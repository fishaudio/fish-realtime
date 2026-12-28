"""OpenAI-compatible ``/v1/chat/completions`` adapter for public vLLM-Omni / SGLang-Omni serving.

Matches ``realtime/fish_duplex/thinker.py``: caller turns travel as standard 16 kHz WAV base64
``input_audio`` parts inside OpenAI ``messages`` (no custom ``/generate`` endpoint, no local
log-mel extractor). Think-while-speaking dual streams run over the same endpoint using:

- **Formulation (F)**: standard streaming ``/v1/chat/completions`` with
  ``chat_template_kwargs={"enable_thinking": true}``, ``skip_special_tokens=false``, and
  ``stop=["</think>"]`` (also handles ``--reasoning-parser`` ``delta.reasoning_content``).
- **Articulation (A)** (Way A in-place continuation): closes F's thinking in place inside the
  final ``assistant`` message and continues with ``continue_final_message=true,
  add_generation_prompt=false``, preserving the default ``chat_template.jinja`` and hitting the
  engine's prefix cache on all audio and F thought tokens. Mid-thought calls hard-block tool
  calls; final calls support both raw ``<tool_call>`` parsing and structured ``delta.tool_calls``.
"""

from __future__ import annotations

import asyncio, base64, threading
from typing import Callable, Sequence

import aiohttp

from tws.model.adapter import ModelAdapter, Piece, TextPiece
from tws.model.audio import SAMPLE_RATE, pcm_to_wav_bytes
from tws.model.chat_format import (
    DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL, IM_END_TAG, SPECIAL_NAMES, THINK_CLOSE_TAG,
    ByteText, CheckpointText, WavAudioStream, build_chat_payload, normalize_closed_assistant,
)
from tws.model.chat_stream import ChatStream
from tws.model.tools import ToolCall

__all__ = [
    "DEFAULT_THINKER_MODEL", "DEFAULT_THINKER_URL", "IM_END_TAG", "SPECIAL_NAMES", "THINK_CLOSE_TAG",
    "ByteText", "CheckpointText", "WavAudioStream", "build_chat_payload", "normalize_closed_assistant",
    "ToolCall", "ChatStream", "OpenAIChatSession", "OpenAIChatAdapter",
]


class OpenAIChatSession:
    """Session API over OpenAI ``/v1/chat/completions`` streams (compatible with ``DualTurn``)."""

    def __init__(self, adapter: "OpenAIChatAdapter", ids: list[int] | None = None,
                 audio: list[str] | None = None, tools: Sequence[dict] = (),
                 server_parses: bool | None = None, turn_meta: dict[int, dict] | None = None,
                 top_p: float | None = None, seed: int | None = None,
                 stream_usage: bool | None = None) -> None:
        self.adapter = adapter
        self.ids: list[int] = list(ids or [])
        self.audio: list[str] = list(audio or [])  # ordered base64 16 kHz WAV per audio_pad
        self.tools: list[dict] = list(tools)
        self.server_parses = adapter.server_parses if server_parses is None else server_parses
        self.turn_meta: dict[int, dict] = dict(turn_meta or {})
        self.top_p = adapter.top_p if top_p is None else top_p
        self.seed = adapter.seed if seed is None else seed
        self.stream_usage = adapter.stream_usage if stream_usage is None else bool(stream_usage)
        self.allow_tools = False
        self.tool_calls: tuple[ToolCall, ...] = ()
        self._tool_blocked = False
        self.stream: ChatStream | None = None
        self.base = 0

    def configure_sampling(self, top_p: float | None = None, seed: int | None = None,
                           stream_usage: bool | None = None) -> None:
        if top_p is not None:
            self.top_p = float(top_p)
        if seed is not None:
            self.seed = int(seed)
        if stream_usage is not None:
            self.stream_usage = bool(stream_usage)

    @property
    def tool_blocked(self) -> bool:
        return self._tool_blocked or bool(self.stream is not None and self.stream.tool_blocked)

    def configure_tools(self, tools: Sequence[dict], history, has_system: bool) -> None:
        self.tools = list(tools)
        off = 1 if has_system else 0
        self.turn_meta = {}
        for i, t in enumerate(history):
            if getattr(t, "tool_calls", ()):
                self.turn_meta[off + i] = {"tool_calls": tuple(t.tool_calls)}
            elif t.role == "tool":
                self.turn_meta[off + i] = {"tool_call_id": getattr(t, "tool_call_id", "")}

    def enable_tools(self, allow: bool = True) -> None:
        self.allow_tools = bool(allow)

    def _new_stream(self, temperature: float, max_new_tokens: int | None = None,
                    extra_ids: Sequence[int] = (), raw_parser=None) -> ChatStream:
        ids = list(self.ids) + list(extra_ids) if extra_ids else list(self.ids)
        return ChatStream(self.adapter, ids, list(self.audio), temperature,
                          max_new_tokens=max_new_tokens, tools=self.tools, server_parses=self.server_parses,
                          turn_meta=self.turn_meta, allow_tools=self.allow_tools, raw_parser=raw_parser,
                          top_p=self.top_p, seed=self.seed, stream_usage=self.stream_usage)

    @property
    def length(self) -> int: return len(self.ids)

    def feed(self, pieces: Sequence[Piece]) -> None:
        for piece in pieces:
            if isinstance(piece, TextPiece):
                self._append(piece.ids)
            elif piece.embeds.shape[0]:
                wav = pcm_to_wav_bytes(piece.embeds[:, 0].detach().cpu().numpy(), SAMPLE_RATE)
                self._invalidate()
                self.audio.append(base64.b64encode(wav).decode("ascii"))
                self.ids.append(self.adapter.special.audio_pad)

    def feed_text(self, text: str) -> None: self._append(self.adapter.tokenize(text))
    def feed_ids(self, ids: Sequence[int]) -> None: self._append(list(ids))

    def _append(self, ids: list[int]) -> None:
        for token in ids:
            s = self.stream
            if s is not None:
                with s.cond:
                    matched = len(self.ids) - self.base < len(s.ids) and s.ids[len(self.ids) - self.base] == token
                if not matched:
                    self._invalidate()
            self.ids.append(token)

    def _invalidate(self) -> None:
        if self.stream is not None:
            self.stream.abort()
            self.adapter.restarts += 1
            self.stream = None

    def token_ids(self) -> list[int]: return list(self.ids)

    def choose(self, temperature: float, check: Callable[[], None] = lambda: None) -> int:
        raw_len = 0
        while True:
            if self.stream is None:
                self.stream, self.base = self._new_stream(temperature), len(self.ids)
            token = self.stream.get(len(self.ids) - self.base, check)
            if token is not None or not self.stream.length_cut:
                if token is None:
                    self.tool_calls = self.stream.tool_calls
                    self._tool_blocked = self.stream.tool_blocked
                    return self.adapter.special.im_end
                return token
            raw = self.stream._raw_tools
            if raw is not None and raw.calling:
                if len(raw.text) <= raw_len and not self.stream.ids:
                    raise RuntimeError("chat stream ended at its length cap without tool progress")
                raw_len = len(raw.text)
                self.stream, self.base = self._new_stream(
                    temperature, extra_ids=self.adapter.tokenize(raw.text), raw_parser=raw), len(self.ids)
                check()
                continue
            if self.stream._delta_calls:
                raise RuntimeError("structured tool_calls truncated by max_tokens")
            if not self.stream.ids:
                raise RuntimeError("chat stream ended at its length cap without a token")
            self.stream = None
            check()

    def once(self, check: Callable[[], None] = lambda: None) -> int | None:
        stream = self._new_stream(0.0, max_new_tokens=1)
        try:
            return stream.get(0, check)
        finally:
            stream.abort(join_timeout=1.0)

    def ready(self) -> int:
        s = self.stream
        if s is None:
            return 0
        with s.cond:
            return max(0, len(s.ids) - (len(self.ids) - self.base))

    def pump(self, temperature: float, check: Callable[[], None] = lambda: None) -> bool:
        s = self.stream
        if s is not None:
            with s.cond:
                if not (s.finished and len(self.ids) - self.base >= len(s.ids)):
                    return False
                error, cut, empty = s.error, s.length_cut, not s.ids
            if error:
                raise RuntimeError(f"chat stream failed: {error}")
            if not cut:
                return False
            if empty:
                raise RuntimeError("chat stream ended at its length cap without a token")
        check()
        self.stream, self.base = self._new_stream(temperature), len(self.ids)
        return True

    def close(self) -> None:
        if self.stream is not None:
            self.stream.abort(join_timeout=2.0)
            self.stream = None

    def fork(self) -> "OpenAIChatSession":
        return OpenAIChatSession(self.adapter, self.ids, self.audio, self.tools, self.server_parses,
                                 self.turn_meta, self.top_p, self.seed, self.stream_usage)
    def snapshot(self) -> "OpenAIChatSession": return self.fork()
    def clone(self) -> "OpenAIChatSession": return self.fork()

    def restore(self, snap: "OpenAIChatSession") -> None:
        self._invalidate()
        self.ids, self.audio, self.tool_calls, self._tool_blocked = list(snap.ids), list(snap.audio), (), False


class OpenAIChatAdapter(ModelAdapter):
    """``ModelAdapter`` backed by a public OpenAI ``/v1/chat/completions`` server (vLLM-Omni / SGLang-Omni)."""

    def __init__(self, base_url: str, model: str = DEFAULT_THINKER_MODEL, text=None,
                 api_key: str = "", max_new_tokens: int = 8192, timeout: float = 120.0,
                 server_parses: bool = False, top_p: float | None = None,
                 seed: int | None = None, stream_usage: bool = False) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        root = base_url.rstrip("/")
        self.chat_url = root if root.endswith("/chat/completions") else root + "/chat/completions"
        self.model, self.text, self.server_parses = model, text if text is not None else ByteText(), server_parses
        self.top_p, self.seed, self.stream_usage = top_p, seed, bool(stream_usage)
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.max_new_tokens, self.timeout = max_new_tokens, timeout
        self.special, self.vocab_size = self.text.special, self.text.vocab_size
        self.hidden_size = getattr(self.text, "hidden_size", 0)
        self.tokenizer = getattr(self.text, "tokenizer", None)
        self.token_to_id = getattr(self.text, "token_to_id", {})
        self.unused_ids = getattr(self.text, "unused_ids", ())
        self.streams_started = self.restarts = 0
        self.usage_records: list[tuple[bool, dict]] = []
        self._closed = False
        self._lock = threading.Lock()
        self._http: aiohttp.ClientSession | None = None
        self._active_streams: set[ChatStream] = set()
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()
        self._loop.call_soon(ready.set)
        self._thread = threading.Thread(target=self._loop.run_forever, name="openai-chat", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)

    @classmethod
    def connect(cls, base_url: str, model: str = DEFAULT_THINKER_MODEL, api_key: str = "",
                tokenizer: str = "", **kw) -> "OpenAIChatAdapter":
        if tokenizer == "none":
            text = ByteText()
        elif tokenizer:
            text = CheckpointText(tokenizer)
        else:
            try:
                text = CheckpointText(model)
            except Exception as exc:  # noqa: BLE001 - fall back offline so local servers still start
                print(f"warning: tokenizer load for {model!r} failed ({exc}); using byte-level fallback", flush=True)
                text = ByteText()
        return cls(base_url, model=model, text=text, api_key=api_key, **kw)

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
        return self._http

    def _register_stream(self, stream: ChatStream, coro) -> bool:
        with self._lock:
            if self._closed or not self._loop.is_running():
                coro.close()
                return False
            self._active_streams.add(stream)
            asyncio.run_coroutine_threadsafe(coro, self._loop)
            return True

    def _unregister_stream(self, stream: ChatStream) -> None:
        with self._lock:
            self._active_streams.discard(stream)

    def _schedule(self, coro) -> bool:
        with self._lock:
            if not self._closed and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, self._loop)
                return True
        coro.close()
        return False

    async def _shutdown_async(self, active: list[ChatStream]) -> None:
        with self._lock:
            streams = list(dict.fromkeys([*active, *self._active_streams]))
        for stream in streams:
            with stream.cond:
                if not stream.aborted and stream.error is None:
                    stream.error = "adapter closed"
                stream.aborted = True
                stream.cond.notify_all()
            await stream._abort_async()
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks(self._loop) if t is not current and not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self._http is not None and not self._http.closed:
            await self._http.close()
        self._http = None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active = list(self._active_streams)
        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(active), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                fut.cancel()
            self._loop.call_soon_threadsafe(self._loop.stop)
        for stream in active:
            stream._mark_finished(error="adapter closed")
        self._thread.join(timeout=5.0)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()

    def record_usage(self, usage: dict, *, is_think: bool = False) -> None:
        with self._lock:
            self.usage_records.append((bool(is_think), dict(usage)))

    def pop_usage(self) -> list[tuple[bool, dict]]:
        with self._lock:
            out = list(self.usage_records)
            self.usage_records.clear()
            return out

    def tokenize(self, text: str) -> list[int]: return self.text.tokenize(text)

    def split_stable(self, text: str) -> tuple[list[int], str]:
        """Ids of streamed ``text`` that later text cannot change, and the rest of the text (see ``CheckpointText``)."""
        split = getattr(self.text, "split_stable", None)
        return split(text) if split is not None else (self.text.tokenize(text), "")

    def detokenize(self, ids: Sequence[int]) -> str: return self.text.detokenize(ids)
    def new_session(self) -> OpenAIChatSession: return OpenAIChatSession(self)
    def audio_stream(self) -> WavAudioStream: return WavAudioStream()
    def stats(self) -> dict: return {"streams": self.streams_started, "restarts": self.restarts}

    def _local_only(self, *_args, **_kwargs):
        raise NotImplementedError("chat-backed adapter: decode through new_session(), no local cache or forward")

    new_cache = copy_cache = cache_length = extend = full_logits = register_tokens = save = _local_only
