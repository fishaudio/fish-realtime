"""OpenAI-compatible ``/v1/chat/completions`` adapter for public vLLM-Omni / SGLang-Omni serving.

Matches ``realtime/fish_duplex/thinker.py``: caller turns travel as standard 16 kHz WAV base64
``input_audio`` parts inside OpenAI ``messages`` (no custom ``/generate`` endpoint, no local
log-mel extractor). Think-while-speaking dual streams run over the same endpoint using:

- **Formulation (F)**: standard streaming ``/v1/chat/completions`` with
  ``chat_template_kwargs={"enable_thinking": true}``, ``skip_special_tokens=false``, and
  ``stop=["</think>"]`` (also handles servers running a ``--reasoning-parser`` that emit
  ``delta.reasoning_content`` / ``delta.reasoning``).
- **Articulation (A)** (Way A in-place continuation: ``opener``, mid-thought ``think``, ``final``,
  ``answer``): closes F's thinking in place inside the final ``assistant`` message and continues
  with ``continue_final_message=true, add_generation_prompt=false``, preserving the default
  ``chat_template.jinja`` and hitting the engine's prefix cache on all audio and F thought tokens.

Cancelling a session closes its HTTP streaming task immediately so vLLM-Omni / SGLang-Omni aborts
generation server-side without requiring a proprietary ``/abort_request`` endpoint.
"""

from __future__ import annotations

import asyncio, base64, json, threading, time
from typing import Callable, Sequence

import aiohttp

from tws.model.adapter import ModelAdapter, Piece, TextPiece
from tws.model.audio import SAMPLE_RATE, pcm_to_wav_bytes
from tws.model.chat_format import (
    DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL, IM_END_TAG, SPECIAL_NAMES, THINK_CLOSE_TAG,
    ByteText, CheckpointText, WavAudioStream, build_chat_payload, hold_suffix, normalize_closed_assistant,
)

__all__ = [
    "DEFAULT_THINKER_MODEL", "DEFAULT_THINKER_URL", "IM_END_TAG", "SPECIAL_NAMES", "THINK_CLOSE_TAG",
    "ByteText", "CheckpointText", "WavAudioStream", "build_chat_payload", "normalize_closed_assistant",
    "ChatStream", "OpenAIChatSession", "OpenAIChatAdapter",
]


class ChatStream:
    """One streamed ``/v1/chat/completions`` request on ``adapter._loop``."""

    def __init__(self, adapter: "OpenAIChatAdapter", ids: list[int], audio: list[str], temperature: float,
                 max_new_tokens: int | None = None) -> None:
        self.adapter = adapter
        self.ids: list[int] = []
        self.finished = False
        self._backend_done = False
        self.ended_at: float | None = None
        self.length_cut = False
        self.error: str | None = None
        self.aborted = False
        self._buf = ""
        self._saw_reasoning = False
        self._closed_think = False
        self.cond = threading.Condition()
        self._done_ev = threading.Event()
        self._task: asyncio.Task | None = None
        payload, self._is_think = build_chat_payload(
            adapter, ids, audio, temperature, max_new_tokens or adapter.max_new_tokens)
        adapter.streams_started += 1
        if not adapter._register_stream(self, self._start(payload)):
            self._mark_finished(error="adapter closed")

    def _mark_finished(self, error: str | None = None) -> None:
        with self.cond:
            if error and self.error is None and not self.aborted:
                self.error = error
            if not self.finished:
                self.finished, self.ended_at = True, time.monotonic()
            self.cond.notify_all()
        self.adapter._unregister_stream(self)
        self._done_ev.set()

    async def _start(self, payload: dict) -> None:
        if self.aborted or self.adapter._closed:
            self._backend_done = True
            self._mark_finished(error=None if self.aborted else "adapter closed")
            return
        self._task = asyncio.create_task(self._read(payload))
        self._task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task) -> None:
        err = None
        if task.cancelled():
            if not self.aborted:
                err = "adapter closed"
        else:
            exc = task.exception()
            if exc is not None and not self.aborted:
                err = f"{type(exc).__name__}: {exc}"
        self._mark_finished(error=err)

    def _emit_ids(self, new_ids: list[int], length_cut: bool = False) -> None:
        with self.cond:
            if new_ids:
                self.ids += new_ids
            if length_cut:
                self.length_cut = True
            self.cond.notify_all()

    async def _read(self, payload: dict) -> None:
        try:
            if self.aborted:
                return
            http = await self.adapter._ensure_http()
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=10.0, sock_read=self.adapter.timeout)
            async with http.post(self.adapter.chat_url, json=payload, headers=self.adapter.headers,
                                 timeout=timeout) as r:
                if r.status != 200:
                    self._backend_done = True
                    raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
                buf = b""
                async for chunk in r.content.iter_any():
                    if self.aborted or self._backend_done:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        self._handle_line(raw_line.rstrip(b"\r"))
                        if self.aborted or self._backend_done:
                            break
                    if self.aborted or self._backend_done:
                        break
                if buf and not self.aborted and not self._backend_done:
                    self._handle_line(buf.rstrip(b"\r"))
                if not self.aborted and not self._backend_done:
                    raise RuntimeError("chat stream ended before terminal frame")
        except asyncio.CancelledError:
            if not self.aborted:
                self._mark_finished(error="adapter closed")
            raise
        except Exception as e:
            if not self.aborted:
                self._mark_finished(error=f"{type(e).__name__}: {e}")
        finally:
            self._mark_finished()

    def _handle_line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        data_bytes = line[5:].strip()
        if not data_bytes:
            return
        if data_bytes == b"[DONE]":
            self._flush_tail(finish_reason="stop", stop_reason=None)
            self._backend_done = True
            return
        d = json.loads(data_bytes)
        if d.get("error"):
            self._backend_done = True
            raise RuntimeError(str(d["error"])[:500])
        for choice in d.get("choices") or ():
            delta = choice.get("delta") or {}
            self._push_delta(delta)
            if self._backend_done:
                return
            fr = choice.get("finish_reason")
            if fr:
                if fr == "abort":
                    self._backend_done = True
                    raise RuntimeError(f"backend aborted generation: {choice.get('stop_reason') or d}")
                self._flush_tail(finish_reason=fr, stop_reason=choice.get("stop_reason"))
                self._backend_done = True
                return

    def _push_delta(self, delta: dict) -> None:
        sp = self.adapter.special
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content = delta.get("content") or ""
        if self._is_think:
            if reasoning:
                self._saw_reasoning = True
                self._emit_ids(self.adapter.tokenize(reasoning))
            if content:
                if self._saw_reasoning:
                    self._closed_think = self._backend_done = True
                    self._emit_ids([sp.think_close])
                    return
                self._buf += content
                if THINK_CLOSE_TAG in self._buf:
                    before, _, _ = self._buf.partition(THINK_CLOSE_TAG)
                    self._buf = ""
                    self._closed_think = self._backend_done = True
                    self._emit_ids(self.adapter.tokenize(before) + [sp.think_close])
                    return
                if IM_END_TAG in self._buf:
                    before, _, _ = self._buf.partition(IM_END_TAG)
                    self._buf = ""
                    self._backend_done = True
                    self._emit_ids(self.adapter.tokenize(before) + [sp.im_end])
                    return
                safe, self._buf = hold_suffix(self._buf, (THINK_CLOSE_TAG, IM_END_TAG))
                if safe:
                    self._emit_ids(self.adapter.tokenize(safe))
            return
        if content:
            self._buf += content
            if IM_END_TAG in self._buf:
                before, _, _ = self._buf.partition(IM_END_TAG)
                self._buf = ""
                self._backend_done = True
                if before:
                    self._emit_ids(self.adapter.tokenize(before))
                return
            safe, self._buf = hold_suffix(self._buf, (IM_END_TAG,))
            if safe:
                self._emit_ids(self.adapter.tokenize(safe))

    def _flush_tail(self, finish_reason: str | None, stop_reason) -> None:
        sp = self.adapter.special
        tail, self._buf = self._buf, ""
        out = self.adapter.tokenize(tail) if tail else []
        if self._is_think and not self._closed_think and (stop_reason == THINK_CLOSE_TAG or (
                self._saw_reasoning and finish_reason == "stop")):
            out.append(sp.think_close)
            self._closed_think = True
        self._emit_ids(out, length_cut=(finish_reason == "length"))

    def get(self, i: int, check: Callable[[], None]) -> int | None:
        with self.cond:
            while len(self.ids) <= i and not self.finished:
                self.cond.wait(0.005)
                check()
            if self.error:
                raise RuntimeError(f"chat stream failed: {self.error}")
            return self.ids[i] if i < len(self.ids) else None

    def abort(self, join_timeout: float = 0.0) -> None:
        need_async = False
        with self.cond:
            if not self.aborted:
                self.aborted = True
                need_async = not self.finished
                self.cond.notify_all()
        if need_async and not self.adapter._schedule(self._abort_async()):
            self._mark_finished()
        if join_timeout > 0:
            self._done_ev.wait(timeout=join_timeout)

    async def _abort_async(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        else:
            self._mark_finished()


class OpenAIChatSession:
    """Session API over OpenAI ``/v1/chat/completions`` streams (compatible with ``DualTurn``)."""

    def __init__(self, adapter: "OpenAIChatAdapter", ids: list[int] | None = None,
                 audio: list[str] | None = None) -> None:
        self.adapter = adapter
        self.ids: list[int] = list(ids or [])
        self.audio: list[str] = list(audio or [])  # ordered base64 16 kHz WAV per audio_pad
        self.stream: ChatStream | None = None
        self.base = 0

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
        while True:
            if self.stream is None:
                self.stream, self.base = ChatStream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
            token = self.stream.get(len(self.ids) - self.base, check)
            if token is not None or not self.stream.length_cut:
                return self.adapter.special.im_end if token is None else token
            if not self.stream.ids:
                raise RuntimeError("chat stream ended at its length cap without a token")
            self.stream = None
            check()

    def once(self, check: Callable[[], None] = lambda: None) -> int | None:
        stream = ChatStream(self.adapter, list(self.ids), list(self.audio), 0.0, max_new_tokens=1)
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
        self.stream, self.base = ChatStream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
        return True

    def close(self) -> None:
        if self.stream is not None:
            self.stream.abort(join_timeout=2.0)
            self.stream = None

    def fork(self) -> "OpenAIChatSession": return OpenAIChatSession(self.adapter, self.ids, self.audio)
    def snapshot(self) -> "OpenAIChatSession": return self.fork()
    def clone(self) -> "OpenAIChatSession": return self.fork()

    def restore(self, snap: "OpenAIChatSession") -> None:
        self._invalidate()
        self.ids, self.audio = list(snap.ids), list(snap.audio)


class OpenAIChatAdapter(ModelAdapter):
    """``ModelAdapter`` backed by a public OpenAI ``/v1/chat/completions`` server (vLLM-Omni / SGLang-Omni)."""

    def __init__(self, base_url: str, model: str = DEFAULT_THINKER_MODEL, text=None,
                 api_key: str = "", max_new_tokens: int = 8192, timeout: float = 120.0) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        root = base_url.rstrip("/")
        self.chat_url = root if root.endswith("/chat/completions") else root + "/chat/completions"
        self.model, self.text = model, text if text is not None else ByteText()
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.max_new_tokens, self.timeout = max_new_tokens, timeout
        self.special, self.vocab_size = self.text.special, self.text.vocab_size
        self.hidden_size = getattr(self.text, "hidden_size", 0)
        self.tokenizer = getattr(self.text, "tokenizer", None)
        self.token_to_id = getattr(self.text, "token_to_id", {})
        self.unused_ids = getattr(self.text, "unused_ids", ())
        self.streams_started = self.restarts = 0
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

    def tokenize(self, text: str) -> list[int]: return self.text.tokenize(text)
    def detokenize(self, ids: Sequence[int]) -> str: return self.text.detokenize(ids)
    def new_session(self) -> OpenAIChatSession: return OpenAIChatSession(self)
    def audio_stream(self) -> WavAudioStream: return WavAudioStream()
    def stats(self) -> dict: return {"streams": self.streams_started, "restarts": self.restarts}

    def _local_only(self, *_args, **_kwargs):
        raise NotImplementedError("chat-backed adapter: decode through new_session(), no local cache or forward")

    new_cache = copy_cache = cache_length = extend = full_logits = register_tokens = save = _local_only
