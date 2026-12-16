"""Realtime1-Mini behind an SGLang-compatible ``/generate`` inference engine: sessions whose next
tokens come from engine-side SSE streams instead of local forwards.

A ``RemoteSession`` holds its context as token ids plus the log-mel features of every audio run
in it (an audio run is a ``<|audio_pad|>`` run of ``get_feat_extract_output_lengths(frames)``
ids; the engine encodes the mels). ``feed`` only appends. The first ``choose`` after the context
changed starts one streamed generation from the whole context (greedy, or the engine's sampling
at ``temperature``); later ``choose`` calls read that stream ahead. While every id fed matches
what the stream produced at that position the stream stays valid; feeding anything else aborts it
and the next ``choose`` starts over from the new context. Forks and snapshots copy the id list
only. ``close`` cancels the stream task immediately and aborts the backend request by ``rid``.

Both incremental-delta and stock cumulative SGLang ``output_ids`` SSE payloads are supported:
when ``meta_info.completion_tokens`` is present, incremental vs. cumulative framing is
disambiguated explicitly and mismatched lengths raise an error; when absent, frames are treated
as incremental deltas.

All HTTP requests reuse one ``aiohttp.ClientSession`` (HTTP keep-alive) on a dedicated background
event-loop thread (synchronized to be running before ``__init__`` returns) so aborting a stalled
stream cancels its socket read immediately and adapter shutdown drains in-flight backend aborts.
"""

from __future__ import annotations

import asyncio, base64, json, threading, time, uuid
from pathlib import Path
from typing import Callable, Sequence

import aiohttp
import torch

from tws.model.adapter import AudioStream, ModelAdapter, Piece, SpecialTokens, TextPiece
from tws.model.audio import HOP, SAMPLE_RATE, CausalLogMel, get_feat_extract_output_lengths


def audio_ids(frames: int) -> int: return int(get_feat_extract_output_lengths(frames))


def extract_delta(existing: Sequence[int], out: Sequence[int], completion_tokens: int | None) -> list[int]:
    """Extract newly generated token ids from incremental or cumulative SGLang SSE frames."""
    if not out:
        return []
    if completion_tokens is None:
        return list(out)
    n_have, n_out = len(existing), len(out)
    if n_have + n_out == completion_tokens:
        return list(out)
    if n_out == completion_tokens and n_out >= n_have and list(out[:n_have]) == list(existing):
        return list(out[n_have:])
    raise RuntimeError(f"engine stream output_ids mismatch: len(output_ids)={n_out}, have={n_have}, completion_tokens={completion_tokens}")


class CheckpointText:
    """Tokenizer and special ids of a checkpoint or Hugging Face repo, without loading weights."""

    def __init__(self, checkpoint: str) -> None:
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        cfg_path = Path(checkpoint) / "config.json"
        if not cfg_path.is_file():
            from huggingface_hub import hf_hub_download
            cfg_path = Path(hf_hub_download(checkpoint, "config.json"))
        config = json.loads(cfg_path.read_text())
        text = config.get("text_config", config)
        self.vocab_size, self.hidden_size = text["vocab_size"], text["hidden_size"]
        ids = self.tokenizer.convert_tokens_to_ids
        self.special = SpecialTokens(ids("<|im_start|>"), ids("<|im_end|>"), ids("<think>"), ids("</think>"),
                                     ids("<|audio_start|>"), ids("<|audio_pad|>"), ids("<|audio_end|>"))
        self.unused_ids = range(len(self.tokenizer), self.vocab_size)

    def tokenize(self, text: str) -> list[int]: return self.tokenizer.encode(text, add_special_tokens=False)
    def detokenize(self, ids: Sequence[int]) -> str: return self.tokenizer.decode(list(ids), skip_special_tokens=False)


class MelStream(AudioStream):
    """Causal log-mel frames [k, n_mels] (time first), so pieces concatenate along time."""

    sample_rate = SAMPLE_RATE

    def __init__(self) -> None: self.mel = CausalLogMel()
    @property
    def patches_per_second(self) -> float: return SAMPLE_RATE / HOP  # mel frames, not patches
    def push(self, waveform: torch.Tensor) -> torch.Tensor: return self.mel.push(waveform).T.contiguous()
    def flush(self) -> torch.Tensor: return self.mel.flush().T.contiguous()


class Stream:
    """One streamed ``/generate`` request running as an asyncio task on ``adapter._loop``."""

    def __init__(self, adapter: "RemoteAdapter", ids: list[int], audio: list[torch.Tensor], temperature: float,
                 max_new_tokens: int | None = None) -> None:
        self.adapter, self.rid = adapter, f"tws-{uuid.uuid4().hex}"
        self.ids: list[int] = []
        self.finished = False
        self._backend_done = False  # True once no backend request is still running
        self.ended_at: float | None = None
        self.length_cut = False
        self.error: str | None = None
        self.aborted = False
        self._abort_sent = False
        self.cond = threading.Condition()
        self._done_ev = threading.Event()
        self._task: asyncio.Task | None = None
        payload = {"rid": self.rid, "input_ids": ids, "stream": True,
                   "sampling_params": {"max_new_tokens": max_new_tokens or adapter.max_new_tokens,
                                       "temperature": float(temperature),
                                       "stop_token_ids": [adapter.special.im_end, adapter.special.think_close]}}
        if audio:
            payload["audio_features"] = [
                {"shape": list(f.shape), "dtype": "float32",
                 "data": base64.b64encode(f.float().contiguous().numpy().tobytes()).decode()} for f in audio]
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

    def _fire_abort_rpc(self) -> None:
        if not self._backend_done and not self._abort_sent:
            self._abort_sent = True
            t = asyncio.create_task(self._post_abort())
            self.adapter._abort_tasks.add(t)
            t.add_done_callback(self.adapter._abort_tasks.discard)

    async def _start(self, payload: dict) -> None:
        if self.aborted or self.adapter._closed:
            self._backend_done = True
            self._mark_finished(error=None if self.aborted else "adapter closed")
            return
        self._task = asyncio.create_task(self._read(payload))
        self._task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task) -> None:
        self.adapter._unregister_stream(self)
        err = None
        if task.cancelled():
            if not self.aborted:
                err = "adapter closed"
        else:
            exc = task.exception()
            if exc is not None and not self.aborted:
                err = f"{type(exc).__name__}: {exc}"
        self._mark_finished(error=err)

    async def _read(self, payload: dict) -> None:
        try:
            if self.aborted:
                return
            http = await self.adapter._ensure_http()
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=10.0, sock_read=self.adapter.timeout)
            async with http.post(self.adapter.url + "/generate", json=payload, timeout=timeout) as r:
                if r.status != 200:
                    self._backend_done = True  # request was rejected, nothing running on server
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
                    raise RuntimeError("engine stream ended before terminal frame")
        except asyncio.CancelledError:
            if not self.aborted:
                self._mark_finished(error="adapter closed")
            raise
        except Exception as e:
            if not self.aborted:
                self._fire_abort_rpc()  # transport/protocol error: backend generation may still be active
                self._mark_finished(error=f"{type(e).__name__}: {e}")
        finally:
            self._mark_finished()

    def _handle_line(self, line: bytes) -> None:
        if line == b"data: [DONE]":
            self._backend_done = True
            return
        if not line.startswith(b"data: "):
            return
        d = json.loads(line[6:])
        if "error" in d:
            self._backend_done = True
            raise RuntimeError(str(d["error"])[:500])
        meta = d.get("meta_info") or {}
        finish = meta.get("finish_reason") or {}
        if finish.get("type"):
            self._backend_done = True
        if finish.get("type") == "abort" and not self.aborted:
            raise RuntimeError(f"engine aborted the request: {str(finish)[:500]}")
        out = d.get("output_ids") or []
        comp = meta.get("completion_tokens")
        with self.cond:
            delta = extract_delta(self.ids, out, comp if isinstance(comp, int) else None)
            if delta:
                self.ids += delta
            self.length_cut = finish.get("type") == "length"
            self.cond.notify_all()

    def get(self, i: int, check: Callable[[], None]) -> int | None:
        """Id ``i`` of the stream, waiting for it; None if the stream ended before it."""
        with self.cond:
            while len(self.ids) <= i and not self.finished:
                self.cond.wait(0.005)
                check()
            if self.error:
                raise RuntimeError(f"engine stream failed: {self.error}")
            return self.ids[i] if i < len(self.ids) else None

    def abort(self, join_timeout: float = 0.0) -> None:
        """Cancel the local stream immediately and ask the engine to abort ``rid`` if still active."""
        need_async = False
        with self.cond:
            if not self.aborted:
                self.aborted = True
                need_async = not self.finished or (not self._backend_done and not self._abort_sent)
                self.cond.notify_all()
        if need_async:
            if not self.adapter._schedule(self._abort_async()):
                self._mark_finished()
        if join_timeout > 0:
            self._done_ev.wait(timeout=join_timeout)

    async def _abort_async(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        else:
            self._mark_finished()
        self._fire_abort_rpc()

    async def _post_abort(self) -> None:
        try:
            http = await self.adapter._ensure_http()
            timeout = aiohttp.ClientTimeout(total=3.0, sock_connect=2.0)
            for attempt in range(2):
                async with http.post(self.adapter.url + "/abort_request", json={"rid": self.rid},
                                     timeout=timeout) as r:
                    if r.status < 400:
                        return
                    if r.status == 404 and attempt == 0:
                        await asyncio.sleep(0.05)  # request may still be registering on the server
                        continue
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            pass


class RemoteSession:
    """Session API of ``runtime.session.Session`` over engine streams (see the module docstring)."""

    def __init__(self, adapter: "RemoteAdapter", ids: list[int] | None = None,
                 audio: list[torch.Tensor] | None = None) -> None:
        self.adapter = adapter
        self.ids: list[int] = list(ids or [])
        self.audio: list[torch.Tensor] = list(audio or [])  # [n_mels, frames] per audio run, in order
        self.stream: Stream | None = None
        self.base = 0  # context length when the stream started

    @property
    def length(self) -> int:
        return len(self.ids)

    def feed(self, pieces: Sequence[Piece]) -> None:
        for piece in pieces:
            if isinstance(piece, TextPiece):
                self._append(piece.ids)
            elif piece.embeds.shape[0]:
                frames = piece.embeds.T.contiguous()  # MelStream output: [frames, n_mels]
                self._invalidate()
                self.audio.append(frames)
                self.ids += [self.adapter.special.audio_pad] * audio_ids(frames.shape[1])

    def feed_text(self, text: str) -> None:
        self._append(self.adapter.tokenize(text))

    def feed_ids(self, ids: Sequence[int]) -> None:
        self._append(list(ids))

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

    def token_ids(self) -> list[int]:
        return list(self.ids)

    def choose(self, temperature: float, check: Callable[[], None] = lambda: None) -> int:
        """The next id of this context (not fed); the turn end if the stream ended without one."""
        while True:
            if self.stream is None:
                self.stream, self.base = Stream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
            token = self.stream.get(len(self.ids) - self.base, check)
            if token is not None or not self.stream.length_cut:
                return self.adapter.special.im_end if token is None else token
            if not self.stream.ids:
                raise RuntimeError("engine stream ended at its length cap without a token")
            self.stream = None
            check()

    def once(self, check: Callable[[], None] = lambda: None) -> int | None:
        """The next id of this context from a one-token greedy request of its own."""
        stream = Stream(self.adapter, list(self.ids), list(self.audio), 0.0, max_new_tokens=1)
        try:
            return stream.get(0, check)
        finally:
            stream.abort(join_timeout=1.0)

    def ready(self) -> int:
        """Ids the stream has delivered beyond this context, now (no waiting, no new request)."""
        s = self.stream
        if s is None:
            return 0
        with s.cond:
            return max(0, len(s.ids) - (len(self.ids) - self.base))

    def pump(self, temperature: float, check: Callable[[], None] = lambda: None) -> bool:
        """Non-blockingly ensure a stream is running: start one if absent, or continue one cut at cap."""
        s = self.stream
        if s is not None:
            with s.cond:
                if not (s.finished and len(self.ids) - self.base >= len(s.ids)):
                    return False
                error, cut, empty = s.error, s.length_cut, not s.ids
            if error:
                raise RuntimeError(f"engine stream failed: {error}")
            if not cut:
                return False
            if empty:
                raise RuntimeError("engine stream ended at its length cap without a token")
        check()
        self.stream, self.base = Stream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
        return True

    def close(self) -> None:
        if self.stream is not None:
            self.stream.abort(join_timeout=2.0)
            self.stream = None

    def fork(self) -> "RemoteSession": return RemoteSession(self.adapter, self.ids, self.audio)
    def snapshot(self) -> "RemoteSession": return self.fork()
    def clone(self) -> "RemoteSession": return self.fork()

    def restore(self, snap: "RemoteSession") -> None:
        self._invalidate()
        self.ids, self.audio = list(snap.ids), list(snap.audio)


class RemoteAdapter(ModelAdapter):
    """Text and audio front end of ``text`` (``CheckpointText``, or a mock adapter in tests) with
    decoding on the engine at ``url``; sessions only (``new_session``), no cache or forward."""

    def __init__(self, url: str, text, max_new_tokens: int = 2048, timeout: float = 600.0) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.url, self.text, self.max_new_tokens, self.timeout = url.rstrip("/"), text, max_new_tokens, timeout
        self.special, self.vocab_size = text.special, text.vocab_size
        self.hidden_size = getattr(text, "hidden_size", 0)
        self.tokenizer = getattr(text, "tokenizer", None)
        self.token_to_id = getattr(text, "token_to_id", {})
        self.unused_ids = getattr(text, "unused_ids", ())
        self.streams_started = self.restarts = 0
        self._closed = False
        self._lock = threading.Lock()
        self._http: aiohttp.ClientSession | None = None
        self._active_streams: set[Stream] = set()
        self._abort_tasks: set[asyncio.Task] = set()
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()
        self._loop.call_soon(ready.set)
        self._thread = threading.Thread(target=self._loop.run_forever, name="remote-http", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    def _register_stream(self, stream: Stream, coro) -> bool:
        with self._lock:
            if self._closed or not self._loop.is_running():
                coro.close()
                return False
            self._active_streams.add(stream)
            asyncio.run_coroutine_threadsafe(coro, self._loop)
            return True

    def _unregister_stream(self, stream: Stream) -> None:
        with self._lock:
            self._active_streams.discard(stream)

    def _schedule(self, coro) -> bool:
        with self._lock:
            if not self._closed and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, self._loop)
                return True
        coro.close()
        return False

    async def _shutdown_async(self, active: list[Stream]) -> None:
        with self._lock:
            streams = list(dict.fromkeys([*active, *self._active_streams]))
        for stream in streams:
            with stream.cond:
                if not stream.aborted and stream.error is None:
                    stream.error = "adapter closed"
                stream.aborted = True
                stream.cond.notify_all()
            await stream._abort_async()
        if self._abort_tasks:
            try:
                await asyncio.wait_for(asyncio.gather(*list(self._abort_tasks), return_exceptions=True), timeout=3.0)
            except asyncio.TimeoutError:
                pass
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

    @classmethod
    def connect(cls, url: str, checkpoint: str, **kw) -> "RemoteAdapter": return cls(url, CheckpointText(checkpoint), **kw)
    def tokenize(self, text: str) -> list[int]: return self.text.tokenize(text)
    def detokenize(self, ids: Sequence[int]) -> str: return self.text.detokenize(ids)
    def new_session(self) -> RemoteSession: return RemoteSession(self)
    def audio_stream(self) -> MelStream: return MelStream()
    def stats(self) -> dict: return {"streams": self.streams_started, "restarts": self.restarts}

    def _local_only(self, *_args, **_kwargs):
        raise NotImplementedError("engine-backed adapter: decode through new_session(), no local cache or forward")

    new_cache = copy_cache = cache_length = extend = full_logits = register_tokens = save = _local_only
