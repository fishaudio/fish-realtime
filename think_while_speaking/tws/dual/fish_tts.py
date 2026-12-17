"""Streaming speech synthesis for Think-While-Speaking, aligned with ``realtime/fish_duplex/tts.py``.

Two backends yield float32 16 kHz mono PCM pieces as audio arrives (for ``media.SpeechWorker``):

- ``SpeechServerTTS``: local OpenAI-compatible ``/v1/audio/speech`` (SGLang-Omni / vLLM-Omni
  serving ``fishaudio/s2-pro``) with a reference clip + transcript (defaulting to
  ``../realtime/voices/agent.wav``), streaming 44.1 kHz PCM resampled to 16 kHz via ``soxr``;
- ``FishStreamTTS``: hosted Fish Audio API (``https://api.fish.audio/v1/tts``), requesting
  16 kHz PCM directly using ``FISH_API_KEY`` (or ``key_file``).

Both backends run over a shared ``aiohttp.ClientSession`` on a background event loop so:
- transient errors before the first audio byte are retried up to 4 times with backoff;
- calling ``abort()`` on an in-flight stream cancels its HTTP task immediately (even while
  stalled on connect, headers, body read, or retry sleep), unblocking ``SpeechWorker``.
"""

from __future__ import annotations

import asyncio
import base64
import os
import queue
import threading
from pathlib import Path
from typing import Iterator

import aiohttp
import numpy as np

from tws.dual.media import RATE

FISH_URL = "https://api.fish.audio/v1/tts"
FISH_MODEL = "s2-pro"
# Public Fish Audio reference_id: s2-pro samples a random voice per request when reference_id is omitted,
# which would change speaker timbre on every streamed clause.
FISH_VOICE = "faccba1a8ac54016bcfc02761285e67f"  # public library: 温柔动听女声 (gentle Chinese/bilingual female)
SERVER_URL = "http://127.0.0.1:8091/v1"
SERVER_MODEL = "fishaudio/s2-pro"
SERVER_NATIVE_RATE = 44100
DEFAULT_VOICE = Path(__file__).resolve().parents[3] / "realtime" / "voices" / "agent.wav"
_DONE = object()


def resolve_fish_key(api_key: str = "", key_file: str = "", key_env: str = "FISH_API_KEY") -> str:
    """Resolve a Fish Audio API key from explicit value, ``key_env``, or ``key_file``."""
    key = (api_key or os.environ.get(key_env, "")).strip()
    if not key and key_file:
        key = Path(key_file).expanduser().read_text().strip()
    if not key:
        raise ValueError(f"Fish Audio API key required: set {key_env} or pass --fish-key-file")
    return key


class _AudioStream(Iterator[np.ndarray]):
    """Interruptible iterator yielding float32 16 kHz PCM pieces from an ``aiohttp`` stream task."""

    def __init__(self, tts: "_BaseTTS", text: str) -> None:
        self._tts = tts
        self._q: queue.Queue = queue.Queue()
        self._aborted = False
        self._closed = False
        self._done_pushed = False
        self._lock = threading.Lock()
        self._task: asyncio.Task | None = None
        if not tts._register_stream(self, self._start(text)):
            self._finish(RuntimeError("TTS client is closed"))

    def _finish(self, err: BaseException | None = None) -> None:
        with self._lock:
            if self._done_pushed:
                return
            self._done_pushed = True
        self._tts._unregister_stream(self)
        self._q.put((_DONE, None if self._aborted else err))

    async def _start(self, text: str) -> None:
        if self._aborted or self._tts._closed:
            self._finish(None if self._aborted else RuntimeError("TTS client is closed"))
            return
        self._task = asyncio.create_task(self._run(text))
        self._task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            self._finish(None if self._aborted else RuntimeError("TTS client is closed"))
        else:
            self._finish(task.exception())

    async def _run(self, text: str) -> None:
        err: BaseException | None = None
        try:
            await self._tts._stream_with_retry(text, self._emit)
        except asyncio.CancelledError:
            if not self._aborted:
                err = RuntimeError("TTS client is closed")
        except Exception as exc:  # noqa: BLE001
            if not self._aborted:
                err = exc
        finally:
            self._finish(err)

    def _emit(self, pcm: np.ndarray) -> None:
        if not self._aborted and len(pcm):
            self._q.put((pcm, None))

    def abort(self) -> None:
        """Immediately cancel any in-flight HTTP connect, read, or retry backoff."""
        if self._aborted:
            return
        self._aborted = True
        self._finish(None)
        self._tts._schedule(self._cancel_task())

    async def _cancel_task(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.abort()

    def __iter__(self) -> "_AudioStream":
        return self

    def __next__(self) -> np.ndarray:
        if self._closed or self._aborted:
            raise StopIteration
        item, err = self._q.get()
        if item is _DONE:
            self._closed = True
            if err is not None and not self._aborted:
                raise err
            raise StopIteration
        return item


class _BaseTTS:
    native_rate = RATE

    def __init__(self, url: str, headers: dict[str, str], timeout: float = 120.0,
                 connect_timeout: float = 10.0, read_timeout: float = 30.0, retries: int = 4) -> None:
        self.url = url
        self.headers = headers
        self.timeout = aiohttp.ClientTimeout(total=timeout, sock_connect=connect_timeout, sock_read=read_timeout)
        self.retries = max(1, retries)
        self._closed = False
        self._lock = threading.Lock()
        self._active_streams: set[_AudioStream] = set()
        self._http: aiohttp.ClientSession | None = None
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()
        self._loop.call_soon(ready.set)
        self._thread = threading.Thread(target=self._loop.run_forever, name="tts-http", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)

    def _register_stream(self, stream: _AudioStream, coro) -> bool:
        with self._lock:
            if self._closed or not self._loop.is_running():
                coro.close()
                return False
            self._active_streams.add(stream)
            asyncio.run_coroutine_threadsafe(coro, self._loop)
            return True

    def _unregister_stream(self, stream: _AudioStream) -> None:
        with self._lock:
            self._active_streams.discard(stream)

    def _schedule(self, coro) -> bool:
        with self._lock:
            if not self._closed and self._loop.is_running():
                asyncio.run_coroutine_threadsafe(coro, self._loop)
                return True
        coro.close()
        return False

    def _body(self, text: str) -> dict:
        raise NotImplementedError

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    def _make_resampler(self):
        if self.native_rate == RATE:
            return None
        try:
            import soxr
        except ImportError as exc:
            raise ImportError(
                f"soxr is required for streaming resampling ({self.native_rate} Hz -> {RATE} Hz): "
                "install with `pip install soxr`"
            ) from exc
        return soxr.ResampleStream(self.native_rate, RATE, 1, dtype="float32", quality="HQ")

    async def _stream_with_retry(self, text: str, emit) -> None:
        last: object = "no audio"
        http = await self._ensure_http()
        for attempt in range(self.retries):
            got = False
            try:
                resampler = self._make_resampler()
                async with http.post(self.url, json=self._body(text), headers=self.headers, timeout=self.timeout) as r:
                    if r.status != 200:
                        msg = f"HTTP {r.status}: {(await r.text())[:200]}"
                        if r.status == 429 or r.status >= 500:
                            raise aiohttp.ClientError(msg)
                        raise RuntimeError(f"speech error for {text[:40]!r}: {msg}")
                    carry = b""
                    async for data in r.content.iter_any():
                        data = carry + data
                        cut = len(data) & ~1
                        carry = data[cut:]
                        if not cut:
                            continue
                        pcm = np.frombuffer(data[:cut], dtype="<i2").astype(np.float32) / 32768.0
                        if resampler is not None:
                            pcm = resampler.resample_chunk(pcm)
                        if len(pcm):
                            got = True
                            emit(pcm)
                    if resampler is not None:
                        tail = resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                        if len(tail):
                            got = True
                            emit(tail)
                if got:
                    return
                last = "no audio"
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                if got:
                    raise RuntimeError(f"speech broke off in {text[:40]!r}: {exc}") from exc
                last = exc
            if attempt + 1 < self.retries:
                await asyncio.sleep(0.3 * 2**attempt)
        raise RuntimeError(f"no speech for {text[:40]!r}: {last}")

    def stream(self, text: str) -> _AudioStream:
        return _AudioStream(self, text)

    __call__ = stream

    async def _shutdown_async(self) -> None:
        with self._lock:
            active = list(self._active_streams)
        for stream in active:
            stream._finish(RuntimeError("TTS client is closed"))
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
        for stream in active:
            stream._finish(RuntimeError("TTS client is closed"))
        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_async(), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                fut.cancel()
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()


class SpeechServerTTS(_BaseTTS):
    """OpenAI-compatible ``/v1/audio/speech`` streamer (SGLang-Omni / vLLM-Omni ``s2-pro``)."""

    def __init__(self, base_url: str = SERVER_URL, model: str = SERVER_MODEL,
                 voice: str | Path = DEFAULT_VOICE, voice_text: str = "",
                 native_rate: int = SERVER_NATIVE_RATE, timeout: float = 120.0) -> None:
        ref = Path(voice)
        if not voice_text:
            txt = ref.with_suffix(".txt")
            if not txt.is_file():
                raise ValueError(f"What does {ref} say? Pass --voice-text or place a .txt file beside it.")
            voice_text = txt.read_text(encoding="utf-8").strip()
        self.native_rate = native_rate
        self._make_resampler()  # fail fast if soxr is missing
        kind = ref.suffix.lstrip(".").replace("mp3", "mpeg") or "wav"
        ref_b64 = base64.b64encode(ref.read_bytes()).decode("ascii")
        self.options = {
            "model": model, "voice": "default", "response_format": "pcm", "stream": True,
            "ref_audio": f"data:audio/{kind};base64,{ref_b64}", "ref_text": voice_text,
        }
        self.name = f"server:{model}:voice={ref.name}"
        super().__init__(base_url.rstrip("/") + "/audio/speech", headers={}, timeout=timeout)

    def _body(self, text: str) -> dict:
        return {**self.options, "input": text}


class FishStreamTTS(_BaseTTS):
    """Hosted Fish Audio API (``https://api.fish.audio/v1/tts``) 16 kHz PCM streamer."""

    def __init__(self, key_file: str = "", model: str = FISH_MODEL, voice: str = FISH_VOICE,
                 url: str = FISH_URL, timeout: float = 60.0, api_key: str = "",
                 key_env: str = "FISH_API_KEY") -> None:
        self.key = resolve_fish_key(api_key=api_key, key_file=key_file, key_env=key_env)
        endpoint = url if url.rstrip("/").endswith("/v1/tts") else url.rstrip("/") + "/v1/tts"
        self.model, self.voice = model, voice
        self.name = f"fish:{model}:voice={voice or 'default'}"
        super().__init__(endpoint, headers={"Authorization": f"Bearer {self.key}", "model": model}, timeout=timeout)

    def _body(self, text: str) -> dict:
        body = {"text": text, "format": "pcm", "sample_rate": RATE, "latency": "balanced", "normalize": True}
        if self.voice:
            body["reference_id"] = self.voice
        return body


def build_tts(kind: str, tts_url: str = "", tts_model: str = "", voice: str = "",
              voice_text: str = "", key_env: str = "FISH_API_KEY", key_file: str = ""):
    """Create the configured streaming TTS backend (``server`` = local s2-pro, ``fish`` = hosted Fish API)."""
    if kind == "server":
        return SpeechServerTTS(
            base_url=tts_url or SERVER_URL,
            model=tts_model or SERVER_MODEL,
            voice=voice or DEFAULT_VOICE,
            voice_text=voice_text,
        )
    if kind == "fish":
        return FishStreamTTS(
            key_file=key_file,
            model=tts_model or FISH_MODEL,
            voice=voice or FISH_VOICE,
            url=tts_url or FISH_URL,
            key_env=key_env,
        )
    raise ValueError(f"unsupported tts backend: {kind!r}")
