"""Live transcript of the user's voice for the web UI and session log (the model itself hears raw audio).

One Fish Audio realtime STT session per conversation over ``wss://api.fish.audio/v1/asr/realtime``
with ``Authorization: Bearer <key>``. Messages are binary msgpack frames: first ``config``
(16 kHz pcm_s16le mono, server VAD with 700 ms silence timeout and drafts). The STT turns are
display speech pieces, independent of turn-taking events.

``on_text(kind, turn, text, start_ms, end_ms)`` (on the event loop) receives ``start``, ``draft``,
and ``final`` updates, or ``kind="failed"`` once if the session cannot open or breaks. Audio fed
before the session opens is buffered and sent once connected. ``close`` sends ``audio_done`` and
waits up to ``wait`` seconds for ``session_done``. Failures only stop transcription and never
interrupt the conversation. The API key is never logged.
"""

from __future__ import annotations

import asyncio
import re
from typing import Callable

from tws.dual.fish_tts import resolve_fish_key

URL = "wss://api.fish.audio/v1/asr/realtime"
SR = 16000
CHUNK_BYTES = SR * 2 // 10  # 100 ms of pcm_s16le per audio message
KEEPALIVE_S = 10.0  # the server drops a session idle for 30 s
READY_TIMEOUT_S = 15.0  # deadline for session_started after WebSocket upgrade
MAX_PENDING_CHUNKS = 100  # cap pre-connection audio buffer (~10 s)
CONFIG = {"type": "config", "protocol_version": 1,
          "audio": {"format": "pcm_s16le", "sample_rate": SR, "channels": 1},
          "turn_detection": {"mode": "vad", "silence_timeout_ms": 700},
          "results": {"drafts": True, "vad_events": False, "diarize": False, "tag_audio_events": False},
          "client_reference_id": "fish-tws"}
_SPEAKER = re.compile(r"<\|speaker:\d+\|>")


def clean(text: str | None) -> str:
    return " ".join(_SPEAKER.sub(" ", text or "").split())


class FishStt:
    def __init__(self, key_file: str, on_text: Callable[..., None], url: str = URL,
                 api_key: str = "", key_env: str = "FISH_API_KEY") -> None:
        self.key = resolve_fish_key(api_key=api_key, key_file=key_file, key_env=key_env)
        self.on_text, self.url = on_text, url
        self.status = "connecting"  # connecting | open | failed | closed
        self.starts: dict[int, int] = {}  # STT turn -> its speech start (ms)
        self.sent_bytes = 0
        self._dropped_ms = 0  # offset for audio evicted before connection opened
        self._pending = bytearray()
        self._q: asyncio.Queue = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._writer: asyncio.Task | None = None
        self._done = asyncio.Event()  # session_done, a failure or the reader's end
        self._ending = False  # audio_done is queued (sent once the session is open)
        self._ws = self._http = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    def feed(self, pcm16: bytes) -> None:
        if self.status in ("failed", "closed") or self._ending:
            return
        self._pending += pcm16
        if len(self._pending) >= CHUNK_BYTES:
            self._flush()

    def _flush(self) -> None:
        if self._pending:
            if self.status == "connecting" and self._q.qsize() >= MAX_PENDING_CHUNKS:
                try:
                    dropped = self._q.get_nowait()  # drop oldest chunk to bound pre-connect memory
                    self._dropped_ms += len(dropped.get("data", b"")) * 1000 // (SR * 2)
                except asyncio.QueueEmpty:
                    pass
            self.sent_bytes += len(self._pending)
            self._q.put_nowait({"type": "audio", "data": bytes(self._pending)})
            self._pending.clear()

    async def close(self, wait: float = 2.5) -> None:
        """Queue what is left and ``audio_done`` (still connecting: they go out in order once open); wait up to
        ``wait`` s for ``session_done``; then stop."""
        if self.status in ("connecting", "open"):
            if not self._ending:
                self._ending = True
                self._flush()
                self._q.put_nowait({"type": "audio_done"})
            try:
                await asyncio.wait_for(self._done.wait(), wait)
            except asyncio.TimeoutError:
                pass
        if self.status != "failed":
            self.status = "closed"
        for task in (self._writer, self._task):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(t for t in (self._writer, self._task) if t is not None), return_exceptions=True)
        for closing in (self._ws, self._http):
            if closing is not None and not closing.closed:
                try:
                    await asyncio.wait_for(closing.close(), 1.0)
                except Exception:  # noqa: BLE001 - the socket is gone either way
                    pass

    def _fail(self, why: str) -> None:
        if self.status not in ("failed", "closed"):
            self.status = "failed"
            self._done.set()
            self.on_text("failed", None, why[:200], None, None)

    async def _run(self) -> None:
        import aiohttp
        import msgpack

        try:
            self._http = aiohttp.ClientSession()
            for attempt in range(3):  # a busy server (429 / 503) is tried again
                try:
                    self._ws = await asyncio.wait_for(self._http.ws_connect(
                        self.url, headers={"Authorization": f"Bearer {self.key}"}, max_msg_size=4 << 20), 15.0)
                    break
                except aiohttp.WSServerHandshakeError as e:
                    if e.status not in (429, 503) or attempt == 2:
                        raise
                    await asyncio.sleep(2.0 * (attempt + 1))
            await self._ws.send_bytes(msgpack.packb(CONFIG))
            ready_deadline = asyncio.get_running_loop().time() + READY_TIMEOUT_S
            while self.status in ("connecting", "open"):
                if self.status == "connecting":
                    rem = ready_deadline - asyncio.get_running_loop().time()
                    if rem <= 0:
                        raise asyncio.TimeoutError("STT session_started timed out")
                    msg = await asyncio.wait_for(self._ws.receive(), rem)
                else:
                    msg = await self._ws.receive()
                if msg.type != aiohttp.WSMsgType.BINARY:
                    if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        self._fail(f"closed {self._ws.close_code}")
                    continue
                m = msgpack.unpackb(msg.data, raw=False)
                if isinstance(m, dict):
                    self._message(m)
                if self.status == "open" and self._writer is None:
                    self._writer = asyncio.create_task(self._write(msgpack.packb))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - refused, DNS, timeout, a broken socket
            self._fail(f"{type(e).__name__}: {e}")
        finally:
            self._done.set()
            if self._writer is not None:
                self._writer.cancel()
            for closing in (self._ws, self._http):
                if closing is not None and not closing.closed:
                    try:
                        await asyncio.wait_for(closing.close(), 1.0)
                    except Exception:  # noqa: BLE001
                        pass

    async def _write(self, pack) -> None:
        try:
            while True:
                try:
                    msg = await asyncio.wait_for(self._q.get(), KEEPALIVE_S)
                except asyncio.TimeoutError:
                    msg = {"type": "keepalive"}
                await self._ws.send_bytes(pack(msg))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self._fail(f"write: {type(e).__name__}")

    def _shift(self, ms):
        return (ms + self._dropped_ms) if isinstance(ms, (int, float)) else ms

    def _message(self, m: dict) -> None:
        kind, turn = m.get("type"), m.get("turn_index")
        if kind == "session_started":
            self.status = "open"
        elif kind == "speech_start":
            at = self._shift(m.get("audio_ms"))
            self.starts[turn] = at
            self.on_text("start", turn, "", at, at)
        elif kind == "draft":
            self.on_text("draft", turn, clean(m.get("text")), self.starts.get(turn), self._shift(m.get("audio_ms")))
        elif kind == "committed":
            start = self.starts.pop(turn, self._shift(m.get("audio_start_ms")))
            self.on_text("final", turn, clean(m.get("text")), start, self._shift(m.get("audio_end_ms")))
        elif kind == "error" and not m.get("recoverable"):
            self._fail(f"error {m.get('error_type')}: {m.get('message')}")
        elif kind == "session_done":
            self.status = "closed"
            self._done.set()
