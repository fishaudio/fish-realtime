"""Wire audio formats, caller-audio clock playout, and async ATD client for ``/v1/realtime``.

Aligned with ``realtime/fish_duplex/{audio,playout,atd}.py``: supports 24 kHz PCM and 8 kHz G.711
(μ-law / A-law), paces outbound audio & protocol events on the caller-audio clock (so offline
benchmarks running faster or slower than real time measure barge-in accurately), and talks to
``realtime/atd_server`` over ``/v1/atd/session?sr=16000``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import uuid
from collections import deque
from dataclasses import dataclass, field

import aiohttp
import numpy as np
import soxr

log = logging.getLogger("tws.realtime")
RATE = 16000
PIECE_S = 0.32
LEAD_S = 0.1
CJK = re.compile(r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def join_parts(parts) -> str:
    """Concatenate contiguous ``AnswerText`` fragments verbatim (they already carry model whitespace)."""
    return "".join(part for part in parts if part)


def _ulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    mag = ((((u & 0x0F) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84
    return np.where(u & 0x80, -mag, mag).astype(np.int16)


def _alaw_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    val, seg = (a & 0x0F) << 4, (a & 0x70) >> 4
    val = np.where(seg == 0, val + 8, val + 0x108)
    val = np.where(seg > 1, val << np.maximum(seg - 1, 0), val)
    return np.where(a & 0x80, val, -val).astype(np.int16)


ULAW, ALAW = _ulaw_table(), _alaw_table()


def ulaw_encode(pcm: np.ndarray) -> bytes:
    v = np.asarray(pcm, dtype=np.int32) >> 2
    mask = np.where(v < 0, 0x7F, 0xFF)
    mag = np.minimum(np.abs(v), 8159) + 33
    seg = np.searchsorted([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF], mag)
    code = (seg << 4) | ((mag >> (np.minimum(seg, 7) + 1)) & 0x0F)
    return (np.where(seg >= 8, 0x7F, code) ^ mask).astype(np.uint8).tobytes()


def alaw_encode(pcm: np.ndarray) -> bytes:
    v = np.asarray(pcm, dtype=np.int32) >> 3
    mask = np.where(v < 0, 0x55, 0xD5)
    mag = np.where(v < 0, -v - 1, v)
    seg = np.minimum(np.searchsorted([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF], mag), 7)
    code = (seg << 4) | ((mag >> np.where(seg < 2, 1, seg)) & 0x0F)
    return (code ^ mask).astype(np.uint8).tobytes()


def to_float(pcm: np.ndarray) -> np.ndarray:
    return np.asarray(pcm, dtype=np.float32) / 32768.0


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, dtype=np.float32) * 32768.0), -32768, 32767).astype(np.int16)


class WireFormat:
    NAMES = {"pcm16": "pcm", "audio/pcm": "pcm", "g711_ulaw": "pcmu", "audio/pcmu": "pcmu",
             "g711_alaw": "pcma", "audio/pcma": "pcma"}

    def __init__(self, fmt=None) -> None:
        fmt = {"type": fmt} if isinstance(fmt, str) else (fmt or {"type": "audio/pcm"})
        if fmt.get("type") not in self.NAMES:
            raise ValueError(f"unsupported audio format {fmt.get('type')!r}")
        self.kind = self.NAMES[fmt["type"]]
        self.rate = int(fmt.get("rate") or (24000 if self.kind == "pcm" else 8000))
        if not 8000 <= self.rate <= 48000:
            raise ValueError(f"unsupported audio rate {self.rate}")

    def view(self) -> dict:
        return {"type": f"audio/{self.kind}", **({"rate": self.rate} if self.kind == "pcm" else {})}

    def decode(self, data: bytes) -> np.ndarray:
        if self.kind == "pcm":
            return np.frombuffer(data[: len(data) & ~1], dtype="<i2")
        return (ULAW if self.kind == "pcmu" else ALAW)[np.frombuffer(data, dtype=np.uint8)]

    def encode(self, pcm: np.ndarray) -> bytes:
        return {"pcm": lambda x: np.asarray(x, dtype="<i2").tobytes(),
                "pcmu": ulaw_encode, "pcma": alaw_encode}[self.kind](pcm)


class CallerAudio:
    """Tracks caller audio continuously resampled to 16 kHz for both ATD and the thinker."""

    def __init__(self, wire: WireFormat) -> None:
        self.wire = wire
        self.buf16 = np.zeros(RATE * 60, dtype=np.int16)
        self.n = self.n16 = 0
        self._resampler = None if wire.rate == RATE else soxr.ResampleStream(
            wire.rate, RATE, 1, dtype="float32", quality="HQ")

    def push(self, data: bytes) -> np.ndarray:
        pcm = self.wire.decode(data)
        self.n += len(pcm)
        out = pcm if self._resampler is None else to_int16(self._resampler.resample_chunk(to_float(pcm)))
        if self.n16 + len(out) > len(self.buf16):
            self.buf16 = np.concatenate([self.buf16, np.zeros(max(len(self.buf16), len(out)), dtype=np.int16)])
        self.buf16[self.n16 : self.n16 + len(out)] = out
        self.n16 += len(out)
        return out

    def segment_16k_float(self, start_ms: int, end_ms: int) -> np.ndarray:
        s = max(0, int(start_ms)) * RATE // 1000
        e = min(int(end_ms) * RATE // 1000, self.n16)
        return to_float(self.buf16[s:e].copy())


@dataclass
class Spoken:
    text: str
    start: float
    seconds: float


def heard(spoken: list[Spoken], until: float) -> str:
    """Text heard by ``until``: verbatim complete fragments plus the heard prefix of a cut-off fragment."""
    out: list[str] = []
    for s in spoken:
        share = min(1.0, (until - s.start) / max(s.seconds, 1e-6))
        if share <= 0:
            break
        if share >= 1.0:
            out.append(s.text)
        elif CJK.search(s.text):
            out.append(s.text[: int(len(s.text) * share)])
        else:
            lead = s.text[: len(s.text) - len(s.text.lstrip())]
            words = s.text.split()
            kept = words[: int(len(words) * share)]
            if kept:
                out.append(lead + " ".join(kept))
    return "".join(out)


class Playout:
    """Paces audio deltas and ordered protocol callbacks on the caller-audio clock."""

    def __init__(self, rate: int, send_audio) -> None:
        self.rate, self._send_audio = rate, send_audio
        self.now, self.cursor = 0.0, 0
        self._queue: deque = deque()
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._run())

    @property
    def end_s(self) -> float: return self.cursor / self.rate
    @property
    def playing(self) -> bool: return self.end_s > self.now
    @property
    def unplayed_s(self) -> float: return max(0.0, self.end_s - self.now)

    def advance(self, now: float) -> None:
        self.now = now
        self._wake.set()

    def schedule(self, item, pcm: np.ndarray) -> float:
        start, step = max(self.cursor, int(self.now * self.rate)), max(1, int(PIECE_S * self.rate))
        for i in range(0, len(pcm), step):
            self._queue.append(((start + i) / self.rate, item, pcm[i : i + step]))
        self.cursor = start + len(pcm)
        self._wake.set()
        return start / self.rate

    def event(self, send) -> None:
        self._queue.append((None, None, send))
        self._wake.set()

    def stop(self) -> None:
        self._queue.clear()
        self.cursor = min(self.cursor, int(self.now * self.rate))

    async def drained(self) -> None:
        while self._queue or self.playing:
            await asyncio.sleep(0.02)

    async def _run(self) -> None:
        while True:
            while self._queue and (self._queue[0][0] is None or self._queue[0][0] - LEAD_S <= self.now):
                due, item, what = self._queue.popleft()
                try:
                    await (what() if due is None else self._send_audio(item, what))
                except Exception:  # noqa: BLE001
                    log.exception("playout")
            self._wake.clear()
            if not self._queue or (self._queue[0][0] is not None and self._queue[0][0] - LEAD_S > self.now):
                await self._wake.wait()

    def close(self) -> None:
        self._task.cancel()


class AsyncATD:
    """Async WebSocket client for ``realtime/atd_server`` (``/v1/atd/session?sr=16000``)."""

    def __init__(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        self._ws, self._playing = ws, False

    @classmethod
    async def open(cls, http: aiohttp.ClientSession, url: str) -> "AsyncATD":
        sep = "&" if "?" in url else "?"
        return cls(await http.ws_connect(f"{url}{sep}sr={RATE}", heartbeat=20, max_msg_size=2**24))

    async def audio(self, pcm: np.ndarray) -> None:
        with contextlib.suppress(ConnectionError):
            await self._ws.send_bytes(np.asarray(pcm, dtype="<i2").tobytes())

    async def playing(self, value: bool) -> None:
        if value != self._playing:
            self._playing = value
            with contextlib.suppress(ConnectionError):
                await self._ws.send_str(json.dumps({"type": "playing", "value": value}))

    async def ticks(self):
        async for msg in self._ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                break
            tick = json.loads(msg.data)
            if tick.get("type") == "error":
                raise RuntimeError(f"turn detector: {tick.get('code')}: {tick.get('message')}")
            if tick.get("type") == "tick":
                yield tick
        raise RuntimeError("the connection to the turn detector is gone")

    async def close(self) -> None:
        await self._ws.close()


@dataclass
class Response:
    """In-flight OpenAI Realtime response state tracked across ``Playout`` callbacks."""

    id: str = field(default_factory=lambda: new_id("resp"))
    items: list = field(default_factory=list)  # finished function_call items
    message: dict | None = None
    filling: int = 0
    closing: bool = False
    cancelled: bool = False


class Clip:
    """One spoken segment being synthesized via an interruptible TTS stream (or callable)."""

    def __init__(self, text: str, tts, out_rate: int) -> None:
        self.text, self._tts, self._out_rate = text, tts, out_rate
        self._q: asyncio.Queue = asyncio.Queue()
        self._stream = None
        self.task = asyncio.create_task(self._fill())

    def abort(self) -> None:
        stream = self._stream
        if stream is not None and hasattr(stream, "abort"):
            stream.abort()
        self.task.cancel()

    async def _fill(self) -> None:
        resampler = None if self._out_rate == RATE else soxr.ResampleStream(
            RATE, self._out_rate, 1, dtype="float32", quality="HQ")
        try:
            res = self._tts(self.text)
            if isinstance(res, np.ndarray):
                arr = np.asarray(res, dtype=np.float32)
                if resampler is not None and len(arr):
                    arr = resampler.resample_chunk(arr, last=True)
                if len(arr):
                    self._q.put_nowait(to_int16(arr))
            else:
                self._stream = res
                while True:
                    piece = await asyncio.to_thread(self._next_piece, res)
                    if piece is None:
                        break
                    arr = np.asarray(piece, dtype=np.float32)
                    if resampler is not None and len(arr):
                        arr = resampler.resample_chunk(arr)
                    if len(arr):
                        self._q.put_nowait(to_int16(arr))
                if resampler is not None:
                    tail = resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                    if len(tail):
                        self._q.put_nowait(to_int16(tail))
            self._q.put_nowait(None)
        except asyncio.CancelledError:
            if self._stream is not None and hasattr(self._stream, "abort"):
                self._stream.abort()
            raise
        except Exception as exc:  # noqa: BLE001
            self._q.put_nowait(exc)
        finally:
            if self._stream is not None and hasattr(self._stream, "close"):
                self._stream.close()

    @staticmethod
    def _next_piece(it):
        try:
            return next(it)
        except StopIteration:
            return None

    async def piece(self):
        pcm = await self._q.get()
        if isinstance(pcm, Exception):
            raise pcm
        return pcm


@dataclass
class Reply:
    """One active or draft ``DualEngine`` generation inside a ``RealtimeSession``."""

    generation: int
    user: object | None
    committed: asyncio.Event = field(default_factory=asyncio.Event)
    model_done: asyncio.Event = field(default_factory=asyncio.Event)
    model_status: str = ""
    model_error: str = ""
    generated: bool = False
    words: list[Spoken] = field(default_factory=list)
    said: list[tuple[object, list[Spoken]]] = field(default_factory=list)
    tool_calls: tuple = ()
    rounds: int = 0
    response: Response | None = None
    clips: asyncio.Queue = field(default_factory=asyncio.Queue)
    active_clips: list[Clip] = field(default_factory=list)
    reserved: dict[int, float] = field(default_factory=dict)
    sent_at: dict[int, float] = field(default_factory=dict)
    seg_seq: int = 0
    task: asyncio.Task | None = None

