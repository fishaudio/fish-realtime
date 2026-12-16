"""WebSocket client for ``realtime/atd_server`` (Realtime1-Mini-ATD) behind ``TurnTakingAdapter``.

Each 320 ms user chunk (5120 samples at 16 kHz) is one turn-detection tick. The assistant's floor
state follows ``answering`` (from committing a reply until its last sample has played; an
uncommitted draft is not playing).

Server ticks and events become session events, in order:

- ``turn_start`` while playing -> ``BargeIn`` followed by ``Opened(t, start)``;
- ``turn_start`` while idle -> ``Opened(t, start)`` with the time of the segment's first chunk,
  so the session takes the user's audio from there (earlier ignored backchannels are excluded);
- ``eager`` -> ``EagerEnd`` (start a draft reply without playing audio);
- ``resumed`` -> ``Resumed`` (withdraw the draft);
- ``turn_end`` -> ``TurnEnd`` (commit the draft or start replying now);
- ``token == "backchannel"`` while playing (without ``turn_start``) -> ``HeldBackchannel``
  (audio is kept in case a later ``turn_start`` recovers it, while suppressed from ``voiced``).

On ``reset()`` the client opens a fresh ``/v1/atd/session?sr=16000`` connection and sends 15 ms
(240 samples) of leading silence so the server finishes its preroll lookahead immediately and
every 5120-sample ``push`` returns its tick synchronously with exact ``playing`` alignment.
Calling ``disconnect()`` closes the per-call WebSocket so ``realtime/atd_server`` frees its GPU
slot between conversations while keeping the client ready for the next ``reset()``.
"""

from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

import aiohttp
import numpy as np

from tws.runtime.events import BargeIn, Event, TurnEnd, UserChunk
from tws.runtime.turntaking import TurnTakingAdapter

DEFAULT_ATD_URL = "ws://127.0.0.1:9300/v1/atd/session"
SAMPLE_RATE = 16000
CHUNK_MS = 320
TICK_SAMPLES = SAMPLE_RATE * CHUNK_MS // 1000  # 5120 samples
LOOKAHEAD_SAMPLES = 240  # 15 ms lookahead consumed by atd_server's preroll tail
VOICE_TOKENS = frozenset(("speak", "taken", "backchannel", "resumed"))


@dataclass(frozen=True)
class EagerEnd:
    """The user paused and what they said is complete; the turn may still go on."""

    t: float


@dataclass(frozen=True)
class Resumed:
    """The user went on speaking after ``EagerEnd``."""

    t: float


@dataclass(frozen=True)
class Opened:
    """A user segment begins; its audio starts with the chunk at ``start``."""

    t: float
    start: float


@dataclass(frozen=True)
class HeldBackchannel:
    """An acknowledgement during a reply, ignored for now; a later ``Opened`` may recover it."""

    t: float


def _session_url(url: str) -> str:
    parts = urlsplit(url)
    query = parts.query
    if "sr=" not in query:
        query = f"{query}&sr={SAMPLE_RATE}" if query else f"sr={SAMPLE_RATE}"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, query, ""))


def _health_url(url: str) -> str:
    parts = urlsplit(url)
    scheme = "https" if parts.scheme == "wss" else "http"
    path = parts.path.rstrip("/")
    suffix = "/v1/atd/session"
    health_path = (path[: -len(suffix)] + "/health") if path.endswith(suffix) else "/health"
    return urlunsplit((scheme, parts.netloc, health_path, "", ""))


class ATDTurnTaking(TurnTakingAdapter):
    """Synchronous ``TurnTakingAdapter`` backed by ``realtime/atd_server`` over WebSocket."""

    def __init__(
        self,
        url: str = DEFAULT_ATD_URL,
        answering: Callable[[], bool] = lambda: False,
        timeout: float = 30.0,
    ) -> None:
        self.url = url
        self.answering = answering
        self.timeout = timeout
        self.ready: dict | None = None
        self._playing = False
        self._closed = False
        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._loop = asyncio.new_event_loop()
        ready = threading.Event()
        self._loop.call_soon(ready.set)
        self._thread = threading.Thread(target=self._loop.run_forever, name="atd-ws", daemon=True)
        self._thread.start()
        ready.wait(timeout=5.0)
        self._clear()

    def _clear(self) -> None:
        self.ticks: list[dict] = []
        self.tick_t: list[float] = []
        self.raw: dict[float, bool] = {}
        self.counts: dict[float, bool] = {}
        self.run: list[float] = []
        self.ignoring = False

    def _run(self, coro, timeout: float | None = None, *, invalidate_on_timeout: bool = True):
        if self._closed:
            coro.close()
            raise RuntimeError("ATDTurnTaking is closed")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return fut.result(timeout=self.timeout if timeout is None else timeout)
        except BaseException:
            fut.cancel()
            if invalidate_on_timeout and not self._closed and self._loop.is_running():
                drop = asyncio.run_coroutine_threadsafe(self._disconnect_ws(), self._loop)
                try:
                    drop.result(timeout=2.0)
                except Exception:  # noqa: BLE001
                    drop.cancel()
            raise

    async def _ensure_http(self) -> aiohttp.ClientSession:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession()
        return self._http

    async def _health(self) -> dict:
        http = await self._ensure_http()
        async with http.get(_health_url(self.url), timeout=aiohttp.ClientTimeout(total=10)) as resp:
            if resp.status != 200:
                raise RuntimeError(f"ATD server health HTTP {resp.status}: {(await resp.text())[:200]}")
            return await resp.json()

    async def _disconnect_ws(self) -> None:
        ws, self._ws = self._ws, None
        self._playing = False
        if ws is not None and not ws.closed:
            try:
                await asyncio.wait_for(ws.close(), timeout=2.0)
            except Exception:  # noqa: BLE001
                pass

    async def _reconnect(self) -> None:
        await self._disconnect_ws()
        http = await self._ensure_http()
        ws = await asyncio.wait_for(
            http.ws_connect(_session_url(self.url), heartbeat=20, max_msg_size=2**24),
            timeout=min(self.timeout, 15.0),
        )
        try:
            # Feed 15 ms of leading silence so atd_server finishes run_preroll_tail immediately.
            await ws.send_bytes(bytes(LOOKAHEAD_SAMPLES * 2))
        except BaseException:
            await ws.close()
            raise
        self._ws = ws
        self._playing = False

    async def _step_ws(self, pcm16: bytes, playing: bool) -> dict:
        if self._ws is None or self._ws.closed:
            await self._reconnect()
        assert self._ws is not None
        if playing != self._playing:
            self._playing = playing
            await self._ws.send_str(json.dumps({"type": "playing", "value": playing}))
        await self._ws.send_bytes(pcm16)
        while True:
            msg = await self._ws.receive(timeout=self.timeout)
            if msg.type != aiohttp.WSMsgType.TEXT:
                raise RuntimeError(f"ATD server connection closed (type={msg.type.name}, code={self._ws.close_code})")
            payload = json.loads(msg.data)
            if payload.get("type") == "error":
                raise RuntimeError(f"ATD server error: {payload.get('code')}: {payload.get('message')}")
            if payload.get("type") == "tick":
                return payload

    async def _shutdown_ws(self) -> None:
        current = asyncio.current_task()
        pending = [t for t in asyncio.all_tasks(self._loop) if t is not current and not t.done()]
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await self._disconnect_ws()
        if self._http is not None and not self._http.closed:
            await self._http.close()
        self._http = None

    def wait_ready(self) -> dict:
        """Verify that ``realtime/atd_server`` is reachable via ``/health``."""
        if self.ready is None:
            self.ready = self._run(self._health(), invalidate_on_timeout=False)
        return self.ready

    def reset(self) -> dict:
        """Open a fresh ATD WebSocket session and clear per-call state."""
        self._clear()
        self._run(self._reconnect())
        return {"ok": True, "url": self.url}

    def disconnect(self) -> None:
        """Close the active per-call WebSocket so the server frees its slot between calls."""
        if not self._closed and self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._disconnect_ws(), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                fut.cancel()

    def _process_tick(self, t: float, playing: bool, tick: dict) -> list[Event]:
        token = str(tick.get("token", ""))
        voiced = token in VOICE_TOKENS
        self.tick_t.append(t)
        self.raw[t] = voiced
        self.run = self.run + [t] if voiced else []
        self.ignoring = self.ignoring and voiced
        self.counts[t] = voiced and not self.ignoring

        events: list[Event] = []
        opened = False
        for ev in tick.get("events") or ():
            kind = ev.get("type")
            if kind == "turn_start":
                opened = True
                if playing:
                    events.append(BargeIn(t))
                idx = max(0, min(len(self.tick_t) - 1, int(ev.get("start_ms", 0)) // CHUNK_MS))
                self.ignoring = False
                for u in self.tick_t[idx:]:
                    self.counts[u] = self.raw[u]
                events.append(Opened(t, self.tick_t[idx]))
            elif kind == "eager":
                events.append(EagerEnd(t))
            elif kind == "resumed":
                events.append(Resumed(t))
            elif kind == "turn_end":
                events.append(TurnEnd(t))

        if token == "backchannel" and playing and not opened:
            self.ignoring = voiced
            for u in self.run:
                self.counts[u] = False
            events.append(HeldBackchannel(t))

        self.ticks.append({"t": t, **tick, "voiced": voiced, "playing": playing, "counts": self.counts[t]})
        return events

    def push(self, chunk: UserChunk) -> list[Event]:
        if chunk.samples is None:
            return []
        x = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
        if len(x) != TICK_SAMPLES:
            raise ValueError(f"ATD ticks are {TICK_SAMPLES} samples, got {len(x)}")
        pcm16 = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2").tobytes()
        playing = bool(self.answering())
        tick = self._run(self._step_ws(pcm16, playing))
        return self._process_tick(chunk.t, playing, tick)

    def voiced(self, chunk: UserChunk) -> bool:
        """Whether ``chunk`` counts as speech of a user turn still to be answered."""
        return self.counts.get(chunk.t, False)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._shutdown_ws(), self._loop)
            try:
                fut.result(timeout=5.0)
            except Exception:  # noqa: BLE001
                fut.cancel()
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5.0)
        if not self._loop.is_running() and not self._loop.is_closed():
            self._loop.close()
