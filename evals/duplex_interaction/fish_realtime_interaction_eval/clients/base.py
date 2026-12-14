"""Session settings, error classes and the provider base class shared by every real-time client."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fish_realtime_interaction_eval.clients.timeline import Timeline


@dataclass(frozen=True)
class SessionSettings:
    """What one session needs to know. ``url`` is opened as ``{url}?model={model}``."""

    provider: str  # openai | higgs | fish | moss | sophon
    url: str
    model: str
    in_rate: int  # PCM16 rate sent to the API
    out_rate: int  # PCM16 rate the API sends back
    chunk_ms: int = 20  # input chunk length, sent on a wall clock
    reasoning: Optional[str] = None  # Higgs only: "on" | "off"


class SessionError(RuntimeError):
    def __init__(self, msg: str, busy: bool = False) -> None:
        super().__init__(msg)
        self.busy = busy  # server busy / concurrency or rate limit: wait and retry without using an attempt


class FatalRunError(RuntimeError):
    """Stops the whole run (bad key, unexpected session settings)."""


class QuotaExhausted(RuntimeError):
    """This key has no credit left: its slots move to the next spare key, if any."""


BUSY_MARKERS = ("concurrency", "rate limit", "rate_limit", "capacity", "busy", "try again later")


class Provider:
    """One live session. Subclasses implement configure(), send_audio() and handle()."""

    binary_audio = False

    def __init__(self, ws: Any, settings: SessionSettings, tl: Timeline) -> None:
        self.ws = ws
        self.settings = settings
        self.tl = tl
        self.fatal: Optional[str] = None
        self.closed_by_server: Optional[str] = None
        self.session_id: Optional[str] = None
        self.session_echo: Dict[str, Any] = {}
        self.events: List[Dict[str, Any]] = []  # speech / response lifecycle with times
        self.errors: List[Dict[str, Any]] = []
        self.counts: Dict[str, int] = {}
        self.dead: set = set()  # replies whose further audio is dropped (interrupted)
        self.dropped_bytes = 0
        self._acks: Dict[str, asyncio.Future] = {}
        self._early: Dict[str, Dict[str, Any]] = {}  # acks that arrived before anyone waited for them

    def ev(self, name: str, **kw: Any) -> None:
        self.events.append({"t": round(self.tl.now_s(), 3) if self.tl.t0 else None, "ev": name, **kw})

    def count(self, name: str) -> None:
        self.counts[name] = self.counts.get(name, 0) + 1

    async def expect(self, name: str, timeout: float = 20.0) -> Dict[str, Any]:
        if name in self._early:  # e.g. session.created buffered before configure() started waiting
            return self._early.pop(name)
        fut = asyncio.get_running_loop().create_future()
        self._acks[name] = fut
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            raise SessionError(f"no {name} within {timeout}s; errors={self.errors[-3:]}") from None

    def resolve(self, name: str, event: Dict[str, Any]) -> None:
        fut = self._acks.pop(name, None)
        if fut is not None and not fut.done():
            fut.set_result(event)
        else:
            self._early[name] = event

    def fail_acks(self, reason: str) -> None:
        for fut in self._acks.values():
            if not fut.done():
                fut.set_exception(SessionError(reason))
        self._acks.clear()

    async def send_json(self, obj: Dict[str, Any]) -> None:
        await self.ws.send(json.dumps(obj))

    async def receive(self) -> None:
        async for message in self.ws:
            self.handle(message)

    def handle(self, message: Any) -> None:
        raise NotImplementedError

    async def configure(self) -> None:
        raise NotImplementedError

    async def send_audio(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def finish(self) -> None:
        pass

    def summary(self) -> Dict[str, Any]:
        return {}
