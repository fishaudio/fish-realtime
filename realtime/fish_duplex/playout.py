"""Paces the agent's audio on the session clock.

The clock is the caller's audio: "now" is how many seconds of it have arrived. Live clients stream the microphone
continuously, so for them this is real time; benchmarks that simulate a call usually run slower than real time, and with
a wall clock the server would believe a sentence had been heard long before the simulated caller heard it.

Everything the client gets for a reply goes through one queue, audio and protocol events alike, so the events stay in
step with the audio they belong to.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque

import numpy as np

log = logging.getLogger("fish_duplex")
PIECE_S = 0.32                    # audio goes out in pieces of this length ...
LEAD_S = 0.1                      # ... each this long before it is due


class Playout:
    def __init__(self, rate: int, send_audio) -> None:
        self.rate, self._send_audio = rate, send_audio          # async (item, int16 samples) -> None
        self.now, self.cursor = 0.0, 0                          # seconds of caller audio; end of the scheduled audio
        self._queue: deque = deque()
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._run())

    @property
    def end_s(self) -> float:
        return self.cursor / self.rate

    @property
    def playing(self) -> bool:
        return self.end_s > self.now

    def advance(self, now: float) -> None:
        self.now = now
        self._wake.set()

    def schedule(self, item, pcm: np.ndarray) -> float:
        """Queue audio behind what is already scheduled; returns when it starts (session seconds)."""
        start, step = max(self.cursor, int(self.now * self.rate)), int(PIECE_S * self.rate)
        for i in range(0, len(pcm), step):
            self._queue.append(((start + i) / self.rate, item, pcm[i:i + step]))
        self.cursor = start + len(pcm)
        self._wake.set()
        return start / self.rate

    def event(self, send) -> None:
        """Run ``await send()`` once everything queued before it has gone out."""
        self._queue.append((None, None, send))
        self._wake.set()

    def stop(self) -> None:
        """The caller took the floor: nothing more of what is queued goes out."""
        self._queue.clear()
        self.cursor = min(self.cursor, int(self.now * self.rate))

    async def drained(self) -> None:
        """Wait until everything has been sent and has played."""
        while self._queue or self.playing:
            await asyncio.sleep(0.02)

    async def _run(self) -> None:
        while True:
            while self._queue and (self._queue[0][0] is None or self._queue[0][0] - LEAD_S <= self.now):
                due, item, what = self._queue.popleft()
                try:
                    await (what() if due is None else self._send_audio(item, what))
                except Exception:  # noqa: BLE001 - the rest of the call still has to go out
                    log.exception("playout")
            self._wake.clear()
            if not self._queue or (self._queue[0][0] is not None and self._queue[0][0] - LEAD_S > self.now):
                await self._wake.wait()

    def close(self) -> None:
        self._task.cancel()
