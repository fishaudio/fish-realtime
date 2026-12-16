"""Energy-based turn taking on 320 ms chunks, the fallback while no turn-taking model is wired.

A chunk is speech when its RMS reaches ``threshold``. User speech that starts while the
assistant is not answering ends with a ``TurnEnd`` after ``end_chunks`` silent chunks.
Speech that starts during an answer becomes a ``BargeIn`` once it lasts ``barge_chunks``
chunks (the turn then ends like any other); shorter speech during an answer ends as a
``Backchannel``. Energy cannot tell a backchannel from background voices, so this is a
conservative stand-in: sustained speech always interrupts.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from tws.runtime.events import Backchannel, BargeIn, Event, TurnEnd, UserChunk
from tws.runtime.turntaking import TurnTakingAdapter


class EnergyVAD(TurnTakingAdapter):
    def __init__(self, answering: Callable[[], bool], threshold: float = 0.01, end_chunks: int = 3,
                 barge_chunks: int = 3) -> None:
        self.answering, self.threshold = answering, threshold
        self.end_chunks, self.barge_chunks = end_chunks, barge_chunks
        self.in_speech = False
        self.over_answer = self.barged = False
        self.voiced_run = self.silent_run = 0

    def voiced(self, chunk: UserChunk) -> bool:
        if chunk.samples is None:
            return False
        samples = np.asarray(chunk.samples, dtype=np.float32)
        return bool(samples.size) and float(np.sqrt(np.mean(samples ** 2))) >= self.threshold

    def push(self, chunk: UserChunk) -> list[Event]:
        events: list[Event] = []
        if self.voiced(chunk):
            self.silent_run, self.voiced_run = 0, self.voiced_run + 1
            if not self.in_speech:
                self.in_speech, self.over_answer, self.barged = True, self.answering(), False
            if self.over_answer and not self.barged and self.voiced_run >= self.barge_chunks:
                self.barged = True
                events.append(BargeIn(chunk.t))
            return events
        self.voiced_run = 0
        if self.in_speech:
            self.silent_run += 1
            if self.silent_run >= self.end_chunks:
                self.in_speech, self.silent_run = False, 0
                events.append(Backchannel(chunk.t) if self.over_answer and not self.barged else TurnEnd(chunk.t))
        return events
