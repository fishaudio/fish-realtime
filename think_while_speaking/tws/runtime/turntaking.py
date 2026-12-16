"""Turn-taking adapter interface and a scripted replay implementation.

The full system runs an external 320 ms turn-taking model; it consumes user audio
chunks and emits ``TurnEnd`` / ``Backchannel`` / ``BargeIn`` decisions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from tws.runtime.events import Event, UserChunk


class TurnTakingAdapter(ABC):
    @abstractmethod
    def push(self, chunk: UserChunk) -> list[Event]:
        """Consume one user audio chunk; return the decisions made up to ``chunk.t``."""


class ScriptedTurnTaking(TurnTakingAdapter):
    """Replays a fixed list of decisions, releasing each once the clock reaches it."""

    def __init__(self, script: Sequence[Event]) -> None:
        self.script = sorted(script, key=lambda e: e.t)

    def push(self, chunk: UserChunk) -> list[Event]:
        due = [e for e in self.script if e.t <= chunk.t + 1e-9]
        self.script = self.script[len(due) :]
        return due
