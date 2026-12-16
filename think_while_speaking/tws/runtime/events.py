"""Timestamped conversation events (times in seconds on the session clock)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Union


@dataclass(frozen=True)
class UserChunk:
    """One chunk of user audio (320 ms in the full system)."""

    t: float
    samples: Any = None


@dataclass(frozen=True)
class TurnEnd:
    """Turn-taking decided the user finished; the assistant should answer."""

    t: float


@dataclass(frozen=True)
class Backchannel:
    """Short listener feedback ("嗯", "对"); the current answer keeps going."""

    t: float


@dataclass(frozen=True)
class BargeIn:
    """The user interrupts; the current answer is cancelled."""

    t: float


@dataclass(frozen=True)
class AudioQueued:
    """TTS finished a segment; its audio occupies [start, end) of the generation's audio."""

    t: float
    generation: int
    segment_id: int
    start: float
    end: float


@dataclass(frozen=True)
class TTSProgress:
    """The player has consumed ``played`` seconds of the generation's audio."""

    t: float
    generation: int
    played: float


Event = Union[UserChunk, TurnEnd, Backchannel, BargeIn, AudioQueued, TTSProgress]
