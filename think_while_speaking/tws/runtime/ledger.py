"""Playback ledger: what was generated, sent to TTS, queued as audio, and actually played.

Continuations use the text that is generated and still planned to be spoken; history
across turns keeps only segments the player confirmed as fully played. A segment cut
off mid-playback is cancelled and flagged ``interrupted``: the user heard an unknown
part of it, so it never enters history. Results of cancelled generations are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

EPS = 1e-6


class SegmentState(str, Enum):
    GENERATED = "generated"
    SUBMITTED = "submitted_to_tts"
    QUEUED = "queued_audio"
    PLAYED = "played"
    CANCELLED = "cancelled"


@dataclass
class Segment:
    id: int
    generation: int
    text: str
    token_span: tuple[int, int] | None = None
    state: SegmentState = SegmentState.GENERATED
    audio_span: tuple[float, float] | None = None
    interrupted: bool = False


class PlaybackLedger:
    def __init__(self) -> None:
        self.segments: list[Segment] = []
        self.cancelled: set[int] = set()

    def is_live(self, generation: int) -> bool:
        return generation not in self.cancelled

    def of(self, generation: int) -> list[Segment]:
        return [s for s in self.segments if s.generation == generation]

    def add(self, generation: int, text: str, token_span: tuple[int, int] | None = None) -> Segment | None:
        if not self.is_live(generation):
            return None
        seg = Segment(id=len(self.segments), generation=generation, text=text, token_span=token_span)
        self.segments.append(seg)
        return seg

    def submitted(self, seg: Segment) -> None:
        assert seg.state is SegmentState.GENERATED, seg
        seg.state = SegmentState.SUBMITTED

    def queued(self, generation: int, segment_id: int, start: float, end: float) -> bool:
        if not self.is_live(generation):
            return False
        seg = self.segments[segment_id]
        assert seg.generation == generation and seg.state is SegmentState.SUBMITTED, seg
        seg.state, seg.audio_span = SegmentState.QUEUED, (start, end)
        return True

    def progress(self, generation: int, played: float) -> list[Segment]:
        """Mark segments whose audio the player has fully consumed; return them."""
        if not self.is_live(generation):
            return []
        done = [
            s for s in self.of(generation)
            if s.state is SegmentState.QUEUED and s.audio_span[1] <= played + EPS
        ]
        for s in done:
            s.state = SegmentState.PLAYED
        return done

    def cancel(self, generation: int, played: float) -> list[Segment]:
        """Cancel everything of ``generation`` that has not fully played."""
        self.cancelled.add(generation)
        dropped = [s for s in self.of(generation) if s.state is not SegmentState.PLAYED]
        for s in dropped:
            span = s.audio_span
            s.interrupted = span is not None and span[0] < played + EPS < span[1]
            s.state = SegmentState.CANCELLED
        return dropped

    def planned_text(self, generation: int) -> str:
        """Generated text still planned to be spoken: the prefix a continuation builds on."""
        return "".join(s.text for s in self.of(generation) if s.state is not SegmentState.CANCELLED)

    def played_text(self, generation: int) -> str:
        """Text the user is known to have heard in full: the only part history keeps."""
        return "".join(s.text for s in self.of(generation) if s.state is SegmentState.PLAYED)

    def unplayed_seconds(self, generation: int, played: float) -> float:
        """Queued audio not yet consumed by the player."""
        return sum(
            s.audio_span[1] - max(s.audio_span[0], played)
            for s in self.of(generation)
            if s.state is SegmentState.QUEUED
        )

    def all_played(self, generation: int) -> bool:
        return all(s.state is SegmentState.PLAYED for s in self.of(generation))
