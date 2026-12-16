"""TTS adapter interface and a mock TTS + player driven by the session clock.

Only speakable answer text may reach TTS: the base class rejects any text that contains
a model control string (``<think>``, ``<|im_end|>``, added control tokens, ...).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable

from tws.runtime.events import AudioQueued, Event, TTSProgress


class TTSAdapter(ABC):
    def __init__(self, forbidden: Iterable[str]) -> None:
        self.forbidden = tuple(forbidden)

    def submit(self, now: float, generation: int, segment_id: int, text: str) -> None:
        leaked = [f for f in self.forbidden if f in text]
        if leaked:
            raise ValueError(f"control strings must not reach TTS: {leaked} in {text!r}")
        self._synthesize(now, generation, segment_id, text)

    @abstractmethod
    def _synthesize(self, now: float, generation: int, segment_id: int, text: str) -> None:
        """Start synthesising ``text`` as the next audio of ``generation``."""

    @abstractmethod
    def cancel(self, generation: int) -> None:
        """Stop synthesis and playback of ``generation``; it reports nothing afterwards."""

    @abstractmethod
    def advance(self, now: float) -> list[Event]:
        """Move the clock to ``now``; return ``AudioQueued`` / ``TTSProgress`` events."""


@dataclass
class _Track:
    ready: list[tuple[float, int, float, float]] = field(default_factory=list)  # (ready_at, seg, start, end)
    queued_end: float = 0.0  # end of audio handed to the player so far
    synth_end: float = 0.0  # end of audio scheduled for synthesis
    played: float = 0.0
    clock: float | None = None


class MockTTS(TTSAdapter):
    """Duration from character count; fixed synthesis latency; real-time playback.

    The player consumes queued audio at 1 s per second and stalls on underrun, so the
    reported progress is consumption, not synthesis completion.
    """

    def __init__(self, forbidden: Iterable[str], seconds_per_char: float = 0.2, latency: float = 0.15) -> None:
        super().__init__(forbidden)
        self.seconds_per_char = seconds_per_char
        self.latency = latency
        self.tracks: dict[int, _Track] = {}
        self.spoken: list[tuple[int, str]] = []

    def _synthesize(self, now: float, generation: int, segment_id: int, text: str) -> None:
        track = self.tracks.setdefault(generation, _Track())
        start = track.synth_end
        track.synth_end = start + self.seconds_per_char * len(text.strip())
        track.ready.append((now + self.latency, segment_id, start, track.synth_end))
        self.spoken.append((generation, text))

    def cancel(self, generation: int) -> None:
        self.tracks.pop(generation, None)

    def advance(self, now: float) -> list[Event]:
        events: list[Event] = []
        for gen, track in self.tracks.items():
            # Play the old queue up to each ready time before enqueueing the new audio, so
            # time spent waiting on an empty queue is never credited as playback.
            for item in sorted(r for r in track.ready if r[0] <= now):
                track.ready.remove(item)
                ready_at, seg, start, end = item
                self._play(track, ready_at)
                track.queued_end = end
                events.append(AudioQueued(t=ready_at, generation=gen, segment_id=seg, start=start, end=end))
            if track.clock is not None:
                self._play(track, now)
                events.append(TTSProgress(t=now, generation=gen, played=track.played))
        return events

    @staticmethod
    def _play(track: _Track, until: float) -> None:
        if track.clock is not None and until > track.clock:
            track.played = min(track.queued_end, track.played + (until - track.clock))
        track.clock = until if track.clock is None else max(track.clock, until)
