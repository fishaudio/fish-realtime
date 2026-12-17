"""Tick-driven conversation loop: user audio in, turn-taking decisions, answer segments to TTS.

The answer itself comes from a route-specific ``Responder`` that yields speakable
segments; the loop owns generation ids, the playback ledger and the history. Every
model or TTS result carries its generation id and is dropped once that generation has
been cancelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, Sequence

from tws.runtime.events import (
    AudioQueued,
    BargeIn,
    Backchannel,
    Event,
    TTSProgress,
    TurnEnd,
    UserChunk,
)
from tws.runtime.ledger import PlaybackLedger
from tws.runtime.tts import TTSAdapter
from tws.runtime.turntaking import TurnTakingAdapter


@dataclass
class Turn:
    role: str  # "user", "assistant", "tool", or "system"
    text: str = ""
    audio: list[UserChunk] = field(default_factory=list)
    interrupted: bool = False
    tool_calls: tuple = ()  # tuple[ToolCall, ...] on assistant turns that invoked tools
    tool_call_id: str = ""  # tool call id on role="tool" turns


class Responder(Protocol):
    def respond(self, generation: int, history: Sequence[Turn]) -> Iterator[str]:
        """Yield the answer as speakable segments, one per call to ``next`` (one per tick).
        An empty string means nothing to say on this tick."""


class ConversationLoop:
    def __init__(self, responder: Responder, tts: TTSAdapter, turntaking: TurnTakingAdapter) -> None:
        self.responder = responder
        self.tts = tts
        self.turntaking = turntaking
        self.ledger = PlaybackLedger()
        self.history: list[Turn] = []
        self.user_audio: list[UserChunk] = []
        self.generation = 0
        self.active: int | None = None
        self.stream: Iterator[str] | None = None
        self.played: dict[int, float] = {}
        self.log: list[Event] = []

    def tick(self, chunk: UserChunk) -> None:
        """Advance the clock by one user audio chunk."""
        self.user_audio.append(chunk)
        for event in self.turntaking.push(chunk):
            # Playback up to the decision time counts before the decision takes effect.
            self._sync(event.t)
            self.handle(event)
        if self.active is not None and self.stream is not None:
            text = next(self.stream, None)
            if text is None:
                self.stream = None
            elif text:
                self.on_segment(self.active, text, chunk.t)
        self._sync(chunk.t)

    def _sync(self, now: float) -> None:
        """Bring playback to ``now``; commit the answer once all of it has been played."""
        for event in self.tts.advance(now):
            self.handle(event)
        if self.active is not None and self.stream is None and self.ledger.all_played(self.active):
            self._finish()

    def handle(self, event: Event) -> None:
        self.log.append(event)
        if isinstance(event, TurnEnd):
            self._start()
        elif isinstance(event, BargeIn):
            if self.active is not None:
                self._cancel()
        elif isinstance(event, Backchannel):
            pass  # the current answer keeps playing
        elif isinstance(event, AudioQueued):
            self.ledger.queued(event.generation, event.segment_id, event.start, event.end)
        elif isinstance(event, TTSProgress) and self.ledger.is_live(event.generation):
            self.played[event.generation] = event.played
            self.ledger.progress(event.generation, event.played)

    def on_segment(self, generation: int, text: str, now: float) -> bool:
        """Accept one answer segment of ``generation``; late results of a cancelled one are dropped."""
        if generation != self.active:
            return False
        seg = self.ledger.add(generation, text)
        if seg is None:
            return False
        self.tts.submit(now, generation, seg.id, text)
        self.ledger.submitted(seg)
        return True

    def _start(self) -> None:
        if self.active is not None:
            self._cancel()
        self.history.append(Turn("user", audio=self.user_audio))
        self.user_audio = []
        self.generation += 1
        self.active = self.generation
        self.played[self.active] = 0.0
        self.stream = iter(self.responder.respond(self.active, list(self.history)))

    def _cancel(self) -> None:
        # User audio is left untouched: the interruption belongs to the next user turn.
        gen = self.active
        self.tts.cancel(gen)
        self.ledger.cancel(gen, self.played.get(gen, 0.0))
        self.history.append(Turn("assistant", text=self.ledger.played_text(gen), interrupted=True))
        self.active, self.stream = None, None

    def _finish(self) -> None:
        self.history.append(Turn("assistant", text=self.ledger.played_text(self.active)))
        self.active = None
