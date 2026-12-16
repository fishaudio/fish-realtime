"""Decoding session with snapshot / clone / restore over a non-truncatable hybrid cache.

Every token the session emits is written into the cache before control returns, so a
snapshot never holds unwritten tokens; it keeps the next-token logits instead. Rolling
back means restoring a snapshot taken at the boundary; there is no crop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import torch

from tws.model.adapter import AudioPiece, ModelAdapter, Piece, TextPiece, piece_length
from tws.model.decode import DecodeResult, decode_tokens
from tws.model.stop import StopMatcher


@dataclass
class SessionSnapshot:
    cache: Any  # private deep copy; never mutated after creation
    pieces: list[Piece]
    logits: torch.Tensor | None
    length: int


@dataclass
class Session:
    adapter: ModelAdapter
    cache: Any = None
    pieces: list[Piece] = field(default_factory=list)
    logits: torch.Tensor | None = None  # next-token logits at the end of the cache

    def __post_init__(self) -> None:
        if self.cache is None:
            self.cache = self.adapter.new_cache()

    @property
    def length(self) -> int:
        """Decoder positions written so far; also the position of the next input."""
        return self.adapter.cache_length(self.cache)

    def feed(self, pieces: Sequence[Piece]) -> torch.Tensor:
        pieces = [p for p in pieces if piece_length(p) > 0]
        if pieces:
            self.logits = self.adapter.extend(self.cache, pieces)
            self.pieces.extend(pieces)
        return self.logits

    def feed_text(self, text: str) -> torch.Tensor:
        return self.feed([TextPiece(self.adapter.tokenize(text))])

    def feed_ids(self, ids: Sequence[int]) -> torch.Tensor:
        return self.feed([TextPiece(list(ids))])

    def decode(
        self,
        max_new_tokens: int,
        stop: StopMatcher | None = None,
        banned_ids: Iterable[int] = (),
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> DecodeResult:
        """Continue the answer. ``stop`` keeps its partial segment across calls, so a boundary
        split over two calls still fires; reset it (or pass a new one) to start a new segment."""
        if self.logits is None:
            raise ValueError("feed a prompt before decoding")
        result = decode_tokens(
            self.adapter, self.cache, self.logits, max_new_tokens, stop, banned_ids, temperature, generator
        )
        if result.ids:
            self.pieces.append(TextPiece(result.ids))
        self.logits = result.logits
        return result

    def snapshot(self) -> SessionSnapshot:
        return SessionSnapshot(
            cache=self.adapter.copy_cache(self.cache),
            pieces=list(self.pieces),
            logits=None if self.logits is None else self.logits.clone(),
            length=self.length,
        )

    def restore(self, snap: SessionSnapshot) -> None:
        """Return to ``snap``; the snapshot stays reusable."""
        self.cache = self.adapter.copy_cache(snap.cache)
        self.pieces = list(snap.pieces)
        self.logits = None if snap.logits is None else snap.logits.clone()
        assert self.length == snap.length

    @classmethod
    def from_snapshot(cls, adapter: ModelAdapter, snap: SessionSnapshot) -> "Session":
        """Independent session that continues from ``snap`` (a clone)."""
        session = cls(adapter, cache=adapter.new_cache())
        session.restore(snap)
        return session

    def clone(self) -> "Session":
        return Session.from_snapshot(self.adapter, self.snapshot())

    def token_ids(self) -> list[int]:
        """Flat id sequence, audio rendered as its placeholder token."""
        pad = self.adapter.special.audio_pad
        ids: list[int] = []
        for piece in self.pieces:
            if isinstance(piece, TextPiece):
                ids.extend(piece.ids)
            elif isinstance(piece, AudioPiece):
                ids.extend([pad] * piece_length(piece))
        return ids
