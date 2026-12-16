"""Interface every think-while-speaking route uses to talk to the language model.

The Realtime1-Mini backbone mixes full attention with Gated DeltaNet layers, so a cache can be
copied but never truncated: callers roll back by keeping a copy (``copy_cache``) taken at
the boundary they may need to return to.

Inputs are a sequence of pieces. A ``TextPiece`` is token ids; an ``AudioPiece`` is
encoder patches already projected to the decoder hidden size. The adapter renders an
``AudioPiece`` as a run of audio placeholder tokens whose embeddings are replaced by the
patches, so audio can be appended whether the cache is empty or not. The surrounding
audio start/end markers are ordinary ``TextPiece`` ids supplied by the caller.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, Union

import torch


@dataclass(frozen=True)
class SpecialTokens:
    im_start: int
    im_end: int  # turn end; also the model's eos
    think_open: int
    think_close: int
    audio_start: int
    audio_pad: int
    audio_end: int


@dataclass
class TextPiece:
    ids: list[int]


@dataclass
class AudioPiece:
    embeds: torch.Tensor  # [num_patches, hidden_size]


Piece = Union[TextPiece, AudioPiece]


def piece_length(piece: Piece) -> int:
    """Number of decoder positions a piece occupies."""
    if isinstance(piece, TextPiece):
        return len(piece.ids)
    return int(piece.embeds.shape[0])


class AudioStream(ABC):
    """Causal streaming audio front end: waveform in, committed patches out.

    A committed patch is final: later input never changes it. ``push`` returns only the
    patches that became final with this chunk; ``flush`` finalises whatever is buffered
    at the end of the user's speech.
    """

    sample_rate: int

    @property
    @abstractmethod
    def patches_per_second(self) -> float:
        """Average committed patches per second of audio (reported, not assumed)."""

    @abstractmethod
    def push(self, waveform: torch.Tensor) -> torch.Tensor:
        """Feed mono samples; return newly committed patches [k, hidden_size] (k may be 0)."""

    @abstractmethod
    def flush(self) -> torch.Tensor:
        """Commit the buffered tail; return the remaining patches [k, hidden_size]."""


class ModelAdapter(ABC):
    special: SpecialTokens
    vocab_size: int
    hidden_size: int

    @abstractmethod
    def tokenize(self, text: str) -> list[int]:
        """Encode text; special-token strings (e.g. ``<|im_start|>``) map to their ids."""

    @abstractmethod
    def detokenize(self, ids: Sequence[int]) -> str:
        """Decode ids back to text, special tokens rendered as their strings."""

    @abstractmethod
    def new_cache(self) -> Any:
        """Empty cache for a new decoding session."""

    @abstractmethod
    def copy_cache(self, cache: Any) -> Any:
        """Independent deep copy: KV and every recurrent (linear-attention) state."""

    @abstractmethod
    def cache_length(self, cache: Any) -> int:
        """Number of decoder positions already written into the cache."""

    @abstractmethod
    def extend(self, cache: Any, pieces: Sequence[Piece]) -> torch.Tensor:
        """Append pieces to ``cache`` in place; return logits [vocab_size] at the last new position."""

    @abstractmethod
    def full_logits(self, pieces: Sequence[Piece]) -> torch.Tensor:
        """Cache-free forward over the whole sequence; logits [num_positions, vocab_size].

        Reference for checking that incremental decoding matches a single forward pass.
        """

    @abstractmethod
    def audio_stream(self) -> AudioStream:
        """New causal audio front end for one user turn."""

    @abstractmethod
    def register_tokens(
        self, names: Sequence[str], init_from: Sequence[str] | None = None
    ) -> dict[str, int]:
        """Add special tokens on spare vocabulary rows (no resize) and initialise their rows.

        ``init_from`` lists existing token strings whose embedding/output rows are averaged
        to initialise the new rows. Already registered names keep their ids.
        """

    @abstractmethod
    def save(self, path: str) -> None:
        """Save weights and tokenizer so a reload keeps every token id unchanged."""
