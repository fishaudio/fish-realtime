"""Model-facing layer: adapter interface, mock model, stop matching, token registration, decoding."""

from tws.model.adapter import (
    AudioPiece,
    AudioStream,
    ModelAdapter,
    Piece,
    SpecialTokens,
    TextPiece,
    piece_length,
)
from tws.model.decode import DecodeResult, decode_tokens
from tws.model.stop import StopHit, StopMatcher

__all__ = [
    "AudioPiece",
    "AudioStream",
    "DecodeResult",
    "ModelAdapter",
    "Piece",
    "SpecialTokens",
    "StopHit",
    "StopMatcher",
    "TextPiece",
    "decode_tokens",
    "piece_length",
]
