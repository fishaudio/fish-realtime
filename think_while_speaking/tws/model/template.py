"""Realtime1-Mini chat-template rendering for inference with raw audio segments.

The checkpoint template cannot render audio items, so prompts are rendered here as a
list of text parts plus ``AUDIO`` markers. Text parts are tokenized one by one (as the
SFT converter does); an ``AUDIO`` marker becomes ``<|audio_start|>``, the audio
placeholders, ``<|audio_end|>`` (inference: projected patches; export: mel features).
History keeps only spoken answers: earlier assistant turns carry no thinking.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch

from tws.model.adapter import AudioPiece, ModelAdapter, Piece, TextPiece

AUDIO = object()
THINK_OPEN = "<think>\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def render_prompt(
    history: Sequence[Mapping[str, str]], query_text: str | None, with_audio: bool, think: bool | None
) -> list:
    """Parts up to the assistant prefix: thinking open (True), empty think (False), or
    ``<|im_start|>assistant\n`` alone (None, for exporters that write the rest themselves)."""
    parts: list = [f"<|im_start|>{t['role']}\n{t['text']}<|im_end|>\n" for t in history]
    parts.append("<|im_start|>user\n")
    if with_audio:
        parts.append(AUDIO)
    tail = (query_text or "") + "<|im_end|>\n<|im_start|>assistant\n"
    parts.append(tail + ("" if think is None else THINK_OPEN if think else EMPTY_THINK))
    return parts


def to_pieces(adapter: ModelAdapter, parts: Sequence, audio: torch.Tensor | None) -> list[Piece]:
    """Rendered parts to adapter pieces; ``audio`` holds the committed patches."""
    sp = adapter.special
    pieces: list[Piece] = []
    for part in parts:
        if part is AUDIO:
            assert audio is not None
            pieces += [TextPiece([sp.audio_start]), AudioPiece(audio), TextPiece([sp.audio_end])]
        elif part:
            pieces.append(TextPiece(adapter.tokenize(part)))
    return pieces


def split_thinking(text: str) -> tuple[str | None, str]:
    """Split generated text that follows ``<think>\\n`` into (thought, answer).

    Returns ``(None, text)`` when the thinking block was never closed.
    """
    head, sep, tail = text.partition("</think>")
    if not sep:
        return None, text
    return head.strip("\n"), tail.lstrip("\n")
