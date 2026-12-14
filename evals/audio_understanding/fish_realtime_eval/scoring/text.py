"""Remove chain-of-thought from a reply before it is scored.

Clients already split well-formed ``<think>...</think>`` blocks off, but a reply cut off mid-thought or written by a
backend that does not split reasoning still reaches scoring with it, so every scorer applies this as a second pass
(a no-op on clean text).
"""

from __future__ import annotations

import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
# A bare closing tag with no opener: everything before the LAST close tag is reasoning.
_LAST_CLOSE = re.compile(r"^.*</think>\s*", re.DOTALL)
_OPEN_TAG = re.compile(r"<think>.*\Z", re.DOTALL)


def strip_thinking(text: str) -> str:
    """``text`` without reasoning: closed blocks, everything before an orphan ``</think>``, and an unclosed
    ``<think>`` tail (a reply truncated mid-thought has no answer, so it scores as empty)."""
    return split_thinking_spans(text)[0]


def split_thinking_spans(text: str) -> tuple[str, list[str]]:
    """``strip_thinking``'s result plus every span it removed, in order."""
    if not text:
        return text, []
    spans = [match.group(0) for match in _THINK_BLOCK.finditer(text)]
    cleaned = _THINK_BLOCK.sub("", text)
    if "</think>" in cleaned:
        match = _LAST_CLOSE.match(cleaned)
        spans.append(match.group(0))
        cleaned = cleaned[match.end():]
    if "<think>" in cleaned:
        match = _OPEN_TAG.search(cleaned)
        spans.append(match.group(0))
        cleaned = cleaned[:match.start()]
    return cleaned.strip(), spans
