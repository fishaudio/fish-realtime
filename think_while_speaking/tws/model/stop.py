"""Stop conditions for streaming decoding.

Single-token markers (``</think>``, ``<|im_end|>``, added control tokens) are matched by
id. Text boundaries that can span several tokens (a ``\\n\\n`` paragraph break, sentence
punctuation) are matched on the decoded text and fire only once the whole pattern has
appeared. The whole segment is decoded and searched on every token, because completing a
multi-byte character can replace earlier ``\ufffd`` placeholders rather than append text.
The segment starts over after each hit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence


@dataclass
class StopHit:
    token_id: int | None = None
    pattern: str | None = None


@dataclass
class StopMatcher:
    detokenize: Callable[[Sequence[int]], str]
    stop_ids: Iterable[int] = ()
    patterns: Sequence[str] = ()
    _ids: list[int] = field(default_factory=list, init=False)
    _text: str = field(default="", init=False)

    def __post_init__(self) -> None:
        self.stop_ids = frozenset(self.stop_ids)
        self.patterns = tuple(p for p in self.patterns if p)

    def reset(self) -> None:
        self._ids = []
        self._text = ""

    def feed(self, token_id: int) -> StopHit | None:
        """Account for one generated token; return a hit if decoding should stop after it."""
        if token_id in self.stop_ids:
            self.reset()
            return StopHit(token_id=token_id)
        self._ids.append(token_id)
        self._text = self.detokenize(self._ids)
        for pattern in self.patterns:
            if pattern in self._text:
                self.reset()
                return StopHit(pattern=pattern)
        return None
