"""Think-while-speaking policy: first-segment mode, length limits, final-continuation hook.

Numbers are tunable defaults, not targets. Routes read the config through
``load_policy``; whether a route honours each field is that route's business.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Protocol

import yaml

FIRST_SEGMENT_MODES = ("speak_first", "think_first")
LIMIT_FIELDS = ("max_think_tokens", "max_continuation_tokens", "max_segment_tokens", "think_first_tokens")


@dataclass(frozen=True)
class PolicyConfig:
    # speak_first: the first answer segment is generated with an empty think block while
    # private thinking starts in parallel; think_first: think briefly before speaking.
    first_segment: str = "speak_first"
    max_think_tokens: int = 1024
    max_continuation_tokens: int = 256
    max_segment_tokens: int = 24
    think_first_tokens: int = 80
    final_continuation: str = "default"  # name of a registered hook

    def validate(self) -> "PolicyConfig":
        if self.first_segment not in FIRST_SEGMENT_MODES:
            raise ValueError(f"first_segment must be one of {FIRST_SEGMENT_MODES}, got {self.first_segment!r}")
        for name in LIMIT_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.final_continuation not in FINAL_CONTINUATIONS:
            raise ValueError(
                f"unknown final_continuation {self.final_continuation!r}; registered: {sorted(FINAL_CONTINUATIONS)}"
            )
        return self


@dataclass(frozen=True)
class FinalContinuationRequest:
    """Thinking has finished; the rest of the answer is generated once from here."""

    generation: int
    thought: str  # complete private reasoning, closed
    kept_answer: str  # answer text already generated and still planned to be spoken
    max_tokens: int


class FinalContinuation(Protocol):
    def __call__(self, request: FinalContinuationRequest) -> str:
        """Return the remaining speakable answer."""


FINAL_CONTINUATIONS: dict[str, FinalContinuation | None] = {"default": None}


def register_final_continuation(name: str, hook: FinalContinuation) -> None:
    FINAL_CONTINUATIONS[name] = hook


def load_policy(source: str | Path | Mapping[str, Any] | None = None) -> PolicyConfig:
    """Load and validate a policy from a YAML file, a mapping, or the defaults."""
    if source is None:
        data: Mapping[str, Any] = {}
    elif isinstance(source, Mapping):
        data = source
    else:
        data = yaml.safe_load(Path(source).read_text()) or {}
    known = {f.name for f in fields(PolicyConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown policy fields: {sorted(unknown)}")
    return PolicyConfig(**data).validate()
