"""Small pieces the clients share."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class SystemPrompt:
    prompt: Optional[str]
    source: str
    key: Optional[str] = None


def resolve_system_prompt(metadata: Mapping[str, Any], configured: Optional[str]) -> SystemPrompt:
    """The model config's system prompt, if any (no benchmark here brings its own)."""
    del metadata
    if isinstance(configured, str) and configured.strip():
        return SystemPrompt(prompt=configured, source="config")
    return SystemPrompt(prompt=None, source="none")
