"""Tool call types, OpenAI schema helpers, and raw ``<tool_call>`` stream parser.

Aligned with ``realtime/fish_duplex/rawtext.py`` and ``realtime/fish_duplex/thinker.py`` so
``think_while_speaking`` parses both raw-text tool calls (no server ``--tool-call-parser``) and
structured OpenAI ``delta.tool_calls`` (with ``--server-parses``).
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Sequence

TOOL_MARKS = ("<tool_call>", "<function=")
NAME_RE = re.compile(r"<function=([^>\s]+)>")
FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)
BOOL_NULL = {"true": ("boolean", True), "false": ("boolean", False), "null": ("null", None), "none": ("null", None)}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON object string


def normalize_openai_tools(raw_tools: Sequence[dict] | None) -> list[dict]:
    """Normalize OpenAI Realtime or Chat tool specs into Chat Completions ``tools`` format."""
    out: list[dict] = []
    for t in raw_tools or ():
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        spec = {k: fn[k] for k in ("name", "description", "parameters") if k in fn}
        if spec.get("name"):
            out.append({"type": "function", "function": spec})
    return out


def format_tool_calls_openai(calls: Sequence[ToolCall]) -> list[dict]:
    """Serialize ``ToolCall`` tuples into OpenAI ``assistant.tool_calls`` message format."""
    return [
        {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
        for c in calls
    ]


def _coerce_value(text: str, schema: dict):
    raw = [s.get("type") for s in [schema, *schema.get("anyOf", []), *schema.get("oneOf", [])] if isinstance(s, dict)]
    kinds = {k for kind in raw for k in (kind if isinstance(kind, list) else [kind]) if isinstance(k, str)}
    kind, value = BOOL_NULL.get(text.lower(), (None, None))
    if kind in kinds:
        return value
    if not kinds or "string" in kinds:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


class RawToolParser:
    """Streaming splitter for post-``</think>`` text that separates speakable words from
    ``<tool_call><function=...><parameter=...>...</function></tool_call>`` blocks."""

    def __init__(self, tools: Sequence[dict]) -> None:
        self.text = ""
        self.calling = False
        self.named = False
        self.schemas = {
            t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {}
            for t in tools if isinstance(t.get("function"), dict) and t["function"].get("name")
        }

    def push(self, piece: str) -> tuple[str, str | None]:
        """Feed a text chunk; returns ``(speakable_prefix, first_tool_name_or_none)``."""
        self.text += piece
        words = ""
        name = None
        if not self.calling:
            at = min((i for i in (self.text.find(m) for m in TOOL_MARKS) if i >= 0), default=None)
            self.calling = at is not None
            if at is None:
                hold = max((n for m in TOOL_MARKS for n in range(1, len(m)) if self.text.endswith(m[:n])), default=0)
                at = len(self.text) - hold
            words, self.text = self.text[:at], self.text[at:]
        if self.calling and not self.named and (m := NAME_RE.search(self.text)):
            self.named, name = True, m[1]
        return words, name

    def rest(self) -> str:
        """Speakable suffix still buffered when the stream ends without a tool call."""
        return "" if self.calling else self.text

    def calls(self) -> tuple[ToolCall, ...]:
        """Parse all completed ``<function=...>...</function>`` blocks into ``ToolCall`` objects."""
        if not self.calling:
            return ()
        out: list[ToolCall] = []
        for name, body in FUNC_RE.findall(self.text):
            props = self.schemas.get(name, {})
            args = {k: _coerce_value(v, props.get(k) or {}) for k, v in PARAM_RE.findall(body)}
            out.append(ToolCall(f"call_{uuid.uuid4().hex[:20]}", name, json.dumps(args, ensure_ascii=False)))
        return tuple(out)


def finalize_tool_calls(delta_calls: dict[int, list[str]], raw_parser: RawToolParser | None) -> tuple[ToolCall, ...]:
    """Merge structured ``delta.tool_calls`` and raw ``<tool_call>`` parses into ``ToolCall`` tuples."""
    out: list[ToolCall] = []
    for idx in sorted(delta_calls):
        cid, name, args = delta_calls[idx]
        if name:
            out.append(ToolCall(cid or f"call_{uuid.uuid4().hex[:20]}", name, args or "{}"))
    if raw_parser is not None:
        out.extend(raw_parser.calls())
    return tuple(out)
