"""The agent model's raw text, as it comes from a server without a reasoning parser and a tool-call parser:

    thinking</think>

    words to say

    <tool_call>
    <function=NAME>
    <parameter=KEY>
    value
    </parameter>
    </function>
    </tool_call>
"""

from __future__ import annotations

import json
import re

MARKS = ("<tool_call>", "<function=")                  # servers that skip special tokens leave the first one out
NAME = re.compile(r"<function=([^>\s]+)>")
FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
PARAMETER = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)
WORDS = {"true": ("boolean", True), "false": ("boolean", False), "null": ("null", None), "none": ("null", None)}


class RawText:
    """Takes the text as it streams in. ``push`` returns the words that can be said by now and, once, the name of the first
    tool as soon as it is written; ``calls`` has the tool calls at the end."""

    def __init__(self, tools: list[dict], thinking: bool) -> None:
        self.text, self.thinking, self.calling, self.named = "", thinking, False, False
        self.schemas = {t["function"]["name"]: (t["function"].get("parameters") or {}).get("properties") or {} for t in tools}

    def push(self, piece: str) -> tuple[str, str | None]:
        self.text += piece
        if self.thinking:
            _, end, rest = self.text.partition("</think>")
            if not end:
                return "", None
            self.text, self.thinking = rest, False
        words = name = None
        if not self.calling:
            words = self.text
            at = min((i for i in (words.find(mark) for mark in MARKS) if i >= 0), default=None)
            self.calling = at is not None
            if at is None:                               # the end may be the beginning of a tool call: wait for more
                at = len(words) - max((n for mark in MARKS for n in range(1, len(mark)) if words.endswith(mark[:n])), default=0)
            words, self.text = words[:at], words[at:]
        if self.calling and not self.named and (match := NAME.search(self.text)):
            self.named, name = True, match[1]
        return words or "", name

    def rest(self) -> str:
        """Words still held back when the text has ended."""
        return "" if self.calling or self.thinking else self.text

    def calls(self) -> list[tuple[str, dict]]:
        return [(name, {key: _value(text, self.schemas.get(name, {}).get(key) or {}) for key, text in PARAMETER.findall(body)})
                for name, body in FUNCTION.findall(self.text)] if self.calling else []


def _value(text: str, schema: dict):
    """A parameter's text as the type its schema asks for."""
    kinds = {s.get("type") for s in [schema, *schema.get("anyOf", []), *schema.get("oneOf", [])]}
    kinds = {k for kind in kinds for k in (kind if isinstance(kind, list) else [kind])} - {None}
    kind, value = WORDS.get(text.lower(), (None, None))
    if kind in kinds:
        return value
    if not kinds or "string" in kinds:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text
