"""Cuts the model's streaming text into sentences: every sentence is synthesized on its own, as soon as it is complete."""

from __future__ import annotations

import re

# a mark counts only with whitespace behind it, so "12.50", "1,000" and "e-mail." are never split; CJK marks need none
MARK = re.compile(r"[.!?,;:]+[\"')\]]*\s+|[。！？，；：、]+[”’」』）)]*\s*|\n\s*")
END = re.compile(r"[.!?。！？\n]")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")
MIN_WORDS, LONG_WORDS = 2, 30     # a one-word "Sure!" goes with the next sentence; a run-on may end at a comma


def words(text: str) -> int:
    return sum((len(CJK.findall(token)) + 1) // 2 or 1 for token in text.split())


class Chunker:
    def __init__(self) -> None:
        self.buffer = ""

    def push(self, text: str) -> list[str]:
        self.buffer += text
        out = []
        while (cut := self._cut()) is not None:
            out.append(self.buffer[:cut].strip())
            self.buffer = self.buffer[cut:]
        return [c for c in out if speakable(c)]

    def flush(self) -> list[str]:
        rest, self.buffer = self.buffer.strip(), ""
        return [rest] if speakable(rest) else []

    def _cut(self) -> int | None:
        for m in MARK.finditer(self.buffer):
            n = words(self.buffer[:m.end()])
            if n >= LONG_WORDS or (n >= MIN_WORDS and END.search(m.group())):
                return m.end()
        return None


def speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)
