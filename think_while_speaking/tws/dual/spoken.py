"""Spoken-style answer text: the processor that enforces it (A is asked for it by the note
its fork closes the thinking with, ``dual.pace``).

The processor removes a fixed set of written formats from the answer stream before the
text is committed (sent to TTS, recorded in the ledger, and fed back as the answer prefix):

- emphasis delimiter runs (``*``, ``_``), paired by CommonMark flanking rules with the
  same local exceptions as the data filter: ``2**3`` / ``x*y`` are operators and an
  ``_`` inside an ASCII identifier (``snake_case``) is part of the word;
- a heading ``#`` or a list marker (``- ``, ``* ``, ``+ ``, ``1. ``) at the start of a line;
- inline-code backticks;
- line breaks, which become a pause (or nothing after punctuation).

Spoken math's ``SPACE`` marks pass through untouched and count for nothing here: not as a
character around a run, before a pause or at a line start, nor toward ``hold_chars``.

Text arrives in pieces (one answer segment at a time), so a delimiter at the end of a
piece waits for its next character, and text after an opening run is held until a closing
run arrives. Runs pair as in CommonMark's emphasis algorithm: a closer consumes up to two
characters at a time from the nearest opener of the same character (rule of three
included), so one run can close several levels (``**a *b***``), and runs left between a
pair stay literal. Emphasis may span sentence stops and single line breaks; held text is
released literally (unmatched runs kept) only at a paragraph break or a block marker
(where CommonMark emphasis ends), when it grows past ``hold_chars``, or when the answer
finishes. ``tail`` is the raw text received but not yet released.
"""

from __future__ import annotations

import re
import unicodedata

from tws.dual.mathspeech import SPACE

ASCII_WORD = re.compile(r"[A-Za-z0-9_]")
ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")

LINE_MARKER = re.compile(r"[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|\d{1,3}[.)][ \t]+)")
MARKER_START = re.compile(r"[ \t]*(?:#{1,6}|[-*+]|\d{1,3}[.)]?)?")  # a prefix that may still become a marker
TABLE_SEP_RE = re.compile(r"^[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*$")
TABLE_SEP_PREFIX_RE = re.compile(r"^[ \t]*\|?[ \t]*[:\-| \t]*[-|][:\-| \t]*$")
NO_PAUSE_AFTER = set("，。！？；：、")
SPACE_AFTER = set(",.!?;:")


def _punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


class SpokenText:
    def __init__(self, hold_chars: int = 48, *, spoken_v2: bool = False) -> None:
        self.hold_chars = hold_chars
        self.spoken_v2 = spoken_v2
        self._dropped_doubles: list[str] = []
        self.raw = ""  # received, not yet examined
        self.prev = "\n"  # last raw character examined (flanking context)
        self.line_start = True
        self.held = ""  # processed text after an opening run, waiting for the closer
        self.held_raw = ""  # the raw text that produced ``held``
        self.opens: list[list] = []  # [delimiter, remaining, original length, both-flanking, position in held]
        self.last = ""  # last processed character (emitted or held)
        self._out: list[str] = []

    @property
    def tail(self) -> str:
        """Raw text received but not yet released as spoken text."""
        return self.held_raw + self.raw

    def push(self, text: str) -> str:
        self.raw += text
        return self._run(final=False)

    def finish(self, *, drop_unclosed_double: bool = False) -> str:
        """Release everything: unfinished markers and unclosed runs are kept literally
        unless ``drop_unclosed_double`` drops unmatched ``**``/``__`` emphasis openers."""
        text = self._run(final=True)
        self._give_up(drop_double=drop_unclosed_double)
        return text + self._drain()

    # ------------------------------------------------------------------ internals

    def _drain(self) -> str:
        text, self._out = "".join(self._out), []
        return text

    def _take(self, raw: str, text: str) -> None:
        if text and text != SPACE:
            self.last = text[-1]
        if self.opens:
            self.held += text
            self.held_raw += raw
        else:
            self._out.append(text)

    def _restore(self, opens: list[list], drop_double: bool = False) -> None:
        """Put the remaining characters of unmatched opening runs back into ``held``."""
        for ch, n, _, _, pos in reversed(opens):
            if drop_double and n >= 2:
                continue
            self.held = self.held[:pos] + ch * n + self.held[pos:]

    def _give_up(self, drop_double: bool = False) -> None:
        """Release held text with unmatched opening runs kept (or double openers dropped)."""
        if drop_double and self.spoken_v2:
            for ch, n, _, _, _ in self.opens:
                if n >= 2:
                    self._dropped_doubles.append(ch)
        self._restore(self.opens, drop_double=drop_double)
        self._out.append(self.held)
        self.opens, self.held, self.held_raw = [], "", ""

    def _separator(self) -> str:
        if not self.last or self.last.isspace() or self.last in NO_PAUSE_AFTER:
            return ""
        if self.last in SPACE_AFTER:
            return " "
        return ", " if self.last.isascii() else "，"

    def _delimiter(self, run: str, after: str) -> None:
        ch, before = run[0], self.prev
        left = not after.isspace() and (not _punct(after) or before.isspace() or _punct(before))
        right = not before.isspace() and (not _punct(before) or after.isspace() or _punct(after))
        operator = ch == "*" and ASCII_ALNUM.match(before) and ASCII_ALNUM.match(after) and (
            len(run) == 1 or after.isdigit())
        if ch == "_":
            left = left and not ASCII_WORD.match(before)
            right = right and not ASCII_WORD.match(after)
        if operator:
            self._take(run, run)
            return
        both, left_over, had_opens = left and right, len(run), bool(self.opens)
        while right and left_over:
            k = next((k for k in range(len(self.opens) - 1, -1, -1) if self.opens[k][0] == ch and not (
                (both or self.opens[k][3]) and (self.opens[k][2] + len(run)) % 3 == 0
                and not (self.opens[k][2] % 3 == 0 and len(run) % 3 == 0))), None)
            if k is None:
                break
            opener = self.opens[k]
            use = 2 if opener[1] >= 2 and left_over >= 2 else 1
            opener[1] -= use
            left_over -= use
            self._restore(self.opens[k + 1:])  # runs between the pair stay literal
            del self.opens[k + 1:]
            if not opener[1]:
                self.opens.pop()
        if self.spoken_v2 and right and left_over >= 2 and not self.opens and self._dropped_doubles and self._dropped_doubles[-1] == ch:
            left_over -= 2
            self._dropped_doubles.pop()
        if had_opens or (left and left_over):
            self.held_raw += run
        if left and left_over:
            self.opens.append([ch, left_over, len(run), both, len(self.held)])
        elif left_over:  # an unmatched closer, or a run that can do neither: literal
            self.held += ch * left_over
            self.last = ch
        if not self.opens:
            self._out.append(self.held)
            self.held, self.held_raw = "", ""

    def _run(self, final: bool) -> str:
        s, i = self.raw, 0
        while i < len(s):
            if s[i] == SPACE:
                self._take(SPACE, SPACE)
                i += 1
                continue
            if self.line_start:
                if self.spoken_v2:
                    nl = s.find("\n", i)
                    if nl != -1 or final:
                        line_seg = s[i:] if nl == -1 else s[i:nl]
                        if TABLE_SEP_RE.match(line_seg):
                            if self.opens:
                                self._give_up(drop_double=True)
                            self._dropped_doubles.clear()
                            end_i = len(s) if nl == -1 else nl + 1
                            self._take(s[i:end_i], "")
                            self.prev, self.line_start, i = "\n", True, end_i
                            continue
                    elif TABLE_SEP_PREFIX_RE.match(s[i:]):
                        break
                m = LINE_MARKER.match(s, i)
                if m:
                    if self.opens:  # a block marker ends the paragraph, and emphasis with it
                        self._give_up(drop_double=self.spoken_v2)
                    self._dropped_doubles.clear()
                    self._take(m.group(), "")
                    self.prev, self.line_start, i = m.group()[-1], False, m.end()
                    continue
                if self.spoken_v2 and s[i] == "|":
                    if i + 1 == len(s) and not final:
                        break
                    if i + 1 == len(s) or s[i + 1] in " \t\n":
                        self._take("|", "")
                        self.prev, self.line_start, i = "|", False, i + 1
                        continue
                p = MARKER_START.match(s, i)
                if p and p.end() == len(s) and not final:
                    break  # indentation, "#", "1." or "-" at the end of the piece: wait for more
                self.line_start = False
            ch = s[i]
            if self.spoken_v2 and ch == "|":
                if self.prev == "<":
                    self._take("|", "|")
                    self.prev, i = "|", i + 1
                    continue
                j = i + 1
                while j < len(s) and s[j] in " \t":
                    j += 1
                if j == len(s) and not final:
                    break
                if i + 1 < len(s) and s[i + 1] == ">":
                    self._take("|", "|")
                    self.prev, i = "|", i + 1
                    continue
                is_eol = (j == len(s) or s[j] == "\n")
                if self.prev in " \t" or j > i + 1 or is_eol:
                    self._take(s[i:j], "" if is_eol else self._separator())
                    self.prev, i = "|", j
                    continue
                self._take("|", "|")
                self.prev, i = "|", i + 1
                continue
            if ch == "\n":
                j = i
                while j < len(s) and s[j] in "\n \t":
                    j += 1
                if j == len(s) and not final and self.opens:
                    break  # a blank line (paragraph break) may follow
                if self.opens and s[i:j].count("\n") > 1:
                    self._give_up(drop_double=self.spoken_v2)  # emphasis does not cross paragraphs
                if s[i:j].count("\n") > 1:
                    self._dropped_doubles.clear()
                self._take(s[i:j], self._separator())
                self.prev, self.line_start, i = "\n", True, j
                continue
            if ch == "`":
                self._take(ch, "")
                self.prev, i = ch, i + 1
                continue
            if ch in "*_":
                j = i
                while j < len(s) and s[j] == ch:
                    j += 1
                k = j
                while k < len(s) and s[k] == SPACE:
                    k += 1
                if k == len(s) and not final:
                    break  # the run may continue, and its flanking depends on the next character
                self._delimiter(s[i:j], s[k] if k < len(s) else " ")
                self.prev, i = ch, j
                continue
            self._take(ch, ch)
            self.prev, i = ch, i + 1
            if self.opens and len(self.held) - self.held.count(SPACE) > self.hold_chars:
                self._give_up(drop_double=self.spoken_v2)
        self.raw = s[i:]
        return self._drain()
