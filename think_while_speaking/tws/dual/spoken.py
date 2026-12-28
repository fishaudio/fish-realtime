"""Spoken-style answer text: the processor that enforces it (A is asked for it by the note
its fork closes the thinking with, ``dual.pace``).

The processor removes a fixed set of written formats from the answer stream before the
text is committed (sent to TTS, recorded in the ledger, and fed back as the answer prefix):

- emphasis delimiter runs (``*``, ``_``), paired by CommonMark flanking rules with local
  exceptions: ``2**3`` / ``x*y`` are operators and an ``_`` inside an ASCII identifier
  (``snake_case``) is part of the word;
- a heading ``#`` or a list marker (``- ``, ``* ``, ``+ ``) at the start of a line; a number
  there (``1. ``) is a list marker only in a numbered list, which a ``2.`` line after the ``1.``
  line confirms and which goes on while each line opens with the next number (blank lines
  between items are allowed; any other line ends it): a number that opens the answer, or a
  line after a list (``7. That is the total.``), stays;
- Markdown tables (with ``spoken_v2=True``): confirmed by a separator row (``|---|---|``,
  ``:--- | ---:``, or single-column ``|---|``); separator rows are dropped and pipe-delimited
  header and body rows (both spaced ``| A | B |`` and compact ``|A|B|``) have their cell pipes
  replaced by natural spoken pauses, while literal pipes outside tables (such as math absolute
  values ``|x| = 3``, ``|-3|=3``, ``|x| + |y|``) are preserved verbatim;
- inline-code backticks;
- line breaks, which become a pause (or nothing after punctuation).

Spoken math's ``SPACE`` marks pass through untouched and count for nothing here: not as a
character around a run, before a pause or at a line start, nor toward ``hold_chars``.
"""

from __future__ import annotations

import re
import unicodedata

from tws.dual.mathspeech import SPACE

ASCII_WORD = re.compile(r"[A-Za-z0-9_]")
ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")

LINE_MARKER = re.compile(r"[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|\d{1,3}[.)][ \t]+)")
MARKER_START = re.compile(r"[ \t]*(?:#{1,6}|[-*+]|\d{1,3}[.)]?)?")  # a prefix that may still become a marker
NUMBER_MARKER = re.compile(r"[ \t]*(\d{1,3})[.)][ \t]+")
SECOND_ITEM = re.compile(r"[ \t\n]*2[.)][ \t]+")  # the line that confirms a numbered list
SECOND_ITEM_START = re.compile(r"[ \t\n]*(?:2[.)]?)?")  # a prefix that may still become it
TABLE_SEP_RE = re.compile(
    r"^[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*\|[ \t]*|\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*)$"
)
TABLE_SEP_PREFIX_RE = re.compile(r"^[ \t]*\|?[ \t]*[:\-| \t]+$")
TABLE_ROW_RE = re.compile(r"^[ \t]*\|(?:[^|\n]*\|)+[ \t]*$")
TABLE_ROW_START_RE = re.compile(r"^[ \t]*\|(?!>)")
TABLE_HEADER_MAX = 256  # symmetric cap for buffering a pre-separator candidate header row
NO_PAUSE_AFTER = set("，。！？；：、")
SPACE_AFTER = set(",.!?;:")


def _punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


class SpokenText:
    def __init__(self, hold_chars: int = 48, *, spoken_v2: bool = False) -> None:
        self.hold_chars = hold_chars
        self.spoken_v2 = spoken_v2
        self._dropped_doubles: list[list] = []  # [delimiter_char, remaining_len]
        self.raw = ""  # received, not yet examined
        self.prev = "\n"  # last raw character examined (flanking context)
        self.line_start = True
        self.in_table = False  # inside a confirmed Markdown table block (separator seen)
        self.in_table_row = False  # currently parsing a confirmed table row's cells
        self.list_next = 0  # the number the next item of a confirmed numbered list carries; 0: no list
        self.held = ""  # processed text after an opening run, waiting for the closer
        self.held_raw = ""  # the raw text that produced ``held``
        self.opens: list[list] = []  # [delimiter, remaining, original length, both-flanking, position in held]
        self.last = ""  # last processed character (emitted or held)
        self.last_nonspace = ""  # last non-whitespace processed character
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
            stripped = text.replace(SPACE, "").rstrip()
            if stripped:
                self.last_nonspace = stripped[-1]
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
                    self._dropped_doubles.append([ch, n])
        self._restore(self.opens, drop_double=drop_double)
        self._out.append(self.held)
        self.opens, self.held, self.held_raw = [], "", ""

    def _separator(self, *, ignore_space: bool = False) -> str:
        ch = self.last_nonspace if ignore_space else self.last
        if not ch or ch.isspace() or ch in NO_PAUSE_AFTER:
            return ""
        if ch in SPACE_AFTER:
            return " "
        return ", " if ch.isascii() else "，"

    def _enter_table_row(self, s: str, i: int) -> int:
        if self.opens:
            self._give_up(drop_double=True)
        self._dropped_doubles.clear()
        self.list_next = 0
        j = i
        while j < len(s) and s[j] in " \t":
            j += 1
        j += 1  # consume leading '|'
        while j < len(s) and s[j] in " \t":
            j += 1
        self._take(s[i:j], "")
        self.in_table_row = True
        self.prev, self.line_start = "|", False
        return j

    def _list_number(self, s: str, i: int, end: int, number: int, final: bool) -> bool | None:
        """Whether the number opening the line at ``i`` (its marker ends at ``end``) is a list
        marker: yes for the next item of the list under way, and for a ``1.`` whose next line
        begins ``2.``; None while that next line has not arrived. The ``1.`` line is measured
        without its indentation, which a piece boundary may or may not have left in ``s``."""
        if self.list_next and number == self.list_next:
            self.list_next += 1
            return True
        self.list_next = 0
        if number != 1:
            return False
        start, nl = end - len(s[i:end].lstrip(" \t")), s.find("\n", end)
        if nl == -1:
            return None if (not final and len(s) - start <= TABLE_HEADER_MAX) else False
        if nl - start > TABLE_HEADER_MAX:
            return False
        if not final and SECOND_ITEM_START.fullmatch(s, nl + 1):
            return None
        self.list_next = 2 if SECOND_ITEM.match(s, nl + 1) else 0
        return bool(self.list_next)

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
        if self.spoken_v2 and right and left_over and not self.opens:
            while left_over and self._dropped_doubles and self._dropped_doubles[-1][0] == ch:
                use = min(left_over, self._dropped_doubles[-1][1])
                left_over -= use
                self._dropped_doubles[-1][1] -= use
                if self._dropped_doubles[-1][1] == 0:
                    self._dropped_doubles.pop()
        if had_opens or (left and left_over):
            self.held_raw += run
        if left and left_over:
            self.opens.append([ch, left_over, len(run), both, len(self.held)])
        elif left_over:  # an unmatched closer, or a run that can do neither: literal
            self.held += ch * left_over
            self.last = self.last_nonspace = ch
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
                self.in_table_row = False
                j = i
                while j < len(s) and s[j] in " \t":
                    j += 1
                if j < len(s) and s[j] == "\n":  # a blank line: the paragraph ends, a numbered list may go on
                    while j < len(s) and s[j] in "\n \t":
                        j += 1
                    if self.opens:
                        self._give_up(drop_double=self.spoken_v2)
                    self._dropped_doubles.clear()
                    self.in_table = False
                    self._take(s[i:j], "")
                    self.prev, i = "\n", j
                    continue
                if self.spoken_v2:
                    rem = s[i:]
                    if not final and all(c in " \t" for c in rem):
                        break  # wait for first non-space char to classify table / marker lines
                    nl = s.find("\n", i)
                    if nl != -1 or final:
                        line_seg = s[i:] if nl == -1 else s[i:nl]
                        if TABLE_SEP_RE.match(line_seg):
                            if self.opens:
                                self._give_up(drop_double=True)
                            self._dropped_doubles.clear()
                            self.in_table, self.list_next = True, 0
                            end_i = len(s) if nl == -1 else nl + 1
                            self._take(s[i:end_i], "")
                            self.prev, self.line_start, i = "\n", True, end_i
                            continue
                    elif TABLE_SEP_PREFIX_RE.match(rem):
                        break
                    if self.in_table:
                        if TABLE_ROW_START_RE.match(rem):
                            # Hold only while trailing spaces after leading '|' are still arriving.
                            k = i
                            while k < len(s) and s[k] in " \t":
                                k += 1
                            k += 1
                            while k < len(s) and s[k] in " \t":
                                k += 1
                            if k == len(s) and not final:
                                break
                            i = self._enter_table_row(s, i)
                            continue
                        self.in_table = False
                    elif TABLE_ROW_START_RE.match(rem):
                        # Candidate header row before separator: require a following TABLE_SEP_RE line.
                        # Measure length after stripping leading indent so chunk splits after "\n" match whole pushes.
                        if nl == -1:
                            if not final and len(rem.lstrip(" \t")) <= TABLE_HEADER_MAX:
                                break
                        else:
                            line_seg = s[i:nl]
                            if len(line_seg.lstrip(" \t")) <= TABLE_HEADER_MAX and TABLE_ROW_RE.match(line_seg):
                                after = s[nl + 1:]
                                nl2 = s.find("\n", nl + 1)
                                if nl2 == -1 and not final and (not after or TABLE_SEP_PREFIX_RE.match(after)):
                                    break
                                line2 = after if nl2 == -1 else s[nl + 1 : nl2]
                                if TABLE_SEP_RE.match(line2):
                                    self.in_table = True
                                    i = self._enter_table_row(s, i)
                                    continue
                m = LINE_MARKER.match(s, i)
                numbered = NUMBER_MARKER.fullmatch(m.group()) if m else None
                if numbered:
                    listed = self._list_number(s, i, m.end(), int(numbered.group(1)), final)
                    if listed is None:
                        break  # "1." opens a list or is the answer itself: its next line decides
                    if not listed:  # a number that starts the sentence is text (its indentation is not)
                        j = m.end() - len(m.group().lstrip(" \t"))
                        self._take(s[i:j], "")
                        i, m = j, None
                elif m:
                    self.list_next = 0
                if m:
                    if self.opens:  # a block marker ends the paragraph, and emphasis with it
                        self._give_up(drop_double=self.spoken_v2)
                    self._dropped_doubles.clear()
                    self._take(m.group(), "")
                    self.prev, self.line_start, i = m.group()[-1], False, m.end()
                    continue
                p = MARKER_START.match(s, i)
                if p and p.end() == len(s) and not final and not numbered:
                    break  # indentation, "#", "1." or "-" at the end of the piece: wait for more
                self.line_start, self.list_next = False, 0  # a line of text ends a numbered list
            ch = s[i]
            if self.in_table_row:
                if ch in " \t":
                    j = i
                    while j < len(s) and s[j] in " \t":
                        j += 1
                    if j == len(s) and not final:
                        break
                    if j < len(s) and s[j] == "|":
                        k = j + 1
                        while k < len(s) and s[k] in " \t":
                            k += 1
                        if k == len(s) and not final:
                            break
                        is_eol = (k == len(s) or s[k] == "\n")
                        self._take(s[i:k], "" if is_eol else self._separator(ignore_space=True))
                        if is_eol:
                            self.in_table_row = False
                        self.prev, i = "|", k
                        continue
                elif ch == "|":
                    k = i + 1
                    while k < len(s) and s[k] in " \t":
                        k += 1
                    if k == len(s) and not final:
                        break
                    is_eol = (k == len(s) or s[k] == "\n")
                    self._take(s[i:k], "" if is_eol else self._separator(ignore_space=True))
                    if is_eol:
                        self.in_table_row = False
                    self.prev, i = "|", k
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
                    self.in_table = False
                self._take(s[i:j], self._separator())
                self.in_table_row = False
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
