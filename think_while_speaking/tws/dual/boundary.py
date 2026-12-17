"""Stage A+ three-state punctuation boundary detection for streaming clauses and dynamic openers.

Protects:
- decimals (``3.14``), thousands separators (``3,000``), timestamps (``12:30``),
- URLs and domain/version dots (``http://``, ``https://example.com``, ``v2.0``, including cross-chunk),
- line-start numbered list prefixes (``1.``),
- title vs. clause-ending abbreviations (``Dr. Smith`` vs. ``etc. The answer is B.``),
- ellipses (``...``, ``……``), balanced quotes/brackets/Markdown spans, and trailing closing delimiters.
"""

from __future__ import annotations

import re
from typing import Callable, Sequence

SEGMENT_PUNCT = "，。！？；：、,!?;:"  # plus "." when safe
SENTENCE_END = "。！？!?"
OPENER_CLAUSE_PUNCT = ",，、;；"
_URL_SCHEME_PREFIXES = ("http", "https", "ftp", "file")
_LIST_NUMBER_LINE_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,3}$")
_TITLE_ABBREV_RE = re.compile(r"(?:^|[\s(\"'“‘])(?:mr|mrs|ms|dr|prof|st|vs|fig|no|vol)$", re.IGNORECASE)
_CLAUSE_ABBREV_RE = re.compile(r"(?:^|[\s(\"'“‘])(?:etc|jr|sr|ph\.d|(?:[a-z]\.){1,3}[a-z])$", re.IGNORECASE)
_MULTI_DOT_START_RE = re.compile(r"(?:^|[\s(\"'“‘])(?:[eipau]|ph)$", re.IGNORECASE)
_CLOSING_TRAIL = "\"'”’）)」』】]"


def speakable(text: str) -> bool:
    """True when ``text`` holds at least one letter, digit, or CJK character."""
    return any(ch.isalnum() for ch in text)


def _is_cjk(ch: str) -> bool:
    return ("\u3040" <= ch <= "\u30ff") or ("\u3400" <= ch <= "\u9fff")


def _in_url_token(prefix: str) -> bool:
    """True when the trailing non-whitespace token in ``prefix`` begins with a URL scheme."""
    tok = prefix.rsplit(None, 1)[-1].lstrip("(\"'“‘「[") if prefix and not prefix[-1].isspace() else ""
    return tok.lower().startswith(("http://", "https://", "ftp://", "www."))


def _pair_closed(text: str, opener: str, closer: str) -> bool:
    depth = 0
    for ch in text:
        if ch == opener:
            depth += 1
        elif ch == closer and depth > 0:
            depth -= 1
    return depth == 0


def quotes_and_md_balanced(text: str) -> bool:
    """True when quotes, brackets, bold markers, and inline code backticks are balanced."""
    return (
        text.count('"') % 2 == 0
        and _pair_closed(text, "“", "”")
        and _pair_closed(text, "「", "」")
        and _pair_closed(text, "『", "』")
        and _pair_closed(text, "（", "）")
        and _pair_closed(text, "(", ")")
        and text.count("**") % 2 == 0
        and text.count("`") % 2 == 0
    )


def advance_closing_trail(text: str, pos: int) -> int:
    """Advance past trailing closing quotes/brackets and balanced closing Markdown (``**``, `` ` ``)."""
    n, end = len(text), pos
    while end < n:
        if text[end] in _CLOSING_TRAIL:
            end += 1
        elif text.startswith("**", end) and text[:end].count("**") % 2 == 1:
            end += 2
        elif text[end] == "`" and text[:end].count("`") % 2 == 1:
            end += 1
        else:
            break
    return end


def segment_mark_positions(text: str, before: str = "", marks: str = SEGMENT_PUNCT) -> list[int]:
    """Ascending indices just after safe clause/sentence marks in ``text``."""
    out: list[int] = []
    full, off, n = before + text, len(before), len(text)
    for i, ch in enumerate(text):
        if ch not in marks and ch != ".":
            continue
        pos = off + i
        prev_digit = pos > 0 and full[pos - 1].isdigit()
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == ".":
            if prev_digit:
                continue
            if nxt and nxt.isalnum():
                continue
            if not nxt and _in_url_token(full[:pos]):
                continue
            if _LIST_NUMBER_LINE_RE.search(full[:pos]) or _TITLE_ABBREV_RE.search(full[:pos]):
                continue
        elif ch == ",":
            if prev_digit and (not nxt or nxt.isdigit()):
                continue
        elif ch == ":":
            if prev_digit and (not nxt or nxt.isdigit()):
                continue
            if nxt == "/":
                continue
            if not nxt and full[:pos].lower().endswith(_URL_SCHEME_PREFIXES):
                continue
        end = advance_closing_trail(full, pos + 1) - off
        out.append(end)
    return out


def last_mark(text: str, before: str = "", marks: str = SEGMENT_PUNCT) -> int:
    """Index just after the last safe punctuation mark in ``text`` (0 if none)."""
    positions = segment_mark_positions(text, before, marks)
    return positions[-1] if positions else 0


def completes_boundary(detokenize: Callable[[Sequence[int]], str], ids: Sequence[int],
                       marks: str = SEGMENT_PUNCT) -> bool:
    """Whether the last of ``ids`` completes a safe mark in ``marks`` (handling cross-token lookahead)."""
    before = detokenize(ids[:-1]).rstrip("\ufffd")
    text = detokenize(ids).rstrip("\ufffd")
    new = text[len(before):] if text.startswith(before) else text[-1:]
    if "," in marks and len(before) >= 2 and before[-1] == "," and before[-2].isdigit() and new and not new[0].isdigit():
        return True
    if ":" in marks and len(before) >= 2 and before[-1] == ":" and before[-2].isdigit() and new and not new[0].isdigit():
        return True
    if ":" in marks and before.endswith(":") and before[:-1].lower().endswith(_URL_SCHEME_PREFIXES) and new and new[0] != "/":
        return True
    return last_mark(new, before, marks) > 0


def find_opener_sentence_end(text: str, *, final: bool = False) -> int:
    """Three-state lookahead returning the index just after the first completed sentence end, or -1."""
    n, i = len(text), 0
    while i < n:
        ch = text[i]
        if ch == "\u2026" or (ch == "." and i + 1 < n and text[i + 1] == "."):
            j = i
            while j < n and text[j] in (".", "\u2026"):
                j += 1
            end_trail = advance_closing_trail(text, j)
            k = end_trail
            while k < n and text[k].isspace():
                k += 1
            if k == n:
                return end_trail if (final and quotes_and_md_balanced(text[:end_trail])) else -1
            nxt = text[k]
            if (nxt.isupper() or nxt.isdigit() or _is_cjk(nxt)) and quotes_and_md_balanced(text[:end_trail]):
                return end_trail
            i = j
            continue
        if ch in SENTENCE_END or ch == ".":
            if ch == ".":
                if i == n - 1 and not final:
                    return -1
                if i + 1 < n and text[i + 1].isalnum():
                    i += 1
                    continue
                prefix = text[:i]
                if _LIST_NUMBER_LINE_RE.search(prefix) or _TITLE_ABBREV_RE.search(prefix) or _in_url_token(prefix):
                    i += 1
                    continue
                if _MULTI_DOT_START_RE.search(prefix) and i + 1 < n and text[i + 1].isalpha():
                    i += 1
                    continue
                if _CLAUSE_ABBREV_RE.search(prefix):
                    end_trail = advance_closing_trail(text, i + 1)
                    k = end_trail
                    while k < n and text[k].isspace():
                        k += 1
                    if k == n:
                        return end_trail if (final and quotes_and_md_balanced(text[:end_trail])) else -1
                    if (k > end_trail and (text[k].isupper() or text[k].isdigit() or _is_cjk(text[k]))
                            and quotes_and_md_balanced(text[:end_trail])):
                        return end_trail
                    i += 1
                    continue
            if i == n - 1 and not final:
                return -1
            end = advance_closing_trail(text, i + 1)
            if end == n and not final and not quotes_and_md_balanced(text[:end]):
                return -1
            if quotes_and_md_balanced(text[:end]):
                return end
            i = end
            continue
        i += 1
    return -1


def find_opener_clause_end(text: str, *, final: bool = False, min_chars: int = 4,
                           prefer_last: bool = False) -> int:
    """Index just after a safe balanced clause boundary in ``text``, or -1 if none."""
    n, best, min_len = len(text), -1, max(1, int(min_chars))
    for i, ch in enumerate(text):
        if ch not in OPENER_CLAUSE_PUNCT:
            continue
        if i == n - 1 and not final:
            break
        if ch == ",":
            prev_digit = i > 0 and text[i - 1].isdigit()
            if prev_digit and (i + 1 == n or text[i + 1].isdigit()):
                continue
            if text[:i].rstrip().endswith("."):
                continue
        end = advance_closing_trail(text, i + 1)
        cand = text[:end]
        if len(cand.strip()) < min_len or not speakable(cand) or not quotes_and_md_balanced(cand):
            continue
        if not prefer_last:
            return end
        best = end
    return best
