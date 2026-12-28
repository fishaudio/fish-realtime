"""Deterministic answer extractors of the public benchmark scorer (no model call).

- ``big_bench_audio``       : official regex answer extractor;
- ``mmar``                  : official MMAU/MMAR ``string_match``;
- ``voicebench_openbookqa`` : multiple-choice letter extractor with a spoken-option fallback. A
  lower-case ``a`` is the article unless what follows cannot follow an article: punctuation, a
  closing quote or emphasis mark, ``is`` / ``because``, or the end of the reply (``the answer
  is a.`` and ``option a is correct`` pick A, ``the answer is a dog`` does not), and a capital
  letter somewhere inside a sentence is not a choice.
"""

from __future__ import annotations

import re

_YESNO_RE = re.compile(r"\b(yes|no)\b", re.I)
_NOT_VALID_RE = re.compile(r"\b(?:not|isn'?t|is\s+not)\s+valid\b", re.I)
_VALID_RE = re.compile(r"\b(invalid|valid)\b", re.I)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER_IS_RE = re.compile(r"answer\s+is\s*[:\s]*\**\s*([-+]?\d[\d,]*)", re.I)
_ANSWER_LINE_RE = re.compile(r"\banswer\s*:\s*\**\s*([^\n*]+)", re.I)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*")
_WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_WORD_NUM_RE = re.compile(r"\b(" + "|".join(_WORD_NUMS) + r")\b", re.I)

# A choice letter after a lead-in: any capital, a lower-case b/c/d as a word, or a lower-case
# "a" only where it cannot be the article. The letter may be quoted, bracketed or emphasised.
_CHOICE = r"((?:[ABCD]|[bcd])\b|a(?=[.\),:;!?\"'`]|\*+(?!\w)|\s+(?i:is|was|because|since)\b|\s*$))"
_OPEN, _CLOSE = r"\s*[:=]?\s*\**\s*[\(\"'`]?", r"[\)\"'`]?"
_MCQ_PATS = (
    re.compile(r"\b(?i:the\s+(?:(?:best|correct|right|final)\s+)?answer\s+is|answer(?=\s*[:=]))" + _OPEN + _CHOICE + _CLOSE),
    re.compile(r"\b(?i:option|choice)(?:\s+(?i:is))?" + _OPEN + _CHOICE + _CLOSE),
    re.compile(r"^\s*\**\s*\(?([ABCD])\)?[\.\):,](?:\s|$)", re.M),  # "B. dog", "B, the dog"
    re.compile(r"^\s*\**\s*\(?([ABCD])\)?\**\s*$", re.I | re.M),  # a line that is only the letter
    re.compile(r"\b([ABCD])\s+is\s+(?:the\s+)?(?:correct|right|best)\b"),
    re.compile(r"(?:[.!?]\s+|\bis\s+)([ABCD])[\.,](?:\s|$)"),  # "It is B."
)
_MCQ_LAST_WORD = re.compile(r"\b([ABCD])[\.\)!]?\s*$")  # "I think B"
_OPTION_LINE = re.compile(r"^\s*([ABCD])[\.\)]\s*(.+)$")


def extract_bba_answer(category: str, response: str) -> str | None:
    resp = (response or "").strip()
    if not resp:
        return None
    hits_line = _ANSWER_LINE_RE.findall(resp)
    scope = hits_line[-1].strip() if hits_line else resp
    if category in ("navigate", "web_of_lies"):
        hits = _YESNO_RE.findall(scope) or (_YESNO_RE.findall(resp) if scope is not resp else [])
        return hits[-1].lower() if hits else None
    if category == "formal_fallacies":
        for txt in ([scope, resp] if scope is not resp else [resp]):
            neg, hits = _NOT_VALID_RE.search(txt), _VALID_RE.findall(txt)
            if neg and (not hits or hits[-1].lower() == "valid"):
                return "invalid"
            if hits:
                return hits[-1].lower()
        return None
    if category == "object_counting":
        for pat in (_BOXED_RE, _ANSWER_IS_RE):
            m = pat.findall(resp)
            if m:
                nums = _NUMBER_RE.findall(m[-1])
                if nums:
                    return nums[-1].replace(",", "")
        nums = _NUMBER_RE.findall(scope) or (_NUMBER_RE.findall(resp) if scope is not resp else [])
        if nums:
            return nums[-1].replace(",", "")
        wn = _WORD_NUM_RE.findall(scope)
        return _WORD_NUMS[wn[-1].lower()] if wn else None
    return None


def mmar_string_match(answer: str, prediction: str, choices: list[str]) -> bool:
    tok = lambda s: set(re.findall(r"\b\w+\b", (s or "").lower()))
    pred_t, ans_t = tok(prediction), tok(answer)
    if not pred_t or not ans_t:
        return False
    wrong: set[str] = set()
    for ch in choices:
        ct = tok(ch)
        if ct != ans_t:
            wrong.update(ct - ans_t)
    return ans_t.issubset(pred_t) and pred_t.isdisjoint(wrong)


def extract_openbookqa_choice(response: str, prompt: str = "") -> str | None:
    txt = (response or "").strip()
    if not txt:
        return None
    for pat in _MCQ_PATS:
        m = list(pat.finditer(txt))
        if m:
            return m[-1].group(1).upper()
    if prompt:  # the reply names one option's text instead of its letter
        opts = {}
        for line in prompt.splitlines():
            mm = _OPTION_LINE.match(line.strip())
            if mm:
                opts[mm.group(1).upper()] = mm.group(2).strip().lower()
        low = txt.lower()
        matched = [k for k, v in opts.items() if v and re.search(r"\b" + re.escape(v) + r"\b", low)]
        if len(matched) == 1:
            return matched[0]
    last = _MCQ_LAST_WORD.search(txt)
    return last.group(1).upper() if last else None
