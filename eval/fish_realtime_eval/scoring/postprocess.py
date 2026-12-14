"""The post-processed choice accuracy: the headline score of MMAU, MMAR and MMSU in the tables.

Each reply is re-read to find the option it commits to (``choice_extract``) and scored against the reference, with
every item in the denominator. A reply the extractor cannot resolve keeps its official verdict (``official``), so a
refusal or an empty reply stays wrong. The official scores are reported beside it, unchanged.

Models whose replies are conversational speech (``spoken_choice_rule: true`` in their config: PersonaPlex 7B,
PersonaPlex-RL, Moshika-RL) also read an answer that names one option inside a longer sentence
(``spoken_choice_index``); their result adds ``post_acc_strict``, the score without that rule.

For every model, a reply that nothing else reads and that is a short filler followed by one option letter on the
same line ("One sec. B") counts as that option (``_filler_letter``).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from fish_realtime_eval.scoring.choice_extract import (_ABSTAIN, _HEDGE, _OTHER_LABEL, _REFUSAL, _REJECT_WORD,
                                                      _SOFT_HEDGE, _UNCERTAIN, LETTERS, _named, _norm, _same_stem,
                                                      _words, extract_choice_index, fuzzy_choice_index,
                                                      spoken_choice_index)
from fish_realtime_eval.scoring.official import extract_mmsu_choice, official_correct
from fish_realtime_eval.scoring.text import strip_thinking

BENCHES = ("mmsu", "mmau", "mmar")

REFUSAL = re.compile(
    r"can'?t hear|cannot hear|no audio|can'?t (?:access|play|listen)|unable to (?:hear|listen|play)"
    r"|don'?t (?:have|hear) (?:the |any )?audio|without (?:the |hearing the )?audio"
    r"|(?:don'?t|do not) have access to|need to hear",
    re.IGNORECASE,
)


# why an answer still has no option after post-processing, checked in this order
REASONS = {
    "empty": "empty reply",
    "tool_json": "tool-call JSON",
    "no_audio": "says it cannot hear the audio or asks for it",
    "cannot_judge": "says it cannot tell",
    "invalid_option": "picks an option that does not exist",
    "free_text": "other (free answer matching no option, off-topic reply)",
}
_NO_AUDIO = re.compile(
    r"can'?t (?:hear|listen|access|play|see)|cannot (?:hear|listen|see)|unable to (?:hear|listen|play|access)"
    r"|no (?:audio|recording|clip)|not hearing|(?:don'?t|do not) (?:have|hear)\b[^.]{0,30}\b(?:audio|recording|clip|sound|file)"
    r"|(?:don'?t|do not) have access to|need to hear|without (?:hearing|listening|the audio|the clip|the recording|audio)"
    r"|(?:share|send|play|provide|upload)\b[^.]{0,20}\b(?:audio|recording|clip|file|transcript|sentence)"
    r"|text-based|听不到|没有音频|听不了", re.IGNORECASE)
_CANNOT = re.compile(r"can'?t|cannot|unable to|(?:don'?t|do not) know|not sure|no idea|无法|不确定", re.IGNORECASE)
_LETTER_ONLY = re.compile(r"(?:^|answer is|answer:)\s*\(?([A-H])\)?(?=[\s.,:;—–-]|$)", re.IGNORECASE)


# Curly and full-width apostrophes/quotes read as ASCII before the reason patterns, which spell "can't" with "'"
# . Reasons only: never the extracted option.
_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'", "\uff07": "'",
                         "\u201c": '"', "\u201d": '"', "\uff02": '"'})

# Every model: a reply that is a short filler, then one option letter at the end of the
# same line ("One sec. B", "Just a sec. A") commits to that option, as "B" alone or "One sec.\nB" already does. The
# filler: at most 6 words ending in punctuation, naming no option and no other label, with no hedge, refusal, negation
# or answer/option/choice word. Applied only when nothing else reads the reply.
_FILLER_LETTER = re.compile(
    r"^(?P<pre>[^\n]+?[.!?,…:;—–-])(?P<gap>[^\S\n]*)(?P<open>\()?(?P<letter>[A-H])(?P<close>\))?[.!]?$")
_FILLER_WORDS = re.compile(r"\b(?:answers?|options?|choices?|letters?|not|no|nope|never|neither|nor|none|both|maybe|perhaps"
                           r"|possibly|probably|likely|unlikely|guess\w*|uncertain|unsure|refus\w*|tell|wrong|incorrect|rule\s+out|rul(?:ed|ing)\s+out"
                           r"|eliminat\w*|exclud\w*|except)\b|n't\b",
                           re.IGNORECASE)
# another label, whatever follows it: "C: B", "A vs. B", "'C': B", "A's right. B", "c: B" ("I'd" is not a label)
_STANDALONE_LABEL = re.compile(r"(?<!\w)[A-H](?!\w)|(?<![\w'])[b-h](?![\w'])")
# "U.S.A", "L.A", "Mr. B", "MR. B", "Ph.D.", "M.Sc. B", "Fig. B" (not "One sec.Okay. B")
_ABBREVIATION = re.compile(r"(?:^|[^A-Za-z])[A-Za-z]\.$|(?:^|[^A-Za-z])[A-Za-z]{1,2}\.[A-Za-z]{1,3}\.$"
                           r"|\b(?:mr|mrs|ms|dr|prof|st|ph|fig|figs|no|nos|vol|ch|eq|vs|etc)\.$", re.IGNORECASE)
# function words an option shares with a filler without the filler naming it ("Sure, I can help with that. B")
_FUNCTION_WORDS = frozenset("that that's this with your yours have from they them their there these those what when where "
                            "which will would could should been were than then into about just some very also only here".split())


def _filler_letter(answer: str, choices: list):
    """Index of the option letter that ends a short filler reply ("One sec. B"), else None."""
    match = _FILLER_LETTER.match(strip_thinking(answer).strip().translate(_QUOTES))
    if not match:
        return None
    pre, letter = match.group("pre"), match.group("letter")
    if match.group("open") and not match.group("close"):
        return None  # "One sec. (B": cut off before the parenthesis closes
    if not match.group("gap") and (pre[-1] not in ".!?:" or _ABBREVIATION.search(pre) or pre[-2:-1].isdigit()):
        return None  # "Vitamin-C", "U.S.A", "Section 2.B": the letter belongs to the word before it ("the ball.A" is read)
    if match.group("gap") and _ABBREVIATION.search(pre):
        return None  # "It is Mr. B", "L. A"
    names = [_norm(c) for c in choices]
    if any(len(n) == 1 and n.isalpha() for n in names):
        return None  # options that are letters themselves ("C", "D", ...): label or option? ("3", "4" are fine)
    words = set(_norm(pre).split())
    if (_words(re.sub(r"[…—–]", " ", pre)) > 6 or _STANDALONE_LABEL.search(pre) or _OTHER_LABEL.search(pre)
            or _FILLER_WORDS.search(pre) or _named(pre, names) or _REFUSAL.search(pre) or _HEDGE.search(pre)
            or _UNCERTAIN.search(pre) or _SOFT_HEDGE.search(pre) or _ABSTAIN.search(pre) or _REJECT_WORD.search(pre)
            or any(_same_stem(w, o) for w in words - _FUNCTION_WORDS for n in names for o in set(n.split()) - _FUNCTION_WORDS)):
        return None  # "The speaker sounds Indian. B" for the option "India"
    index = LETTERS.index(letter)
    return index if index < len(choices) and choices[index].strip() else None  # not an empty padding slot


def _reason(text: str, choices: list) -> str:
    text = text.translate(_QUOTES)
    if not text:
        return "empty"
    if text.lstrip().startswith("{") or '"query"' in text or '"instruction_data"' in text:
        return "tool_json"
    if _NO_AUDIO.search(text):
        return "no_audio"
    if _CANNOT.search(text):
        return "cannot_judge"
    m = _LETTER_ONLY.search(text)
    if m and m.group(1).isupper():
        i = LETTERS.index(m.group(1))
        if i >= len(choices) or not choices[i].strip():
            return "invalid_option"
    if re.search(r"none of the (?:options|choices|above)", text, re.IGNORECASE):
        return "invalid_option"
    return "free_text"


def _reference_indices(target: str, choices: list) -> set:
    """The option(s) the reference is: same text, else same up to spaces, else same tokens, else the one
    option that contains the reference as a whole phrase ("Verbal slip, ..." for "Because verbal slip, ...")."""
    for same in (lambda c: c == target, lambda c: c.strip() == target.strip(), lambda c: _norm(c) == _norm(target)):
        found = {i for i, c in enumerate(choices) if same(c)}
        if found:
            return found
    ref = _norm(target)
    found = {i for i, c in enumerate(choices) if ref and f" {ref} " in f" {_norm(c)} "}
    return found if len(found) == 1 else set()




def postprocess(bench: str, rows: List[Dict[str, Any]], relaxed: bool = False) -> Optional[Dict[str, Any]]:
    """The post-processed accuracy of one run. ``rows``: one per item, with ``hyp_text``, ``target_text``,
    ``choices`` and ``metadata`` (``category``, ``sub_category``)."""
    if not rows:
        return None
    strict_correct = 0
    out = {"n": len(rows), "official_correct": 0, "post_correct": 0, "resolved": 0,
           "unresolved_empty": 0, "unresolved_refusal": 0, "unresolved_other": 0, "unmapped_reference": 0,
           "fuzzy_resolved": 0, "unresolved_reasons": {k: 0 for k in REASONS},
           "rescued": 0, "reversed": 0, "official_unparsed": 0, "unparsed_resolved": 0, "unparsed_resolved_correct": 0}
    for row in rows:
        answer = row.get("hyp_text") or ""
        target = row["target_text"]
        choices = [c for c in (row.get("choices") or []) if isinstance(c, str)]
        official = official_correct(bench, answer, target, choices)
        index = extract_choice_index(answer, choices)
        if index is None:  # the answer names an option in other words: closest option by word overlap
            index = fuzzy_choice_index(answer, choices)
            out["fuzzy_resolved"] += index is not None
        strict_index = index
        if index is None and relaxed:  # spoken models only: one option named in conversational speech
            index = spoken_choice_index(answer, choices)
        reference = _reference_indices(target, choices)
        if not reference:  # the reference is none of the options: keep the official verdict
            out["unmapped_reference"] += 1
            index = strict_index = None
        elif index is None and (filler := _filler_letter(answer, choices)) is not None:
            index = strict_index = filler  # nothing else read it ("One sec. B")
            out["filler_letter_resolved"] = out.get("filler_letter_resolved", 0) + 1
            out["filler_letter_correct"] = out.get("filler_letter_correct", 0) + (filler in reference)
        if relaxed:
            out["relaxed_resolved"] = out.get("relaxed_resolved", 0) + (strict_index is None and index is not None)
            strict_correct += official if strict_index is None else strict_index in reference
        if index is None:
            post = official
            text = strip_thinking(answer).strip().translate(_QUOTES)
            kind = "empty" if not text else "refusal" if REFUSAL.search(text) else "other"
            out[f"unresolved_{kind}"] += 1
            out["unresolved_reasons"][_reason(text, choices)] += 1
        else:
            post = index in reference
            out["resolved"] += 1
        out["official_correct"] += official
        out["post_correct"] += post
        metadata = row.get("metadata") or {}
        for level in ("category", "sub_category"):
            name = metadata.get(level)
            if name:
                cell = out.setdefault(f"by_{level}", {}).setdefault(name, {"n": 0, "post": 0, "official": 0})
                cell["n"] += 1
                cell["post"] += post
                cell["official"] += official
        out["rescued"] += post and not official
        out["reversed"] += official and not post
        if bench == "mmsu" and strip_thinking(answer).strip() and extract_mmsu_choice(answer) is None:
            out["official_unparsed"] += 1  # the released parser cannot read it and drops it
            out["unparsed_resolved"] += index is not None
            out["unparsed_resolved_correct"] += index is not None and post
    n = out["n"]
    out["official_strict_acc"] = round(100 * out["official_correct"] / n, 2)
    out["post_acc"] = round(100 * out["post_correct"] / n, 2)
    if relaxed:
        out["relaxed_rule"] = True
        out["post_acc_strict"] = round(100 * strict_correct / n, 2)
    return out
