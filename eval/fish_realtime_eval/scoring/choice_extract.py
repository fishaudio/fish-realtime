"""Post-processing: find the option a verbose multiple-choice answer commits to.

The official parsers are strict on purpose. MMSU's released parser reads only the
first or the penultimate character, so ``The answer is D — United States.`` is
excluded from its denominator. MMAU/MMAR's ``string_match`` marks an answer wrong
as soon as it contains a word from another option, which long answers often do.

This module is a separate, clearly labelled post-processing step; it never
changes an official score. It is conservative: when in doubt it returns ``None``
(no answer), and the caller then keeps the official verdict.

1. Answer statements (``\\boxed{X}``, ``... the answer is X``, ``Answer: X``,
   ``答案是 X``) are read in textual order and only the last one that is an
   answer attempt counts. If that attempt is hedged ("whether the answer is"),
   refuses, names two options or contradicts itself, there is no answer; an
   earlier statement is not used instead.
2. Without a statement: a line that is exactly one option's text when no other
   option is named anywhere; otherwise a letter on the last line, or the whole
   reply naming exactly one option (short reply, or one that ends with it).

A letter is read as an option label unless it starts a word group ("A woman",
"C and Am ..."); when the options themselves are letters or note names and the
two readings disagree, there is no answer.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Set

from fish_realtime_eval.scoring.text import strip_thinking

LETTERS = "ABCDEFGH"
_SHORT_WORDS = 8

_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_STATEMENT = re.compile(
    r"(?<!\w)(?:final answer|correct (?:answer|option|choice)|best (?:answer|option|choice)"
    r"|answer|choice|option)\s*(?:is|would be|should be|=|:)\s*:?\s*"
    r"(.+?)(?=\.\s|\.$|\n|$)",
    re.IGNORECASE,
)
# "Actually, it is D.", "On second thought, I choose D.", "I'll go with D."
_CHOOSE = re.compile(
    # a bare "No, it's ..." is usually an option's own wording ("No, it's training audio"): "no" needs a marker first
    r"(?:(?<!\w)(?:actually|on second thought|wait|correction)[,:!—–-]*\s+(?:no[,:!—–-]*\s+)?"
    r"it(?:'s|\s+is|\s+would be|\s+should be)|(?<!\w)i(?:'ll|\s+will|\s+would)?\s+(?:choose|pick|select|go with|default to|guess))"
    r"\s+(.+?)(?=\.\s|\.$|\n|$)",
    re.IGNORECASE,
)
_LEADING_MARKERS = re.compile(r"^\s*(?:(?:wait|hmm+|actually|oh|no|nope|on second thought|correction|scratch that)\b"
                              r"[,:!—–-]*\s*)+", re.IGNORECASE)  # \b: "Not sure" keeps its "Not"
_STATEMENT_ZH = re.compile(r"(?:答案|正确选项|选项|选择)(?:是|为|应为|指向|选)?\s*[：:]?\s*(.+?)(?=[。，；\n]|$)")
_LETTER = re.compile(r"^\(?([A-H])\)?(?=$|[\s.,:;)\]—–\-/。，；：）])")
_BARE_LETTER = re.compile(r"^\(?[A-H]\)?[.。]?$")
# "A woman", "C and Am appear ...": a letter followed by a lowercase word is not a label
# ("D because ...", "D since ..." keep the label)
_LETTER_IN_WORDS = re.compile(r"^[A-H]\s+(?!(?:because|since|as|given|due|based)\b)[a-z]")
# another label in the rest of a statement ("C / D"); "A" before a lowercase word is the article
_OTHER_LABEL = re.compile(r"(?<![\w#♯♭])(?:A(?!\s+[a-z])|[B-H])(?![\w#♯♭:])")
_TOKEN = re.compile(r"(?:(?<![\w.])-(?=\d))?[\w'#♯♭+]+(?:[.:/][\w'#♯♭+]+)*")
_NEGATION = {"not", "no", "nor", "never", "neither"}
_HEDGE = re.compile(
    r"\b(?:whether|if|either|neither|cannot|can'?t|unable|not sure|unsure|don'?t know"
    r"|could be|might be|may be)\b|无法|不确定|不能确定",
    re.IGNORECASE,
)
# after an answer only the model's own doubt withdraws it ("The speaker is unsure ..." explains the answer)
_SELF_UNCERTAIN = re.compile(
    r"\b(?:I(?:'m|\s+am)?\s+(?:not sure|unsure|uncertain)|I\s+(?:don'?t|do not)\s+know|no idea"
    r"|I\s+(?:cannot|can'?t|am unable to|couldn'?t)\s+(?:determine|tell|decide|say|be sure))\b|无法确定|不确定|不能确定",
    re.IGNORECASE,
)
# a committed guess despite a refusal: "The answer is A. I can't hear it, so I'm going with the default option."
_GUESS = re.compile(r"\b(?:go(?:ing)? with|default(?:ing)? to|(?:my|best) guess|I'?ll guess|guessing)\b", re.IGNORECASE)
_STOPWORDS = {"and", "or", "the", "a", "an", "of"}
_UNCERTAIN = re.compile(
    r"\b(?:whether|not sure|unsure|don'?t know|no idea|(?:cannot|can'?t|unable to) (?:determine|tell|decide|say))\b"
    r"|无法确定|不确定|不能确定",
    re.IGNORECASE,
)
# hedges checked on the line before a shortcut answer ("It could be\nCanada"); not "if",
# which reasoning uses all the time
_SOFT_HEDGE = re.compile(r"\b(?:could be|might be|may be|maybe|perhaps|possibly|either|neither)\b", re.IGNORECASE)
# a label's tail that withdraws it: "D: not my answer", "B is wrong"
_WITHDRAWN = re.compile(r"^[\s.,:;)\]—–-]*(?:(?:is|was|seems)\s+)?(?:not\b(?!\s+\(?(?-i:[A-H])\b(?!\s+[a-z]))|isn'?t\b|wrong\b|incorrect\b|ruled out\b)", re.IGNORECASE)
_ABSTAIN = re.compile(r"\b(?:none of the above|unknown|none|n/a|no answer|not applicable)\b", re.IGNORECASE)
_REJECT_WORD = re.compile(r"\b(?:wrong|incorrect|ruled out)\b", re.IGNORECASE)  # "Canada, but that is wrong"
_SUBJECT_REJECT = (r"(?:that|this|it|which|my (?:previous |earlier |first )?answer)\s*(?:'s|is|was|seems|would be|might be)?\s*"
                   r"(?:not\s+(?:correct|right)|n'?t\s+(?:correct|right)|incorrect|wrong)\b")
# the answer itself withdrawn right after it: "C, but that is not correct"
_TAIL_REJECT = re.compile(r"^[\s,;:—–-]*(?:but|though|although|however|and)?[\s,]*" + _SUBJECT_REJECT, re.IGNORECASE)
_MARKER = r"^(?:(?:actually|wait|hmm|no|oh|on second thought|correction|scratch that)\b[,:!]?\s*)*"
# a later sentence withdrawing it: "Actually, that is incorrect.", "On second thought, none of the above."
_LATER_REJECT = re.compile(_MARKER + r"(?:" + _SUBJECT_REJECT + r"|(?:none of the above|no answer|unknown|n/a)\s*[.!]?$)",
                           re.IGNORECASE)
# "The incorrect option is A", "The wrong answer is B": names an eliminated option, not the answer
_ELIMINATED = re.compile(r"\b(?:incorrect|wrong|false|worst|eliminated|rejected)\s*$", re.IGNORECASE)
# a bare self-retraction after the answer: "Wait, no—maybe not.", "Hmm, no.", "Maybe not."
_RETRACT = re.compile(r"^(?:(?:wait|hmm+|actually|oh|hold on|on second thought)[,!.\s—–-]*)+"
                      r"(?:no|nope|not really|(?:maybe|perhaps|probably) not)(?=\s*(?:[,.!?—–-]|$))"
                      r"|^(?:maybe|perhaps|probably) not\s*[.!?]?$", re.IGNORECASE)
_REFUSAL = re.compile(
    r"can'?t hear|cannot hear|no audio|unable to|don'?t have access|need to hear"
    r"|can'?t (?:tell|determine)|cannot (?:tell|determine)|听不到|无法",
    re.IGNORECASE,
)


def _words(text: str) -> int:
    """Word count, with each CJK character counted as a word."""
    return len(re.findall(r"[A-Za-z0-9']+|[^\x00-\x7f]", text))


def _norm(text: str) -> str:
    """Lowercased tokens; keeps what tells options apart (C# vs C, -3 vs 3, 0.95, D:min/1)."""
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    return " ".join(_TOKEN.findall(text.lower()))


def _clean(text: str) -> str:
    text = strip_thinking(text or "")
    text = text.replace("\u2019", "'").replace("\u2018", "'")  # "I’ll go with D"
    return re.sub(r"\*\*|__|`", "", text).strip()


def _negated(norm: str, start: int) -> bool:
    """A negation among the two words before the option ("is not cognitively clear")."""
    return any(w in _NEGATION or w.endswith("n't") for w in norm[:start].split()[-2:])


def _mentions(norm: str, names: Sequence[str], keep_negated: bool = False) -> Set[str]:
    """Distinct options named (not negated, unless keep_negated) in normalized text, minus ones inside another."""
    found = [(m.start(), m.end(), n) for n in set(names) if n
             for m in re.finditer(rf"(?<!\S){re.escape(n)}(?!\S)", norm)
             if keep_negated or not _negated(norm, m.start())]
    # "a woman" contains "woman": drop a match only where it sits inside a longer match
    return {n for s, e, n in found if not any(s2 <= s and e <= e2 and e2 - s2 > e - s for s2, e2, _ in found)}


def _abstains(text: str, names: Sequence[str]) -> bool:
    """An explicit abstention ("none of the above", "unknown") that is not itself part of an option."""
    return any(not any(re.search(rf"(?<!\S){re.escape(_norm(m.group(0)))}(?!\S)", n) for n in names)
               for m in _ABSTAIN.finditer(text))


def _withdrawn_after(after: str, index: Optional[int] = None, choices: Sequence[str] = ()) -> bool:
    """Text after an answer refuses, doubts or withdraws it: "... Actually, that is incorrect.",
    and, given the chosen index, "... Actually, India is incorrect." or "... C is wrong."."""
    sentences = [x.strip() for x in re.split(r"(?<=[.!?。！？\n])", after) if x.strip()]
    if any(_LATER_REJECT.search(x) or _RETRACT.search(x) for x in sentences):
        return True
    if (_REFUSAL.search(after) or _SELF_UNCERTAIN.search(after)) and not (index is not None and _GUESS.search(after)):
        return True  # "The answer is C. I cannot determine it." (a stated guess keeps the answer)
    if index is None:
        return False
    subject = re.compile(rf"(?:(?:option|answer|choice)\s+)?(?:\(?(?-i:{LETTERS[index]})\)?(?![\w#♯♭])"
                         rf"|{re.escape(choices[index].strip().rstrip('.。'))}(?!\w))", re.IGNORECASE)
    for x in sentences:
        x = re.sub(_MARKER, "", x, flags=re.IGNORECASE)
        m = subject.match(x)
        if m and _WITHDRAWN.match(x[m.end():]):
            return True  # the chosen option named again and rejected; other options may be rejected freely
    return False


def _option_withdrawn(span: str, choice: str) -> bool:
    """The option itself is rejected right where it is named: "Canada is incorrect", "Canada, but that is wrong"."""
    m = re.search(rf"(?<!\w){re.escape(choice.strip().rstrip('.。'))}(?!\w)", span, re.IGNORECASE)
    if not m:
        return False
    after = span[m.end():]
    return bool(_WITHDRAWN.match(after) or _TAIL_REJECT.match(after))


def _rejects(text: str, keep: Sequence[str]) -> bool:
    """A rejection word ("wrong", "incorrect") that is not part of the options in keep."""
    return any(not any(_norm(m.group(0)) in n for n in keep) for m in _REJECT_WORD.finditer(text))


def _prefix_option(norm: str, names: Sequence[str]) -> Optional[int]:
    """The one option that starts with norm (at least two words or a number), else None."""
    if not norm or not (len(norm.split()) >= 2 or re.search(r"\d", norm)):
        return None
    prefix = {n for n in names if n.startswith(norm + " ")}
    return names.index(prefix.pop()) if len(prefix) == 1 else None


def _named(text: str, names: Sequence[str], keep_negated: bool = False) -> Set[str]:
    """_mentions per sentence or clause, so "No.\nYes." names both (negation does not cross a sentence)."""
    clauses = re.split(r"(?<=[.!?。！？;；])\s+|\n|[;；]", text)
    return set().union(*(_mentions(_norm(c), names, keep_negated) for c in clauses))


def _letter_index(span: str, choices: Sequence[str], names: Sequence[str]) -> Optional[int]:
    """The label's option index, -1 for a label with no option, None for no label."""
    if _LETTER_IN_WORDS.match(span):
        return None
    m = _LETTER.match(span)
    if not m:
        return None
    index = LETTERS.index(m.group(1))
    return index if index < len(choices) and names[index] else -1


def _exact(span: str, choices: Sequence[str], names: Sequence[str]) -> List[int]:
    """Options whose text the span is; distinct options that normalize alike need a literal match."""
    exact = [i for i, n in enumerate(names) if n and n == _norm(span)]
    if len({choices[i] for i in exact}) > 1:
        exact = [i for i in exact if choices[i].strip() == span.strip().rstrip(".")]
        if len({choices[i] for i in exact}) != 1:
            return [-1]  # ambiguous
    return exact


def _resolve(span: str, choices: Sequence[str], names: Sequence[str]) -> Optional[int]:
    span = _BOXED.sub(r"\1", span).strip().strip("\"'*").strip()
    norm = _norm(span)
    if not norm:
        return None
    exact = _exact(span, choices, names)
    if exact == [-1]:
        return None
    letter = _letter_index(span, choices, names)
    if exact:
        if letter is not None and letter >= 0 and _BARE_LETTER.match(span) and names[letter] != names[exact[0]]:
            return None  # "D" among ["C", "D", "G", "A"]: label D or the option "D"?
        return exact[0]
    if _abstains(span, names):
        return None  # "none of the above, including India"
    if letter is not None:
        if letter < 0:
            return None
        rest = span[_LETTER.match(span).end():]
        tail = set(_norm(rest).split()) - _STOPWORDS
        if tail and tail == set(names[letter].split()) - _STOPWORDS:
            return letter  # "C — filled pauses and restarts" for the option "filled pauses, restarts"
        if _exact(rest.strip(" \t.,:;)—–-"), choices, names) == [letter]:
            return letter  # "B. Incorrect pronunciation": the label with its own option text
        if _REFUSAL.search(rest) or _HEDGE.search(rest) or _WITHDRAWN.match(rest) or _TAIL_REJECT.match(rest):
            return None  # "C, but I cannot determine it", "D: not my answer"
        clause = lambda end: re.split(r"[;；.。!?]", rest[:end])[-1]  # negation stops at a clause end
        if any(m.group(0) != LETTERS[letter] and not _negated(clause(m.start()).lower(), len(clause(m.start())))
               for m in _OTHER_LABEL.finditer(rest)):
            return None  # "C / D" ("C, not D" is fine)
        own = re.escape(choices[letter].strip())
        if own and re.search(rf"['\"‘“]{own}['\"’”]", rest, re.IGNORECASE):
            return letter  # "C — the word 'man' is the one ...": its own option quoted; "the" is just a word
        named = _named(rest, names)
        if named - {names[letter]}:
            return None  # "C — Canada" when C is another option; negation stays in its clause
        return letter
    if _REFUSAL.search(span) or _HEDGE.search(span) or any(w in _NEGATION or w.endswith("n't") for w in norm.split()):
        return None
    named = _named(span, names)
    if len(named) > 1:
        return None  # "either India or Canada"
    if any(_option_withdrawn(span, choices[names.index(n)]) for n in named):
        return None  # "Canada, but that is wrong"; "C because the other options are wrong" is fine
    if not named and _prefix_option(norm, names) is not None:
        return _prefix_option(norm, names)  # speech cut off mid-option, or "0.95" for "0.95 seconds"
    if len(named) == 1:
        n = next(iter(named))
        if _words(span) <= _SHORT_WORDS or norm.endswith(" " + n):
            return names.index(n)
    return None


def _statements(text: str, choices: Sequence[str], names: Sequence[str]) -> List[tuple]:
    """(position, span, sentence before the keyword) for every answer statement."""
    found = []
    for regex in (_STATEMENT, _CHOOSE, _STATEMENT_ZH, _BOXED):
        for m in regex.finditer(text):
            if regex is _BOXED and any(f[0] < m.start() < f[3] for f in found):
                continue  # "the answer is \boxed{C} or D": one statement, read whole
            sentence_start = max(text.rfind(c, 0, m.start()) for c in ".!?\n。！？") + 1
            span, end = m.group(1), m.end(1)
            if regex in (_STATEMENT, _CHOOSE) and re.fullmatch(r"\(?[A-H]\)?", span.strip()):
                # "The answer is B. Canada.": keep option text that follows the label's period
                tail = re.match(r"\.[ \t]+([^\n.!?]+)", text[end:])
                if tail and _exact(tail.group(1), choices, names):
                    span, end = f"{span}. {tail.group(1)}", end + tail.end()
            if regex is _BOXED:  # "\boxed{C} or D.": the box with the rest of its sentence
                tail = re.match(r"[^\n.!?。！？]*", text[m.end():]).group(0)
                span, end = span + tail, m.end() + len(tail)
            if regex is _CHOOSE and any(_norm(text[m.start():]).startswith(n) for n in names if n):
                continue  # the match is the start of an option's own text
            # an explicit commitment ("Final answer: ...", "I choose ...") is an attempt even when unreadable
            explicit = regex is _CHOOSE or text[m.start():m.start() + 12].lower() == "final answer"
            found.append((m.start(), span, text[sentence_start:m.start()], end, explicit))
    return sorted(found, key=lambda f: f[0])


def _is_attempt(span: str, context: str, choices: Sequence[str], names: Sequence[str]) -> bool:
    """A statement that tries to answer, as opposed to prose like "this option is consistent"."""
    span = _BOXED.sub(r"\1", span).strip().strip("\"'*").strip()
    return bool(
        _letter_index(span, choices, names) is not None
        or _mentions(_norm(span), names, keep_negated=True)  # "the answer is not India" withdraws
        or _OTHER_LABEL.search(span)
        or _prefix_option(_norm(span), names) is not None  # "Final answer: 0.95." for "0.95 seconds"
        or _REFUSAL.search(span)
        or _UNCERTAIN.search(span)
        or _ABSTAIN.search(span)  # "Final answer: none of the above"
        or _HEDGE.search(context)
    )


def _uncertain_near(lines: Sequence[str], index: int) -> bool:
    """Refusal or uncertainty on the line or the one before ("I cannot determine whether it is\nCanada")."""
    return any(_UNCERTAIN.search(line) or _REFUSAL.search(line) or _SOFT_HEDGE.search(line)
               for line in lines[max(0, index - 1):index + 1])


def extract_choice_index(response: str, choices: Sequence[str]) -> Optional[int]:
    """Index into ``choices`` of the option the response commits to, else None."""
    text = _clean(response)
    if not text or not choices:
        return None
    names = [_norm(c) for c in choices]
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    last = lines[-1] if len(lines) > 1 and _words(lines[-1]) <= _SHORT_WORDS else None
    last_is_letter = last is not None and bool(_BARE_LETTER.match(last))
    statements = _statements(text, choices, names)
    final_line = lines[-1] if len(lines) > 1 else None  # any length: a correction may be a long option
    last_exact = _exact(final_line, choices, names) if final_line is not None and not last_is_letter else []
    later_option = bool(statements) and len(last_exact) == 1 and last_exact[0] >= 0  # a correction by text
    if (last_is_letter or later_option) and (not statements or text.rfind(final_line) >= statements[-1][3]):
        # a letter or an option on its own last line, after every statement: "...\nCorrection:\nD"
        return None if _uncertain_near(lines, len(lines) - 1) else _resolve(final_line, choices, names)
    eliminated = []
    for start, span, context, end, explicit in reversed(statements):
        # an explicit "final answer" supersedes earlier ones even when it cannot be read ("Final answer: Japan")
        if _ELIMINATED.search(context):
            eliminated.append((start, end))
            continue  # "The answer is C. The incorrect option is A."
        if explicit or _is_attempt(span, context, choices, names):
            own = _LEADING_MARKERS.sub("", context)  # "Wait, no, the answer is D": the "no" corrects, not negates
            guess = bool(_GUESS.search(text[start:end]))  # "I can't hear it, so I'll default to D, happy."
            if not guess and (_HEDGE.search(own) or any(w in _NEGATION or w.endswith("n't") for w in _norm(own).split())):
                return None  # "I cannot determine whether the answer is Canada", "I do not think the answer is C"
            index = _resolve(span, choices, names)
            if _withdrawn_after(text[end:], index, choices):
                return None  # "The answer is C. I cannot determine it.", "... Actually, that is incorrect."
            return index
    for start, end in eliminated:  # "The wrong answer is India." names no answer
        text = text[:start] + " " * (end - start) + text[end:]
    if eliminated:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        last = lines[-1] if len(lines) > 1 and _words(lines[-1]) <= _SHORT_WORDS else None
    named = _named(text, names)
    whole_lines = [(k, i) for k, line in enumerate(lines) if not _BARE_LETTER.match(line)  # "A": label or "a"?
                   for i in _exact(line, choices, names)]
    if whole_lines and len({names[i] if i >= 0 else None for _, i in whole_lines}) == 1:  # "Not clear.\n<explanation>"
        k, i = whole_lines[0]
        if i >= 0 and named <= {names[i]}:
            withdrawn = _uncertain_near(lines, k) or _withdrawn_after("\n".join(lines[k + 1:]), i, choices)
            return None if withdrawn else i  # "India\nActually, that is incorrect." withdraws it
    if len(named) > 1:
        return None  # "Yes.\nNo."
    if last is not None and _uncertain_near(lines, len(lines) - 1):
        return None  # "I cannot determine whether it is\nfrom Canada."
    hits = {i for i in (_resolve(c, choices, names) for c in [text] + ([last] if last else [])) if i is not None}
    if len({names[i] for i in hits}) != 1:
        return None
    index = hits.pop()
    first = re.match(r"[^\n.!?。！？]*[\n.!?。！？]?", text).end()
    return None if _withdrawn_after(text[first:], index, choices) else index  # "C. Actually, that is incorrect."


_LABEL_REF = re.compile(r"\b(?:letter|option|choice|answer)\s+\(?([A-H])\)?(?![\w#♯♭])", re.IGNORECASE)
_NUMBER_REF = re.compile(r"\b(?:option|choice|answer)\s+(?:number\s+|#\s*|no\.?\s*)?([1-8])\b", re.IGNORECASE)
# a spoken reply that leaves the choice open: "the parking garage could work too", "pick one of those two"
_SPOKEN_OPEN = re.compile(r"\b(?:could|might|may|can)\s+(?:also\s+)?(?:work|fit)\b|\bone of (?:those|these|them|the)\b"
                          r"|\b(?:both|either)\b|\b(?:pick|choose|select)\s+(?:the\s+)?one\s+that\b|\byou could say\b"
                          r"|\b(?:choices|options)\b", re.IGNORECASE)  # "you have 4 choices, ... pick the one that matches"
_NUMBER_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                 "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
                 "once", "twice", "thrice"}


def _same_stem(a: str, b: str) -> bool:
    """Two words of four or more letters that differ only in their ending ("loves"/"love", "Blaire"/"Blair")."""
    if len(a) < 4 or len(b) < 4:
        return False
    common = len(next((p for p in (a[:k] for k in range(min(len(a), len(b)), 0, -1)) if b.startswith(p)), ""))
    return common >= max(4, min(len(a), len(b)) - 2)


def spoken_choice_index(response: str, choices: Sequence[str]) -> Optional[int]:
    """Relaxed reading for conversational spoken answers, for callers that opt in (postprocess_choices.py uses it
    only for the Moshi-family speech-only models), and only after
    ``extract_choice_index`` and ``fuzzy_choice_index`` both return None.

    Spoken replies name their choice inside a longer sentence without an answer statement ("I believe the
    speaker's voice most likely corresponds to a New Zealand accent. ..."), which rule 2 above leaves
    unread once the reply is longer than a few words. Here such a reply counts as choosing the option when:
    exactly one option is named anywhere (negated mentions included); no clause naming it has a negation;
    the reply has no refusal, hedge, doubt or abstention; every option label it uses ("letter B", "that's D")
    is that option's; no other multi-word option is spelled out in other words (all of its distinct words
    present); and the option is not withdrawn after it."""
    text = _clean(response)
    if not text or not choices:
        return None
    if (_REFUSAL.search(text) or _HEDGE.search(text) or _UNCERTAIN.search(text) or _SOFT_HEDGE.search(text)
            or _SPOKEN_OPEN.search(text)):
        return None
    names = [_norm(c) for c in choices]
    if _abstains(text, names):
        return None
    named = _named(text, names, keep_negated=True)
    if len(named) != 1:
        return None
    name = next(iter(named))
    if names.count(name) > 1:
        return None  # duplicated option text
    index = names.index(name)
    if len(name) == 1 and name.isalpha():
        return None  # options "A".."D": the article "a" is not a choice
    if name in _NUMBER_WORDS or re.fullmatch(r"\d+(?:\.\d+)?", name):
        numbers = {w for w in _norm(text).split() if w in _NUMBER_WORDS or re.fullmatch(r"\d+(?:\.\d+)?", w)}
        if numbers != {name}:
            return None  # "words with at least one unstressed vowel: 7" names a count that is no option
    clauses = re.split(r"(?<=[.!?。！？;；,，])\s+|\n|[;；]", text)
    if any(_mentions(_norm(c), [name], keep_negated=True)
           and any(w in _NEGATION or w.endswith("n't") for w in _norm(c).split()) for c in clauses):
        return None  # "it doesn't fit funk", "not a man"
    labels = {LETTERS.index(m.group(1).upper()) for m in _LABEL_REF.finditer(text)}
    labels |= {int(m.group(1)) - 1 for m in _NUMBER_REF.finditer(text)}  # "choice number 3"
    labels |= {LETTERS.index(m.group(0)) for m in _OTHER_LABEL.finditer(text)}
    if labels - {index}:
        return None  # "an Irish twang for letter A, ... a Hong Kong tone for letter D"
    norm_text = f" {_norm(text)} "
    words = set(norm_text.split())
    own = set(name.split())
    for other in names:
        if other == name:
            continue
        tokens = other.split()
        rest = set(tokens) - _STOPWORDS - own
        if len(set(tokens) - _STOPWORDS) >= 2 and rest and rest <= words:
            return None  # "a sound studio, a bird sanctuary, or a library": other options in other words
        pairs = {f"{x} {y}" for x, y in zip(tokens, tokens[1:]) if x not in _STOPWORDS and y not in _STOPWORDS}
        if any(f" {p} " in norm_text and f" {p} " not in f" {name} " for p in pairs):
            return None  # "the parking garage" for "Underground parking garage"
        stems = [t for t in set(tokens) - own if len(t) >= 4]  # "they love ... distraction" for "He loves", "distracting"
        if stems and (len(stems) >= 2 or len(set(tokens) - _STOPWORDS) == 1) and all(
                any(_same_stem(t, w) for w in words) for t in stems):
            return None  # "I'd say Blair is ..." for the option "Blaire"
        if any(re.search(r"\d", t) and t in words for t in set(tokens) - own):
            return None  # "race car accel, 1.565 seconds" also names "Accelerating (1.565-10.000)"
    m = re.search(rf"(?<!\w){re.escape(choices[index].strip().rstrip('.。'))}(?!\w)", text, re.IGNORECASE)
    after = text[m.end():] if m else ""
    if _option_withdrawn(text, choices[index]) or _withdrawn_after(after, index, choices):
        return None
    return index


def fuzzy_choice_index(response: str, choices: Sequence[str], min_f1: float = 0.6, margin: float = 0.25) -> Optional[int]:
    """Fallback for answers that name an option in other words ("bells, water leaking, and choir singing"
    for "Bells, water leaking, choir singing"; "The answer is Overtone." for "Overtone, 8").
    Takes the final answer statement, else a short last line, and returns the option whose words overlap it
    best (F1 over content words) when that option clearly beats the others. None on refusals, doubt or negation."""
    text = _clean(response)
    if not text or not choices:
        return None
    names = [_norm(c) for c in choices]
    statements = _statements(text, choices, names)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    span = statements[-1][1] if statements else (lines[-1] if lines and _words(lines[-1]) <= 25 else None)
    if not span or _REFUSAL.search(span) or _SELF_UNCERTAIN.search(span) or _HEDGE.search(span):
        return None
    words = set(_norm(span).split()) - _STOPWORDS
    if not words or words & (_NEGATION | {"yes"}) and not any(set(n.split()) & (_NEGATION | {"yes"}) for n in names):
        return None
    scores = []
    for n in names:
        option = set(n.split()) - _STOPWORDS
        common = len(option & words)
        scores.append(0.0 if not option or not common else 2 * common / (len(option) + len(words)))
    ranked = sorted(range(len(names)), key=lambda i: -scores[i])
    best = ranked[0]
    second = scores[ranked[1]] if len(ranked) > 1 else 0.0
    if scores[best] < min_f1 or scores[best] - second < margin:
        return None
    if sum(1 for n in names if n == names[best]) > 1:
        return None  # duplicated option text
    return best
