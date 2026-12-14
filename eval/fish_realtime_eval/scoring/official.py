"""The released per-item rules of MMAU, MMAR and MMSU.

* MMAU and MMAR: ``string_match`` from MMAU's released ``evaluation.py`` (MMAR publishes the same rule). The reply
  must contain every word of the correct option and no word that only another option has; a bare letter is never
  correct.
* MMSU: the released ``mmsu_evaluation.py`` parser, which reads the first character, else the penultimate one.
  The released evaluator drops a non-empty reply it cannot parse from the denominator; ``mmsu_summary`` reports
  that accuracy and a strict one over every item.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from fish_realtime_eval.scoring.text import strip_thinking

LETTERS = "ABCD"


def string_match(answer: str, prediction: str, choices: List[str]) -> bool:
    def tokenize(text: str) -> Set[str]:
        return set(re.findall(r"\b\w+\b", text.lower()))

    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False
    incorrect_tokens = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)
    return answer_tokens.issubset(prediction_tokens) and prediction_tokens.isdisjoint(incorrect_tokens)


def extract_mmsu_choice(response: str) -> Optional[str]:
    """The released MMSU parser, after reasoning is removed."""
    prediction = strip_thinking(response).strip().replace("\n", "")
    if not prediction or prediction == "None":
        return None
    if prediction[0] in LETTERS:
        return prediction[0]
    if len(prediction) > 1 and prediction[-2] in LETTERS:
        return prediction[-2]
    return None


def mmsu_excluded(response: str) -> bool:
    """The released evaluator's ``continue`` branch: a non-empty reply other than "None" that does not parse."""
    prediction = strip_thinking(response).strip().replace("\n", "")
    return bool(prediction and prediction != "None" and extract_mmsu_choice(response) is None)


def correct_letter(answer: str, choices: List[str]) -> Optional[str]:
    for index, choice in enumerate(choices[:4]):
        if choice == answer:
            return LETTERS[index]
    return None


def official_correct(bench: str, answer: str, target: str, choices: List[str]) -> bool:
    """The released verdict for one reply."""
    if bench == "mmsu":  # a reference that is no option letter is never matched
        expected = correct_letter(target, choices)
        return expected is not None and extract_mmsu_choice(answer) == expected
    return string_match(target, strip_thinking(answer), choices)


def accuracy_summary(bench: str, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The official accuracy of one run: MMAU/MMAR over every item; MMSU as released (unparsable non-empty replies
    dropped) plus the strict accuracy over every item."""
    total = len(rows)
    correct = sum(official_correct(bench, row.get("hyp_text") or "", row["target_text"], row["choices"]) for row in rows)
    if bench != "mmsu":
        return {"accuracy": 100.0 * correct / total if total else 0.0, "correct": correct, "total": total}
    excluded = sum(mmsu_excluded(row.get("hyp_text") or "") for row in rows)
    parsed_total = total - excluded
    return {"accuracy": 100.0 * correct / parsed_total if parsed_total else 0.0,
            "strict_accuracy": 100.0 * correct / total if total else 0.0,
            "correct": correct, "total": total, "excluded_malformed": excluded}
