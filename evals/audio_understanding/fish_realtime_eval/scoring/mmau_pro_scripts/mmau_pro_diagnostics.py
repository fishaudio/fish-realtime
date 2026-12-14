"""Offline readings of one scored MMAU-Pro run. None of these is the released number; they say how to read it.

    mmau_pro_diagnostics.py --run-score DIR --parquet test.parquet [--output diagnostics.json]

DIR holds results.json and per_item.jsonl written by `mmau_pro_score.py merge`. Standard library + pandas only,
no model is run: every figure is recomputed from the judgments and choices the scored run kept.

  open     The released parser reads "CORRECTNESS: 4" but not "CORRECTNESS: [4]"; a field it cannot read becomes
           3.0. Here the SAME retained judge replies are read again with an optional "[" before the number; every
           other released rule is kept (a field still not found is 3.0, an overall of exactly 3.0 is replaced by
           the mean of the four criteria). Reports the open-ended average and the overall that would follow.
  closed   The released scorer picks the choice nearest to the model output by NV-Embed-v2 cosine. Here: of the
           outputs that are one of the listed choices, how many were given that same choice; and the accuracy a
           plain string comparison with the answer would give. "Are" / "comparison" mean equal after normalise():
           whitespace collapsed, ends stripped, trailing full stops dropped, case folded.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

OPEN = "open"
CRITERIA = ("correctness", "relevance", "completeness", "clarity")
BRACKET_FIELDS = {"correctness": r"CORRECTNESS:\s*\[?\s*(\d+)", "relevance": r"RELEVANCE:\s*\[?\s*(\d+)",
                  "completeness": r"COMPLETENESS:\s*\[?\s*(\d+)", "clarity": r"CLARITY:\s*\[?\s*(\d+)",
                  "overall": r"OVERALL:\s*\[?\s*(\d+(?:\.\d+)?)"}


def bracket_aware_scores(evaluation: str) -> dict:
    """The released extract_scores_from_evaluation with one change: an optional "[" before each number."""
    scores = {}
    for criterion, pattern in BRACKET_FIELDS.items():
        match = re.search(pattern, evaluation, re.IGNORECASE)
        scores[criterion] = float(match.group(1)) if match else 3.0
    if scores["overall"] == 3.0:
        scores["overall"] = np.mean([scores[name] for name in CRITERIA])  # np.mean, as released
    return scores


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().rstrip(".").rstrip().casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-score", required=True, type=Path)
    parser.add_argument("--parquet", required=True, type=Path, help="the released test.parquet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import pandas as pd

    results = json.loads((args.run_score / "results.json").read_text())
    rows = [json.loads(line) for line in (args.run_score / "per_item.jsonl").open() if line.strip()]
    released = pd.read_parquet(args.parquet).set_index("id")
    categories = results["category_results"]
    stored_overall = results["evaluation_summary"]["overall_weighted_performance"]
    scored_rows = sum(entry["count"] for entry in categories.values())
    recomputed = sum(entry["count"] * entry["performance_score"] for entry in categories.values()) / scored_rows
    if abs(recomputed - stored_overall) > 1e-12:
        raise SystemExit(f"results.json: overall {stored_overall} is not the weighted mean of its categories {recomputed}")

    # open-ended: the same judge replies, brackets read
    open_rows = [row for row in rows if row["kind"] == "open"]
    if len(open_rows) != categories[OPEN]["count"]:
        raise SystemExit("per_item.jsonl and results.json disagree on the number of open-ended rows")
    released_mean = sum(row["scores"]["overall"] for row in open_rows) / len(open_rows)
    if abs(released_mean - categories[OPEN]["metrics"]["avg_overall"]) > 1e-9:
        raise SystemExit("per_item.jsonl does not reproduce the released open-ended average")
    reread = [bracket_aware_scores(row["evaluation"]) for row in open_rows]
    bracket_mean = sum(score["overall"] for score in reread) / len(reread)
    changed = [(row, new) for row, new in zip(open_rows, reread) if abs(new["overall"] - row["scores"]["overall"]) > 1e-9]
    still_unread = sum(1 for row in open_rows
                       if not all(re.search(pattern, row["evaluation"], re.IGNORECASE) for pattern in BRACKET_FIELDS.values()))
    open_report = {
        "judgments": len(open_rows),
        "released_avg_overall": released_mean,
        "bracket_aware_avg_overall": bracket_mean,
        "judgments_whose_overall_changed": len(changed),
        "changed_up": sum(1 for row, new in changed if new["overall"] > row["scores"]["overall"]),
        "changed_down": sum(1 for row, new in changed if new["overall"] < row["scores"]["overall"]),
        "judgments_with_a_field_still_not_found": still_unread,
        "released_open_score_percent": 100 * released_mean / 5,
        "bracket_aware_open_score_percent": 100 * bracket_mean / 5,
        "released_overall_percent": 100 * stored_overall,
        "overall_percent_with_the_bracket_aware_open_score":
            100 * (stored_overall + (bracket_mean - released_mean) / 5 * len(open_rows) / scored_rows),
        "empty_model_outputs": sum(1 for row in open_rows if not str(row["model_output"]).strip()),
        "released_avg_overall_of_empty_model_outputs": (lambda values: sum(values) / len(values) if values else None)(
            [row["scores"]["overall"] for row in open_rows if not str(row["model_output"]).strip()]),
    }

    # closed: word-for-word outputs and plain string comparison
    closed_rows = [row for row in rows if row["kind"] == "closed"]
    groups = Counter()
    right = Counter()
    verbatim_given_another_choice = []
    string_match = 0
    per_category = {}
    for row in closed_rows:
        choices = [str(choice) for choice in released.loc[row["id"]]["choices"]]
        output = str(row["model_output"])
        same = [choice for choice in choices if normalise(choice) == normalise(output)] if output.strip() else []
        group = "empty" if not output.strip() else "equals_one_listed_choice" if same else "other_text"
        groups[group] += 1
        right[group] += bool(row["correct"])
        if same and normalise(row["prediction"]) not in {normalise(choice) for choice in same}:
            verbatim_given_another_choice.append({"id": row["id"], "output": output, "matched_to": row["prediction"]})
        hit = bool(output.strip()) and normalise(output) == normalise(row["answer"])
        string_match += hit
        entry = per_category.setdefault(row["category"], {"rows": 0, "released_correct": 0, "string_match_correct": 0,
                                                          "empty": 0, "other_text": 0})
        entry["rows"] += 1
        entry["released_correct"] += bool(row["correct"])
        entry["string_match_correct"] += hit
        entry["empty"] += group == "empty"
        entry["other_text"] += group == "other_text"
    closed_report = {
        "rows": len(closed_rows),
        "released_accuracy": sum(right.values()) / len(closed_rows),
        "comparison": "strings are equal after: whitespace collapsed, ends stripped, trailing full stops dropped, case folded",
        "accuracy_by_normalised_string_comparison_with_the_answer": string_match / len(closed_rows),
        "outputs": {group: {"rows": groups[group], "released_correct": right[group]} for group in sorted(groups)},
        "outputs_equal_to_a_listed_choice_but_matched_to_a_different_choice": len(verbatim_given_another_choice),
        "examples": verbatim_given_another_choice[:20],
        "per_category": per_category,
    }

    statuses = Counter((row.get("request_status"), row.get("finish_reason"), row.get("thinking_state")) for row in rows)
    report = {"open": open_report, "closed": closed_report,
              "requests": [{"status": status, "finish_reason": finish, "thinking_state": thinking, "rows": count}
                           for (status, finish, thinking), count in statuses.most_common()],
              "empty_outputs_by_category": dict(Counter(row["category"] for row in rows if not str(row["model_output"]).strip()))}
    text = json.dumps(report, indent=2, ensure_ascii=False, default=float) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
