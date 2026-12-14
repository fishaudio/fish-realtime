"""Score MMAU-Pro predictions with the released scorer's own functions, split across GPUs.

    mmau_pro_score.py shard   --predictions P.parquet --official evaluate_mmau_pro_comprehensive.py --output DIR --shard K/N
    mmau_pro_score.py merge   --predictions P.parquet --official ... --output DIR --shards N [--records predictions.jsonl]
    mmau_pro_score.py released --official ... [the released script's own arguments]
    mmau_pro_score.py selftest-input --parquet test.parquet --output selftest.parquet
    mmau_pro_score.py compare --released released.json --merged DIR/results.json

The released script (github.com/sonalkum/MMAUPro, evaluate_mmau_pro_comprehensive.py) scores one row at a time on
one GPU and keeps only category totals. This driver imports that file unchanged and calls its functions:

  shard    rows K, K+N, K+2N, ... of the open-ended frame through load_qwen_model / evaluate_openended_with_qwen
           (Qwen2.5-7B-Instruct judge) and of the closed frame through load_nvembed_model /
           evaluate_closedended_with_nvembed (NV-Embed-v2 nearest choice). A closed row's result depends on that
           row alone, so splitting cannot change it. The judge samples (temperature 0.1, no seed, in the released
           script too): a split run is the same procedure with a different random draw, as two runs of the
           released script are; every judgment is kept in per_item.jsonl.
  merge    puts the rows back in the released order, runs evaluate_aif_sample on the instruction-following rows,
           and builds the released summary with calculate_openended_metrics / calculate_metrics /
           calculate_weighted_performance. The frames, column handling and summary layout below repeat the
           released main() line for line (marked "released main()"). Adds per-row results (per_item.jsonl) and a
           block of extra counts under "extras"; the released numbers are untouched.
  released runs the released file itself, unchanged, as a program (the self-test's reference), with a bound on
           the NLTK index requests its imports make.
  Both shard and released first set PyTorch's attention switches to the plain kernel
  (use_reference_attention_kernels): on B300 GPUs the judge wrote corrupted text under the default
  switches and reproduced a CPU run under this one. The embedding model's own code overrides the switches.
  selftest-input / compare
           the self-test: a small file with made-up outputs, scored by the released program and by this driver.
           Closed and instruction-following results, every category's score and the way each summary's overall
           follows from its categories must agree exactly; the open-ended average may differ only by the judge's
           sampling, and the two overalls must differ by exactly that amount times the open-ended weight.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

COLUMN = "model_output"
OPEN = "open"
AIF = "instruction following"
NETWORK_TIMEOUT_S = 30.0  # the released file's nltk.download calls ask for an index; the data itself is local
# The released extract_scores_from_evaluation patterns, repeated only to count replies it could not parse.
JUDGE_FIELDS = {"correctness": r"CORRECTNESS:\s*(\d+)", "relevance": r"RELEVANCE:\s*(\d+)",
                "completeness": r"COMPLETENESS:\s*(\d+)", "clarity": r"CLARITY:\s*(\d+)",
                "overall": r"OVERALL:\s*(\d+(?:\.\d+)?)"}


def use_reference_attention_kernels() -> dict:
    """Set PyTorch's process-wide scaled-dot-product-attention switches to the plain ("math") kernel only.

    What was observed on B300 GPUs (sm_103) with torch 2.11.0+cu130 and transformers 4.42.4
    (three real judge prompts, greedy, 100 new tokens, against the same model
    in fp32 on CPU): with the default switches the judge, loaded exactly as the released script loads it, wrote
    doubled words ("the the") in every continuation and left the CPU continuation after four or five tokens; with
    the cuDNN kernel switched off the doubled words were gone; with only the math kernel all three continuations
    equalled the CPU ones for all 100 tokens. A fault in the cuDNN kernel on this GPU is the suspected cause; that
    was not isolated further.

    Scope: the switches govern the Qwen judge (transformers' SDPA attention). They are outer settings only for
    NV-Embed-v2: its released model code enters torch.backends.cuda.sdp_kernel(enable_flash=True,
    enable_mem_efficient=True) around its latent attention, which under torch 2.11 turns every kernel back on for
    that call, and it runs under CUDA autocast. That code is left as released; its embeddings of eight test strings
    on this GPU had cosine >= 0.999993 with fp32 CPU embeddings whatever the outer switches were.
    Nothing here changes a prompt, weight, dtype or sampling setting of the released scorer.
    """
    import torch

    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    return {"cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(), "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdp": torch.backends.cuda.math_sdp_enabled()}


def load_official(path: Path):
    import socket

    spec = importlib.util.spec_from_file_location("mmau_pro_released", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mmau_pro_released"] = module
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(NETWORK_TIMEOUT_S)
    try:
        spec.loader.exec_module(module)  # top level: imports and nltk.download calls only; main() is guarded
    finally:
        socket.setdefaulttimeout(previous)
    return module


def released(args) -> None:
    """The released file as a program, unchanged; only socket waits are bounded."""
    import runpy
    import socket

    socket.setdefaulttimeout(NETWORK_TIMEOUT_S)
    use_reference_attention_kernels()
    sys.argv = [str(args.official), *args.arguments]
    runpy.run_path(str(args.official), run_name="__main__")


def frames(df):
    """released main(): the three frames, in the released row order."""
    open_df = df[df["category"] == OPEN].copy()
    aif_df = df[df["category"] == AIF].copy()
    closed_categories = [cat for cat in df["category"].unique() if cat not in [OPEN, AIF]]
    closed_df = df[df["category"].isin(closed_categories)].copy()
    closed_df = closed_df[closed_df["choices"].notna()].copy()
    closed_df = closed_df[closed_df["choices"].apply(lambda x: len(x) > 1 if hasattr(x, "__len__") else False)].copy()
    return open_df, aif_df, closed_categories, closed_df


def closed_inputs(closed_df):
    """released main(): the argument lists of evaluate_closedended_with_nvembed."""
    questions = closed_df["question"].tolist()
    ground_truth_answers = closed_df["answer"].tolist()
    choices_list = [list(choices) if hasattr(choices, "__iter__") else [str(choices)]
                    for choices in closed_df["choices"].tolist()]
    model_predictions = closed_df[COLUMN].fillna("").tolist()
    task_types = closed_df["category"].tolist()
    return questions, choices_list, ground_truth_answers, model_predictions, task_types


def read_predictions(path: Path):
    import pandas as pd

    df = pd.read_parquet(path)
    if COLUMN not in df.columns:
        raise SystemExit(f"{path} has no {COLUMN} column")
    if df["id"].duplicated().any():
        raise SystemExit("duplicate ids")
    return df


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
    temporary.replace(path)


def shard(args) -> None:
    index, count = (int(part) for part in args.shard.split("/"))
    if not 0 <= index < count:
        raise SystemExit("--shard K/N needs 0 <= K < N")
    official = load_official(args.official)
    kernels = use_reference_attention_kernels()
    df = read_predictions(args.predictions)
    open_df, _, _, closed_df = frames(df)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / f"kernels-{index}-of-{count}.json").write_text(json.dumps(kernels) + "\n")

    part = open_df.iloc[index::count]
    rows = []
    if len(part) > 0:
        model, tokenizer = official.load_qwen_model()
        # released main(): questions, reference answers, responses with nulls as "", task type "open"
        scores, detailed = official.evaluate_openended_with_qwen(
            model, tokenizer, part["question"].tolist(), part["answer"].tolist(),
            part[COLUMN].fillna("").tolist(), ["open"] * len(part))
        rows = [{"id": key, "scores": score, "evaluation": detail["evaluation"]}
                for key, score, detail in zip(part["id"].tolist(), scores, detailed)]
        del model, tokenizer
        official.torch.cuda.empty_cache()
    write_jsonl(args.output / f"open-{index}-of-{count}.jsonl", rows)

    part = closed_df.iloc[index::count]
    rows = []
    if len(part) > 0:
        model = official.load_nvembed_model()
        questions, choices_list, ground_truth, predictions_in, task_types = closed_inputs(part)
        matched, confidence = official.evaluate_closedended_with_nvembed(
            model, questions, choices_list, ground_truth, predictions_in, task_types)
        rows = [{"id": key, "category": category, "prediction": choice, "confidence": value}
                for key, category, choice, value in zip(part["id"].tolist(), task_types, matched, confidence)]
    write_jsonl(args.output / f"closed-{index}-of-{count}.jsonl", rows)
    print(json.dumps({"shard": args.shard, "open": len(open_df.iloc[index::count]), "closed": len(part)}), flush=True)


def read_shards(directory: Path, prefix: str, count: int, expected_ids: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for index in range(count):
        path = directory / f"{prefix}-{index}-of-{count}.jsonl"
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in rows:
                    raise SystemExit(f"{row['id']} scored twice ({prefix})")
                rows[row["id"]] = row
    if set(rows) != set(expected_ids) or len(rows) != len(expected_ids):
        raise SystemExit(f"{prefix}: {len(rows)} scored rows for {len(expected_ids)} expected")
    return rows


def merge(args) -> None:
    import numpy as np

    official = load_official(args.official)
    df = read_predictions(args.predictions)
    open_df, aif_df, closed_categories, closed_df = frames(df)
    category_results = {}
    per_item: dict[str, dict] = {key: {"id": key, "category": category} for key, category in zip(df["id"], df["category"])}

    # released main(): open-ended
    judge_fields = {"judgments": 0, "any_field_not_found": 0, "overall_not_found": 0, "some_criterion_not_found": 0,
                    "nothing_found": 0, "overall_3_replaced_by_the_criterion_mean": 0}
    if len(open_df) > 0:
        scored = read_shards(args.output, "open", args.shards, open_df["id"].tolist())
        openended_scores = [scored[key]["scores"] for key in open_df["id"].tolist()]
        openended_metrics = official.calculate_openended_metrics(openended_scores)
        category_results[OPEN] = {"type": "openended", "count": len(open_df), "metrics": openended_metrics,
                                  "scores": openended_scores}
        for key in open_df["id"].tolist():
            per_item[key].update(kind="open", scores=scored[key]["scores"], evaluation=scored[key]["evaluation"])
            # The released parser gives a criterion it cannot find 3.0 and replaces an overall of exactly 3.0 (found
            # or not) by the mean of the four criteria. Count how often that happened; the scores stay as released.
            found = {name: re.search(pattern, scored[key]["evaluation"], re.IGNORECASE) is not None
                     for name, pattern in JUDGE_FIELDS.items()}
            parsed_overall = re.search(JUDGE_FIELDS["overall"], scored[key]["evaluation"], re.IGNORECASE)
            judge_fields["judgments"] += 1
            judge_fields["any_field_not_found"] += not all(found.values())
            judge_fields["overall_not_found"] += not found["overall"]
            judge_fields["some_criterion_not_found"] += not all(found[name] for name in JUDGE_FIELDS if name != "overall")
            judge_fields["nothing_found"] += not any(found.values())
            judge_fields["overall_3_replaced_by_the_criterion_mean"] += bool(
                parsed_overall and float(parsed_overall.group(1)) == 3.0)

    # released main(): instruction following
    aif_rules_an_empty_output_passes = 0
    if len(aif_df) > 0:
        aif_results = []
        for idx, row in aif_df.iterrows():
            model_response = str(row.get(COLUMN, ""))
            sample_data = {"task_identifier": row.get("task_identifier"), "kwargs": row.get("kwargs"),
                           "prompt_transcription": row.get("question", "")}
            success = official.evaluate_aif_sample(model_response, sample_data)
            aif_results.append(success)
            aif_rules_an_empty_output_passes += bool(official.evaluate_aif_sample("", sample_data))
            per_item[row["id"]].update(kind="aif", task_identifier=row.get("task_identifier"), success=bool(success))
        success_rate = np.mean([float(r) for r in aif_results])
        category_results[AIF] = {"type": "aif", "count": len(aif_df), "success_rate": success_rate,
                                 "results": aif_results}

    # released main(): closed-ended
    overall_closed_metrics = {}
    answer_not_listed = 0
    if len(closed_df) > 0:
        scored = read_shards(args.output, "closed", args.shards, closed_df["id"].tolist())
        _, choices_list, ground_truth_answers, _, _ = closed_inputs(closed_df)
        answer_not_listed = sum(1 for truth, choices in zip(ground_truth_answers, choices_list) if truth not in choices)
        predictions = [scored[key]["prediction"] for key in closed_df["id"].tolist()]
        overall_closed_metrics = official.calculate_metrics(ground_truth_answers, predictions)
        for category in closed_categories:
            cat_mask = closed_df["category"] == category
            if cat_mask.sum() > 0:
                cat_gt = [ground_truth_answers[i] for i, mask in enumerate(cat_mask) if mask]
                cat_pred = [predictions[i] for i, mask in enumerate(cat_mask) if mask]
                cat_metrics = official.calculate_metrics(cat_gt, cat_pred)
                category_results[category] = {"type": "closed", "count": cat_mask.sum(), "metrics": cat_metrics}
        for key, truth, choice in zip(closed_df["id"].tolist(), ground_truth_answers, predictions):
            per_item[key].update(kind="closed", answer=truth, prediction=choice, correct=bool(choice == truth),
                                 confidence=scored[key]["confidence"])

    overall_weighted_performance, category_scores = official.calculate_weighted_performance(category_results)

    # released main(): the saved summary
    total_samples = len(df)
    evaluated_samples = sum([result["count"] for result in category_results.values()])
    results_summary = {
        "evaluation_summary": {
            "total_samples": total_samples,
            "evaluated_samples": evaluated_samples,
            "parquet_file": str(args.predictions),
            "model_output_column": COLUMN,
            "overall_weighted_performance": overall_weighted_performance,
        },
        "category_results": {},
    }
    for category, result in category_results.items():
        json_result = {"type": result["type"], "count": result["count"],
                       "performance_score": category_scores.get(category, 0.0)}
        if result["type"] == "openended":
            json_result["metrics"] = result["metrics"]
        elif result["type"] == "aif":
            json_result["success_rate"] = result["success_rate"]
        elif result["type"] == "closed":
            json_result["metrics"] = result["metrics"]
        results_summary["category_results"][category] = json_result

    # Not in the released summary: counts that say how to read it.
    outputs = df[COLUMN].fillna("")
    empty = {key for key, text in zip(df["id"], outputs) if not str(text).strip()}
    closed_ids = closed_df["id"].tolist()
    strict_correct = sum(1 for key in closed_ids if per_item[key]["correct"] and key not in empty)
    records = {}
    if args.records and args.records.exists():
        with args.records.open() as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    records[record["id"]] = record
    for key, text in zip(df["id"], outputs):
        per_item[key]["model_output"] = text
        per_item[key].setdefault("kind", "unscored")
        if key in records:
            per_item[key].update(request_status=records[key].get("status"), finish_reason=records[key].get("finish_reason"),
                                 thinking_state=records[key].get("thinking_state"))
    kernel_settings = [json.loads((args.output / f"kernels-{index}-of-{args.shards}.json").read_text())
                       for index in range(args.shards)]
    if any(setting != kernel_settings[0] for setting in kernel_settings):
        raise SystemExit("the scorer shards did not all record the same attention switches")
    results_summary["extras"] = {
        "score_percent": 100.0 * overall_weighted_performance,
        # Process-wide switches each shard set (use_reference_attention_kernels): they govern the judge;
        # NV-Embed-v2's own code turns every kernel back on around its latent attention.
        "outer_torch_sdpa_switches_while_scoring": kernel_settings[0],
        "scored_rows": {"closed": len(closed_df), "open": len(open_df), "instruction_following": len(aif_df)},
        "requests_failed_after_retries": sum(1 for record in records.values() if record.get("status") == "error"),
        "closed_overall": {"count": len(closed_df), "accuracy": overall_closed_metrics.get("accuracy")},
        "rows_dropped_by_the_released_filter": int(total_samples - evaluated_samples),
        # Properties of the released file and scorer, the same for every model:
        "closed_rows_whose_answer_is_not_a_listed_choice": answer_not_listed,
        "instruction_following_rules_an_empty_output_passes": aif_rules_an_empty_output_passes,
        "judge_replies_the_released_parser_filled_in": judge_fields,
        "empty_model_outputs": {"total": len(empty),
                                "closed": sum(1 for key in closed_ids if key in empty),
                                "open": sum(1 for key in open_df["id"] if key in empty),
                                "instruction_following": sum(1 for key in aif_df["id"] if key in empty)},
        "closed_accuracy_with_empty_outputs_counted_wrong": (strict_correct / len(closed_df)) if len(closed_df) else None,
        "closed_empty_outputs_matched_to_the_right_choice": sum(1 for key in closed_ids if key in empty and per_item[key]["correct"]),
    }
    (args.output / "results.json").write_text(json.dumps(results_summary, indent=2, default=float) + "\n")
    write_jsonl(args.output / "per_item.jsonl", [per_item[key] for key in df["id"]])
    print(json.dumps({"overall_weighted_performance": overall_weighted_performance,
                      "evaluated": evaluated_samples, "total": total_samples,
                      "categories": {category: round(float(score), 4) for category, score in category_scores.items()},
                      "extras": results_summary["extras"]}, indent=2, default=float))


def selftest_input(args) -> None:
    """A small file with made-up outputs that exercises every scorer path: the first eight rows of every category,
    every instruction-following row (all its rule types; no model involved), every closed-category row the released
    filter drops; outputs that are right, wrong, evasive, empty and missing (null)."""
    import pandas as pd

    df = pd.read_parquet(args.parquet)
    keep = set(df.index[df["category"] == AIF].tolist())
    for category in df["category"].unique():
        keep.update(df.index[df["category"] == category][:8].tolist())
    dropped = df[(~df["category"].isin([OPEN, AIF]))
                 & ~df["choices"].apply(lambda x: len(x) > 1 if hasattr(x, "__len__") else False)]
    keep.update(dropped.index.tolist())
    part = df.loc[sorted(keep)].copy()
    outputs = []
    position: dict[str, int] = {}
    for _, row in part.iterrows():
        i = position.get(row["category"], 0)
        position[row["category"]] = i + 1
        if row["category"] == AIF:
            outputs.append([row["transcription"], "ok", "", None,
                            "<<Title>>\n* one\n* two\n***\nSECOND part [name], *bold* text.\nP.S. THE END"][i % 5])
        elif row["category"] == OPEN:
            outputs.append([row["answer"], "I do not know.", "", None][i % 4])
        else:
            choices = list(row["choices"]) if hasattr(row["choices"], "__len__") else []
            wrong = next((choice for choice in choices if choice != row["answer"]), "something else")
            outputs.append([row["answer"], "I do not know.", "", f"The answer is {wrong}", None][i % 5])
    part[COLUMN] = pd.Series(outputs, index=part.index, dtype=object)
    part.to_parquet(args.output, index=False)
    print(json.dumps({"rows": len(part), "categories": part["category"].value_counts().to_dict(),
                      "rows_the_released_filter_drops": len(dropped),
                      "instruction_rules": int(part.loc[part["category"] == AIF, "task_identifier"].nunique()),
                      "null_outputs": int(part[COLUMN].isna().sum())}))


def compare(args) -> None:
    released = json.loads(args.released.read_text())
    merged = json.loads(args.merged.read_text())
    problems = []
    exact = 1e-12

    def own_overall(summary, name):
        """Each summary's overall must be the count-weighted mean of its own category scores."""
        categories = summary["category_results"]
        total = sum(entry["count"] for entry in categories.values())
        value = sum(entry["performance_score"] * entry["count"] for entry in categories.values()) / total
        stated = summary["evaluation_summary"]["overall_weighted_performance"]
        if abs(stated - value) > 1e-9:
            problems.append(f"{name}: overall {stated!r} is not the weighted mean of its categories ({value!r})")
        if summary["evaluation_summary"]["evaluated_samples"] != total:
            problems.append(f"{name}: evaluated_samples is not the sum of the category counts")
        return stated, total

    a, b = released["category_results"], merged["category_results"]
    if set(a) != set(b):
        problems.append(f"categories differ: {sorted(set(a) ^ set(b))}")
    open_shift = 0.0
    for category in sorted(set(a) & set(b)):
        x, y = a[category], b[category]
        if x["type"] != y["type"] or x["count"] != y["count"]:
            problems.append(f"{category}: type/count {x['type']}/{x['count']} vs {y['type']}/{y['count']}")
        elif x["type"] == "openended":
            for name, entry in (("released", x), ("driver", y)):
                if abs(entry["performance_score"] - entry["metrics"]["avg_overall"] / 5.0) > exact:
                    problems.append(f"{category} ({name}): score is not the judge average / 5")
            delta = y["metrics"]["avg_overall"] - x["metrics"]["avg_overall"]
            open_shift = delta * x["count"] / 5.0
            print(f"{category}: judge average {x['metrics']['avg_overall']:.3f} (released) vs "
                  f"{y['metrics']['avg_overall']:.3f} (driver), difference {delta:+.3f}")
            # Only a sanity bound on two random draws of the judge, not evidence of equal aggregation.
            if abs(delta) > args.open_tolerance:
                problems.append(f"{category}: judge averages differ by {delta:+.3f} (> {args.open_tolerance})")
        elif x["type"] == "aif":
            if x["success_rate"] != y["success_rate"] or x["performance_score"] != y["performance_score"] \
                    or abs(y["performance_score"] - y["success_rate"]) > exact:
                problems.append(f"{category}: success rate / score {x['success_rate']}/{x['performance_score']} vs "
                                f"{y['success_rate']}/{y['performance_score']}")
        elif x["metrics"] != y["metrics"] or x["performance_score"] != y["performance_score"] \
                or abs(y["performance_score"] - y["metrics"]["accuracy"]) > exact:
            problems.append(f"{category}: metrics / score differ: {x} vs {y}")
    for key in ("total_samples", "evaluated_samples"):
        if released["evaluation_summary"][key] != merged["evaluation_summary"][key]:
            problems.append(f"{key}: {released['evaluation_summary'][key]} vs {merged['evaluation_summary'][key]}")
    released_overall, total = own_overall(released, "released")
    driver_overall, _ = own_overall(merged, "driver")
    # With identical closed / instruction-following scores, the overalls differ by the open-ended shift alone.
    if abs((driver_overall - released_overall) - open_shift / total) > 1e-9:
        problems.append(f"overall: driver {driver_overall!r} vs released {released_overall!r} is not explained by "
                        f"the open-ended difference ({open_shift / total!r})")
    if problems:
        raise SystemExit("self-test failed:\n  " + "\n  ".join(problems))
    print(json.dumps({"self_test": "passed", "categories": len(a), "released_overall": released_overall,
                      "driver_overall": driver_overall, "explained_by_judge_sampling": open_shift / total}))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("shard", "merge"):
        sub = commands.add_parser(name)
        sub.add_argument("--predictions", required=True, type=Path)
        sub.add_argument("--official", required=True, type=Path)
        sub.add_argument("--output", required=True, type=Path)
    commands.choices["shard"].add_argument("--shard", required=True, help="K/N")
    commands.choices["merge"].add_argument("--shards", required=True, type=int)
    commands.choices["merge"].add_argument("--records", type=Path, help="predictions.jsonl of mmau_pro_infer.py")
    sub = commands.add_parser("compare")
    sub.add_argument("--released", required=True, type=Path)
    sub.add_argument("--merged", required=True, type=Path)
    sub.add_argument("--open-tolerance", type=float, default=0.5)
    sub = commands.add_parser("selftest-input")
    sub.add_argument("--parquet", required=True, type=Path, help="the released test.parquet")
    sub.add_argument("--output", required=True, type=Path)
    sub = commands.add_parser("released")
    sub.add_argument("--official", required=True, type=Path)
    sub.add_argument("arguments", nargs=argparse.REMAINDER, help="passed to the released script as they are")
    args = parser.parse_args()
    {"shard": shard, "merge": merge, "compare": compare, "selftest-input": selftest_input,
     "released": released}[args.command](args)


if __name__ == "__main__":
    main()
