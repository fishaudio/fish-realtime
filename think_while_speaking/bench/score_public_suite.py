"""Official-protocol scorer and system-metrics aggregator for TWS Suite v2 public benchmarks.

Deterministic scoring (runs fully offline with ``--no-judge``; extractors in ``bench.extract``):
  - ``big_bench_audio``       : official regex answer extractor (``det_acc_pct``)
  - ``mmar``                  : official MMAU/MMAR ``string_match`` (``det_acc_pct``)
  - ``voicebench_openbookqa`` : MCQ extractor with spoken option fallback (``det_acc_pct``)
  - System metrics            : ``first_play_s`` p50/p90, ``first_substantive_play_s`` p50/p90,
    inter-segment rebuffering (>100 ms), empty replies, replies that ran into a token budget,
    control-tag leaks, KV cache hit rate.

Optional OpenAI-compatible LLM Judge (``bench.judge``; bring your own endpoint/key via
``--judge-base-url``, ``--judge-model``, and ``--judge-api-key-env``):
  - ``audiomc``               : atomic-rubric ``APR`` (all-pass) & ``ARS`` (rubric mean)
  - ``voicebench_alpacaeval`` : VoiceBench 1–5 rating
  - ``voicebench_commoneval`` : VoiceBench 1–5 rating
  - ``big_bench_audio`` / ``mmar`` semantic cross-check (with ``--judge-bba-mmar``)

Denominators: every suite is scored against the items the manifest lists for it
(``n_expected``). An item whose run failed (``n_err``) counts as incorrect, or as the lowest
rating, in every quality metric. Items with no record (``n_missing``) or without a judge verdict
(``n_judge_failed``) make the summary ``"complete": false`` and the command exit non-zero unless
``--allow-incomplete`` is given. All records of a mode must come from one run configuration
(one ``config_meta.fingerprint``).

Policy: ``mmar`` is strictly isolated in ``mmar_acoustic_preservation`` and NEVER merged into
pure-speech interactive aggregates (``speech_interactive_system``).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import aiohttp

from bench import PUBLIC_SUITES
from bench.datasets import BenchItem, load_public_suite, safe_name
from bench.extract import extract_bba_answer, extract_openbookqa_choice, mmar_string_match
from bench.judge import CachedJudge, apply_judge, parse_bool, parse_rating
from bench.metrics import ClientKvAccumulator, aggregate_server_kv

__all__ = [
    "CachedJudge", "extract_bba_answer", "extract_openbookqa_choice", "limit_flags", "main",
    "mmar_string_match", "parse_bool", "parse_rating", "parser", "score_suite",
]

_CTRL_RE = re.compile(r"</?think>|<\|im_(?:start|end)\|>|<\|role_end\|>|<tool_call>|</tool_call>", re.I)
_JUDGED_SUITES = ("audiomc", "voicebench_alpacaeval", "voicebench_commoneval")
_LIMIT_KEYS = ("n_answer_limit_empty", "n_answer_limit_nonempty", "n_think_limit_empty", "n_think_limit_nonempty")


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (q / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(pos)), min(len(s) - 1, int(math.floor(pos)) + 1)
    return round(s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo), 4)


def _rate(num: float, den: float, digits: int = 2) -> float | None:
    """A percentage, or None when there is nothing to divide by (not measured is not zero)."""
    return round(100.0 * num / den, digits) if den else None


def limit_flags(rec: dict[str, Any]) -> tuple[bool, bool]:
    """Whether a finished reply ran into the answer budget, and whether its thinking was cut at
    the thinking cap. A single-stream ``length`` stop counts as one or the other."""
    think_cut = str(rec.get("closed_by") or "") == "limit"
    ended = str(rec.get("ended_by") or "")
    return ended == "limit" or (ended == "length" and not think_cut), think_cut


def _deterministic(suite: str, it: BenchItem, spoken: str) -> bool | None:
    """The deterministic verdict on ``spoken`` (None: the suite has no deterministic metric)."""
    if suite == "big_bench_audio":
        gold = str(it.metadata.get("reference") or it.metadata.get("official_answer") or "").strip().lower()
        return extract_bba_answer(str(it.metadata.get("category") or ""), spoken) == gold
    if suite == "mmar":
        return mmar_string_match(str(it.gold or ""), spoken, [str(c) for c in (it.metadata.get("choices") or [])])
    if suite == "voicebench_openbookqa":
        gold = str(it.metadata.get("reference") or "").strip().upper()
        return extract_openbookqa_choice(spoken, str(it.metadata.get("prompt") or "")) == gold
    return None


def _load_records(rdir: Path, mode: str, by_suite: dict[str, list[BenchItem]], suites: list[str]):
    """Every expected item of ``mode`` with its record (None when there is none), and the
    single configuration fingerprint its records share."""
    loaded: dict[str, list[tuple[BenchItem, dict[str, Any] | None]]] = {}
    prints: set[str | None] = set()
    for suite in suites:
        rows = []
        for it in by_suite.get(suite, []):
            path = rdir / suite / mode / f"{safe_name(it.item_id)}.json"
            try:
                rec = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            except (OSError, ValueError):
                rec = None
            if not isinstance(rec, dict):
                rec = None  # a record that cannot be read, or is no record at all, is a missing one
            if rec is not None:
                meta = rec.get("config_meta")
                prints.add(meta.get("fingerprint") if isinstance(meta, dict) else None)
            rows.append((it, rec))
        loaded[suite] = rows
    if len(prints) > 1:
        raise SystemExit(
            f"{rdir}: records of mode {mode!r} carry more than one run configuration "
            f"(fingerprints {sorted(str(p) for p in prints)}); score one results directory per configuration."
        )
    return loaded, (next(iter(prints)) if prints else None)


async def score_suite(
    manifest_path: str | Path,
    runs_dir: str | Path,
    suites: list[str],
    modes: list[str],
    *,
    judge: CachedJudge | None = None,
    judge_bba_mmar: bool = False,
    limit_per_suite: int = 0,
) -> dict[str, Any]:
    """Score ``modes`` of one results directory. Whatever ends the scoring, the verdicts the judge
    has given by then are saved."""
    try:
        return await _score(manifest_path, runs_dir, suites, modes, judge, judge_bba_mmar, limit_per_suite)
    finally:
        if judge is not None:
            judge.save()


async def _score(manifest_path: str | Path, runs_dir: str | Path, suites: list[str], modes: list[str],
                 judge: CachedJudge | None, judge_bba_mmar: bool, limit_per_suite: int) -> dict[str, Any]:
    rdir = Path(runs_dir)
    by_suite: dict[str, list[BenchItem]] = {}
    for it in load_public_suite(manifest_path, suites=suites):
        by_suite.setdefault(it.suite, []).append(it)
    absent = [s for s in suites if not by_suite.get(s)]
    if absent:  # an empty entry would read as a suite with nothing missing
        raise SystemExit(f"{manifest_path}: the manifest holds no items for {', '.join(absent)}; "
                         "give --suites only suites it holds.")
    if limit_per_suite > 0:  # the same first-N selection as the runner's --limit-per-suite
        by_suite = {s: v[:limit_per_suite] for s, v in by_suite.items()}
    # Every mode is read and checked here: a mode that cannot be scored stops the command before the judge is asked.
    records = {mode: _load_records(rdir, mode, by_suite, suites) for mode in modes}

    incomplete: list[str] = []
    summary: dict[str, Any] = {
        "repeats": 1,
        "mmar_isolation_policy": (
            "MMAR is strictly reported as Native AudioLLM Acoustic Reasoning Preservation; "
            "never merged into pure-speech interactive aggregates."
        ),
        "latency_measurement_note": (
            "no_think/native first_play_s measures first post-think text token + 0.15s TTS buffer (TTFT+0.15s); "
            "TWS modes measure first complete speakable clause emitted to TTS + 0.15s (First-Clause+0.15s), "
            "strictly conservative against TWS. Every clock starts when the item's first request is sent: "
            "loading the audio and building the client are outside it."
        ),
        "denominator_note": (
            "Quality metrics count failed runs (n_err) as incorrect or lowest-rated; items without a record "
            "(n_missing) and items the judge could not score (n_judge_failed) are listed under 'incomplete'."
        ),
        "modes": {},
    }
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60.0)) as http:
        for mode in modes:
            loaded, fingerprint = records[mode]
            mode_out: dict[str, Any] = {"suites": {}, "server_kv": aggregate_server_kv(rdir, mode, fingerprint)}
            sp_fp: list[float] = []; sp_fsub: list[float] = []; sp_gaps: list[float] = []; sp_op_gaps: list[float] = []
            sp = {k: 0 for k in ("n_expected", "n_missing", "n_err", "n_done", "n_empty_spoken", "ctrl_leaks", *_LIMIT_KEYS)}
            sp_multi = sp_stall = sp_reqs = tot_reqs = tot_done = 0
            kv_acc = ClientKvAccumulator()
            sample_meta: dict[str, Any] | None = None

            for suite in suites:
                c = {k: 0 for k in sp}
                s_reqs = det_ok = det_tot = 0
                fp_l: list[float] = []; fsub_l: list[float] = []; th_l: list[float] = []; ov_l: list[float] = []
                jtasks: list[tuple[BenchItem, dict[str, Any] | None]] = []
                has_det = suite in ("big_bench_audio", "mmar", "voicebench_openbookqa")
                wants_judge = judge is not None and (suite in _JUDGED_SUITES or (judge_bba_mmar and suite in ("big_bench_audio", "mmar")))
                is_mmar = suite == "mmar"
                for it, rec in loaded[suite]:
                    c["n_expected"] += 1
                    if rec is None:
                        c["n_missing"] += 1
                        continue
                    if sample_meta is None and isinstance(rec.get("config_meta"), dict):
                        sample_meta = dict(rec["config_meta"])
                    if rec.get("status") != "done":  # a failed run: incorrect in every quality metric
                        c["n_err"] += 1
                        det_tot += int(has_det)
                        if wants_judge:
                            jtasks.append((it, None))
                        continue
                    c["n_done"] += 1; tot_done += 1
                    creqs = max(1, int(rec.get("client_requests") or 1))
                    s_reqs += creqs; tot_reqs += creqs
                    kv_acc.add(rec.get("kv_usage"))
                    spoken = str(rec.get("spoken") or "").strip()
                    empty = "empty" if not spoken else "nonempty"
                    answer_cut, think_cut = limit_flags(rec)
                    c["n_empty_spoken"] += int(not spoken)
                    c[f"n_answer_limit_{empty}"] += int(answer_cut)
                    c[f"n_think_limit_{empty}"] += int(think_cut)
                    c["ctrl_leaks"] += int(bool(_CTRL_RE.search(spoken)))
                    if not is_mmar:
                        sp_reqs += creqs
                    if rec.get("first_play_s") is not None:
                        v = float(rec["first_play_s"]); fp_l.append(v)
                        if not is_mmar:
                            sp_fp.append(v)
                    if rec.get("first_substantive_play_s") is not None:
                        v = float(rec["first_substantive_play_s"]); fsub_l.append(v)
                        if not is_mmar:
                            sp_fsub.append(v)
                    th_l.append(float(rec.get("think_tokens") or 0))
                    ov_l.append(float(rec.get("overlap_s") or 0.0))
                    segs = rec.get("segments") or []
                    if not is_mmar and len(segs) >= 2:
                        sp_multi += 1
                        stalled = False
                        for i in range(1, len(segs)):
                            g = max(0.0, float(segs[i]["start"]) - float(segs[i - 1]["end"]))
                            sp_gaps.append(g)
                            stalled = stalled or (g > 0.10)
                            if segs[i - 1].get("is_opening") and not segs[i].get("is_opening"):
                                sp_op_gaps.append(g)
                        sp_stall += int(stalled)
                    if has_det:
                        ok = bool(_deterministic(suite, it, spoken))
                        det_tot += 1; det_ok += int(ok)
                    if wants_judge:
                        jtasks.append((it, rec))

                done = c["n_done"]
                sr: dict[str, Any] = {
                    **c, "empty_spoken_rate_pct": _rate(c["n_empty_spoken"], done),
                    "client_requests_per_item": round(s_reqs / done, 2) if done else None,
                    "first_play_p50_s": _pct(fp_l, 50), "first_play_p90_s": _pct(fp_l, 90),
                    "first_sub_p50_s": _pct(fsub_l, 50), "first_sub_p90_s": _pct(fsub_l, 90),
                    "think_tok_p50": _pct(th_l, 50), "overlap_mean_s": round(sum(ov_l) / len(ov_l), 3) if ov_l else None,
                }
                if det_tot:
                    sr.update({"det_acc_pct": _rate(det_ok, det_tot), "det_ok": det_ok, "det_tot": det_tot,
                               "det_acc_done_pct": _rate(det_ok, done)})  # finished runs only
                if wants_judge and jtasks:
                    await apply_judge(http, judge, suite, jtasks, sr)
                if sr["n_missing"]:
                    incomplete.append(f"{mode}/{suite}: {sr['n_missing']} of {sr['n_expected']} items have no record")
                if sr.get("n_judge_failed"):
                    incomplete.append(f"{mode}/{suite}: {sr['n_judge_failed']} items have no judge verdict")
                mode_out["suites"][suite] = sr
                if not is_mmar:
                    for k in sp:
                        sp[k] += c[k]

            mode_out["protocol_meta"] = {"latency_scope": "raw_audio_llm_only", **(sample_meta or {"repeats": 1})}
            client_kv = kv_acc.summary()
            if client_kv is not None:
                mode_out["client_kv_usage"] = client_kv
            sp_done = sp["n_done"]
            mode_out["speech_interactive_system"] = {
                "scope_note": "Excludes MMAR (pure speech interactive benchmarks only: BBA, AudioMC, VoiceBench)",
                "latency_scope": "raw_audio_llm_only",
                **{k: sp[k] for k in ("n_expected", "n_missing", "n_done", "n_empty_spoken", *_LIMIT_KEYS)},
                "empty_spoken_rate_pct": _rate(sp["n_empty_spoken"], sp_done),
                "speech_client_requests_per_item": round(sp_reqs / sp_done, 2) if sp_done else None,
                "all_suites_client_requests_per_item": round(tot_reqs / tot_done, 2) if tot_done else None,
                "first_play_p50_s": _pct(sp_fp, 50), "first_play_p90_s": _pct(sp_fp, 90),
                "first_sub_p50_s": _pct(sp_fsub, 50), "first_sub_p90_s": _pct(sp_fsub, 90),
                # Rebuffering exists only between segments: without a multi-segment turn it was not measured.
                "multi_seg_turns": sp_multi, "rebuffer_stalled_turns_100ms": sp_stall if sp_multi else None,
                "rebuffer_turn_rate_all_100ms_pct": _rate(sp_stall, sp_done) if sp_multi else None,
                "rebuffer_turn_rate_multi_seg_100ms_pct": _rate(sp_stall, sp_multi),
                "gap_all_mean_ms": round(1000.0 * sum(sp_gaps) / len(sp_gaps), 1) if sp_gaps else None,
                "opener_to_sub_gap_p50_ms": round(1000.0 * (_pct(sp_op_gaps, 50) or 0.0), 1) if sp_op_gaps else None,
                "opener_to_sub_gap_p90_ms": round(1000.0 * (_pct(sp_op_gaps, 90) or 0.0), 1) if sp_op_gaps else None,
                "ctrl_leaks_total": sp["ctrl_leaks"], "errors_total": sp["n_err"],
                # every scored suite, MMAR included: for a reader that counts all items at once
                "all_suites_ctrl_leaks_total": sum(v["ctrl_leaks"] for v in mode_out["suites"].values()),
                "all_suites_errors_total": sum(v["n_err"] for v in mode_out["suites"].values()),
            }
            if "mmar" in mode_out["suites"]:
                ms = mode_out["suites"]["mmar"]
                mode_out["mmar_acoustic_preservation"] = {
                    "scope_note": "Native AudioLLM acoustic-reasoning preservation only; isolated from pure-speech interactive average.",
                    "latency_scope": "raw_audio_llm_only",
                    "first_play_p50_s": ms["first_play_p50_s"], "first_play_p90_s": ms["first_play_p90_s"],
                    **{k: ms[k] for k in ("n_expected", "n_missing", "n_err", "n_done", "n_empty_spoken", *_LIMIT_KEYS,
                                          "ctrl_leaks", "det_acc_pct", "det_acc_done_pct", "judge_acc_pct",
                                          "think_tok_p50") if k in ms},
                }
            summary["modes"][mode] = mode_out
    summary["complete"], summary["incomplete"] = not incomplete, incomplete
    return summary


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score TWS Suite v2 public benchmark runs.")
    p.add_argument("--manifest", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--suites", default=",".join(PUBLIC_SUITES))
    p.add_argument("--modes", default="no_think,native,think_first,speak_first")
    p.add_argument("--out", required=True)
    p.add_argument("--limit-per-suite", type=int, default=0,
                   help="Score the first N items of each suite (match the runner's --limit-per-suite)")
    p.add_argument("--allow-incomplete", action="store_true",
                   help="Exit 0 even when items have no record or no judge verdict (the summary still says so)")
    p.add_argument("--no-judge", action="store_true", help="Deterministic + system metrics only (fully offline)")
    p.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    p.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--judge-cache", default="./judge_cache.json")
    p.add_argument("--judge-concurrency", type=int, default=16)
    p.add_argument("--judge-bba-mmar", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    judge = None if args.no_judge else CachedJudge(
        Path(args.judge_cache), base_url=args.judge_base_url, model=args.judge_model,
        api_key=os.environ.get(args.judge_api_key_env, ""), concurrency=args.judge_concurrency,
    )
    summary = asyncio.run(score_suite(
        args.manifest, args.runs_dir, [s.strip() for s in args.suites.split(",") if s.strip()],
        [m.strip() for m in args.modes.split(",") if m.strip()],
        judge=judge, judge_bba_mmar=args.judge_bba_mmar, limit_per_suite=args.limit_per_suite,
    ))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote public benchmark summary to {out_p}")
    if not summary["complete"]:
        print("Summary is incomplete:\n  " + "\n  ".join(summary["incomplete"]))
        if not args.allow_incomplete:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
