"""Offline CPU self-test of the public benchmark scorer's accounting.

Covers, on hand-written records and a scripted loopback judge:
1. answer extraction for multiple choice (the article ``a`` is not choice A);
2. denominators: expected, missing, failed and finished items, and failed runs counted as wrong;
3. replies that ran into the answer budget or had their thinking cut;
4. one run configuration per mode (fingerprint), unmeasured metrics reported as null;
5. the judge: no call for an empty or failed reply, replies validated before they are cached,
   rating parsing, and unscored items reported instead of dropped.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bench.judge import CachedJudge, parse_rating
from bench.metrics import aggregate_server_kv
import bench.score_public_suite as scorer
from bench.score_public_suite import extract_openbookqa_choice, limit_flags, main as score_main, score_suite
from scripts.gen_benchmark_figures import all_suite_totals

SUITES = ["big_bench_audio", "voicebench_openbookqa", "mmar", "audiomc", "voicebench_alpacaeval"]
OPTIONS = "Pick:\nA. cat\nB. dog"


def _manifest(root: Path) -> Path:
    rows = {
        "big_bench_audio": [{"id": f"nav_{i}", "turns": [{"role": "user", "content": "", "audio_path": "a.wav"}],
                             "metadata": {"category": "navigate", "reference": "yes"}} for i in range(4)],
        "voicebench_openbookqa": [{"id": f"obqa_{i}", "audio_path": "a.wav", "prompt": OPTIONS, "reference": "B"}
                                  for i in range(2)],
        "mmar": [{"id": f"mm_{i}", "audio_path": "a.wav", "question": "Sound?", "choices": ["Owl", "Parrot"],
                  "answer": "Parrot"} for i in range(2)],
        "audiomc": [{"id": f"mc_{i}", "turns": [{"role": "user", "audio_path": "a.wav"}],
                     "metadata": {"rubrics": ["names a city", "stays polite"],
                                  "conversation": [{"role": "user", "content": "Where to?"}]}} for i in range(2)],
        "voicebench_alpacaeval": [{"id": f"alp_{i}", "audio_path": "a.wav", "prompt": f"question {i}"}
                                  for i in range(4)],
    }
    groups: dict[str, list] = {"all": []}
    for name, items in rows.items():
        (root / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf-8")
        groups["all"].append({"name": name, "jsonl": str(root / f"{name}.jsonl"), "audio_base": str(root)})
    path = root / "manifest.json"
    path.write_text(json.dumps({"groups": groups}), encoding="utf-8")
    return path


def _write(runs: Path, suite: str, mode: str, key: str, spoken: str = "", *, status: str = "done",
           ended_by: str = "turn_end", closed_by: str | None = "model", fingerprint: str = "f1") -> None:
    path = runs / suite / mode / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "suite": suite, "key": key, "mode": mode, "status": status, "spoken": spoken, "ended_by": ended_by,
        "closed_by": closed_by, "config_meta": {"fingerprint": fingerprint, "pace": "240/320"},
        "first_play_s": 0.4 if spoken else None, "first_substantive_play_s": 0.4 if spoken else None,
        "think_tokens": 12, "overlap_s": 0.0, "client_requests": 2,
        "segments": [{"start": 0.4, "end": 0.9, "is_opening": False}] if spoken else [],
    }), encoding="utf-8")


def check_extraction() -> dict:
    assert extract_openbookqa_choice("The answer is a dog.", OPTIONS) == "B"  # the article, then the option text
    assert extract_openbookqa_choice("The answer is A.", OPTIONS) == "A"
    assert extract_openbookqa_choice("Option (a).", OPTIONS) == "A"
    assert extract_openbookqa_choice("the answer is b", "") == "B"
    assert extract_openbookqa_choice("I think B", "") == "B"
    assert extract_openbookqa_choice("b", "") == "B"
    assert extract_openbookqa_choice("It is C.", "") == "C"
    assert extract_openbookqa_choice("Vitamin B helps bones, so pick the first one.", "") is None
    assert extract_openbookqa_choice("A cat would not do that.", "") is None
    for text, prompt, want in (  # the letter after a colon, in quotes or in emphasis marks
            ("The answer is: B. Dogs bark.", "", "B"), ("The answer is: a dog.", OPTIONS, "B"),
            ('The answer is "B". Dogs bark.', "", "B"), ("The answer is **a**.", "", "A"),
            ("The answer is *a*.", "", "A"), ('The answer is "a".', "", "A"), ("Answer: (c)", "", "C"),
            ("The correct answer is: **B**", "", "B"), ("Option: B", "", "B"), ("answer = d", "", "D"),
            ("Option a is correct.", "", "A"), ("So the choice is a.", "", "A"), ("The choice is a dog.", OPTIONS, "B"),
            ("My choice: a dog.", OPTIONS, "B"), ("The best option: a dog.", OPTIONS, "B"),
            ("There is one option a person has: the dog.", OPTIONS, "B"),
            ("The answer is a because cats purr.", "", "A"),
            ("The answer is a*b.", "", None), ("The answer is a dog.", "", None), ('The answer is "a dog".', OPTIONS, "B")):
        assert extract_openbookqa_choice(text, prompt) == want, (text, extract_openbookqa_choice(text, prompt))
    for text, want in (("[[4]]", 4.0), ("[[0]]", 1.0), ("4", 4.0), ("Rating: 3/5", 3.0), ("[[ 5 ]]", 5.0),
                       ("On a scale of 1 to 5, I rate this 4", None), ("[[7]]", None), ("", None)):
        assert parse_rating(text) == want, (text, parse_rating(text))
    assert limit_flags({"ended_by": "limit", "closed_by": "model"}) == (True, False)
    assert limit_flags({"ended_by": "limit", "closed_by": "limit"}) == (True, True)
    assert limit_flags({"ended_by": "length", "closed_by": "limit"}) == (False, True)  # native: cut while thinking
    assert limit_flags({"ended_by": "length", "closed_by": "model"}) == (True, False)
    assert limit_flags({"ended_by": "turn_end", "closed_by": "model"}) == (False, False)
    return {"extraction": "ok"}


def check_denominators() -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td); manifest, runs = _manifest(root), root / "runs"
        det = ["big_bench_audio", "voicebench_openbookqa", "mmar"]
        _write(runs, "big_bench_audio", "think_first", "nav_0", "Yes.")
        _write(runs, "big_bench_audio", "think_first", "nav_1", "", ended_by="limit")
        _write(runs, "big_bench_audio", "think_first", "nav_2", status="error")
        (runs / "big_bench_audio" / "think_first" / "nav_3.json").write_text("[]")  # no record: counted missing
        _write(runs, "voicebench_openbookqa", "think_first", "obqa_0", "The answer is a dog.")
        _write(runs, "voicebench_openbookqa", "think_first", "obqa_1", "Half an ans", ended_by="limit")
        _write(runs, "mmar", "think_first", "mm_0", "Parrot.", closed_by="limit")
        _write(runs, "mmar", "think_first", "mm_1", "<think>Parrot")
        summary = asyncio.run(score_suite(manifest, runs, det, ["think_first"]))
        md = summary["modes"]["think_first"]
        bba, obqa, mmar = (md["suites"][s] for s in det)
        assert (bba["n_expected"], bba["n_missing"], bba["n_err"], bba["n_done"]) == (4, 1, 1, 2), bba
        assert (bba["det_tot"], bba["det_ok"], bba["det_acc_pct"], bba["det_acc_done_pct"]) == (3, 1, 33.33, 50.0), bba
        assert (bba["n_answer_limit_empty"], bba["n_answer_limit_nonempty"], bba["n_empty_spoken"]) == (1, 0, 1), bba
        assert (obqa["det_acc_pct"], obqa["n_answer_limit_nonempty"], obqa["n_answer_limit_empty"]) == (50.0, 1, 0), obqa
        assert (mmar["n_think_limit_nonempty"], mmar["ctrl_leaks"], mmar["det_acc_pct"]) == (1, 1, 100.0), mmar
        sp, iso = md["speech_interactive_system"], md["mmar_acoustic_preservation"]
        assert (sp["n_expected"], sp["n_missing"], sp["n_done"], sp["errors_total"]) == (6, 1, 4, 1), sp
        assert (sp["n_answer_limit_empty"], sp["n_answer_limit_nonempty"], sp["ctrl_leaks_total"]) == (1, 1, 0), sp
        assert (iso["ctrl_leaks"], iso["n_think_limit_nonempty"], iso["n_err"]) == (1, 1, 0), iso
        # the totals over every suite stand next to the speech-only ones, for a header that counts both
        assert (sp["all_suites_errors_total"], sp["all_suites_ctrl_leaks_total"]) == (1, 1), sp
        assert all_suite_totals(sp) == (1, 1)
        assert all_suite_totals({"errors_total": 4, "ctrl_leaks_total": 2}) == (4, 2)  # a summary written before the split
        # nothing was measured between segments: null, not a perfect zero
        for key in ("rebuffer_turn_rate_all_100ms_pct", "rebuffer_turn_rate_multi_seg_100ms_pct", "gap_all_mean_ms",
                    "rebuffer_stalled_turns_100ms"):
            assert sp[key] is None, (key, sp[key])
        assert summary["complete"] is False and any("big_bench_audio: 1 of 4" in m for m in summary["incomplete"])
        assert md["protocol_meta"]["fingerprint"] == "f1"

        out = root / "summary.json"
        argv = ["--manifest", str(manifest), "--runs-dir", str(runs), "--suites", ",".join(det),
                "--modes", "think_first", "--out", str(out), "--no-judge"]
        try:
            score_main(argv)
        except SystemExit as exc:
            assert exc.code == 1
        else:
            raise AssertionError("an incomplete run must exit non-zero")
        assert json.loads(out.read_text())["complete"] is False
        score_main(argv + ["--allow-incomplete"])
        # a suite that was asked for and has no item in the manifest is not an empty, complete result
        try:
            asyncio.run(score_suite(manifest, runs, ["big_bench_audio", "voicebench_commoneval"], ["think_first"]))
        except SystemExit as exc:
            assert "voicebench_commoneval" in str(exc) and "manifest" in str(exc), exc
        else:
            raise AssertionError("a requested suite without items must stop the scorer")
        # --limit-per-suite scores the runner's first-N subset: nothing is missing then
        limited = asyncio.run(score_suite(manifest, runs, ["big_bench_audio"], ["think_first"], limit_per_suite=3))
        assert limited["complete"] and limited["modes"]["think_first"]["suites"]["big_bench_audio"]["n_expected"] == 3

        _write(runs, "big_bench_audio", "think_first", "nav_3", "Yes.", fingerprint="f2")
        for other in (None, {"status": "done", "spoken": "Yes.", "config_meta": "none recorded"}):
            if other:  # a finished record that names no configuration is another configuration too
                (runs / "big_bench_audio" / "think_first" / "nav_3.json").write_text(json.dumps(other))
            try:
                asyncio.run(score_suite(manifest, runs, det, ["think_first"]))
            except SystemExit as exc:
                assert "more than one run configuration" in str(exc), exc
            else:
                raise AssertionError("two configurations in one mode must not be scored together")
        return {"denominators": "ok"}


def check_server_kv() -> dict:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        counters = {"prefix_cache_hits_tokens": 10.0, "prefix_cache_queries_tokens": 40.0, "items_run": 2, "wall_s": 1.0}
        (root / "server_kv_metrics_think_first_shard0.json").write_text(json.dumps({**counters, "fingerprint": "f1"}))
        (root / "server_kv_metrics_think_first_shard1.json").write_text(json.dumps(counters))  # left by an older run
        (root / "server_kv_metrics_think_first_shard2.json").write_text(json.dumps({**counters, "fingerprint": "f2"}))
        (root / "server_kv_metrics_think_first_shard3.json").write_text("[]")
        mine = aggregate_server_kv(root, "think_first", "f1")
        assert (mine["shards"], mine["items_run"]) == (1, 2), mine  # only the files of this configuration
        assert aggregate_server_kv(root, "think_first", "f9") is None
        assert aggregate_server_kv(root, "think_first")["shards"] == 3  # no configuration asked for: every file
    return {"server_kv": "ok"}


def check_judge() -> dict:
    calls: list[str] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][-1]["content"]
            calls.append(prompt)
            finish = "stop"
            if "names a city" in prompt:
                text = '```json\n{"explanation": "says Paris", "criteria_met": true}\n```'
            elif "stays polite" in prompt:
                text = '{"explanation": "curt", "criteria_met": false}'
            elif "question 0" in prompt:
                text = "[[4]]"
            elif "question 3" in prompt:
                text = "On a scale of 1 to 5, I rate this 4"  # no parsable rating
            else:
                text, finish = "[[5]]", "length"  # cut at the judge's own token limit
            body = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": finish}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifest, runs = _manifest(root), root / "runs"
            _write(runs, "audiomc", "native", "mc_0", "Go to Paris.")
            _write(runs, "audiomc", "native", "mc_1", "")  # empty: every rubric item unmet, no judge call
            _write(runs, "voicebench_alpacaeval", "native", "alp_0", "A good answer.")
            _write(runs, "voicebench_alpacaeval", "native", "alp_1", "")  # empty: rating 1
            _write(runs, "voicebench_alpacaeval", "native", "alp_2", status="error")  # failed run: rating 1
            _write(runs, "voicebench_alpacaeval", "native", "alp_3", "An answer the judge fumbles.")

            def judge() -> CachedJudge:
                return CachedJudge(root / "judge_cache.json", base_url=f"http://127.0.0.1:{srv.server_address[1]}",
                                   model="judge", api_key="k", retry_s=0.0)

            first = judge()
            summary = asyncio.run(score_suite(manifest, runs, ["audiomc", "voicebench_alpacaeval"], ["native"], judge=first))
            mc, alp = (summary["modes"]["native"]["suites"][s] for s in ("audiomc", "voicebench_alpacaeval"))
            assert (mc["audiomc_apr_pct"], mc["audiomc_ars_pct"], mc["judged_n"], mc["n_judge_failed"]) == (0.0, 25.0, 2, 0), mc
            assert mc["n_judge_skipped_empty"] == 1 and sum("Rubric item" in c for c in calls) == 2, calls
            # alp_0 -> 4, alp_1 (empty) -> 1, alp_2 (failed run) -> 1, alp_3 -> no verdict
            assert (alp["rating_mean_5"], alp["judged_n"], alp["n_judge_failed"], alp["n_judge_skipped_empty"]) == (2.0, 3, 1, 2), alp
            assert summary["complete"] is False and any("no judge verdict" in m for m in summary["incomplete"])
            assert not any("question 1" in c or "question 2" in c for c in calls), "empty and failed replies are not judged"
            assert sum("question 3" in c for c in calls) == 4, "an unparsable reply is asked again, then given up"
            cached = json.loads((root / "judge_cache.json").read_text())
            assert sorted(cached.values()) == sorted(['```json\n{"explanation": "says Paris", "criteria_met": true}\n```',
                                                      '{"explanation": "curt", "criteria_met": false}', "[[4]]"]), cached

            # a cached reply that does not parse is asked again; a cut-off reply is never cached
            stale = judge()
            key = next(k for k, v in stale.cache.items() if v == "[[4]]")
            stale.cache[key] = "four, I guess"
            before = len(calls)
            again = asyncio.run(score_suite(manifest, runs, ["voicebench_alpacaeval"], ["native"], judge=stale))
            assert sum("question 0" in c for c in calls[before:]) == 1 and stale.cache[key] == "[[4]]"
            assert again["modes"]["native"]["suites"]["voicebench_alpacaeval"]["rating_mean_5"] == 2.0

            async def cut_off() -> str | None:
                import aiohttp
                async with aiohttp.ClientSession() as http:
                    return await stale.ask(http, "something else entirely", valid=lambda t: parse_rating(t) is not None)

            size = len(stale.cache)
            assert asyncio.run(cut_off()) is None and len(stale.cache) == size

            # verdicts already fetched reach the cache file even when scoring ends by an exception
            _write(runs, "audiomc", "think_first", "mc_0", "Go to Paris.")
            _write(runs, "audiomc", "think_first", "mc_1", "Go to Paris, please.")

            def broken(_dir, mode, _fingerprint):
                if mode == "think_first":
                    raise RuntimeError("the second mode fails")

            late, kept = CachedJudge(root / "late.json", base_url=judge().base_url, model="judge", api_key="k", retry_s=0.0), None
            scorer.aggregate_server_kv, kept = broken, scorer.aggregate_server_kv
            try:
                asyncio.run(score_suite(manifest, runs, ["audiomc"], ["native", "think_first"], judge=late))
            except RuntimeError:
                assert len(json.loads((root / "late.json").read_text())) == 2, "the first mode's verdicts were not saved"
            else:
                raise AssertionError("the scoring was expected to fail in its second mode")
            finally:
                scorer.aggregate_server_kv = kept

            # every mode's configuration is checked before the judge is asked anything
            _write(runs, "audiomc", "think_first", "mc_1", "Go to Paris, please.", fingerprint="f2")
            before = len(calls)
            try:
                asyncio.run(score_suite(manifest, runs, ["audiomc"], ["native", "think_first"],
                                        judge=CachedJudge(root / "fresh.json", base_url=judge().base_url, model="judge",
                                                          api_key="k", retry_s=0.0)))
            except SystemExit as exc:
                assert "more than one run configuration" in str(exc) and len(calls) == before, (exc, calls[before:])
            else:
                raise AssertionError("two configurations in a later mode must stop the scoring")

            # without a key nothing can be judged: every non-empty item is reported, none is dropped
            keyless = CachedJudge(root / "none.json", base_url="http://127.0.0.1:9", model="judge", api_key="")
            lost = asyncio.run(score_suite(manifest, runs, ["voicebench_alpacaeval"], ["native"], judge=keyless))
            assert lost["modes"]["native"]["suites"]["voicebench_alpacaeval"]["n_judge_failed"] == 2 and not lost["complete"]
            return {"judge": "ok", "judge_calls": len(calls)}
    finally:
        srv.shutdown(); srv.server_close()


def main() -> None:
    out = {**check_extraction(), **check_denominators(), **check_server_kv(), **check_judge()}
    print("bench_scorer smoke: ok", out)


if __name__ == "__main__":
    main()
