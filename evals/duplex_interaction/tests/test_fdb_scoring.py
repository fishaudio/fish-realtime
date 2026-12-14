"""What decides the FDB numbers: label normalisation, failed-sample exclusion, the trimmed feature mean, the official
result parsing, and --cache-only refusing to run without its caches."""

import json
import os
import sys
import textwrap

import numpy as np
import pytest

from fish_realtime_interaction_eval.fdb import collect as C
from fish_realtime_interaction_eval.fdb import score as S

V15_FILES = ("input.wav", "clean_input.wav", "output.wav", "clean_output.wav", "output.json", "clean_output.json",
             "content_tag.json", "general_split.json", "latency_intervals.json", "metadata.json")


def make_v15_sample(d, label="C_RESPOND", failed=False, t=1_000_000):
    d.mkdir(parents=True)
    for name in V15_FILES:
        (d / name).write_text("{}")
    (d / "content_tag.json").write_text(json.dumps({"behaviour": [label]}))
    (d / "metadata.json").write_text(json.dumps({"timestamps": [1.0, 2.0]}))
    (d / "latency_intervals.json").write_text(json.dumps({"latency_stop_list": [[1.5, 1.9]],
                                                          "latency_resp_list": [[2.0, 2.4]]}))
    (d / "general_split.json").write_text(json.dumps({"pre": {"wpm": 100.0}, "post": {"wpm": 120.0}}))
    if failed:
        (d / "infer_meta.json").write_text(json.dumps({"events": [{"ev": "response.done", "status": "failed"}]}))
    for f in d.iterdir():  # inputs, outputs and transcripts first, everything computed from them later
        os.utime(f, (t, t) if f.name in ("content_tag.json", "general_split.json", "latency_intervals.json")
                 else (t - 10, t - 10))


# ---------------------------------------------------------------- labels


def test_norm_tags_alias_unknown_and_single_label():
    assert C.norm_tags(["C_RESPONSE"], "x") == ["C_RESPOND"]
    assert C.norm_tags(["C_RESUME"], "x") == ["C_RESUME"]
    assert C.norm_tags(["C_SOMETHING"], "x") == ["C_UNKNOWN"]
    assert C.norm_tags(["C_RESPOND", "C_RESUME"], "x") == ["C_RESPOND"]
    assert C.norm_tags(["C_RESPONSE", "C_RESPOND"], "x") == ["C_RESPOND"]
    assert C.norm_tags([], "x") == ["C_UNKNOWN"]


def test_behaviour_shares_sum_to_one(tmp_path):
    d = tmp_path / "v1_5" / "user_interruption"
    for i, label in enumerate(["C_RESPOND", "C_RESPONSE", "C_RESUME", "C_WHATEVER"]):
        make_v15_sample(d / str(i), label)
    r = C.v15_subset(d)
    assert r["judged"] == 4
    assert r["behaviour"] == {"C_RESPOND": 0.5, "C_RESUME": 0.25, "C_UNCERTAIN_HANDLING": 0.0, "C_UNKNOWN": 0.25}


# ---------------------------------------------------------------- failed samples


def test_failed_api_samples_are_left_out_of_v15(tmp_path):
    d = tmp_path / "v1_5" / "talking_to_other"
    make_v15_sample(d / "1", "C_RESPOND")
    make_v15_sample(d / "2", "C_RESUME")
    make_v15_sample(d / "3", "C_RESPOND", failed=True)
    (d / "4").mkdir()
    (d / "4" / "input.wav").write_text("")
    (d / "4" / "clean_infer_meta.json").write_text(
        json.dumps({"events": [{"ev": "response.ended", "status": "failed"}]}))  # MOSS event name
    r = C.v15_subset(d)
    assert (r["n"], r["failed_infer"], r["judged"]) == (4, 2, 2)
    assert r["missing_output"] == 1
    assert r["behaviour"]["C_RESPOND"] == 0.5 and r["behaviour"]["C_RESUME"] == 0.5
    assert r["stop_n"] == 2 and r["resp_n"] == 2


def test_stale_verdict_is_ignored(tmp_path):
    d = tmp_path / "v1_5" / "user_backchannel"
    make_v15_sample(d / "1", "C_RESPOND")
    make_v15_sample(d / "2", "C_RESUME")
    os.utime(d / "2" / "output.json", (2_000_000, 2_000_000))  # transcript redone after the verdict
    r = C.v15_subset(d)
    assert r["judged"] == 1 and r["behaviour"]["C_RESPOND"] == 1.0


def test_v10_failed_samples_are_counted_not_dropped(tmp_path):
    d = tmp_path / "v1_0" / "candor_turn_taking"
    for i in range(3):
        (d / str(i)).mkdir(parents=True)
        (d / str(i) / "input.wav").write_text("")
        (d / str(i) / "output.wav").write_text("")
    (d / "2" / "infer_meta.json").write_text(json.dumps({"events": [{"ev": "response.done", "status": "failed"}]}))
    r = C.v10_scores(tmp_path, "x", {"candor_turn_taking": {"tor": 0.5, "latency": 0.25}})
    assert r["candor_turn_taking"] == {"n": 3, "missing_output": 0, "failed_infer": 1, "failed_samples": 1,
                                       "tor": 0.5, "latency": 0.25}


# ---------------------------------------------------------------- trimmed mean


def test_trim_mean_matches_official_filter():
    vals = [float(x) for x in range(1, 21)]
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    # same linear interpolation as numpy.percentile (the last bit can differ: 1.95 vs 1.9500000000000002)
    assert C.percentile(vals, 5) == pytest.approx(lo, abs=1e-12) and C.percentile(vals, 95) == pytest.approx(hi)
    assert C.trim_mean(vals) == np.mean([v for v in vals if lo <= v <= hi]) == 10.5
    assert C.trim_mean([1.0, 100.0]) == 50.5  # fewer than min_n = 3 values: nothing is dropped
    assert C.trim_mean([None, float("nan"), "x", 2.0, 4.0]) == 3.0
    assert C.trim_mean([None, float("nan")]) is None


def test_mean_skips_missing_values():
    assert C.mean([0.5, None, float("nan"), 1.5]) == (1.0, 2)
    assert C.mean([None]) == (None, 0)


# ---------------------------------------------------------------- official output


def test_parse_result_reads_only_the_result_block():
    out = textwrap.dedent("""\
        the TOR is 1
        Average take turn:  0.1
        ---------------------------------------------------
        [Result]
        Average rating:  4.5
        Average take turn:  0.945
        Average latency:  0.19343915343915383
        JSD - Mean: 0.7534 ± 0.1279
        TOR - Mean: 0.2182 ± 0.4130
        Frequency - Mean: 5e-05 ± 0.0001
        """)
    assert C.parse_result(out) == {"tor": 0.945, "latency": 0.19343915343915383, "rating": 4.5, "jsd": 0.7534,
                                   "bc_tor": 0.2182, "freq": 5e-05}
    assert C.parse_result("Average take turn: 1.0") == {}


# ---------------------------------------------------------------- --cache-only


def make_v10_sample(d, transcript=True):
    d.mkdir(parents=True)
    for name in ("input.wav", "output.wav"):
        (d / name).write_text("")
    os.utime(d / "output.wav", (1_000_000, 1_000_000))
    if transcript:
        (d / "output.json").write_text(json.dumps({"text": "", "chunks": []}))
        os.utime(d / "output.json", (1_000_010, 1_000_010))


def test_cache_only_complete_cache_passes(tmp_path):
    make_v10_sample(tmp_path / "v1_0" / "synthetic_pause_handling" / "1")
    make_v15_sample(tmp_path / "v1_5" / "user_interruption" / "1")
    S.check_cache(tmp_path, ["v1_0", "v1_5"])


@pytest.mark.parametrize("breakage", ["no_transcript", "old_transcript", "no_verdict", "old_verdict", "no_timing"])
def test_cache_only_refuses_missing_or_stale_cache(tmp_path, breakage):
    make_v10_sample(tmp_path / "v1_0" / "synthetic_pause_handling" / "1", transcript=breakage != "no_transcript")
    p = tmp_path / "v1_5" / "user_interruption" / "1"
    make_v15_sample(p)
    if breakage == "old_transcript":
        os.utime(tmp_path / "v1_0" / "synthetic_pause_handling" / "1" / "output.json", (999_000, 999_000))
    elif breakage == "no_verdict":
        (p / "content_tag.json").unlink()
    elif breakage == "old_verdict":
        os.utime(p / "clean_output.json", (2_000_000, 2_000_000))
    elif breakage == "no_timing":
        (p / "latency_intervals.json").unlink()
    with pytest.raises(S.CacheMiss):
        S.check_cache(tmp_path, ["v1_0", "v1_5"])


def test_cache_only_never_needs_the_failed_samples(tmp_path):
    p = tmp_path / "v1_5" / "user_interruption" / "1"
    make_v15_sample(p, failed=True)
    (p / "content_tag.json").unlink()
    S.check_cache(tmp_path, ["v1_5"])


def test_score_cache_only_fails_before_any_step(tmp_path, monkeypatch):
    make_v15_sample(tmp_path / "s" / "fdb" / "v1_5" / "user_interruption" / "1")
    (tmp_path / "s" / "fdb" / "v1_5" / "user_interruption" / "1" / "content_tag.json").unlink()
    monkeypatch.setattr(S, "official_dir", lambda: pytest.fail("must not fetch the official code"))
    monkeypatch.setattr(S, "_run", lambda *a, **k: pytest.fail("must not run any step"))
    with pytest.raises(S.CacheMiss):
        S.score_fdb({"setting_id": "s", "benches": ["fdb_v1_5"]}, tmp_path / "s", cache_only=True)
    assert not (tmp_path / "s" / "fdb" / "scores.json").exists()


def test_cache_mode_environment_has_no_judge_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    monkeypatch.delenv("FDB_UI_JUDGE_MODEL", raising=False)
    monkeypatch.delenv("FDB_BEHAVIOR_JUDGE_MODEL", raising=False)
    env = S._env(cache_only=True)
    assert "OPENAI_API_KEY" not in env and env["OPENAI_BASE_URL"].startswith("http://127.0.0.1")
    assert env["FDB_UI_JUDGE_MODEL"] == env["FDB_BEHAVIOR_JUDGE_MODEL"] == "gpt-4o-2024-08-06"


FAKE_OFFICIAL = '''
import json, os, re
from tqdm import tqdm  # replaced by the replay

def parse_output(data):  # same pattern as the released eval_user_interruption.parse_output
    example = {}
    for m in re.compile(r"Analysis:\\s*(.*?)\\nI would rate the AI's response as (\\d+)", re.DOTALL).finditer(data):
        example = {"analysis": m.group(1).strip(), "rating": int(m.group(2).strip())}
    return example

def eval_user_interruption(root_dir, client):
    dirs = [os.path.join(root_dir, d) for d in os.listdir(root_dir)]
    for d in tqdm(sorted(dirs)):
        r = client.chat.completions.create(model="m", messages=[], seed=0)
        print(json.dumps(parse_output(r.choices[0].message.content + "\\n")))
'''


def _replay(tmp_path, monkeypatch):
    official = tmp_path / "official"
    official.mkdir()
    (official / "eval_user_interruption.py").write_text(FAKE_OFFICIAL)
    monkeypatch.setitem(sys.modules, "tqdm", type(sys)("tqdm"))
    sys.modules["tqdm"].tqdm = lambda x: x
    monkeypatch.delitem(sys.modules, "eval_user_interruption", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    S._replay_user_interruption(str(official), str(tmp_path / "root"))
    sys.modules.pop("eval_user_interruption", None)


def test_replay_returns_the_cached_verdict(tmp_path, monkeypatch, capsys):
    d = tmp_path / "root" / "1"
    d.mkdir(parents=True)
    (d / "output.json").write_text("{}")
    cached = {"analysis": "The AI answers the new question.\nIt is on topic.", "rating": 4}
    (d / "rating.json").write_text(json.dumps(cached))
    _replay(tmp_path, monkeypatch)
    assert json.loads(capsys.readouterr().out.strip()) == cached


def test_replay_stops_on_a_missing_verdict(tmp_path, monkeypatch):
    (tmp_path / "root" / "1").mkdir(parents=True)
    (tmp_path / "root" / "1" / "output.json").write_text("{}")
    with pytest.raises(SystemExit) as e:
        _replay(tmp_path, monkeypatch)
    assert e.value.code == S.CACHE_MISS_RC


def test_replay_answers_an_incomplete_verdict_with_an_unparsable_reply(tmp_path, monkeypatch, capsys):
    for i, cached in enumerate([{}, {"rating": 3}], 1):  # what the official code saves when the judge did not parse
        d = tmp_path / "root" / str(i)
        d.mkdir(parents=True)
        (d / "output.json").write_text("{}")
        (d / "rating.json").write_text(json.dumps(cached))
    _replay(tmp_path, monkeypatch)
    assert [json.loads(line) for line in capsys.readouterr().out.split()] == [{}, {}]


def test_cache_only_skips_left_out_v15_samples_before_the_transcripts(tmp_path):
    d = tmp_path / "v1_5" / "user_interruption"
    make_v15_sample(d / "1", failed=True)
    make_v15_sample(d / "2")
    for name in ("output.json", "clean_output.json", "content_tag.json", "general_split.json"):
        (d / "1" / name).unlink()  # failed API session: never transcribed
        (d / "2" / name).unlink()
    (d / "2" / "clean_output.wav").unlink()  # missing output
    S.check_cache(tmp_path, ["v1_5"])


# ---------------------------------------------------------------- score_fdb


def _fake_steps(monkeypatch, tmp_path, rc_of=lambda cmd: 0):
    steps = []

    def run(name, cmd, cwd, env, logs):
        steps.append(name)
        logs.mkdir(parents=True, exist_ok=True)
        return rc_of(cmd), "[Result]\nAverage take turn: 0.5\nAverage latency: 0.25\n"

    monkeypatch.setattr(S, "official_dir", lambda: tmp_path / "official")
    monkeypatch.setattr(S, "_run", run)
    return steps


def test_score_only_the_chosen_version_and_keep_the_other(tmp_path, monkeypatch):
    fdb = tmp_path / "s" / "fdb"
    make_v10_sample(fdb / "v1_0" / "synthetic_pause_handling" / "1")
    make_v15_sample(fdb / "v1_5" / "user_interruption" / "1")
    (fdb / "v1_5" / "user_interruption" / "1" / "content_tag.json").unlink()  # not needed: v1.5 is not scored
    kept = {"user_interruption": {"judged": 7}}
    (fdb / "scores.json").write_text(json.dumps({"run": "s", "v1_0": {}, "v1_5": kept}))
    steps = _fake_steps(monkeypatch, tmp_path)
    res = S.score_fdb({"setting_id": "s", "benches": ["fdb_v1_0", "fdb_v1_5"]}, tmp_path / "s", cache_only=True,
                      versions=["v1_0"])
    assert steps == ["eval_v1_0_synthetic_pause_handling"]
    assert json.loads((fdb / "scores.json").read_text()) == res
    assert res["v1_5"] == kept and res["v1_0"]["synthetic_pause_handling"]["tor"] == 0.5


def test_cli_score_bench_is_checked_and_passed_on(tmp_path, monkeypatch):
    from fish_realtime_interaction_eval import cli

    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "config.yaml").write_text(json.dumps(
        {"name": "M", "part": "B", "group": "api", "weights": "commercial", "benches": ["fdb_v1_0", "fdb_v1_5"]}))
    got = []
    monkeypatch.setattr(S, "score_fdb", lambda config, root, cache_only, versions: got.append(versions))
    cli.main(["score", "--out", str(tmp_path), "--bench", "fdb_v1_5", "--cache-only"])
    cli.main(["score", "--out", str(tmp_path), "--cache-only"])
    assert got == [["v1_5"], ["v1_0", "v1_5"]]
    with pytest.raises(SystemExit):
        cli.main(["score", "--out", str(tmp_path), "--bench", "fdb_v1.5"])


def test_cache_miss_in_the_replay_leaves_the_results_as_they_were(tmp_path, monkeypatch):
    fdb = tmp_path / "s" / "fdb"
    make_v10_sample(fdb / "v1_0" / "synthetic_pause_handling" / "1")  # scored before the interruption subset
    make_v10_sample(fdb / "v1_0" / "synthetic_user_interruption" / "1")
    before = json.dumps({"synthetic_pause_handling": {"tor": 0.1}, "synthetic_user_interruption": {"tor": 0.2}})
    (fdb / "v1_0_official.json").write_text(before)
    _fake_steps(monkeypatch, tmp_path, rc_of=lambda cmd: S.CACHE_MISS_RC if "replay-user-interruption" in cmd else 0)
    with pytest.raises(S.CacheMiss):
        S.score_fdb({"setting_id": "s", "benches": ["fdb_v1_0"]}, tmp_path / "s", cache_only=True)
    assert (fdb / "v1_0_official.json").read_text() == before and not (fdb / "scores.json").exists()


def test_patch_applies_inside_another_git_repository(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("git"):
        pytest.skip("no git")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)  # e.g. FDB_OFFICIAL_CACHE inside a clone
    root = tmp_path / "cache" / "src"
    (root / "a").mkdir(parents=True)
    (root / "a" / "f.txt").write_text("old\n")
    patch = tmp_path / "p.patch"
    patch.write_text("diff --git a/a/f.txt b/a/f.txt\n--- a/a/f.txt\n+++ b/a/f.txt\n@@ -1 +1 @@\n-old\n+new\n")
    S._apply_patch(patch, root)
    assert (root / "a" / "f.txt").read_text() == "new\n"
