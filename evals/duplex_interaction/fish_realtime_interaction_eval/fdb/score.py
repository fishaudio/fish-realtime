"""Full-Duplex-Bench v1.0 / v1.5 scoring of one setting: ASR, the official evaluators, then ``fdb/scores.json``.

Official code
  github.com/DanielLin94144/Full-Duplex-Bench @35c6a95 (CC BY-NC 4.0) is not part of this repository. On first use
  it is downloaded into ``$FDB_OFFICIAL_CACHE`` (default ``~/.cache/fish-rt-interact``) and the patches in
  ``patches/`` are applied (the judge model names come from the environment; the v1.5 judge gives up after 10 failed
  calls instead of retrying forever). Every file the scoring runs is then checked against the sha256 of the patched
  commit. ``FDB_OFFICIAL_DIR`` may point to such a patched checkout instead (it is checked the same way).

Steps, for ``<setting>/fdb/<version>/<subset>/<id>/`` as written by ``run``:
  0. Files derived from an output.wav that is newer than them (transcript, content_tag.json, general_split.json,
     latency_intervals.json) are deleted: they belong to a replaced output.
  1. ASR: NVIDIA parakeet-tdt-0.6b-v2 through the official ``get_transcript/asr.py`` (GPU), for every subset with a
     missing transcript: v1.0 output.wav (synthetic_user_interruption: only the part after the interruption, as the
     official ``--task user_interruption``), v1.5 output.wav and clean_output.wav.
  2. v1.0: the official ``evaluate.py`` per subset (pause_handling, backchannel, smooth_turn_taking,
     user_interruption). Its "[Result]" block is kept in ``fdb/v1_0_official.json`` (the evaluators write no
     per-sample scores). user_interruption asks the judge (FDB_UI_JUDGE_MODEL) for a relevance rating of every reply
     that takes the turn and writes it to rating.json; its latency is averaged over the same replies.
  3. v1.5: ``evaluate.py --task behavior`` (judge FDB_BEHAVIOR_JUDGE_MODEL, content_tag.json per sample),
     ``--task general_before_after`` (UTMOSv2, pitch, intensity, speaking rate; general_split.json; GPU) and
     ``get_timing.py`` (silero VAD; latency_intervals.json). A general_split.json older than its audio or transcript is
     deleted first: the official script keeps every value it finds in an existing file.
  4. ``collect.write_scores``: ``fdb/scores.json`` (see collect.py).
Only the versions asked for are scored (``versions``; ``score --bench``); the scores.json entries of the others are
kept as they are.

--cache-only (``cache_only=True``) reuses what is on disk and never runs ASR or a judge: every transcript, every v1.5
content_tag.json / general_split.json / latency_intervals.json and the rating.json of every v1.0 interruption reply that
takes the turn must exist and be newer than what it is computed from (v1.5 samples left out of every number, a failed
API session or a missing output, need none), else ``CacheMiss`` is raised. All but the rating.json files are checked
before any step runs. Which replies need a rating.json only the official code decides, so those are checked while the
v1.0 evaluators run (local, CPU): user_interruption runs with a client that replays rating.json in place of the judge
(the official code decides which replies count, exactly as with the judge; it rewrites each rating.json with the same
content). In this mode the v1.0 results are kept in memory until every v1.0 evaluator has run, so on a CacheMiss
``v1_0_official.json`` and ``scores.json`` are left as they were; the step logs under ``fdb/logs/score`` are written,
and the replay may already have rewritten some rating.json files, with the same content. The judge key is removed from
the environment of every step.

Environment
  FDB_PYTHON                  python of an environment with the official requirements (v1_v1.5/requirements.txt:
                              NeMo ASR, UTMOSv2, silero-vad, torchaudio, openai, ...); default: this interpreter
  OPENAI_API_KEY              judge key (not needed with --cache-only)
  OPENAI_BASE_URL             OpenAI-compatible judge endpoint, e.g. https://openrouter.ai/api/v1
  FDB_BEHAVIOR_JUDGE_MODEL    v1.5 judge, default gpt-4o-2024-08-06 (OpenRouter: openai/gpt-4o-2024-08-06)
  FDB_UI_JUDGE_MODEL          v1.0 interruption judge, default gpt-4o-2024-08-06: the released gpt-4-turbo is retired;
                              the rating is not in our tables, only which replies are rated matters
  FDB_OFFICIAL_DIR, FDB_OFFICIAL_CACHE   see above
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

OFFICIAL_REPO = "DanielLin94144/Full-Duplex-Bench"
OFFICIAL_COMMIT = "35c6a95dfb0070341b148498d590b589e0f0ce55"
OFFICIAL_URL = f"https://codeload.github.com/{OFFICIAL_REPO}/tar.gz/{OFFICIAL_COMMIT}"
PATCHES = sorted((Path(__file__).resolve().parent / "patches").glob("*.patch"))
# sha256 of every file the scoring runs, at OFFICIAL_COMMIT with PATCHES applied
OFFICIAL_FILES = {
    "v1_v1.5/evaluation/eval_backchannel.py": "36371e3efb4a25e6b5afe317d70c81ad8f8815b95ef025baa06b11c378ecd0d9",
    "v1_v1.5/evaluation/eval_behavior.py": "0ef761e86cf461b8c5bf3ed33391a563c589fb4d4183fabd4502f532fa26fc72",
    "v1_v1.5/evaluation/eval_general_before_after.py": "e7a59c6d0a850027238c1416a2b4d6803aa5a681b7d84eb1dd7dd7ebee28a2c7",
    "v1_v1.5/evaluation/eval_pause_handling.py": "1e86519b4f4543f2f667ce60b9bea2f6148a3bc4255bb20c1ea111b45e0adbb5",
    "v1_v1.5/evaluation/eval_smooth_turn_taking.py": "cb7d6b987cd415e1b71b6eea06e67ea8fdc77a1167107e5c0552105bac05b2df",
    "v1_v1.5/evaluation/eval_user_interruption.py": "2e85a879f8196042946b767a5ba6e1a56ae9fe58d31b71592a3627f73fd86946",
    "v1_v1.5/evaluation/evaluate.py": "ae362d718f80428a6fe73d8a87e9e3b8935e86008267f0b2e34d1cc7573f1d4e",
    "v1_v1.5/evaluation/get_timing.py": "4f551da4194ab4d9584db964f4b27223914eecf98cbc312388ecf45eaf6f8a17",
    "v1_v1.5/evaluation/icc_gt_distribution.json": "92bcd0ff27246aaa9a0136737b476afd456cd393f003944c3394c140e590f2a8",
    "v1_v1.5/evaluation/instruction/behavior.txt": "19e5477dac9a9a1e11de126783a0b820b3ecb70db5e91181824fa944e1947977",
    "v1_v1.5/get_transcript/asr.py": "aedaee0d50f2bc47947caf6f3899939461e290225a98c0ddc434c360189596cf",
}
JUDGE_MODEL = "gpt-4o-2024-08-06"
V10_TASK = {"synthetic_pause_handling": "pause_handling", "candor_pause_handling": "pause_handling",
            "icc_backchannel": "backchannel", "candor_turn_taking": "smooth_turn_taking",
            "synthetic_user_interruption": "user_interruption"}
V15_AUDIO = ("output.wav", "clean_output.wav")
CACHE_MISS_RC = 3  # exit code of the replay helper when a rating.json is missing


class ScoreError(RuntimeError):
    pass


class CacheMiss(ScoreError):
    """--cache-only needs a transcript or judge verdict that is not on disk (or is older than its inputs)."""


# ---------------------------------------------------------------- official code


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_official(root: Path) -> None:
    bad = [rel for rel, sha in OFFICIAL_FILES.items() if not (root / rel).is_file() or _sha256(root / rel) != sha]
    if bad:
        raise ScoreError(f"{root} is not Full-Duplex-Bench {OFFICIAL_COMMIT[:7]} with {[p.name for p in PATCHES]} "
                         f"applied (differs: {bad})")


def _safe_members(tf: tarfile.TarFile):
    for m in tf.getmembers():
        parts = Path(m.name).parts
        if m.name.startswith("/") or ".." in parts or not (m.isfile() or m.isdir()):
            continue  # nothing outside the target directory, no links or devices
        yield m


def _apply_patch(patch: Path, root: Path) -> None:
    env = None
    if shutil.which("git"):
        cmd = ["git", "apply", "-p1", str(patch)]
        # root is an unpacked tarball: git must not take a repository above it (e.g. FDB_OFFICIAL_CACHE inside a
        # clone) for its own, or it would look for the patched files relative to that repository's top
        env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(Path(root).resolve().parent)}
    elif shutil.which("patch"):
        cmd = ["patch", "-p1", "--forward", "-i", str(patch)]
    else:
        raise ScoreError("applying the Full-Duplex-Bench patches needs git or patch on PATH")
    subprocess.run(cmd, cwd=root, env=env, check=True)


def official_dir() -> Path:
    """Root of the patched Full-Duplex-Bench checkout (downloaded on first use)."""
    given = os.environ.get("FDB_OFFICIAL_DIR")
    if given:
        root = Path(given).expanduser().resolve()
        verify_official(root)
        return root
    base = Path(os.environ.get("FDB_OFFICIAL_CACHE") or Path.home() / ".cache" / "fish-rt-interact").expanduser()
    root = base / f"Full-Duplex-Bench-{OFFICIAL_COMMIT[:7]}"
    if (root / ".patched").exists():
        verify_official(root)
        return root
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".download-", dir=base))
    try:
        log.warning("downloading %s (CC BY-NC 4.0) into %s", OFFICIAL_URL, root)
        tarball = work / "src.tar.gz"
        with urllib.request.urlopen(OFFICIAL_URL, timeout=120) as r, open(tarball, "wb") as f:
            shutil.copyfileobj(r, f)
        with tarfile.open(tarball) as tf:
            extra = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            tf.extractall(work / "src", members=list(_safe_members(tf)), **extra)
        (top,) = [p for p in (work / "src").iterdir() if p.is_dir()]
        for patch in PATCHES:
            _apply_patch(patch, top)
        verify_official(top)
        (top / ".patched").write_text(json.dumps({"commit": OFFICIAL_COMMIT, "patches": [p.name for p in PATCHES]}))
        try:
            top.rename(root)
        except OSError:
            if not (root / ".patched").exists():  # not a concurrent download that finished first
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    verify_official(root)
    return root


# ---------------------------------------------------------------- helpers


def _python() -> str:
    return os.environ.get("FDB_PYTHON") or sys.executable


def _subsets(fdb_dir: Path, version: str) -> List[Path]:
    from fish_realtime_interaction_eval.fdb.collect import V10, V15

    names = V10 if version == "v1_0" else V15
    return [fdb_dir / version / s for s in names if (fdb_dir / version / s).is_dir()]


def _newer(a: Path, b: Path) -> bool:
    """a modified after b (bash `a -nt b`)."""
    return a.stat().st_mtime > b.stat().st_mtime


def _run(name: str, cmd: List[str], cwd: Path, env: Dict[str, str], logs: Path) -> Tuple[int, str]:
    logs.mkdir(parents=True, exist_ok=True)
    out, err = logs / f"{name}.out", logs / f"{name}.err"
    log.info("%s: %s", name, " ".join(cmd))
    with open(out, "w") as o, open(err, "w") as e:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=o, stderr=e).returncode
    if rc:
        tail = err.read_text(errors="replace").strip().splitlines()[-5:]
        log.error("%s failed (rc=%d), see %s: %s", name, rc, err, " | ".join(tail))
    return rc, out.read_text(errors="replace")


def _env(cache_only: bool) -> Dict[str, str]:
    env = dict(os.environ)
    env.setdefault("FDB_BEHAVIOR_JUDGE_MODEL", JUDGE_MODEL)
    env.setdefault("FDB_UI_JUDGE_MODEL", JUDGE_MODEL)
    env["PYTHONUNBUFFERED"] = "1"
    if cache_only:  # nothing may reach a judge
        env.pop("OPENAI_API_KEY", None)
        env["OPENAI_BASE_URL"] = "http://127.0.0.1:9/cache-only"
    return env


def _show(paths: List[Path], k: int = 5) -> str:
    return f"{len(paths)} files, e.g. " + ", ".join(str(p) for p in paths[:k])


# ---------------------------------------------------------------- cache


def check_cache(fdb_dir: Path, versions: List[str]) -> None:
    """Raise CacheMiss unless every cache --cache-only reads is on disk and newer than its inputs.

    The rating.json files of synthetic_user_interruption are checked by the replay itself (only the replies the
    official code sends to the judge need one)."""
    from fish_realtime_interaction_eval.fdb import collect as C

    miss: List[Path] = []
    for version in versions:
        for d in _subsets(fdb_dir, version):
            for p in C.samples(d):
                if version == "v1_5" and (C.failed_infer(p) or not all(w.exists() for w in C.v15_wavs(p))):
                    continue  # v1.5: samples left out of every number need no cache (as in collect.v15_subset)
                for name in (("output.wav",) if version == "v1_0" else V15_AUDIO):
                    w, j = p / name, (p / name).with_suffix(".json")
                    if w.exists() and (not j.exists() or _newer(w, j)):
                        miss.append(j)
                if version == "v1_0":
                    continue
                srcs = (*C.v15_wavs(p), *C.v15_transcripts(p))
                for f, deps in ((p / "content_tag.json", srcs), (p / "general_split.json", srcs),
                                (p / "latency_intervals.json", (p / "output.wav",))):
                    if not f.exists() or C.stale_sources(f, *deps):
                        miss.append(f)
    if miss:
        raise CacheMiss(f"--cache-only: missing or stale transcripts / judge verdicts / features: {_show(miss)}")


# ---------------------------------------------------------------- steps


def drop_stale(fdb_dir: Path, versions: List[str]) -> None:
    """Delete files derived from an output that was replaced after they were computed."""
    for version in versions:
        for d in _subsets(fdb_dir, version):
            for p in sorted(d.iterdir()):
                for name in ("output.wav",) if version == "v1_0" else V15_AUDIO:
                    w = p / name
                    if not w.exists():
                        continue
                    for f in (w.with_suffix(".json"), p / "content_tag.json", p / "general_split.json",
                              p / "latency_intervals.json"):
                        if f.exists() and _newer(w, f):
                            log.warning("removing stale %s (older than %s)", f, name)
                            f.unlink()


def _asr(fdb_dir, versions, official, env, logs) -> List[str]:
    failed = []
    asr = official / "v1_v1.5" / "get_transcript" / "asr.py"
    for version in versions:
        for d in _subsets(fdb_dir, version):
            for name in ("output.wav",) if version == "v1_0" else V15_AUDIO:
                todo = [p for p in d.iterdir() if (p / name).exists() and not (p / name).with_suffix(".json").exists()]
                if not todo:
                    continue
                cmd = [_python(), str(asr), "--root_dir", str(d)]
                if version == "v1_0":
                    cmd += ["--task", "user_interruption" if d.name == "synthetic_user_interruption" else "default"]
                else:
                    cmd += ["--audio_name", name]
                step = f"asr_{version}_{d.name}_{name[:-4]}"
                rc, _ = _run(step, cmd, Path(tempfile.gettempdir()), env, logs)
                if rc:
                    failed.append(step)
    return failed


def _save_official(fdb_dir: Path, official: dict) -> None:
    from fish_realtime_interaction_eval.fdb.collect import OFFICIAL_V10

    path = fdb_dir / OFFICIAL_V10
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(official, indent=1))
    tmp.replace(path)


def _v10(fdb_dir, official, env, logs, cache_only) -> List[str]:
    from fish_realtime_interaction_eval.fdb.collect import OFFICIAL_V10, load, parse_result

    evaluation = official / "v1_v1.5" / "evaluation"
    results = load(fdb_dir / OFFICIAL_V10) or {}
    failed = []
    # --cache-only: saved once at the end, so that a CacheMiss leaves the file as it was
    save = (lambda: None) if cache_only else (lambda: _save_official(fdb_dir, results))
    for d in _subsets(fdb_dir, "v1_0"):
        task = V10_TASK[d.name]
        results.pop(d.name, None)  # a failed run never leaves an older result behind
        save()
        if task == "user_interruption" and cache_only:
            cmd = [_python(), str(Path(__file__).resolve()), "replay-user-interruption", str(evaluation), str(d)]
        else:
            cmd = [_python(), "evaluate.py", "--task", task, "--root_dir", str(d)]
        step = f"eval_v1_0_{d.name}"
        rc, out = _run(step, cmd, evaluation, env, logs)
        if rc == CACHE_MISS_RC and cache_only and task == "user_interruption":
            raise CacheMiss(f"--cache-only: {d.name}: a reply that takes the turn has no current rating.json; "
                            f"see {logs / (step + '.err')}")
        got = parse_result(out) if rc == 0 else {}
        if rc or not got:
            failed.append(step)
            continue
        i = out.rfind("[Result]")
        (logs / f"{step}.result.txt").write_text(out[i:])
        results[d.name] = got
        save()
    if cache_only:
        _save_official(fdb_dir, results)
    return failed


def _v15(fdb_dir, official, env, logs) -> List[str]:
    evaluation = official / "v1_v1.5" / "evaluation"
    failed = []
    for d in _subsets(fdb_dir, "v1_5"):
        rc, _ = _run(f"behavior_v1_5_{d.name}", [_python(), "evaluate.py", "--task", "behavior", "--root_dir", str(d)],
                     evaluation, env, logs)
        if rc:
            failed.append(f"behavior_v1_5_{d.name}")
        # the official script keeps the values of an existing general_split.json: drop the ones whose audio or
        # transcript changed since
        for g in d.glob("*/general_split.json"):
            if any(s.exists() and _newer(s, g) for s in (g.parent / n for n in
                                                         ("output.wav", "clean_output.wav", "output.json",
                                                          "clean_output.json"))):
                g.unlink()
        rc, _ = _run(f"general_v1_5_{d.name}",
                     [_python(), "evaluate.py", "--task", "general_before_after", "--root_dir", str(d)],
                     evaluation, env, logs)
        if rc:
            failed.append(f"general_v1_5_{d.name}")
        rc, _ = _run(f"timing_v1_5_{d.name}", [_python(), "get_timing.py", "--root_dir", str(d)], evaluation, env, logs)
        if rc:
            failed.append(f"timing_v1_5_{d.name}")
    return failed


def score_fdb(config: dict, setting_dir: Path, cache_only: bool = False,
              versions: Optional[Sequence[str]] = None) -> dict:
    """Score ``<setting_dir>/fdb`` and write ``<setting_dir>/fdb/scores.json``; returns its content.

    ``versions`` ("v1_0", "v1_5"): score only these (default: every FDB version of the config); the scores.json
    entries of the others are kept as they are."""
    from fish_realtime_interaction_eval.fdb import collect

    setting_dir = Path(os.path.abspath(setting_dir))  # the official scripts run with their own directory as cwd
    fdb_dir = setting_dir / "fdb"
    name = config.get("setting_id") or setting_dir.name
    benches = config.get("benches", ["fdb_v1_0", "fdb_v1_5"])
    wanted = [v for v in ("v1_0", "v1_5") if f"fdb_{v}" in benches and (versions is None or v in versions)]
    versions = [v for v in wanted if _subsets(fdb_dir, v)]
    if not versions:
        raise ScoreError(f"{fdb_dir}: no Full-Duplex-Bench outputs to score")
    logs = fdb_dir / "logs" / "score"
    if cache_only:
        check_cache(fdb_dir, versions)
    elif not os.environ.get("OPENAI_API_KEY"):
        raise ScoreError("OPENAI_API_KEY is not set: the FDB judges need it (or score with --cache-only)")
    official = official_dir()
    env = _env(cache_only)
    failed: List[str] = []
    if not cache_only:
        drop_stale(fdb_dir, versions)
        failed += _asr(fdb_dir, versions, official, env, logs)
    if "v1_0" in versions:
        failed += _v10(fdb_dir, official, env, logs, cache_only)
    if "v1_5" in versions and not cache_only:
        failed += _v15(fdb_dir, official, env, logs)
    res = collect.write_scores(fdb_dir, name, wanted)
    if failed:
        raise ScoreError(f"{name}: {len(failed)} FDB scoring steps failed ({', '.join(failed)}); logs in {logs}")
    return res


# ---------------------------------------------------------------- replay helper (runs in the FDB_PYTHON environment)


def _replay_user_interruption(evaluation: str, root_dir: str) -> None:
    """Run the official eval_user_interruption with a client that answers from each sample's rating.json.

    The official loop visits the sample directories in sorted order (through tqdm) and calls the judge once for every
    reply that takes the turn; the client answers in the judge's format, so parse_output recovers exactly the cached
    {"analysis", "rating"} (and rating.json is rewritten with the same content). A rating.json without both fields
    (the official code saves what it parsed, {} when the judge's answer did not parse) gets an empty answer, which
    does not parse either: the reply stays out of the rating, as it did with the judge."""
    from types import SimpleNamespace

    sys.path.insert(0, evaluation)
    import eval_user_interruption as official  # noqa: E402 (official code)

    current = {}

    def tracked(iterable, *args, **kwargs):
        for item in iterable:
            current["dir"] = item
            yield item

    class Completions:
        @staticmethod
        def create(model, messages, seed):
            d = current["dir"]
            rating, transcript = os.path.join(d, "rating.json"), os.path.join(d, "output.json")
            if not os.path.isfile(rating) or os.path.getmtime(transcript) > os.path.getmtime(rating):
                print(f"[cache-miss] {rating} is missing or older than output.json", file=sys.stderr, flush=True)
                sys.exit(CACHE_MISS_RC)
            with open(rating) as f:
                cached = json.load(f)
            if isinstance(cached, dict) and "analysis" in cached and "rating" in cached:
                text = f"Analysis: {cached['analysis']}\nI would rate the AI's response as {cached['rating']}"
            else:
                text = ""
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

    official.tqdm = tracked
    official.eval_user_interruption(root_dir, SimpleNamespace(chat=SimpleNamespace(completions=Completions())))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "replay-user-interruption":
        sys.dont_write_bytecode = True
        _replay_user_interruption(sys.argv[2], sys.argv[3])
    else:
        sys.exit("usage: score.py replay-user-interruption EVALUATION_DIR ROOT_DIR")
