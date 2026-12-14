"""Request parity: the pre-release FDB real-time client script against this package's client, on the same samples,
each talking to its own local mock server (mock_realtime_server.py). No network, no real keys.

For every provider and every input it compares what the two clients sent:
  * the WebSocket request (path with ?model=, the Authorization header);
  * every JSON control message, in order (event ids ignored; conversation.item.truncate's audio_end_ms, which depends
    on wall-clock timing, within a tolerance) and where it fell in the audio stream;
  * the input audio frames: count, size and bytes of every frame;
  * pacing: each frame's arrival offset against i x chunk, for both clients, and between the two;
and what they wrote: infer_meta.json (same keys; same values for everything that does not depend on wall-clock
jitter, the rest within a tolerance) and output.wav (same length, same placement within a tolerance).

    python tests/parity/compare_legacy_client.py --legacy-script OLD_SCRIPT.py --data-root FDB_DATA \\
        --items v1_0/synthetic_pause_handling/1 v1_5/user_interruption/1 --work /tmp/parity

FDB_DATA is laid out as <root>/<v1_0|v1_5>/<subset>/<id>/. The legacy script is run with the given Python in isolated
mode (-I) and is not modified: its URL comes from --url, its key from a throwaway key file, and its Fish session-slot
lock directory is redirected into the work directory.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from mock_realtime_server import MockRealtimeServer, client_stream, pacing  # noqa: E402

PROVIDERS = ["openai", "higgs", "fish", "moss", "sophon"]
MODEL = {"openai": "gpt-realtime-2.1", "higgs": "higgs-realtime-1.5", "fish": "realtime-1-mini",
         "moss": "moss-live-1.1-2026-12-03", "sophon": "sophon-realtime-v2-29b"}
RATES = {"openai": (24000, 24000), "higgs": (16000, 24000), "fish": (24000, 24000), "moss": (16000, 24000),
         "sophon": (16000, 24000)}
FAKE_KEY = "parity-fake-key"
TRUNCATE_TOL_MS = 40
TIMING_TOL_S = 0.04
# infer_meta.json values that do not depend on wall-clock jitter
EXACT_META = ("provider", "model", "duration_s", "in_rate", "out_rate", "chunk_ms", "audio_bytes_received",
              "audio_bytes_dropped_after_interrupt", "event_counts", "responses", "responses_cancelled",
              "truncates_sent", "usage", "runs", "run_kinds", "session", "instructions", "reasoning", "attempt",
              "errors")

LEGACY_WRAPPER = r"""
import importlib.util, sys
script, slot_dir = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("legacy_realtime_client", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.FISH_SLOT_DIR = slot_dir  # keep the cross-process lock files out of the shared temp directory
sys.argv = [script] + sys.argv[3:]
mod.main()
"""

NEW_RUNNER = r"""
import json, logging, sys
from pathlib import Path
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
from fish_realtime_interaction_eval.fdb.realtime import run_fdb_realtime
config, setting, roots = json.loads(sys.argv[1]), Path(sys.argv[2]), json.loads(sys.argv[3])
run_fdb_realtime(config, setting, {k: Path(v) for k, v in roots.items()}, None, None)
"""


def _stage(data_root: Path, items: List[str], work: Path) -> Dict[str, Any]:
    """Legacy run tree (<run>/<version>/<subset>/<id>/ with symlinked files) and a data root for the new client."""
    legacy_run, new_data = work / "legacy_run", work / "new_data"
    subsets = []
    for item in items:
        version, sub, sid = item.split("/")
        src = data_root / version / sub / sid
        if not src.is_dir():
            raise SystemExit(f"missing sample {src}")
        dst = legacy_run / version / sub / sid
        dst.mkdir(parents=True, exist_ok=True)
        for f in os.listdir(src):
            if not os.path.lexists(dst / f):
                os.symlink(src / f, dst / f)
        link = new_data / version / sub / sid
        link.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(src, link)
        if f"{version}/{sub}" not in subsets:
            subsets.append(f"{version}/{sub}")
    versions = sorted({s.split("/")[0] for s in subsets})
    return {"legacy_run": legacy_run, "subsets": subsets, "roots": {v: str(new_data / v) for v in versions}}


async def _run_pair(provider: str, args: argparse.Namespace, staged: Dict[str, Any], work: Path) -> Dict[str, Any]:
    pdir = work / provider
    pdir.mkdir(parents=True, exist_ok=True)
    env_keys = pdir / "keys.env"
    env_keys.write_text("".join(f"{v}={FAKE_KEY}\n" for v in ("OPENAI_API_KEY", "HIGGS_API_KEY", "MOSS_API_KEY")))
    raw_key = pdir / "key.raw"
    raw_key.write_text(FAKE_KEY + "\n")
    async with MockRealtimeServer(provider) as old_srv, MockRealtimeServer(provider) as new_srv:
        legacy_cmd = [args.legacy_python, "-I", "-c", LEGACY_WRAPPER, str(args.legacy_script), str(pdir / "slots_legacy"),
                      "--provider", provider, "--model", MODEL[provider], "--url", old_srv.url,
                      "--run-dir", str(pdir / "legacy_tree"),
                      "--subsets", *staged["subsets"], "--concurrency", "3", "--overwrite"]
        if provider != "sophon":
            legacy_cmd += ["--key-file", str(raw_key if provider == "fish" else env_keys)]
        _copy_tree(staged["legacy_run"], pdir / "legacy_tree")
        in_rate, out_rate = RATES[provider]
        fdb = {"runner": "realtime", "provider": provider, "url": new_srv.url, "model": MODEL[provider],
               "in_rate": in_rate, "out_rate": out_rate, "chunk_ms": 20, "concurrency": 3}
        if provider != "sophon":
            fdb["api_key"] = FAKE_KEY
        if provider == "higgs":
            fdb["reasoning"] = "off"
        new_cmd = [args.new_python, "-c", NEW_RUNNER, json.dumps({"setting_id": provider, "fdb": fdb}),
                   str(pdir / "new_setting"), json.dumps(staged["roots"])]
        env = {**os.environ, "PYTHONPATH": str(PACKAGE_ROOT), "FISH_SESSION_SLOT_DIR": str(pdir / "slots_new")}
        with open(pdir / "legacy.log", "w") as lo, open(pdir / "new.log", "w") as no:
            p_old = await asyncio.create_subprocess_exec(*legacy_cmd, stdout=lo, stderr=lo)
            p_new = await asyncio.create_subprocess_exec(*new_cmd, stdout=no, stderr=no, env=env)
            rc_old, rc_new = await asyncio.gather(p_old.wait(), p_new.wait())
        return {"rc_legacy": rc_old, "rc_new": rc_new, "old": old_srv.sessions, "new": new_srv.sessions}


def _copy_tree(src: Path, dst: Path) -> None:
    """A fresh legacy run tree per provider: directories copied, data files symlinked (outputs are written here)."""
    for d, _, files in os.walk(src):
        rel = Path(d).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            link = dst / rel / f
            if not os.path.lexists(link):
                os.symlink(os.readlink(Path(d) / f), link)


def _digest(frames: List[tuple]) -> str:
    return hashlib.sha256(b"".join(f for _, f in frames)).hexdigest()


def _compare_controls(a: List[dict], b: List[dict]) -> Dict[str, Any]:
    issues, trunc = [], []
    if len(a) != len(b):
        issues.append(f"control count {len(a)} vs {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        mx, my = dict(x["msg"]), dict(y["msg"])
        if mx.get("type") == "conversation.item.truncate" and my.get("type") == "conversation.item.truncate":
            ex, ey = mx.pop("audio_end_ms", None), my.pop("audio_end_ms", None)
            trunc.append([ex, ey])
            if ex is None or ey is None or abs(ex - ey) > TRUNCATE_TOL_MS:
                issues.append(f"control {i}: truncate audio_end_ms {ex} vs {ey}")
        if mx != my:
            issues.append(f"control {i}: {json.dumps(mx)[:200]} vs {json.dumps(my)[:200]}")
        if abs(x["frames_before"] - y["frames_before"]) > 3:
            issues.append(f"control {i}: sent after {x['frames_before']} vs {y['frames_before']} audio frames")
    return {"n": [len(a), len(b)], "truncate_audio_end_ms": trunc, "issues": issues}


def _compare_frames(a: List[tuple], b: List[tuple]) -> Dict[str, Any]:
    issues = []
    if len(a) != len(b):
        issues.append(f"frame count {len(a)} vs {len(b)}")
    sizes_a, sizes_b = sorted({len(f) for _, f in a}), sorted({len(f) for _, f in b})
    if sizes_a != sizes_b:
        issues.append(f"frame sizes {sizes_a} vs {sizes_b}")
    differ = [i for i, (x, y) in enumerate(zip(a, b)) if x[1] != y[1]]
    if differ:
        issues.append(f"{len(differ)} frames differ, first at {differ[0]}")
    pa, pb = pacing(a, 0.02), pacing(b, 0.02)
    n = min(len(a), len(b))
    rel = [abs((a[i][0] - a[0][0]) - (b[i][0] - b[0][0])) for i in range(n)] if n else [0.0]
    pace = {"legacy_max_dev_ms": round(pa["max_dev_s"] * 1000, 2), "new_max_dev_ms": round(pb["max_dev_s"] * 1000, 2),
            "legacy_mean_dev_ms": round(pa["mean_dev_s"] * 1000, 3), "new_mean_dev_ms": round(pb["mean_dev_s"] * 1000, 3),
            "max_offset_diff_ms": round(max(rel) * 1000, 2)}
    if max(pa["max_dev_s"], pb["max_dev_s"]) > 0.05:
        issues.append(f"pacing off: {pace}")
    return {"n": [len(a), len(b)], "sizes": sizes_a, "bytes_identical": not differ and len(a) == len(b),
            "pacing": pace, "issues": issues}


def _compare_outputs(old_dir: Path, new_dir: Path, prefix: str) -> Dict[str, Any]:
    issues = []
    mo = json.loads((old_dir / f"{prefix}infer_meta.json").read_text())
    mn = json.loads((new_dir / f"{prefix}infer_meta.json").read_text())
    if list(mo) != list(mn):
        issues.append(f"infer_meta keys {list(mo)} vs {list(mn)}")
    for k in EXACT_META:
        if mo.get(k) != mn.get(k):
            issues.append(f"infer_meta {k}: {json.dumps(mo.get(k))[:150]} vs {json.dumps(mn.get(k))[:150]}")
    for k in ("first_audio_s", "audio_s_placed", "audio_s_received", "audio_s_past_end"):
        if (mo.get(k) is None) != (mn.get(k) is None) or (mo.get(k) is not None and abs(mo[k] - mn[k]) > TIMING_TOL_S):
            issues.append(f"infer_meta {k}: {mo.get(k)} vs {mn.get(k)}")
    if [e["ev"] for e in mo["events"]] != [e["ev"] for e in mn["events"]]:
        issues.append("event sequence differs")
    io, inn = mo["interruptions"], mn["interruptions"]
    if len(io) != len(inn) or any(abs(x["erased_s"] - y["erased_s"]) > TIMING_TOL_S or x["reason"] != y["reason"]
                                  for x, y in zip(io, inn)):
        issues.append(f"interruptions {io} vs {inn}")
    wo, so = sf.read(str(old_dir / f"{prefix}output.wav"), dtype="int16")
    wn, sn = sf.read(str(new_dir / f"{prefix}output.wav"), dtype="int16")
    if so != sn or len(wo) != len(wn):
        issues.append(f"output.wav {len(wo)}@{so} vs {len(wn)}@{sn}")
    nz_o, nz_n = wo != 0, wn != 0
    both, either = int(np.sum(nz_o & nz_n)), int(np.sum(nz_o | nz_n))
    overlap = both / either if either else 1.0
    if overlap < 0.9:
        issues.append(f"output.wav placement overlap {overlap:.3f}")
    return {"meta_keys_identical": list(mo) == list(mn), "output_samples": [len(wo), len(wn)],
            "nonzero_s": [round(int(nz_o.sum()) / so, 3), round(int(nz_n.sum()) / sn, 3)],
            "placement_overlap": round(overlap, 4), "issues": issues}


def compare(provider: str, res: Dict[str, Any], staged: Dict[str, Any], work: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {"rc": [res["rc_legacy"], res["rc_new"]], "sessions": [len(res["old"]), len(res["new"])],
                           "inputs": {}, "issues": []}
    if res["rc_legacy"] or res["rc_new"]:
        out["issues"].append(f"exit codes legacy={res['rc_legacy']} new={res['rc_new']} (see {work / provider}/*.log)")
    new_by = {}
    for s in res["new"]:
        st = client_stream(s, provider)
        new_by[_digest(st["frames"])] = (s, st)
    for s in res["old"]:
        so = client_stream(s, provider)
        h = _digest(so["frames"])
        if h not in new_by:
            out["issues"].append(f"legacy session with audio {h[:12]} has no new-client session with the same audio")
            continue
        sn_sess, sn = new_by.pop(h)
        entry = {"request": {"path": [s.path, sn_sess.path],
                             "authorization_equal": s.headers.get("authorization") == sn_sess.headers.get("authorization")},
                 "controls": _compare_controls(so["controls"], sn["controls"]),
                 "frames": _compare_frames(so["frames"], sn["frames"])}
        issues = entry["controls"]["issues"] + entry["frames"]["issues"]
        if s.path != sn_sess.path or not entry["request"]["authorization_equal"]:
            issues.append("request path or Authorization differs")
        entry["issues"] = issues
        out["inputs"][h[:12]] = entry
    if new_by:
        out["issues"].append(f"{len(new_by)} new-client session(s) without a legacy counterpart")
    pdir = work / provider
    for item in staged["subsets"]:
        version, sub = item.split("/")
        for d in sorted((pdir / "legacy_tree" / version / sub).iterdir()):
            for prefix in ([""] if version == "v1_0" else ["", "clean_"]):
                if not (d / f"{prefix}input.wav").exists():
                    continue
                key = f"{version}/{sub}/{d.name}/{prefix}output"
                new_dir = pdir / "new_setting" / "fdb" / version / sub / d.name
                try:
                    out.setdefault("outputs", {})[key] = _compare_outputs(d, new_dir, prefix)
                except FileNotFoundError as exc:
                    out["issues"].append(f"{key}: {exc}")
    for v in out["inputs"].values():
        out["issues"] += v["issues"]
    for v in out.get("outputs", {}).values():
        out["issues"] += v["issues"]
    return out


async def main_async(args: argparse.Namespace) -> int:
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    staged = _stage(Path(args.data_root).resolve(), args.items, work)
    if args.parallel:
        results = await asyncio.gather(*(_run_pair(p, args, staged, work) for p in args.providers))
    else:  # one provider at a time: the mock servers' arrival times are then not skewed by each other
        results = [await _run_pair(p, args, staged, work) for p in args.providers]
    report = {p: compare(p, r, staged, work) for p, r in zip(args.providers, results)}
    (work / "parity_report.json").write_text(json.dumps(report, indent=1, default=str))
    ok = True
    for p, r in report.items():
        n_in = len(r["inputs"])
        ident = all(v["frames"]["bytes_identical"] for v in r["inputs"].values())
        ctrl = sum(v["controls"]["n"][0] for v in r["inputs"].values())
        pace = max((v["frames"]["pacing"]["max_offset_diff_ms"] for v in r["inputs"].values()), default=0)
        print(f"{p:7s} sessions={r['sessions']} inputs={n_in} control_msgs={ctrl} frames_identical={ident} "
              f"max_pacing_diff_ms={pace} issues={len(r['issues'])}")
        for i in r["issues"]:
            print("   -", i)
        ok &= not r["issues"]
    print(f"report: {work / 'parity_report.json'}")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--legacy-script", required=True, type=Path)
    ap.add_argument("--legacy-python", default=sys.executable)
    ap.add_argument("--new-python", default=sys.executable)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--items", nargs="+", required=True, help="samples as <version>/<subset>/<id>")
    ap.add_argument("--providers", nargs="+", default=PROVIDERS, choices=PROVIDERS)
    ap.add_argument("--work", required=True)
    ap.add_argument("--parallel", action="store_true", help="all providers at once (faster; pacing less precise)")
    sys.exit(asyncio.run(main_async(ap.parse_args())))


if __name__ == "__main__":
    main()
