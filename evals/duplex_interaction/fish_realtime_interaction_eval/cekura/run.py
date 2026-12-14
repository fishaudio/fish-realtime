"""Run one model on Cekura turn-taking-bench Track 1 (end of turn, 24 calls, clean condition).

The command is the benchmark's own, with its defaults (wall-clock streaming by the provider adapter, the harness's
default phone-agent prompt, onset readout, the provider's own turn detection):

    turn-taking-bench run --dataset <data> --model s2s:<provider> --config model=<model> --ids <24 ids> --out <out>

The harness opens one provider session at a time (it runs live providers with one worker). Fish Audio sessions count
against the same machine-wide cap of 10 as the FDB runs: the harness starts once it holds as many of their session
slots (fdb/realtime.py) as it opens sessions, and gives them back when it exits.

Output: ``<setting>/cekura/t1/`` (run.json, report.json, report.md, predictions, events, per-call audio artifacts) and
the harness log ``<setting>/cekura/t1.log``. A finished run (report.json for the same call ids, no failed call) is
skipped; an unfinished one is moved aside and redone.

Config (``cekura:`` section of a model config; strings may use ``${ENV}``)::

    provider: openai-realtime | higgs-realtime | fish-online | moss-live | sophon-local
    model: ...                      # passed as --config model=...
    api_key: ${...}                 # handed to the harness in the variable its provider registry reads
    url: ...                        # sophon-local only (the harness reads SOPHON_URL)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fish_realtime_interaction_eval.cekura.harness import ensure_harness, uv_binary
from fish_realtime_interaction_eval.config import expand

log = logging.getLogger(__name__)

# The environment variable each provider's registry entry reads its key from.
KEY_ENV = {"openai-realtime": "OPENAI_API_KEY", "higgs-realtime": "BOSON_API_KEY", "fish-online": "FISH_API_KEY",
           "moss-live": "MOSS_API_KEY", "sophon-local": "SOPHON_DUMMY_KEY"}
_OPTIONS = {"provider", "model", "api_key", "url"}
HARNESS_SESSIONS = 1  # provider sessions the harness keeps open at once


def dataset_dir(data_root: Path) -> Path:
    """The public set's directory (the one holding calls_by_test.json and manifest.json): data_root or a child."""
    root = Path(data_root)
    for d in [root, *sorted(p for p in root.iterdir() if p.is_dir())] if root.is_dir() else []:
        if (d / "calls_by_test.json").is_file() and (d / "manifest.json").is_file():
            return d
    raise SystemExit(f"no Cekura public set (calls_by_test.json + manifest.json) in {root}")


def end_of_turn_ids(ds: Path) -> List[str]:
    return [str(i) for i in json.loads((ds / "calls_by_test.json").read_text())["end_of_turn"]["conversation_ids"]]


def _settings(config: Dict[str, Any]) -> Dict[str, Any]:
    raw = config.get("cekura") or {}
    unknown = sorted(set(raw) - _OPTIONS)
    if unknown:
        raise ValueError(f"unknown cekura option(s): {unknown}")
    sec = expand(raw)
    if sec.get("provider") not in KEY_ENV:
        raise ValueError(f"cekura.provider must be one of {sorted(KEY_ENV)}, got {sec.get('provider')!r}")
    if not sec.get("model"):
        raise ValueError("cekura.model is required")
    return sec


def _finished(out: Path, ids: List[str]) -> bool:
    try:
        run = json.loads((out / "run.json").read_text())
    except (OSError, ValueError):
        return False
    return (out / "report.json").is_file() and not run.get("failures") and [str(i) for i in run.get("ids") or []] == ids


@contextmanager
def _session_slots(provider: str):
    """For Fish Audio: hold HARNESS_SESSIONS of the machine-wide Fish session slots (the FDB runs' lock files)."""
    if provider != "fish-online":
        yield
        return
    from fish_realtime_interaction_eval.fdb import realtime

    slots = realtime.SessionSlots(realtime.FISH_MAX_SESSIONS, realtime.FISH_SLOT_DIR)
    held = []
    try:
        for _ in range(HARNESS_SESSIONS):
            fd = slots.try_acquire()
            if fd is None:
                log.warning("waiting for a free Fish session slot (%d in use, %s)", realtime.FISH_MAX_SESSIONS,
                            realtime.FISH_SLOT_DIR)
                fd = slots.acquire_blocking()
            held.append(fd)
        yield
    finally:
        for fd in held:
            slots.release(fd)


def run_cekura(config: Dict[str, Any], setting_dir: Path, data_root: Path, limit: Optional[int] = None) -> Path:
    sec = _settings(config)
    provider, model = sec["provider"], str(sec["model"])
    ds = dataset_dir(data_root)
    ids = end_of_turn_ids(ds)[:limit]
    out_root = Path(setting_dir) / "cekura"
    out = out_root / "t1"
    if _finished(out, ids):
        print(json.dumps({"cekura": config.get("setting_id"), "t1": "done already"}), flush=True)
        return out
    if out.exists():
        aside = out.with_name(f"t1.unfinished-{time.strftime('%Y%m%dT%H%M%S')}")
        log.warning("moving unfinished %s to %s", out, aside)
        out.rename(aside)
    tb = ensure_harness(data_root=data_root)
    env = dict(os.environ)
    key = str(sec.get("api_key") or "").split(",")[0].strip()
    if provider == "sophon-local":
        env["SOPHON_URL"] = str(sec.get("url") or "ws://127.0.0.1:18100/v1/realtime")
        key = key or "local"  # the gateway has no authentication; the harness wants a non-empty key
    if not key:
        raise SystemExit(f"cekura.api_key is empty for {provider}")
    env[KEY_ENV[provider]] = key
    out_root.mkdir(parents=True, exist_ok=True)
    cmd = [uv_binary(), "run", "--no-sync", "turn-taking-bench", "run", "--dataset", os.path.abspath(ds),
           "--model", f"s2s:{provider}", "--config", f"model={model}", "--ids", ",".join(ids),
           "--out", os.path.abspath(out)]
    log.info("cekura t1: %s (%d calls, one at a time) -> %s", provider, len(ids), out)
    with _session_slots(provider), open(out_root / "t1.log", "w") as logf:
        rc = subprocess.run(cmd, cwd=tb, env=env, stdout=logf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not (out / "report.json").is_file():
        raise SystemExit(f"cekura t1 failed (exit {rc}); see {out_root / 't1.log'}; rerun to redo it")
    print(json.dumps({"cekura": config.get("setting_id"), "t1": str(out)}), flush=True)
    return out
