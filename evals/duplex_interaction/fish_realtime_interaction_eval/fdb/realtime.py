"""Full-Duplex-Bench v1.0 / v1.5 through real-time APIs and self-hosted real-time servers.

For every sample and every input (``input.wav``; for v1.5 also ``clean_input.wav``) one fresh WebSocket session
streams the input in 20 ms chunks on a wall clock, with the API's own server-side turn detection, and records the
reply on the input's timeline (see ``clients.timeline``). Per sample the run tree holds

    <setting>/fdb/<v1_0|v1_5>/<subset>/<id>/
        <data files>              symlinks to the item's files listed in data/checksums/<bench>.json.gz
        [clean_]output.wav        reply, mono PCM16 at the API's output rate, exactly as long as the input
        [clean_]infer_meta.json   session stats (timings, events, interruptions, server echo of the settings)

On any session failure nothing is written (the partial output is a temp file that is never renamed). Rerunning skips
inputs whose output and infer_meta.json exist, so it retries only the failed ones.

Config (``fdb:`` section of a model config; strings may use ``${ENV}``)::

    runner: realtime
    provider: openai | higgs | fish | moss | sophon
    url: wss://...                  # opened as {url}?model={model}
    model: ...
    api_key: ${...}                 # optional (self-hosted servers); several keys comma-separated, `concurrency` each
    spare_api_key: ${...}           # optional: keys that take over the slots of a key that runs out of credit
    in_rate: 16000                  # PCM16 rate sent to the API
    out_rate: 24000                 # PCM16 rate the API sends back
    chunk_ms: 20
    concurrency: 4                  # sessions per key
    reasoning: 'off'                # Higgs only
    server_label: ...               # optional free text saved in infer_meta.json (self-hosted server mode)
    attempts: 3                     # session attempts per input (busy refusals do not count)
    busy_waits: 30                  # busy / rate-limit refusals tolerated per input
    connect_interval: 0.5           # seconds between session opens

Fish Audio's Realtime API: all sessions together, over every process on the machine, never exceed 10 (lock files in
``$FISH_SESSION_SLOT_DIR``, default ``<temp dir>/fdb_fish_session_slots_<uid>``; Cekura's Fish runs take them too).
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import logging
import os
import random
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import soundfile as sf

from fish_realtime_interaction_eval.clients import (
    PROVIDERS,
    FatalRunError,
    Pacer,
    QuotaExhausted,
    SessionError,
    SessionSettings,
    run_session,
)
from fish_realtime_interaction_eval.config import expand
from fish_realtime_interaction_eval.data import item_files, link_item

log = logging.getLogger(__name__)

SUBSETS = {
    "v1_0": ["icc_backchannel", "synthetic_pause_handling", "synthetic_user_interruption",
             "candor_pause_handling", "candor_turn_taking"],
    "v1_5": ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"],
}
PREFIXES = {"v1_0": [""], "v1_5": ["", "clean_"]}  # v1.5: the noisy input and its clean counterpart

# Fish Audio's Realtime API: at most 10 sessions in total, summed over every process. The per-run check covers one
# process; every Fish session also holds one of 10 lock files on this machine, which covers several processes.
FISH_MAX_SESSIONS = 10
FISH_SLOT_DIR = (os.environ.get("FISH_SESSION_SLOT_DIR")
                 or os.path.join(tempfile.gettempdir(), f"fdb_fish_session_slots_{os.getuid()}"))

_OPTIONS = {"runner", "provider", "url", "model", "api_key", "spare_api_key", "in_rate", "out_rate", "chunk_ms",
            "concurrency", "reasoning", "server_label", "attempts", "busy_waits", "connect_interval"}


# --------------------------------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------------------------------
def _keys(value: Any, prefix: str) -> List[Tuple[str, str]]:
    """Comma-separated keys -> [(name, key)]; names (never the keys) appear in logs."""
    keys = [k.strip() for k in str(value or "").split(",") if k.strip()]
    return [(f"{prefix}{i + 1}", k) for i, k in enumerate(keys)]


def realtime_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and expand a model config's ``fdb`` section for the real-time runner."""
    raw = config["fdb"]
    unknown = sorted(set(raw) - _OPTIONS)
    if unknown:
        raise ValueError(f"unknown fdb option(s) for the realtime runner: {unknown}")
    sec = expand(raw)
    provider = sec.get("provider")
    if provider not in PROVIDERS:
        raise ValueError(f"fdb.provider must be one of {sorted(PROVIDERS)}, got {provider!r}")
    for k in ("url", "model", "in_rate", "out_rate"):
        if not sec.get(k):
            raise ValueError(f"fdb.{k} is required")
    reasoning = sec.get("reasoning")
    if provider == "higgs" and reasoning not in ("on", "off"):
        raise ValueError("fdb.reasoning must be 'on' or 'off' for Higgs")
    session = SessionSettings(provider=provider, url=str(sec["url"]), model=str(sec["model"]),
                              in_rate=int(sec["in_rate"]), out_rate=int(sec["out_rate"]),
                              chunk_ms=int(sec.get("chunk_ms", 20)),
                              reasoning=reasoning if provider == "higgs" else None)
    if provider == "openai" and (session.in_rate, session.out_rate) != (24000, 24000):
        raise ValueError("OpenAI Realtime audio/pcm is 24 kHz only")
    active = _keys(sec.get("api_key"), "key")
    spare = _keys(sec.get("spare_api_key"), "spare")
    if not active:
        active = [("nokey", "")]  # self-hosted endpoint without auth: one slot pool
    concurrency = int(sec.get("concurrency", 3))
    if provider == "fish" and concurrency * len(active) > FISH_MAX_SESSIONS:
        raise SystemExit(f"fish: at most {FISH_MAX_SESSIONS} Fish sessions in total (all processes together); "
                         f"concurrency {concurrency} x {len(active)} key(s) is more")
    return {"session": session, "active": active, "spare": spare, "concurrency": concurrency,
            "server_label": sec.get("server_label"), "attempts": int(sec.get("attempts", 3)),
            "busy_waits": int(sec.get("busy_waits", 30)), "connect_interval": float(sec.get("connect_interval", 0.5))}


# --------------------------------------------------------------------------------------------------------------
# Run tree
# --------------------------------------------------------------------------------------------------------------
def _ids(subset_dir: Path) -> List[str]:
    return sorted((d for d in os.listdir(subset_dir) if (subset_dir / d).is_dir()), key=lambda x: (len(x), x))


def build_run_tree(setting_dir: Path, roots: Dict[str, Path], subsets: Optional[Sequence[str]],
                   limit: Optional[int]) -> List[Tuple[Path, Path]]:
    """Mirror <root>/<subset>/<id>/ under <setting>/fdb/<version>/ with symlinks to the item's data files (only those
    the checksum file lists); return the (input, output) jobs whose output is not complete yet."""
    if subsets:
        known = {s for v in SUBSETS.values() for s in v}
        unknown = sorted(set(subsets) - known)
        if unknown:
            raise SystemExit(f"unknown FDB subset(s) {unknown}; known: {sorted(known)}")
    jobs = []
    for version in ("v1_0", "v1_5"):
        if version not in roots:
            continue
        for sub in SUBSETS[version]:
            if subsets and sub not in subsets:
                continue
            src = Path(roots[version]) / sub
            if not src.is_dir():
                log.warning("missing subset dir %s: skipped", src)
                continue
            bench = f"fdb_{version}"
            found = _ids(src)
            ids = [i for i in found if item_files(bench, sub, i)]
            if len(ids) < len(found):
                log.warning("%s: %d directories the checksum file does not list: skipped", src, len(found) - len(ids))
            for i in ids[:limit]:
                dst = setting_dir / "fdb" / version / sub / i
                dst.mkdir(parents=True, exist_ok=True)
                link_item(bench, sub, i, Path(os.path.abspath(src / i)), dst)
                for p in PREFIXES[version]:
                    inp, out = dst / f"{p}input.wav", dst / f"{p}output.wav"
                    if not inp.exists():
                        log.warning("missing %s", inp)
                        continue
                    stale = out.with_name(out.name + ".tmp")
                    if stale.exists():
                        stale.unlink()
                    if out.exists() and _meta_path(out).exists():
                        continue
                    jobs.append((inp, out))
    return jobs


def _meta_path(out_path: Path) -> Path:
    return out_path.with_name(out_path.name.replace("output.wav", "infer_meta.json"))


# --------------------------------------------------------------------------------------------------------------
# Session slots
# --------------------------------------------------------------------------------------------------------------
class KeyPool:
    """Session slots: `per_key` per live key. A key out of credit is retired and its slots go to the next spare."""

    def __init__(self, active: List[tuple], spare: List[tuple], per_key: int) -> None:
        self.q: asyncio.Queue = asyncio.Queue()
        self.spare = list(spare)
        self.per_key = per_key
        self.dead: set = set()
        self.live = {name for name, _ in active}
        for item in active:
            for _ in range(per_key):
                self.q.put_nowait(item)

    async def get(self) -> Optional[tuple]:
        while True:
            if not self.live:
                return None
            item = await self.q.get()
            if item is None:  # every key is out of credit: pass the news on to the next waiter
                self.q.put_nowait(None)
                return None
            if item[0] not in self.dead:
                return item

    def put(self, item: tuple) -> None:
        if item[0] not in self.dead:
            self.q.put_nowait(item)

    def retire(self, item: tuple) -> None:
        if item[0] in self.dead:
            return
        self.dead.add(item[0])
        self.live.discard(item[0])
        if self.spare:
            nxt = self.spare.pop(0)
            self.live.add(nxt[0])
            log.warning("[KEY] %s out of credit -> its slots move to %s", item[0], nxt[0])
            for _ in range(self.per_key):
                self.q.put_nowait(nxt)
        else:
            log.warning("[KEY] %s out of credit, no spare key left; live keys: %s", item[0], sorted(self.live))
            if not self.live:
                self.q.put_nowait(None)


class SessionSlots:
    """Cross-process session cap: a job holds an exclusive flock on one of n lock files while it runs.
    flock locks belong to the open file description, so two jobs of one process also exclude each other, and a
    killed process releases its slots automatically."""

    def __init__(self, n: int, d: str):
        os.makedirs(d, mode=0o700, exist_ok=True)
        self.paths = [os.path.join(d, f"slot{i}.lock") for i in range(n)]

    def try_acquire(self) -> Optional[int]:
        for p in self.paths:
            fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                os.close(fd)
        return None

    async def acquire(self) -> int:
        while True:
            fd = self.try_acquire()
            if fd is not None:
                return fd
            await asyncio.sleep(1.0)

    def acquire_blocking(self) -> int:
        while True:
            fd = self.try_acquire()
            if fd is not None:
                return fd
            time.sleep(1.0)

    def release(self, fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# --------------------------------------------------------------------------------------------------------------
# One input
# --------------------------------------------------------------------------------------------------------------
async def process(run: Dict[str, Any], in_path: Path, out_path: Path, keys: KeyPool, pacer: Pacer,
                  stats: Dict[str, int], stop: List[str]) -> None:
    s: SessionSettings = run["session"]
    meta_path = _meta_path(out_path)
    last = ""
    attempt = 0
    waits = 0
    while attempt < run["attempts"]:
        if stop:
            return
        item = await keys.get()
        if item is None:
            stop.append("all keys out of credit")
            log.error("[ERROR] %s no API key with credit left", out_path)
            stats["error"] += 1
            return
        key_name, key = item
        t_start = time.monotonic()
        retired = False
        try:
            log.info("[START] %s attempt=%d key=%s", out_path, attempt + 1, key_name)
            buf, meta = await run_session(s, key, in_path, pacer)
        except FatalRunError as exc:
            stop.append(str(exc))
            log.error("[ERROR] %s FATAL (run stops): %s", out_path, exc)
            stats["error"] += 1
            return
        except QuotaExhausted as exc:
            retired = True
            keys.retire(item)
            log.warning("[RETRY] %s key %s out of credit: %s", out_path, key_name, str(exc)[:200])
            continue
        except Exception as exc:  # noqa: BLE001 - every session failure is retried, then reported
            last = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, SessionError) and exc.busy and waits < run["busy_waits"]:
                waits += 1
                log.info("[WAIT] %s server busy (%d/%d): %s", out_path, waits, run["busy_waits"], last[:200])
                await asyncio.sleep(10 + random.random() * 10)
                continue
            if not isinstance(exc, SessionError):
                last += " | " + traceback.format_exc(limit=3).replace("\n", " / ")
            attempt += 1
            log.warning("[RETRY] %s attempt=%d/%d: %s", out_path, attempt, run["attempts"], last)
            if attempt < run["attempts"]:
                await asyncio.sleep(min(60, 5 * 2 ** (attempt - 1)) + random.random() * 3)
            continue
        finally:
            if not retired:
                keys.put(item)
        attempt += 1
        meta["attempt"] = attempt
        meta["wall_s"] = round(time.monotonic() - t_start, 3)
        meta["instructions"] = "(API default)"
        if run["server_label"]:
            meta["server_label"] = run["server_label"]
        if s.provider == "higgs":
            meta["reasoning"] = s.reasoning
        tmp = out_path.with_name(out_path.name + ".tmp")
        sf.write(str(tmp), buf, s.out_rate, subtype="PCM_16", format="WAV")
        meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False))
        os.replace(tmp, out_path)
        n_sp = sum(1 for e in meta["events"] if e["ev"] == "speech_started")
        flag = " ZERO_MODEL_AUDIO" if meta["audio_bytes_received"] == 0 else ""
        log.info("[DONE] %s dur=%ss setup=%ss first_audio=%s recv=%ss placed=%ss speech_started=%d interrupts=%d "
                 "errors=%d%s", out_path, meta["duration_s"], meta["setup_s"], meta["first_audio_s"],
                 meta["audio_s_received"], meta["audio_s_placed"], n_sp, len(meta["interruptions"]),
                 len(meta["errors"]), flag)
        stats["done"] += 1
        return
    log.error("[ERROR] %s %s", out_path, last)
    stats["error"] += 1


async def _run_jobs(run: Dict[str, Any], jobs: List[Tuple[Path, Path]]) -> Dict[str, Any]:
    from tqdm import tqdm

    keys = KeyPool(run["active"], run["spare"], run["concurrency"])
    pacer = Pacer(run["connect_interval"])
    stats = {"done": 0, "error": 0}
    stop: List[str] = []
    sem = asyncio.Semaphore(run["concurrency"] * len(run["active"]))
    slots = SessionSlots(FISH_MAX_SESSIONS, FISH_SLOT_DIR) if run["session"].provider == "fish" else None
    bar = tqdm(total=len(jobs), desc=f"fdb {run['session'].provider}", unit="session", disable=not jobs)

    async def one(job: Tuple[Path, Path]) -> None:
        async with sem:
            fd = await slots.acquire() if slots else None
            try:
                await process(run, job[0], job[1], keys, pacer, stats, stop)
            finally:
                if fd is not None:
                    slots.release(fd)
                bar.update(1)

    await asyncio.gather(*(one(j) for j in jobs))
    bar.close()
    return {**stats, "stop": stop}


def run_fdb_realtime(config: Dict[str, Any], setting_dir: Path, roots: Dict[str, Path],
                     subsets: Optional[Sequence[str]] = None, limit: Optional[int] = None) -> Dict[str, Any]:
    """Run every selected FDB input through the configured real-time API; resumable (see module docstring).

    ``roots`` maps "v1_0" / "v1_5" to prepared data roots laid out as <root>/<subset>/<id>/<files>.
    """
    run = realtime_settings(config)
    s: SessionSettings = run["session"]
    setting_dir = Path(setting_dir)
    jobs = build_run_tree(setting_dir, roots, subsets, limit)
    log.info("[RUN] provider=%s model=%s url=%s jobs=%d concurrency=%dx%d keys spare=%d chunk_ms=%d in_rate=%d "
             "out_rate=%d%s", s.provider, s.model, s.url, len(jobs), run["concurrency"], len(run["active"]),
             len(run["spare"]), s.chunk_ms, s.in_rate, s.out_rate,
             f" reasoning={s.reasoning}" if s.provider == "higgs" else "")
    result = asyncio.run(_run_jobs(run, jobs)) if jobs else {"done": 0, "error": 0, "stop": []}
    summary = {"fdb_realtime": config.get("setting_id"), "jobs": len(jobs), "done": result["done"],
               "error": result["error"], "not_run": len(jobs) - result["done"] - result["error"],
               "stop": result["stop"][:1]}
    print(json.dumps(summary), flush=True)
    if result["error"] or result["stop"]:
        raise SystemExit(f"fdb realtime: {result['error']} input(s) failed{' and the run stopped' if result['stop'] else ''}"
                         f"; rerun the same command to retry only those")
    return summary
