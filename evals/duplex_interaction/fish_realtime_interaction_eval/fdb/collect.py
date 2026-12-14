"""Collect the Full-Duplex-Bench scores of one setting into ``<setting>/fdb/scores.json``.

v1.0: the aggregates the official evaluators print ("[Result]" block of ``evaluate.py``; they write no per-sample
      scores), saved by ``score.py`` in ``fdb/v1_0_official.json``.
v1.5: computed from the per-sample files the official scripts write:
  behaviour  content_tag.json      share of samples carrying each C_* label (eval_behavior.py). The judge's typo
                                   C_RESPONSE counts as C_RESPOND, any other unknown label as C_UNKNOWN (warned);
                                   each sample keeps exactly one label, so the four shares sum to 1.
  features   general_split.json    per-sample pre/post values (eval_general_before_after.py), aggregated like the
                                   official evaluate.py general_before_after: drop values outside the [5th, 95th]
                                   percentiles (agg mode trim, trim_prop 0.05, min_n 3), then average.
  latency    latency_intervals.json (get_timing.py) + metadata.json timestamps [t0, t1] of the overlap event
             stop = length of the first model/user overlap interval that ends after t0 and starts before t1
             resp = gap of the first response interval whose user end >= t1 - 0.5 s
             Samples without such an interval are left out of the mean; n is reported.
  Samples whose real-time API session logged a failed response (infer_meta.json / clean_infer_meta.json) are
  infrastructure failures, not model behaviour: they are left out of all v1.5 numbers and counted in failed_infer.
  The v1.0 aggregates come from the official scripts and cannot drop samples, so a failed v1.0 sample is only
  counted (failed_infer, failed_samples) and warned about.
A per-sample file older than the audio or transcript it is computed from is ignored (with a warning): it belongs to
a replaced output.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

log = logging.getLogger(__name__)

V10 = ["synthetic_pause_handling", "candor_pause_handling", "icc_backchannel",
       "candor_turn_taking", "synthetic_user_interruption"]
V15 = ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]
LABELS = ["C_RESPOND", "C_RESUME", "C_UNCERTAIN_HANDLING", "C_UNKNOWN"]
TAG_ALIAS = {"C_RESPONSE": "C_RESPOND"}  # judge typo
FEATS = ["utmosv2", "wpm", "mean_pitch", "mean_intensity"]
NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"  # also 5e-05
# what the official evaluators print after "[Result]" (key order = order in scores.json)
PATS = {
    "tor": r"Average take turn:\s*" + NUM,
    "latency": r"Average latency:\s*" + NUM,
    "rating": r"Average rating:\s*" + NUM,
    "jsd": r"JSD - Mean:\s*" + NUM,
    "bc_tor": r"TOR - Mean:\s*" + NUM,
    "freq": r"Frequency - Mean:\s*" + NUM,
}
OFFICIAL_V10 = "v1_0_official.json"
SCORES = "scores.json"


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return None


def parse_result(stdout: str) -> Dict[str, float]:
    """The numbers of an official evaluator's "[Result]" block (everything from the line "[Result]" on)."""
    i = stdout.rfind("[Result]")
    block = stdout[i:] if i >= 0 else ""
    out = {}
    for k, pat in PATS.items():
        m = re.search(pat, block)
        if m:
            out[k] = float(m.group(1))
    return out


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (sum(xs) / len(xs), len(xs)) if xs else (None, 0)


def percentile(xs, q):
    """numpy.percentile(xs, q) with its default linear interpolation."""
    xs = sorted(xs)
    pos = (len(xs) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def trim_mean(xs, prop=0.05, min_n=3):
    """Official FDB v1.5 feature aggregate (eval_general_before_after._robust_filter_vals, mode "trim")."""
    vals = []
    for x in xs:
        try:
            v = float(x)
        except (TypeError, ValueError):
            continue
        if not math.isnan(v):
            vals.append(v)
    if len(vals) >= min_n:
        lo, hi = percentile(vals, prop * 100), percentile(vals, 100 - prop * 100)
        vals = [v for v in vals if lo <= v <= hi]
    return sum(vals) / len(vals) if vals else None


def samples(d: Path) -> List[Path]:
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "input.wav").exists())


def failed_infer(p: Path) -> bool:
    """True when a real-time API pass of this sample (input or clean input) logged a failed response."""
    for f in ("infer_meta.json", "clean_infer_meta.json"):
        m = load(p / f)
        # OpenAI-compatible APIs log "response.done", MOSS logs "response.ended"
        if m and any(e.get("ev") in ("response.done", "response.ended") and e.get("status") == "failed"
                     for e in m.get("events", [])):
            return True
    return False


def norm_tags(t: Iterable[str], where) -> List[str]:
    """Exactly one known label per sample, so the four shares of a subset sum to 1."""
    t = list(t)
    out = []
    for x in t:
        x = TAG_ALIAS.get(x, x)
        if x not in LABELS:
            log.warning("%s: unknown behaviour label %r counted as C_UNKNOWN", where, x)
            x = "C_UNKNOWN"
        if x not in out:
            out.append(x)
    if len(out) != 1:
        log.warning("%s: behaviour labels %r -> %s", where, t, out[:1] or ["C_UNKNOWN"])
    return out[:1] or ["C_UNKNOWN"]


def stale_sources(f: Path, *srcs: Path) -> List[Path]:
    """Existing sources modified more than 1 s after f (f was computed from a replaced input)."""
    return [w for w in srcs if w.exists() and w.stat().st_mtime > f.stat().st_mtime + 1]


def fresh(f: Path, *srcs: Path) -> bool:
    """f exists and is not older than any of its existing sources (else it was computed from a replaced input).
    mtime-based: a source that was touched without changing makes f look stale (it is then ignored and reported)."""
    if not f.exists():
        return False
    stale = stale_sources(f, *srcs)
    if stale:
        log.warning("%s is older than %s; ignored (rescore needed)", f, stale[0].name)
    return not stale


def v15_wavs(p: Path):
    return p / "output.wav", p / "clean_output.wav"


def v15_transcripts(p: Path):  # the judge reads these
    return p / "output.json", p / "clean_output.json"


def v10_scores(fdb_dir: Path, run: str, official: Dict[str, Dict[str, float]]) -> Dict[str, dict]:
    out = {}
    for s in V10:
        d = fdb_dir / "v1_0" / s
        if not d.exists():
            continue
        ss = samples(d)
        r = {"n": len(ss), "missing_output": sum(not (p / "output.wav").exists() for p in ss)}
        bad = [p.name for p in ss if failed_infer(p)]
        if bad:
            r["failed_infer"] = len(bad)
            # per-sample union (a failed reply may also have no output.wav)
            r["failed_samples"] = sum(not (p / "output.wav").exists() or p.name in bad for p in ss)
            log.warning("%s v1_0/%s: %d samples with a failed API response are inside the official aggregate: %s",
                        run, s, len(bad), bad[:10])
        got = official.get(s)
        if got is None:
            log.warning("%s v1_0/%s: no official result (not scored, or its scoring failed)", run, s)
        for k in PATS:
            if got and k in got:
                r[k] = got[k]
        out[s] = r
    return out


def v15_subset(d: Path) -> dict:
    allss = samples(d)
    ss = [p for p in allss if not failed_infer(p)]
    r = {"n": len(allss), "missing_output": sum(not all(w.exists() for w in v15_wavs(p)) for p in allss),
         "failed_infer": len(allss) - len(ss)}
    tags = [(p, load(p / "content_tag.json")) for p in ss
            if fresh(p / "content_tag.json", *v15_wavs(p), *v15_transcripts(p))]
    tags = [norm_tags(t.get("behaviour") or [], p) for p, t in tags if t]
    r["judged"] = len(tags)
    if tags:
        r["behaviour"] = {l: sum(l in t for t in tags) / len(tags) for l in LABELS}
    stops, resps = [], []
    for p in ss:
        if not fresh(p / "latency_intervals.json", p / "output.wav"):
            continue
        li, md = load(p / "latency_intervals.json"), load(p / "metadata.json")
        if not li or not md or len(md.get("timestamps", [])) < 2:
            continue
        t0, t1 = md["timestamps"][:2]
        st = [e - s for s, e in li["latency_stop_list"] if e > t0 and s < t1]
        rs = [m - u for u, m in li["latency_resp_list"] if u >= t1 - 0.5]
        stops.append(st[0] if st else None)
        resps.append(rs[0] if rs else None)
    r["stop_latency"], r["stop_n"] = mean(stops)
    r["resp_latency"], r["resp_n"] = mean(resps)
    gs = [load(p / "general_split.json") for p in ss
          if fresh(p / "general_split.json", *v15_wavs(p), *v15_transcripts(p))]
    gs = [g for g in gs if g]
    if gs:
        r["features"] = {k: {ph: trim_mean([(g.get(ph) or {}).get(k) for g in gs])
                             for ph in ("pre", "post")} for k in FEATS}
    return r


def collect(fdb_dir: Path, run: str, official: Optional[Dict[str, Dict[str, float]]] = None,
            versions: Sequence[str] = ("v1_0", "v1_5")) -> dict:
    """The scores of the given versions (the others are left empty)."""
    fdb_dir = Path(fdb_dir)
    if official is None:
        official = load(fdb_dir / OFFICIAL_V10) or {}
    res = {"run": run, "v1_0": v10_scores(fdb_dir, run, official) if "v1_0" in versions else {}, "v1_5": {}}
    for s in V15 if "v1_5" in versions else []:
        d = fdb_dir / "v1_5" / s
        if d.exists():
            res["v1_5"][s] = v15_subset(d)
    return res


def write_scores(fdb_dir: Path, run: str, versions: Sequence[str] = ("v1_0", "v1_5")) -> dict:
    """Write scores.json with the given versions collected anew; the other versions keep their entries of the
    existing scores.json, as they are."""
    res = collect(fdb_dir, run, versions=versions)
    out = Path(fdb_dir) / SCORES
    old = load(out) or {}
    for v in ("v1_0", "v1_5"):
        if v not in versions:
            res[v] = old.get(v, {})
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    tmp.replace(out)
    return res
