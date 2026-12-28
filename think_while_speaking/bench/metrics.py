"""Shared simulated playback clock, rebuffering, and vLLM Prometheus KV-cache helpers."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import aiohttp

FIRST_PIECE = 0.15  # shared simulated first-chunk TTS buffer (s) across all modes
CJK_SECONDS = 0.17
OTHER_SECONDS = 0.057

_PROM_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_KV_KEYS = (
    "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total",
    "vllm:gpu_prefix_cache_hits_total", "vllm:gpu_prefix_cache_queries_total",
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
    "vllm:num_preemptions_total", "vllm:request_success_total",
)


def read_json_object(path: Path) -> dict[str, Any] | None:
    """The JSON object stored in ``path``; None when it is missing, unreadable or not an object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def estimate_tokens(text: str) -> int:
    """Lightweight CJK + word token count fallback when no HF tokenizer is loaded."""
    if not text:
        return 0
    return max(1, len(_CJK_RE.findall(text)) + len(_ASCII_WORD_RE.findall(text))) if text.strip() else 0


def count_tokens(text: str, text_tok=None) -> int:
    """Count tokens using a loaded HF tokenizer when available, else ``estimate_tokens``."""
    if not text:
        return 0
    if text_tok is not None and getattr(text_tok, "tokenizer", None) is not None:
        return len(text_tok.tokenize(text))
    return estimate_tokens(text)


class ClientKvAccumulator:
    """Aggregates per-item client SSE ``kv_usage`` with ``<1024`` / ``>=1024`` prompt buckets."""

    def __init__(self) -> None:
        self.items = self.p_sum = self.c_sum = self.unknown = 0
        self.lt_n = self.lt_p = self.lt_c = 0
        self.ge_n = self.ge_p = self.ge_c = 0

    def add(self, ku: dict[str, Any] | None) -> None:
        if not isinstance(ku, dict) or ku.get("total_prompt_tokens") is None:
            return
        pt = int(ku.get("total_prompt_tokens") or 0)
        if pt <= 0:
            return
        if ku.get("total_cached_tokens") is None:  # the server reported no cached-token count
            self.unknown += 1
            return
        ct = int(ku["total_cached_tokens"])
        self.items += 1; self.p_sum += pt; self.c_sum += ct
        if pt < 1024:
            self.lt_n += 1; self.lt_p += pt; self.lt_c += ct
        else:
            self.ge_n += 1; self.ge_p += pt; self.ge_c += ct

    def summary(self) -> dict[str, Any] | None:
        if self.items <= 0:
            return {"items_with_kv_usage": 0, "items_without_cached_count": self.unknown} if self.unknown else None
        return {
            "items_with_kv_usage": self.items, "items_without_cached_count": self.unknown,
            "mean_prompt_tokens": round(self.p_sum / self.items, 1),
            "mean_cached_tokens": round(self.c_sum / self.items, 1),
            "hit_rate_pct": round(100.0 * self.c_sum / self.p_sum, 2) if self.p_sum else None,
            "prompt_lt_1024": {
                "items": self.lt_n,
                "hit_rate_pct": round(100.0 * self.lt_c / self.lt_p, 2) if self.lt_p else None,
            },
            "prompt_ge_1024": {
                "items": self.ge_n,
                "hit_rate_pct": round(100.0 * self.ge_c / self.ge_p, 2) if self.ge_p else None,
            },
        }


def estimate_speech_seconds(text: str) -> float:
    dur = 0.0
    for ch in text or "":
        if not ch.isspace():
            dur += CJK_SECONDS if ("\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff") else OTHER_SECONDS
    return dur


def summarize_usage(records: list[tuple[bool, dict[str, Any]]]) -> dict[str, Any] | None:
    if not records:
        return None
    f_calls = a_calls = p_tot = c_tot = comp_tot = 0
    saw_cached = False
    for is_think, u in records:
        if is_think:
            f_calls += 1
        else:
            a_calls += 1
        p = int(u.get("prompt_tokens") or 0)
        det = u.get("prompt_tokens_details") or {}
        c = det.get("cached_tokens")
        if c is not None:
            saw_cached = True
            c_tot += int(c)
        p_tot += p
        comp_tot += int(u.get("completion_tokens") or 0)
    return {
        "f_usage_calls": f_calls, "a_usage_calls": a_calls,
        "total_prompt_tokens": p_tot, "total_cached_tokens": c_tot if saw_cached else None,
        "total_uncached_prefill_tokens": max(0, p_tot - c_tot) if saw_cached else None,
        "total_completion_tokens": comp_tot,
        "kv_cache_hit_rate": round(c_tot / p_tot, 4) if (p_tot > 0 and saw_cached) else None,
    }


def rebuffer_metrics(segments: list[dict[str, Any]]) -> dict[str, Any]:
    gaps = [round(max(0.0, float(segments[i]["start"]) - float(segments[i - 1]["end"])), 4)
            for i in range(1, len(segments))]
    s10 = [g for g in gaps if g > 0.01]
    s100 = [g for g in gaps if g > 0.10]
    return {
        "transitions": len(gaps), "rebuffer_events": len(s10), "rebuffer_events_100ms": len(s100),
        "rebuffer_gap_total_s": round(sum(s10), 4), "rebuffer_gap_max_s": round(max(gaps), 4) if gaps else 0.0,
        "inter_segment_gaps_s": gaps,
    }


class SimPlaybackSink:
    """Simulated real-time playout sink for ``DualEngine`` matching Suite v2's playback clock."""

    def __init__(self, t0: float) -> None:
        self.t0 = t0
        self.play_cursor = 0.0
        self.segments: list[dict[str, Any]] = []
        self.done_ev = threading.Event()
        self.status = "running"
        self.error = ""
        self._opener_indices: set[int] = set()

    def schedule_state(self, _generation: int) -> tuple[float, int]:
        return max(0.0, self.play_cursor - max(0.0, time.monotonic() - self.t0)), 0

    def submit(self, _generation: int, text: str) -> bool:
        made = max(0.0, time.monotonic() - self.t0)
        prev_end = self.play_cursor if self.segments else None
        p_start = max(self.play_cursor, made + FIRST_PIECE)
        gap = max(0.0, p_start - prev_end) if prev_end is not None else 0.0
        p_end = p_start + estimate_speech_seconds(text)
        self.play_cursor = p_end
        idx = len(self.segments)
        self.segments.append({
            "clause": idx, "is_opening": idx in self._opener_indices, "text": text,
            "made": round(made, 4), "start": round(p_start, 4), "end": round(p_end, 4), "gap_s": round(gap, 4),
        })
        return True

    def mark_opening(self, clause_idx: int) -> None:
        self._opener_indices.add(clause_idx)
        if 0 <= clause_idx < len(self.segments):
            self.segments[clause_idx]["is_opening"] = True

    def model_finished(self, _generation: int, status: str, error: str = "") -> None:
        self.status, self.error = status, error
        self.done_ev.set()

    def lead_seconds(self) -> float: return 0.0
    def committed(self, _generation: int) -> bool: return True


def server_root(engine_url: str) -> str:
    """The server's root URL: ``engine_url`` without a trailing ``/v1`` (or ``/v1/chat/completions``)."""
    base = engine_url.rstrip("/").removesuffix("/chat/completions")
    return base.removesuffix("/v1")


async def scrape_prometheus(http: aiohttp.ClientSession, engine_url: str) -> dict[str, float] | None:
    base = server_root(engine_url)
    try:
        async with http.get(f"{base}/metrics", timeout=aiohttp.ClientTimeout(total=5.0)) as r:
            if r.status != 200:
                return None
            totals: dict[str, float] = {}
            for line in (await r.text()).splitlines():
                m = _PROM_RE.match(line)
                if m and m.group(1) in _KV_KEYS:
                    totals[m.group(1)] = totals.get(m.group(1), 0.0) + float(m.group(2))
            return totals
    except Exception:
        return None


def kv_delta(before: dict[str, float] | None, after: dict[str, float] | None,
             wall_s: float, items: int) -> dict[str, Any] | None:
    if not before or not after:
        return None
    d = {k: max(0.0, after.get(k, 0.0) - before.get(k, 0.0)) for k in _KV_KEYS}
    hits = d["vllm:prefix_cache_hits_total"] or d["vllm:gpu_prefix_cache_hits_total"]
    queries = d["vllm:prefix_cache_queries_total"] or d["vllm:gpu_prefix_cache_queries_total"]
    prompt, gen = d["vllm:prompt_tokens_total"], d["vllm:generation_tokens_total"]
    return {
        "wall_s": round(wall_s, 3), "items_run": items,
        "prefix_cache_hits_tokens": round(hits, 1), "prefix_cache_queries_tokens": round(queries, 1),
        "prefix_cache_hit_rate": round(hits / queries, 4) if queries > 0 else None,
        "prompt_tokens_total": round(prompt, 1),
        "uncached_prefill_tokens_total": round(max(0.0, prompt - hits) if queries > 0 else prompt, 1),
        "generation_tokens_total": round(gen, 1),
        "num_preemptions_total": round(d["vllm:num_preemptions_total"], 1),
        "request_success_total": round(d["vllm:request_success_total"], 1),
    }


def aggregate_server_kv(runs_dir: Path, mode: str, fingerprint: str | None = None) -> dict[str, Any] | None:
    """Sum the per-shard server counter deltas of ``mode``. With ``fingerprint``, only files
    written under that run configuration count: one that names another, or none (left by an
    older run), is left out."""
    deltas = []
    for path in sorted(runs_dir.glob(f"server_kv_metrics_{mode}_shard*.json")):
        d = read_json_object(path)
        if d is not None and (fingerprint is None or d.get("fingerprint") == fingerprint):
            deltas.append(d)
    if not deltas:
        return None
    hits = queries = prompt = uncached = gen = preempt = reqs = 0.0
    items, walls = 0, []
    for d in deltas:
        hits += float(d.get("prefix_cache_hits_tokens") or 0.0)
        queries += float(d.get("prefix_cache_queries_tokens") or 0.0)
        prompt += float(d.get("prompt_tokens_total") or 0.0)
        uncached += float(d.get("uncached_prefill_tokens_total") or 0.0)
        gen += float(d.get("generation_tokens_total") or 0.0)
        preempt += float(d.get("num_preemptions_total") or 0.0)
        reqs += float(d.get("request_success_total") or 0.0)
        items += int(d.get("items_run") or 0)
        walls.append(float(d.get("wall_s") or 0.0))
    return {
        "shards": len(deltas), "items_run": items,
        "partial_shards": sum(1 for d in deltas if d.get("items_skipped")),
        "vllm_completed_requests_per_item": round(reqs / items, 2) if items else None,
        "prefix_cache_hit_rate_pct": round(100.0 * hits / queries, 2) if queries > 0 else None,
        "prompt_tokens_per_item": round(prompt / items, 1) if items else None,
        "uncached_prefill_per_item": round(uncached / items, 1) if items else None,
        "generation_tokens_per_item": round(gen / items, 1) if items else None,
        "num_preemptions_total": round(preempt, 1),
        "wall_max_s": round(max(walls), 2) if walls else 0.0,
    }
