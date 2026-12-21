"""Reproducible Suite v2 public-benchmark runner for Training-Free Think-While-Speaking.

Runs ``fishaudio/realtime1-mini-thinker`` (or any OpenAI-compatible audio-reasoning model on
public ``vLLM-Omni`` / ``SGLang-Omni``) across 6 public benchmarks (3,306 items):
  - Pure speech interactive (2,306): ``big_bench_audio``, ``audiomc``, ``voicebench_alpacaeval``,
    ``voicebench_commoneval``, ``voicebench_openbookqa``
  - Isolated acoustic reasoning preservation (1,000): ``mmar``
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp

from bench import PUBLIC_SUITES
from bench.datasets import BenchItem, load_audio_16k, load_public_suite, prepare_public_suite, safe_name
from bench.metrics import (
    FIRST_PIECE, SimPlaybackSink, count_tokens, estimate_speech_seconds, kv_delta,
    rebuffer_metrics, scrape_prometheus, summarize_usage,
)
from tws.dual.config import ENGINE, DualConfig, load_dual
from tws.dual.engine import DualEngine
from tws.dual.spoken import SpokenText
from tws.model.audio import SAMPLE_RATE, pcm_to_wav_bytes
from tws.model.chat_format import DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL, THINK_CLOSE_TAG
from tws.model.openai_chat import OpenAIChatAdapter
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn

SUPPORTED_MODES: tuple[str, ...] = ("no_think", "native", "think_first", "speak_first")


def parse_shard(spec: str) -> tuple[int, int]:
    parts = str(spec).split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard must be IDX/CNT, got {spec!r}")
    idx, cnt = int(parts[0]), int(parts[1])
    if cnt < 1 or not (0 <= idx < cnt):
        raise ValueError(f"invalid --shard {spec!r}")
    return idx, cnt


def build_mode_config(
    mode: str, *, first_think_tokens: int = 240, think_first_tokens: int = 320,
    max_think_tokens: int = 8192, temperature_f: float = 0.6,
    temperature_a: float = 0.3, top_p: float | None = 0.95, seed: int | None = 42,
    system_prompt: str = "",
) -> DualConfig:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported mode {mode!r}; allowed: {SUPPORTED_MODES}")
    return load_dual(**{
        **ENGINE,
        "think_mode": "never" if mode == "no_think" else "always",
        "first_segment": "speak_first" if mode == "speak_first" else "think_first",
        "first_think_tokens": first_think_tokens, "think_first_tokens": think_first_tokens,
        "pace_tokens": 80, "pace_max_tokens": 128,
        "first_min_segment_tokens": 4, "min_segment_tokens": 12,
        "max_segment_tokens": 64, "max_continuation_tokens": 512,
        "max_think_tokens": max_think_tokens, "emit_min_chars": 4,
        "draft_one_segment": False,
        "f_temperature": float(temperature_f), "a_temperature": float(temperature_a),
        "top_p": top_p if (temperature_f > 0 or temperature_a > 0) else 1.0,
        "seed": seed, "system_prompt": system_prompt,
    })


def _item_to_turns(item: BenchItem) -> list[Turn]:
    turns: list[Turn] = []
    if item.suite == "audiomc" and item.history_turns:
        for t in item.history_turns:
            role = str(t.get("role") or "user")
            if role == "assistant":
                turns.append(Turn("assistant", text=str(t.get("content") or "")))
            elif t.get("audio_path"):
                wav = load_audio_16k(t["audio_path"])
                turns.append(Turn("user", audio=[UserChunk(len(wav) / SAMPLE_RATE, wav)]))
            else:
                turns.append(Turn("user", text=str(t.get("content") or "")))
        return turns
    audio = [UserChunk(len(w) / SAMPLE_RATE, w)] if (item.audio_path and (w := load_audio_16k(item.audio_path)) is not None) else []
    turns.append(Turn("user", text=(item.prompt_text or "").strip(), audio=audio))
    return turns


def _item_to_openai_messages(item: BenchItem, system_prompt: str = "") -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}] if system_prompt else []

    def _part(path: str) -> dict[str, Any]:
        b64 = base64.b64encode(pcm_to_wav_bytes(load_audio_16k(path), SAMPLE_RATE)).decode("ascii")
        return {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}

    if item.suite == "audiomc" and item.history_turns:
        for t in item.history_turns:
            role = str(t.get("role") or "user")
            if role == "assistant":
                msgs.append({"role": "assistant", "content": str(t.get("content") or "")})
            elif t.get("audio_path"):
                msgs.append({"role": "user", "content": [_part(t["audio_path"])]})
            else:
                msgs.append({"role": "user", "content": str(t.get("content") or "")})
        return msgs
    ptxt = (item.prompt_text or "").strip()
    if item.audio_path:
        parts: list[dict[str, Any]] = [_part(item.audio_path)]
        if ptxt:
            parts.append({"type": "text", "text": ptxt})
        msgs.append({"role": "user", "content": parts})
    else:
        msgs.append({"role": "user", "content": ptxt})
    return msgs


async def run_single_stream(
    http: aiohttp.ClientSession, chat_url: str, headers: dict[str, str], model: str,
    item: BenchItem, mode: str, cfg: DualConfig, *, server_parses: bool, cfg_meta: dict[str, Any],
    text_tok=None,
) -> dict[str, Any]:
    """Direct single-stream ``no_think`` or ``native`` baseline over ``/v1/chat/completions``."""
    t0 = time.monotonic()
    is_native = mode == "native"
    max_toks = (cfg.policy.max_think_tokens + cfg.policy.max_continuation_tokens) if is_native else cfg.policy.max_continuation_tokens
    payload: dict[str, Any] = {
        "model": model, "messages": _item_to_openai_messages(item, cfg.system_prompt),
        "stream": True, "temperature": float(cfg.f_temp() if is_native else cfg.a_temp()),
        "top_p": 1.0 if cfg.top_p is None else float(cfg.top_p), "top_k": -1,
        "max_tokens": int(max_toks), "skip_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": is_native}, "stream_options": {"include_usage": True},
    }
    if cfg.seed is not None:
        payload["seed"] = int(cfg.seed)
    think_parts: list[str] = []; ans_parts: list[str] = []
    in_think = is_native and not server_parses
    raw_buf, think_closed_s, first_ans_s, ended_by = "", (0.0 if not is_native else None), None, "stop"
    usage_raw: dict[str, Any] | None = None

    async with http.post(chat_url, json=payload, headers=headers) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        buf = b""
        async for chunk in resp.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.rstrip(b"\r")
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == b"[DONE]":
                    continue
                d = json.loads(raw)
                if isinstance(d.get("usage"), dict):
                    usage_raw = d["usage"]
                for ch in d.get("choices") or ():
                    delta = ch.get("delta") or {}
                    r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    c_txt = delta.get("content") or ""
                    if r_txt:
                        think_parts.append(r_txt)
                    if c_txt:
                        if in_think:
                            raw_buf += c_txt
                            if THINK_CLOSE_TAG in raw_buf:
                                pre, _, post = raw_buf.partition(THINK_CLOSE_TAG)
                                think_parts.append(pre); in_think, raw_buf = False, ""
                                think_closed_s = round(time.monotonic() - t0, 4)
                                if post:
                                    first_ans_s = first_ans_s or round(time.monotonic() - t0, 4)
                                    ans_parts.append(post)
                            else:
                                hold = max((n for n in range(1, len(THINK_CLOSE_TAG))
                                            if raw_buf.endswith(THINK_CLOSE_TAG[:n])), default=0)
                                emit = raw_buf[:-hold] if hold else raw_buf
                                raw_buf = raw_buf[-hold:] if hold else ""
                                if emit:
                                    think_parts.append(emit)
                        else:
                            if is_native and think_closed_s is None:
                                think_closed_s = round(time.monotonic() - t0, 4)
                            if first_ans_s is None:
                                first_ans_s = round(time.monotonic() - t0, 4)
                            ans_parts.append(c_txt)
                    if ch.get("finish_reason"):
                        ended_by = ch["finish_reason"]
    if raw_buf:
        think_parts.append(raw_buf)
    sp = SpokenText(cfg.hold_chars)
    spoken = (sp.push("".join(ans_parts).lstrip("\n")) + sp.finish()).strip()
    wall = round(time.monotonic() - t0, 4)
    fp = round((first_ans_s if first_ans_s is not None else wall) + FIRST_PIECE, 4) if spoken else None
    segs = [{"clause": 0, "is_opening": False, "text": spoken, "start": fp,
             "end": round((fp or 0.0) + estimate_speech_seconds(spoken), 4), "gap_s": 0.0}] if spoken else []
    think_txt = "".join(think_parts)
    return {
        "suite": item.suite, "group": item.group, "key": item.item_id, "lang": item.lang,
        "mode": mode, "protocol": "vllm_omni_chat", "latency_scope": "raw_audio_llm_only",
        "config_meta": cfg_meta, "status": "done", "error": "", "spoken": spoken,
        "think_text": think_txt, "think_tokens": count_tokens(think_txt, text_tok),
        "think_closed_s": think_closed_s, "first_play_s": fp, "first_substantive_play_s": fp,
        "overlap_s": 0.0, "wall_s": wall, "ended_by": ended_by, "client_requests": 1,
        "segments": segs, "rebuffering": rebuffer_metrics(segs),
        "kv_usage": summarize_usage([(True, usage_raw)]) if usage_raw else None,
    }


def run_tws_item(
    base_url: str, model: str, api_key: str, tokenizer_ref: str, item: BenchItem, mode: str,
    cfg: DualConfig, *, server_parses: bool, cfg_meta: dict[str, Any], text_tok=None,
) -> dict[str, Any]:
    """Run one benchmark item through ``think_while_speaking``'s ``DualEngine`` + ``OpenAIChatAdapter``."""
    t0 = time.monotonic()
    sink, think_closed_s, emitted_idx = SimPlaybackSink(t0), [None], [0]

    def on_log(ev: str, **kw: Any) -> None:
        if ev == "think_step" and kw.get("closed_by") and think_closed_s[0] is None:
            think_closed_s[0] = round(time.monotonic() - t0, 4)
        elif ev == "answer_emit":
            if kw.get("opening"):
                sink.mark_opening(emitted_idx[0])
            emitted_idx[0] += 1

    kw = dict(model=model, api_key=api_key, max_new_tokens=max(8192, cfg.policy.max_think_tokens + 1),
              server_parses=server_parses, top_p=cfg.top_p, seed=cfg.seed, stream_usage=True)
    adapter = (OpenAIChatAdapter(base_url, text=text_tok, **kw) if text_tok is not None
               else OpenAIChatAdapter.connect(base_url, tokenizer=tokenizer_ref, **kw))
    engine = DualEngine(adapter, cfg, sink, log=on_log)
    try:
        engine.start(1, _item_to_turns(item), think=(cfg.think_mode != "never"), language=item.lang)
        if not sink.done_ev.wait(timeout=300.0):
            raise TimeoutError("turn timed out after 300s")
        if sink.status != "done":
            raise RuntimeError(sink.error or f"turn ended with status={sink.status}")
        rep = engine.reports.get(1) or {}
        usage_summary, streams_started = summarize_usage(adapter.pop_usage()), adapter.streams_started
    finally:
        engine.close(); adapter.close()
    wall, segs = round(time.monotonic() - t0, 4), sink.segments
    starts = [float(s["start"]) for s in segs if s.get("start") is not None]
    sub_starts = [float(s["start"]) for s in segs if s.get("start") is not None and not s.get("is_opening")]
    fp = round(min(starts), 4) if starts else None
    fsub = round(min(sub_starts), 4) if sub_starts else None
    overlap = round(max(0.0, float(think_closed_s[0]) - float(fp)), 4) if (think_closed_s[0] is not None and fp is not None) else 0.0
    return {
        "suite": item.suite, "group": item.group, "key": item.item_id, "lang": item.lang,
        "mode": mode, "protocol": "vllm_omni_chat", "latency_scope": "raw_audio_llm_only",
        "config_meta": cfg_meta, "status": "done", "error": "",
        "spoken": str(rep.get("committed") or "").strip(),
        "think_text": str(rep.get("thought") or ""), "think_tokens": int(rep.get("think_tokens") or 0),
        "think_closed_s": think_closed_s[0], "closed_by": rep.get("think_closed_by"),
        "ended_by": rep.get("ended_by"), "client_requests": max(1, int(streams_started)),
        "first_play_s": fp, "first_substantive_play_s": fsub,
        "overlap_s": overlap, "wall_s": wall, "segments": segs,
        "rebuffering": rebuffer_metrics(segs), "kv_usage": usage_summary,
    }


async def run_all(args: argparse.Namespace) -> None:
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    shard_idx, shard_cnt = parse_shard(args.shard)
    manifest = Path(args.manifest) if args.manifest else prepare_public_suite(args.cache_dir, suites)
    by_suite: dict[str, list[BenchItem]] = {}
    for it in load_public_suite(manifest, suites=suites):
        by_suite.setdefault(it.suite, []).append(it)
    if args.limit_per_suite > 0:
        by_suite = {s: v[: args.limit_per_suite] for s, v in by_suite.items()}

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(args.api_key_env, "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    chat_url = args.thinker_url.rstrip("/")
    chat_url = chat_url if chat_url.endswith("/chat/completions") else f"{chat_url}/chat/completions"

    probe_ad = OpenAIChatAdapter.connect(args.thinker_url, args.thinker_model, tokenizer=args.tokenizer)
    shared_tok = probe_ad.text; probe_ad.close()

    pool, loop = ThreadPoolExecutor(max_workers=max(2, args.concurrency)), asyncio.get_running_loop()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=180.0)) as http:
        for mode in modes:
            cfg = build_mode_config(
                mode, max_think_tokens=args.max_think, temperature_f=args.temperature_f,
                temperature_a=args.temperature_a, top_p=args.top_p, seed=args.seed, system_prompt=args.instructions,
            )
            cfg_meta = {
                "repeats": 1, "latency_scope": "raw_audio_llm_only", "mode": mode,
                "protocol": "vllm_omni_chat", "mid_style": "inline_think",
                "first_segment": cfg.policy.first_segment,
                "first_think_tokens": cfg.first_think_tokens,
                "think_first_tokens": cfg.policy.think_first_tokens,
                "f_temperature": cfg.f_temp(), "a_temperature": cfg.a_temp(),
                "seed": cfg.seed, "system_prompt_mode": "custom" if args.instructions else "none",
            }
            prom_before, t_mode, mode_run = await scrape_prometheus(http, args.thinker_url), time.monotonic(), 0
            for suite in suites:
                items = [it for i, it in enumerate(by_suite.get(suite, [])) if (i % shard_cnt) == shard_idx]
                sdir = out_root / suite / mode; sdir.mkdir(parents=True, exist_ok=True)
                sem = asyncio.Semaphore(max(1, args.concurrency))

                async def _work(it: BenchItem) -> None:
                    nonlocal mode_run
                    out_file = sdir / f"{safe_name(it.item_id)}.json"
                    if out_file.is_file() and not args.overwrite:
                        try:
                            if json.loads(out_file.read_text(encoding="utf-8")).get("status") == "done":
                                return
                        except Exception:
                            pass
                    async with sem:
                        try:
                            if mode in ("no_think", "native"):
                                rec = await run_single_stream(
                                    http, chat_url, headers, args.thinker_model, it, mode, cfg,
                                    server_parses=args.server_parses, cfg_meta=cfg_meta, text_tok=shared_tok,
                                )
                            else:
                                rec = await loop.run_in_executor(pool, lambda: run_tws_item(
                                    args.thinker_url, args.thinker_model, api_key, args.tokenizer, it, mode, cfg,
                                    server_parses=args.server_parses, cfg_meta=cfg_meta, text_tok=shared_tok,
                                ))
                            mode_run += 1
                        except Exception as exc:
                            rec = {"suite": it.suite, "group": it.group, "key": it.item_id, "mode": mode,
                                   "latency_scope": "raw_audio_llm_only", "config_meta": cfg_meta,
                                   "status": "error", "error": f"{type(exc).__name__}: {exc}", "spoken": ""}
                        tmp = out_file.with_suffix(".tmp")
                        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                        tmp.replace(out_file)

                await asyncio.gather(*(_work(it) for it in items))
            kd = kv_delta(prom_before, await scrape_prometheus(http, args.thinker_url), time.monotonic() - t_mode, mode_run)
            if kd is not None:
                (out_root / f"server_kv_metrics_{mode}_shard{shard_idx}.json").write_text(json.dumps(kd, indent=2), encoding="utf-8")
    pool.shutdown(wait=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run TWS Suite v2 public audio benchmarks against public vLLM-Omni.")
    p.add_argument("--thinker-url", default=os.environ.get("THINKER_URL", DEFAULT_THINKER_URL))
    p.add_argument("--thinker-model", default=os.environ.get("TWS_MODEL", DEFAULT_THINKER_MODEL))
    p.add_argument("--api-key-env", default="THINKER_API_KEY")
    p.add_argument("--tokenizer", default="", help="HF repo/dir for pacing tokenizer ('none' for byte fallback)")
    p.add_argument("--server-parses", action="store_true", help="Set when server runs --reasoning-parser qwen3")
    p.add_argument("--manifest", default="", help="Optional existing manifest JSON; if omitted, downloads from HF")
    p.add_argument("--cache-dir", default="./bench_cache", help="Local cache for downloaded HF benchmarks")
    p.add_argument("--out", required=True, help="Output directory for per-item JSON traces")
    p.add_argument("--suites", default=",".join(PUBLIC_SUITES))
    p.add_argument("--modes", default="no_think,native,think_first,speak_first")
    p.add_argument("--temperature-f", type=float, default=0.6)
    p.add_argument("--temperature-a", type=float, default=0.3)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-think", type=int, default=8192)
    p.add_argument("--instructions", default="")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit-per-suite", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    asyncio.run(run_all(parser().parse_args(argv)))


if __name__ == "__main__":
    main()
