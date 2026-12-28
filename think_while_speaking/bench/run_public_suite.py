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
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp

from bench import PUBLIC_SUITES
from bench.baseline import item_to_openai_messages, run_single_stream, spoken_text
from bench.datasets import BenchItem, load_audio_16k, load_public_suite, prepare_public_suite, safe_name
from bench.metrics import SimPlaybackSink, kv_delta, rebuffer_metrics, scrape_prometheus, summarize_usage
from bench.runconfig import (
    DEFAULT_PACE, SINGLE_STREAM_MODES, SUPPORTED_MODES, build_mode_config, check_resume, config_meta,
    load_tokenizer, reset_server_caches,
)
from tws.dual.answer import vocab_of
from tws.dual.config import PACES, DualConfig
from tws.dual.engine import DualEngine
from tws.model.audio import SAMPLE_RATE
from tws.model.chat_format import DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL
from tws.model.openai_chat import OpenAIChatAdapter
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn

__all__ = [
    "SUPPORTED_MODES", "build_mode_config", "item_to_openai_messages", "main", "parse_shard", "parser",
    "run_all", "run_single_stream", "run_tws_item", "spoken_text",
]


def parse_shard(spec: str) -> tuple[int, int]:
    parts = str(spec).split("/")
    if len(parts) != 2:
        raise ValueError(f"--shard must be IDX/CNT, got {spec!r}")
    idx, cnt = int(parts[0]), int(parts[1])
    if cnt < 1 or not (0 <= idx < cnt):
        raise ValueError(f"invalid --shard {spec!r}")
    return idx, cnt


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


def run_tws_item(
    base_url: str, model: str, api_key: str, item: BenchItem, mode: str, cfg: DualConfig, *,
    server_parses: bool, cfg_meta: dict[str, Any], text_tok,
) -> dict[str, Any]:
    """Run one benchmark item through ``think_while_speaking``'s ``DualEngine`` + ``OpenAIChatAdapter``."""
    clock = [0.0]  # set when the turn starts: building the adapter and loading audio are not latency
    sink, think_closed_s, emitted_idx = SimPlaybackSink(0.0), [None], [0]

    def on_log(ev: str, **kw: Any) -> None:
        if ev == "think_step" and kw.get("closed_by") and think_closed_s[0] is None:
            ago = float(kw.get("stream_ended_ago") or 0.0)  # the worker may report F's end late
            think_closed_s[0] = round(max(0.0, time.monotonic() - clock[0] - ago), 4)
        elif ev == "answer_emit":
            if kw.get("opening"):
                sink.mark_opening(emitted_idx[0])
            emitted_idx[0] += 1

    adapter = OpenAIChatAdapter(
        base_url, model=model, text=text_tok, api_key=api_key,
        max_new_tokens=max(8192, cfg.policy.max_think_tokens + 1),
        server_parses=server_parses, top_p=cfg.top_p, seed=cfg.seed, stream_usage=True)
    engine = DualEngine(adapter, cfg, sink, log=on_log)
    try:
        turns = _item_to_turns(item)
        vocab_of(adapter)  # the vocabulary tables: built once per tokenizer, before the clock
        t0 = clock[0] = sink.t0 = time.monotonic()
        engine.start(1, turns, think=(cfg.think_mode != "never"), language=item.lang)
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


def _done(path: Path) -> bool:
    try:
        rec = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, ValueError):
        return False
    return isinstance(rec, dict) and rec.get("status") == "done"


async def run_all(args: argparse.Namespace) -> None:
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    shard_idx, shard_cnt = parse_shard(args.shard)
    seed = None if args.seed is None or args.seed < 0 else int(args.seed)
    if args.max_tokens <= 0:
        raise SystemExit(f"--max-tokens must be positive (got {args.max_tokens})")
    manifest = Path(args.manifest) if args.manifest else prepare_public_suite(args.cache_dir, suites)
    by_suite: dict[str, list[BenchItem]] = {}
    for it in load_public_suite(manifest, suites=suites):
        by_suite.setdefault(it.suite, []).append(it)
    absent = [s for s in suites if not by_suite.get(s)]
    if absent:
        raise SystemExit(f"{manifest}: the manifest holds no items for {', '.join(absent)}; give --suites only suites it holds.")
    if args.limit_per_suite > 0:
        by_suite = {s: v[: args.limit_per_suite] for s, v in by_suite.items()}
    shard_items = {s: [it for i, it in enumerate(by_suite.get(s, [])) if (i % shard_cnt) == shard_idx] for s in suites}

    out_root = Path(args.out); out_root.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get(args.api_key_env, "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    chat_url = args.thinker_url.rstrip("/")
    chat_url = chat_url if chat_url.endswith("/chat/completions") else f"{chat_url}/chat/completions"
    shared_tok, tok_kind = load_tokenizer(args.thinker_model, args.tokenizer)
    vocab_of(shared_tok)  # the vocabulary tables, built here once: worker threads only read them

    plan: dict[str, tuple[DualConfig, dict[str, Any]]] = {}
    for mode in modes:  # every mode's configuration is checked before the first request is sent
        cfg = build_mode_config(
            mode, pace=args.pace, max_think_tokens=args.max_think, max_continuation_tokens=args.max_continuation,
            temperature_f=args.temperature_f, temperature_a=args.temperature_a, top_p=args.top_p, seed=seed,
            system_prompt=args.instructions,
        )
        meta = config_meta(
            mode, cfg, pace=args.pace, model=args.thinker_model, tokenizer_kind=tok_kind,
            vocab_size=shared_tok.vocab_size, server_parses=args.server_parses, max_tokens=args.max_tokens,
            concurrency=args.concurrency, shard=args.shard,
        )
        if not args.overwrite:
            check_resume(out_root, mode, meta["fingerprint"])
        plan[mode] = (cfg, meta)

    pool, loop = ThreadPoolExecutor(max_workers=max(2, args.concurrency)), asyncio.get_running_loop()
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=180.0)) as http:
            for mode in modes:
                cfg, cfg_meta = plan[mode]
                reset = {"prefix_cache_reset": "skipped"} if args.no_cache_reset else await reset_server_caches(
                    http, args.thinker_url, headers)
                if args.require_cache_reset and reset["prefix_cache_reset"] != "ok":
                    raise SystemExit(
                        f"prefix cache reset before mode {mode!r} did not succeed ({reset['prefix_cache_reset']}); "
                        "start the server with its development routes enabled (VLLM_SERVER_DEV_MODE=1) or drop "
                        "--require-cache-reset."
                    )
                cfg_meta = {**cfg_meta, **reset}
                prom_before, t_mode, mode_run, mode_skipped = await scrape_prometheus(http, args.thinker_url), time.monotonic(), 0, 0
                for suite in suites:
                    sdir = out_root / suite / mode; sdir.mkdir(parents=True, exist_ok=True)
                    sem = asyncio.Semaphore(max(1, args.concurrency))

                    async def _work(it: BenchItem) -> None:
                        nonlocal mode_run, mode_skipped
                        out_file = sdir / f"{safe_name(it.item_id)}.json"
                        if not args.overwrite and _done(out_file):
                            mode_skipped += 1
                            return
                        async with sem:
                            try:
                                if mode in SINGLE_STREAM_MODES:
                                    rec = await run_single_stream(
                                        http, chat_url, headers, args.thinker_model, it, mode, cfg,
                                        server_parses=args.server_parses, cfg_meta=cfg_meta, text_tok=shared_tok,
                                        max_tokens=args.max_tokens,
                                    )
                                else:
                                    rec = await loop.run_in_executor(pool, lambda: run_tws_item(
                                        args.thinker_url, args.thinker_model, api_key, it, mode, cfg,
                                        server_parses=args.server_parses, cfg_meta=cfg_meta, text_tok=shared_tok,
                                    ))
                            except Exception as exc:
                                rec = {"suite": it.suite, "group": it.group, "key": it.item_id, "mode": mode,
                                       "latency_scope": "raw_audio_llm_only", "config_meta": cfg_meta,
                                       "status": "error", "error": f"{type(exc).__name__}: {exc}", "spoken": ""}
                            mode_run += 1
                            tmp = out_file.with_suffix(f".{os.getpid()}.tmp")
                            tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                            tmp.replace(out_file)

                    await asyncio.gather(*(_work(it) for it in shard_items[suite]))
                kd = kv_delta(prom_before, await scrape_prometheus(http, args.thinker_url), time.monotonic() - t_mode, mode_run)
                kv_file = out_root / f"server_kv_metrics_{mode}_shard{shard_idx}.json"
                # A resume that skipped finished items measured only part of the shard: it never
                # replaces the counters of an earlier run.
                if kd is not None and mode_run > 0 and not (mode_skipped and kv_file.is_file()):
                    kd.update({"items_skipped": mode_skipped, "shard": args.shard,
                               "fingerprint": cfg_meta["fingerprint"], **reset})
                    kv_file.write_text(json.dumps(kd, indent=2), encoding="utf-8")
    finally:
        pool.shutdown(wait=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run TWS Suite v2 public audio benchmarks against public vLLM-Omni.")
    p.add_argument("--thinker-url", default=os.environ.get("THINKER_URL", DEFAULT_THINKER_URL))
    p.add_argument("--thinker-model", default=os.environ.get("TWS_MODEL", DEFAULT_THINKER_MODEL))
    p.add_argument("--api-key-env", default="THINKER_API_KEY")
    p.add_argument("--tokenizer", default="", help="HF repo/dir of the pacing tokenizer (default: the thinker "
                   "model's; 'none' selects the byte-level tokenizer on purpose)")
    p.add_argument("--server-parses", action="store_true", help="Set when server runs --reasoning-parser qwen3")
    p.add_argument("--manifest", default="", help="Optional existing manifest JSON; if omitted, downloads from HF")
    p.add_argument("--cache-dir", default="./bench_cache", help="Local cache for downloaded HF benchmarks")
    p.add_argument("--out", required=True, help="Output directory for per-item JSON traces (one per configuration)")
    p.add_argument("--suites", default=",".join(PUBLIC_SUITES))
    p.add_argument("--modes", default="no_think,native,think_first,speak_first")
    p.add_argument("--pace", choices=list(PACES), default=DEFAULT_PACE,
                   help="First-thought gate of think_first / speak_first: boundary after / cap, in thinking tokens")
    p.add_argument("--temperature-f", type=float, default=0.6)
    p.add_argument("--temperature-a", type=float, default=0.3)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42, help="Sampling seed; a negative value sends none")
    p.add_argument("--max-think", type=int, default=8192, help="Thinking-token cap of think_first / speak_first")
    p.add_argument("--max-continuation", type=int, default=8192,
                   help="Answer-token budget of think_first / speak_first")
    p.add_argument("--max-tokens", type=int, default=8192,
                   help="max_tokens of a no_think / native request (thinking and answer together)")
    p.add_argument("--instructions", default="")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit-per-suite", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no-cache-reset", action="store_true",
                   help="Do not reset the server's prefix cache before each mode")
    p.add_argument("--require-cache-reset", action="store_true",
                   help="Stop when the prefix cache cannot be reset before a mode")
    return p


def main(argv: list[str] | None = None) -> None:
    asyncio.run(run_all(parser().parse_args(argv)))


if __name__ == "__main__":
    main()
