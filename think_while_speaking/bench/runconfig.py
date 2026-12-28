"""Run configuration of the public benchmark runner: the four modes, the first-thought gate,
the configuration record written with every item, and the server state modes must not share.

Every item record carries ``config_meta``. Its ``fingerprint`` is a digest of the fields that
change what the model is asked or how much it may generate; a results directory holds one
fingerprint per mode, so runs at different gates or budgets go to different ``--out`` folders.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import aiohttp

from bench.metrics import server_root
from tws.dual.config import ENGINE, PACES, DualConfig, load_dual
from tws.model.chat_format import ByteText, CheckpointText

SUPPORTED_MODES: tuple[str, ...] = ("no_think", "native", "think_first", "speak_first")
SINGLE_STREAM_MODES: tuple[str, ...] = ("no_think", "native")
DEFAULT_PACE = "240/320"
RESET_ATTEMPTS = 5
RESET_RETRY_S = 1.0  # a reset fails while requests that are winding down still hold blocks


def build_mode_config(
    mode: str, *, pace: str = DEFAULT_PACE, max_think_tokens: int = 8192,
    max_continuation_tokens: int = 8192, temperature_f: float = 0.6,
    temperature_a: float = 0.3, top_p: float | None = 0.95, seed: int | None = 42,
    system_prompt: str = "",
) -> DualConfig:
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported mode {mode!r}; allowed: {SUPPORTED_MODES}")
    if pace not in PACES:
        raise ValueError(f"unsupported pace {pace!r}; allowed: {tuple(PACES)}")
    first_think_tokens, think_first_tokens = PACES[pace]
    return load_dual(**{
        **ENGINE,
        "think_mode": "never" if mode == "no_think" else "always",
        "first_segment": "speak_first" if mode == "speak_first" else "think_first",
        "first_think_tokens": first_think_tokens, "think_first_tokens": think_first_tokens,
        "pace_tokens": 80, "pace_max_tokens": 128,
        "first_min_segment_tokens": 4, "min_segment_tokens": 12,
        "max_segment_tokens": 64, "max_continuation_tokens": max_continuation_tokens,
        "max_think_tokens": max_think_tokens, "emit_min_chars": 4,
        "draft_one_segment": False,
        "f_temperature": float(temperature_f), "a_temperature": float(temperature_a),
        "top_p": top_p if (temperature_f > 0 or temperature_a > 0) else 1.0,
        "seed": seed, "system_prompt": system_prompt,
    })


def load_tokenizer(model: str, tokenizer: str = "") -> tuple[Any, str]:
    """The tokenizer the token gates are counted with, and its kind for the run record.

    ``tokenizer="none"`` asks for the byte-level tokenizer on purpose. A checkpoint tokenizer
    that cannot be loaded stops the run: a gate of 240 tokens must never become 240 bytes.
    """
    if tokenizer == "none":
        return ByteText(), "bytes"
    ref = tokenizer or model
    try:
        return CheckpointText(ref), "checkpoint"
    except Exception as exc:  # noqa: BLE001 - any load failure ends the run the same way
        raise SystemExit(
            f"cannot load the tokenizer of {ref!r} ({type(exc).__name__}: {exc}). Token gates would be "
            "counted in bytes; pass --tokenizer <HF repo or local dir>, or --tokenizer none to run "
            "with the byte-level tokenizer on purpose."
        ) from exc


def config_meta(
    mode: str, cfg: DualConfig, *, pace: str, model: str, tokenizer_kind: str, vocab_size: int,
    server_parses: bool, max_tokens: int, concurrency: int = 1, shard: str = "0/1",
) -> dict[str, Any]:
    """The record of one mode's configuration. Fields a mode does not use are null, so a
    single-stream baseline keeps one fingerprint whatever gate the dual-stream modes run at."""
    dual, opener, pol = mode not in SINGLE_STREAM_MODES, mode == "speak_first", cfg.policy
    dual_fields = {
        "max_think_tokens": pol.max_think_tokens, "max_continuation_tokens": pol.max_continuation_tokens,
        "max_segment_tokens": pol.max_segment_tokens, "first_segment": pol.first_segment, "pace": pace,
        "first_think_tokens": cfg.first_think_tokens, "think_first_tokens": pol.think_first_tokens,
        "pace_tokens": cfg.pace_tokens, "pace_max_tokens": cfg.pace_max_tokens,
        "first_min_segment_tokens": cfg.first_min_segment_tokens, "min_segment_tokens": cfg.min_segment_tokens,
        "emit_min_chars": cfg.emit_min_chars,
    }
    opener_fields = {"opener_max_tokens": cfg.opener_max_tokens, "opener_grace_tokens": cfg.opener_grace_tokens}
    generation = {
        "mode": mode, "protocol": "vllm_omni_chat", "mid_style": "inline_think",
        "thinker_model": model, "tokenizer": tokenizer_kind, "tokenizer_vocab_size": int(vocab_size),
        "server_parses": bool(server_parses),
        "f_temperature": None if mode == "no_think" else cfg.f_temp(),
        "a_temperature": None if mode == "native" else cfg.a_temp(),
        "top_p": 1.0 if cfg.top_p is None else float(cfg.top_p), "seed": cfg.seed,
        "system_prompt_sha256": (hashlib.sha256(cfg.system_prompt.encode("utf-8")).hexdigest()[:16]
                                 if cfg.system_prompt else ""),
        "max_tokens": None if dual else int(max_tokens),
        **(dual_fields if dual else dict.fromkeys(dual_fields)),
        **(opener_fields if opener else dict.fromkeys(opener_fields)),
    }
    digest = hashlib.sha256(json.dumps(generation, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    return {
        "repeats": 1, "latency_scope": "raw_audio_llm_only", **generation,
        "system_prompt_mode": "custom" if cfg.system_prompt else "none",
        "fingerprint": digest.hexdigest()[:16], "concurrency": int(concurrency), "shard": shard,
    }


def check_resume(out_root: Path, mode: str, fingerprint: str) -> None:
    """Refuse to add items next to finished records of ``mode`` made under another
    configuration. Every record below ``out_root`` counts, whatever suite or shard wrote it:
    the items about to run need not be among them."""
    for path in sorted(out_root.glob(f"*/{mode}/*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or rec.get("status") != "done":
            continue
        meta = rec.get("config_meta")
        have = meta.get("fingerprint") if isinstance(meta, dict) else None
        if have != fingerprint:
            raise SystemExit(
                f"{path.parent}: finished records were written under another configuration "
                f"(fingerprint {have!r}, this run {fingerprint!r}). Give each configuration its own "
                "--out directory, or pass --overwrite to replace the records."
            )


async def _post_ok(http: aiohttp.ClientSession, url: str, headers: dict[str, str]) -> bool | None:
    """True when the server reports success, False when it refuses for now, None when the
    route is not served."""
    try:
        async with http.post(url, headers=headers, timeout=aiohttp.ClientTimeout(total=30.0)) as resp:
            body = await resp.text()
            if resp.status in (404, 405):
                return None
            if not 200 <= resp.status < 300:
                return False
            try:
                data = json.loads(body) if body.strip() else {}
            except ValueError:
                data = {}
            return not (isinstance(data, dict) and data.get("success") is False)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
        return False


async def reset_server_caches(http: aiohttp.ClientSession, engine_url: str,
                              headers: dict[str, str] | None = None) -> dict[str, str]:
    """Empty the server's prefix cache (and, when it succeeds, its media caches) so a mode does
    not start on the cache another mode filled with the same audio and prompts.

    vLLM serves ``POST /reset_prefix_cache`` only with its development routes enabled
    (``VLLM_SERVER_DEV_MODE=1``); it answers ``{"success": false}`` while blocks are in use.
    """
    root, headers = server_root(engine_url), dict(headers or {})
    for attempt in range(RESET_ATTEMPTS):
        if attempt:
            await asyncio.sleep(RESET_RETRY_S)
        ok = await _post_ok(http, f"{root}/reset_prefix_cache", headers)
        if ok is not False:  # done, or a route that is not served: neither is worth a retry
            break
    if not ok:
        return {"prefix_cache_reset": "failed"}
    media = [await _post_ok(http, f"{root}/{route}", headers) for route in ("reset_mm_cache", "reset_encoder_cache")]
    return {"prefix_cache_reset": "ok", "media_cache_reset": "ok" if all(media) else "failed"}
