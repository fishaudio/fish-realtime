"""Single-stream baselines of the public benchmark runner (``no_think`` and ``native``).

One ``/v1/chat/completions`` request per item. The stream is read to its terminal frame: an
error object, an aborted generation, or a connection that closes before any ``finish_reason``
is a failed item, never a finished empty reply. The answer text then takes the same
spoken-text path as a dual-stream answer (``tws.dual.answer.AnswerText``), so both are scored
on text that went through spoken math, Markdown stripping and control-tag removal.
"""

from __future__ import annotations

import base64
import json
import time
from typing import Any

import aiohttp

from bench.datasets import BenchItem, load_audio_16k
from bench.metrics import FIRST_PIECE, count_tokens, estimate_speech_seconds, rebuffer_metrics, summarize_usage
from tws.dual.answer import AnswerText, vocab_of
from tws.dual.config import DualConfig
from tws.model.audio import SAMPLE_RATE, pcm_to_wav_bytes
from tws.model.chat_format import SPECIAL_NAMES, THINK_CLOSE_TAG


def item_to_openai_messages(item: BenchItem, system_prompt: str = "") -> list[dict[str, Any]]:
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


def spoken_text(raw: str, hold_chars: int, text_tok=None) -> str:
    """``raw`` as a dual-stream answer would be committed: the same processors, fed as text."""
    vocab = vocab_of(text_tok) if text_tok is not None else None
    stream = AnswerText(list(vocab.controls) if vocab is not None else list(SPECIAL_NAMES), hold_chars, vocab)
    stream.push_text(raw.lstrip("\n"))
    stream.finish()
    return stream.committed.strip()


class _Reader:
    """State of one single-stream reply: thinking and answer text, timing, terminal evidence."""

    def __init__(self, t0: float, native: bool, server_parses: bool) -> None:
        self.t0, self.native = t0, native
        self.in_think = native and not server_parses  # a raw server streams the thinking as content
        self.think: list[str] = []
        self.answer: list[str] = []
        self.held = ""  # raw content that may still begin the closing think tag
        self.think_closed_s: float | None = None if native else 0.0
        self.first_answer_s: float | None = None
        self.finish: str | None = None
        self.usage: dict[str, Any] | None = None

    def _now(self) -> float:
        return round(time.monotonic() - self.t0, 4)

    def feed(self, raw: bytes) -> None:
        if not raw or raw == b"[DONE]":
            return
        frame = json.loads(raw)
        if frame.get("error"):
            raise RuntimeError(f"server error in stream: {str(frame['error'])[:500]}")
        if isinstance(frame.get("usage"), dict):
            self.usage = frame["usage"]
        for choice in frame.get("choices") or ():
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if reasoning:  # the server parses the thinking itself: its content is the answer
                self.in_think = False
                self.think.append(reasoning)
            if delta.get("content"):
                self._content(delta["content"])
            reason = choice.get("finish_reason")
            if reason == "abort":
                raise RuntimeError(f"backend aborted generation: {choice.get('stop_reason') or reason}")
            if reason:
                self.finish = reason

    def _content(self, text: str) -> None:
        if not self.in_think:
            if self.native and self.think_closed_s is None:
                self.think_closed_s = self._now()
            if self.first_answer_s is None:
                self.first_answer_s = self._now()
            self.answer.append(text)
            return
        self.held += text
        before, tag, after = self.held.partition(THINK_CLOSE_TAG)
        if tag:
            self.think.append(before)
            self.in_think, self.held = False, ""
            self.think_closed_s = self._now()
            if after:
                self._content(after)
            return
        hold = max((n for n in range(1, len(THINK_CLOSE_TAG)) if self.held.endswith(THINK_CLOSE_TAG[:n])), default=0)
        cut = len(self.held) - hold
        self.think.append(self.held[:cut])
        self.held = self.held[cut:]


async def run_single_stream(
    http: aiohttp.ClientSession, chat_url: str, headers: dict[str, str], model: str,
    item: BenchItem, mode: str, cfg: DualConfig, *, server_parses: bool, cfg_meta: dict[str, Any],
    text_tok=None, max_tokens: int = 8192,
) -> dict[str, Any]:
    """Direct single-stream ``no_think`` or ``native`` baseline over ``/v1/chat/completions``."""
    is_native = mode == "native"
    payload: dict[str, Any] = {
        "model": model, "messages": item_to_openai_messages(item, cfg.system_prompt),
        "stream": True, "temperature": float(cfg.f_temp() if is_native else cfg.a_temp()),
        "top_p": 1.0 if cfg.top_p is None else float(cfg.top_p), "top_k": -1,
        "max_tokens": int(max_tokens), "skip_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": is_native}, "stream_options": {"include_usage": True},
    }
    if cfg.seed is not None:
        payload["seed"] = int(cfg.seed)
    t0 = time.monotonic()  # the audio is loaded and encoded: the clock covers the request alone
    reader = _Reader(t0, is_native, server_parses)

    async with http.post(chat_url, json=payload, headers=headers) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        buf = b""
        async for chunk in resp.content.iter_any():
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.rstrip(b"\r")
                if line.startswith(b"data:"):
                    reader.feed(line[5:].strip())
        if buf.strip().startswith(b"data:"):  # a last frame without its line end
            reader.feed(buf.strip()[5:].strip())
    if reader.finish is None:
        raise RuntimeError("stream ended before a terminal frame (no finish_reason)")
    if reader.held:
        reader.think.append(reader.held)
    closed_by = None
    if is_native:
        closed_by = "limit" if reader.think_closed_s is None and reader.finish == "length" else "model"
    spoken = spoken_text("".join(reader.answer), cfg.hold_chars, text_tok)
    wall = round(time.monotonic() - t0, 4)
    first = reader.first_answer_s
    fp = round((first if first is not None else wall) + FIRST_PIECE, 4) if spoken else None
    segs = [{"clause": 0, "is_opening": False, "text": spoken, "start": fp,
             "end": round((fp or 0.0) + estimate_speech_seconds(spoken), 4), "gap_s": 0.0}] if spoken else []
    think_txt = "".join(reader.think)
    return {
        "suite": item.suite, "group": item.group, "key": item.item_id, "lang": item.lang,
        "mode": mode, "protocol": "vllm_omni_chat", "latency_scope": "raw_audio_llm_only",
        "config_meta": cfg_meta, "status": "done", "error": "", "spoken": spoken,
        "think_text": think_txt, "think_tokens": count_tokens(think_txt, text_tok),
        "think_closed_s": reader.think_closed_s, "closed_by": closed_by,
        "first_play_s": fp, "first_substantive_play_s": fp,
        "overlap_s": 0.0, "wall_s": wall, "ended_by": reader.finish, "client_requests": 1,
        "segments": segs, "rebuffering": rebuffer_metrics(segs),
        "kv_usage": summarize_usage([(True, reader.usage)]) if reader.usage else None,
    }
