"""Tokenizers, WAV audio stream, and ChatML -> OpenAI ``/v1/chat/completions`` payload builder.

Used by ``tws.model.openai_chat`` to run Training-Free Think-While-Speaking on public
``vLLM-Omni`` / ``SGLang-Omni`` servers without custom ``/generate`` endpoints or modified
``chat_template.jinja`` files.
"""

from __future__ import annotations

import re
from typing import Sequence

import torch

from tws.model.adapter import AudioStream, SpecialTokens
from tws.model.audio import SAMPLE_RATE
from tws.model.tools import format_tool_calls_openai

DEFAULT_THINKER_URL = "http://127.0.0.1:8000/v1"
DEFAULT_THINKER_MODEL = "fishaudio/realtime1-mini-thinker"
SPECIAL_NAMES = ("<|im_start|>", "<|im_end|>", "<think>", "</think>",
                 "<|audio_start|>", "<|audio_pad|>", "<|audio_end|>")
THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"
IM_END_TAG = "<|im_end|>"


class ByteText:
    """Zero-download byte-level tokenizer fallback matching ``MockAdapter`` special token ids."""

    def __init__(self) -> None:
        self.token_to_id = {name: 256 + i for i, name in enumerate(SPECIAL_NAMES)}
        self.id_to_token = {i: n for n, i in self.token_to_id.items()}
        self.vocab_size, self.hidden_size = 256 + len(SPECIAL_NAMES), 0
        self.tokenizer, self.unused_ids = None, ()
        t = self.token_to_id
        self.special = SpecialTokens(t["<|im_start|>"], t["<|im_end|>"], t["<think>"], t["</think>"],
                                     t["<|audio_start|>"], t["<|audio_pad|>"], t["<|audio_end|>"])
        names = sorted(self.token_to_id, key=len, reverse=True)
        self._split = re.compile("(" + "|".join(re.escape(n) for n in names) + ")")

    def tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if part in self.token_to_id:
                ids.append(self.token_to_id[part])
            elif part:
                ids.extend(part.encode("utf-8"))
        return ids

    def split_stable(self, text: str) -> tuple[list[int], str]:
        """``(ids, rest)`` of streamed text; nothing is kept back, a byte is a token whatever follows it."""
        return self.tokenize(text), ""

    def detokenize(self, ids: Sequence[int]) -> str:
        out, raw = [], bytearray()
        for i in ids:
            if i < 256:
                raw.append(i)
                continue
            out.append(raw.decode("utf-8", errors="ignore"))
            raw = bytearray()
            out.append(self.id_to_token.get(i, ""))
        out.append(raw.decode("utf-8", errors="ignore"))
        return "".join(out)


class CheckpointText:
    """Tokenizer and special ids from a Hugging Face repo or local directory (no weights loaded)."""

    UNSETTLED = 3  # tokens at the end of streamed text that the next text may still re-tokenize

    def __init__(self, checkpoint: str) -> None:
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        ids = self.tokenizer.convert_tokens_to_ids
        self.special = SpecialTokens(ids("<|im_start|>"), ids("<|im_end|>"), ids("<think>"), ids("</think>"),
                                     ids("<|audio_start|>"), ids("<|audio_pad|>"), ids("<|audio_end|>"))
        self.vocab_size = len(self.tokenizer)
        self.hidden_size, self.unused_ids = 0, ()

    def tokenize(self, text: str) -> list[int]: return self.tokenizer.encode(text, add_special_tokens=False)
    def detokenize(self, ids: Sequence[int]) -> str: return self.tokenizer.decode(list(ids), skip_special_tokens=False)

    def split_stable(self, text: str) -> tuple[list[int], str]:
        """Split streamed ``text`` into the ids later text cannot change and the rest, to tokenize with what follows.

        A server cuts its deltas inside tokens (``' thi'`` then ``'nk'``), so tokenizing each delta alone counts
        more tokens than the model produced. The last ``UNSETTLED`` tokens wait for the text after them, and up
        to three more while the ids before them end inside a character. A split is taken only where the two
        sides decode to the two parts of the text, so a tokenizer that does not decode ids back to the text
        they came from keeps nothing back."""
        ids = self.tokenize(text)
        settled = len(ids) - self.UNSETTLED
        for n in range(settled, settled - 4, -1):
            if n <= 0:
                return [], text
            head, rest = self.detokenize(ids[:n]), self.detokenize(ids[n:])
            if head and head + rest == text:
                return ids[:n], rest
        return ids, ""


class WavAudioStream(AudioStream):
    """Collects raw 16 kHz mono float32 samples; ``OpenAIChatSession`` encodes them to WAV base64."""

    sample_rate = SAMPLE_RATE

    @property
    def patches_per_second(self) -> float: return float(SAMPLE_RATE)
    def push(self, waveform: torch.Tensor) -> torch.Tensor: return waveform.detach().cpu().float().reshape(-1, 1)
    def flush(self) -> torch.Tensor: return torch.zeros(0, 1, dtype=torch.float32)


def hold_suffix(text: str, markers: tuple[str, ...]) -> tuple[str, str]:
    """Split ``text`` into ``(safe_prefix, partial_marker_suffix)`` across SSE chunk boundaries."""
    hold = max((n for m in markers for n in range(1, len(m)) if text.endswith(m[:n])), default=0)
    return (text[:-hold], text[-hold:]) if hold else (text, "")


def normalize_closed_assistant(open_assistant: str) -> str:
    """Canonicalize ``<think>...</think>\\n\\n{said}`` to match ``chat_template.jinja``'s whitespace
    normalization so HuggingFace / vLLM ``continue_final_message=True`` never raises on trim mismatches."""
    head, _, tail = open_assistant.partition(THINK_CLOSE_TAG)
    if THINK_OPEN_TAG in head:
        head = head.split(THINK_OPEN_TAG, 1)[1]
    reasoning = head.replace(THINK_OPEN_TAG, "").strip()
    answer = "" if not tail.strip() else tail.lstrip("\n")
    return f"{THINK_OPEN_TAG}\n{reasoning}\n{THINK_CLOSE_TAG}\n\n{answer}"


def build_chat_payload(adapter, ids: Sequence[int], audio: Sequence[str],
                       temperature: float, max_tokens: int, tools: Sequence[dict] = (),
                       server_parses: bool = False, turn_meta: dict[int, dict] | None = None,
                       top_p: float | None = None, seed: int | None = None,
                       stream_usage: bool = False) -> tuple[dict, bool]:
    """Convert ChatML token ids + ordered WAV base64 clips (+ optional tools/tool metadata) into
    a ``/v1/chat/completions`` payload.

    Returns ``(payload, is_think)`` where ``is_think`` is True when generating inside an open
    ``<think>`` block and False when generating spoken answer text after ``</think>``.
    """
    sp = adapter.special
    turns: list[tuple[list[int], bool]] = []
    cur: list[int] = []
    in_turn = False
    for tok in ids:
        if tok == sp.im_start:
            if in_turn:
                turns.append((cur, False))
            cur, in_turn = [], True
        elif tok == sp.im_end and in_turn:
            turns.append((cur, True))
            cur, in_turn = [], False
        elif in_turn:
            cur.append(tok)
    if in_turn:
        turns.append((cur, False))

    messages: list[dict] = []
    audio_idx = 0
    open_assistant: str | None = None
    meta_map = turn_meta or {}
    for idx, (seg, closed) in enumerate(turns):
        raw_head = adapter.detokenize(seg[:32])
        role, sep, _ = raw_head.partition("\n")
        if not sep:
            role = raw_head.strip()
            body_ids: list[int] = []
        else:
            body_ids = seg[len(adapter.tokenize(role + "\n")):]
        if not closed:
            if role != "assistant":
                raise ValueError(f"expected open assistant turn at end of prompt, got {role!r}")
            open_assistant = adapter.detokenize(body_ids)
            break
        meta = meta_map.get(idx) or {}
        if role == "user":
            clips: list[str] = []
            text_ids: list[int] = []
            for tok in body_ids:
                if tok == sp.audio_pad:
                    if audio_idx >= len(audio):
                        raise ValueError("audio_pad placeholder has no matching WAV clip")
                    clips.append(audio[audio_idx])
                    audio_idx += 1
                elif tok not in (sp.audio_start, sp.audio_end):
                    text_ids.append(tok)
            text = adapter.detokenize(text_ids)
            if clips:
                parts: list[dict] = [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
                                     for b64 in clips]
                if text:
                    parts.append({"type": "text", "text": text})
                messages.append({"role": "user", "content": parts})
            else:
                messages.append({"role": "user", "content": text})
        elif role == "assistant" and meta.get("tool_calls"):
            messages.append({
                "role": "assistant",
                "content": adapter.detokenize(body_ids),
                "tool_calls": format_tool_calls_openai(meta["tool_calls"]),
            })
        elif role == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": meta.get("tool_call_id", ""),
                "content": adapter.detokenize(body_ids),
            })
        else:
            messages.append({"role": role, "content": adapter.detokenize(body_ids)})

    payload: dict = {
        "model": adapter.model,
        "messages": messages,
        "stream": True,
        "temperature": float(temperature),
        "top_p": 1.0 if top_p is None else float(top_p),
        "top_k": -1,
        "max_tokens": int(max_tokens),
        "skip_special_tokens": False,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if stream_usage:
        payload["stream_options"] = {"include_usage": True}
    if tools:
        payload["tools"] = list(tools)
        if not server_parses:
            payload["tool_choice"] = "none"  # vLLM: tools stay in prompt, calls stay in raw text
    if open_assistant is None or open_assistant == f"{THINK_OPEN_TAG}\n":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        payload["stop"] = [THINK_CLOSE_TAG]
        payload["include_stop_str_in_output"] = True
        return payload, True
    if THINK_CLOSE_TAG not in open_assistant:
        messages.append({"role": "assistant", "content": open_assistant})
        payload["add_generation_prompt"] = False
        payload["continue_final_message"] = True
        payload["stop"] = [THINK_CLOSE_TAG]
        payload["include_stop_str_in_output"] = True
        return payload, True
    messages.append({"role": "assistant", "content": normalize_closed_assistant(open_assistant)})
    payload["add_generation_prompt"] = False
    payload["continue_final_message"] = True
    payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload, False
