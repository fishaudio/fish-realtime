"""OpenAI-compatible chat client: offline servers (vLLM, vLLM-Omni, SGLang) and our gateways.

One request per item: the audio as ``audio_url`` data URLs, then the prompt text, in one user turn (Audio
MultiChallenge replays its conversation as role-tagged turns instead). The reply's reasoning is split off by the
rules in ``_parse_completion``; what remains is the answer that is scored.
"""

import asyncio
import base64
import concurrent.futures
import functools
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import httpx
from tqdm import tqdm

from fish_realtime_eval.clients.common import SystemPrompt as SystemPromptResolution
from fish_realtime_eval.clients.common import resolve_system_prompt
from fish_realtime_eval.items import ErrorInfo, Item as EvalItem
from fish_realtime_eval.net import keepalive_transport


class ConfigurationError(ValueError):
    def __init__(self, message: str, **details: object) -> None:
        super().__init__(f"{message} {details}" if details else message)




@dataclass
class VllmAudioConfig:
    """Configuration for vLLM audio inference."""

    api_url: str = "http://127.0.0.1:8000"
    model: Optional[str] = None
    api_key: str = ""
    max_concurrent: int = 32
    max_retries: int = 10
    timeout_s: float = 300
    system_prompt: Optional[str] = None
    prompt: Optional[str] = None
    task: str = "audio_qa"
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 30
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    audio_mime: str = "audio/wav"
    # Re-encode every audio as 16-bit PCM WAV before sending, for servers that read
    # WAV with Python's ``wave`` module and accept nothing else (Sophon-Realtime's
    # gateway rejects float, 24/32-bit and compressed files). Off: the file is sent
    # as stored.
    audio_pcm16: bool = False
    # Send only the last N exchanges of a multi-turn history (an exchange: user
    # turns, then the assistant's reply), for servers that read no further back.
    # Sophon-Realtime's gateway keeps the last 4; long audio histories beyond that
    # only exceed its 64 MiB request limit. None sends the whole history.
    max_history_turns: Optional[int] = None
    # With audio_pcm16: also convert to mono at this rate the way Sophon-Realtime's
    # gateway does on arrival (channel mean, linear interpolation), so the model
    # gets the same samples up to 16-bit rounding in a request small enough for
    # its 64 MiB limit. None keeps the file's own rate and channels.
    audio_pcm16_rate: Optional[int] = None
    enable_thinking: Optional[bool] = None
    # Whether the chat template renders the opening <think> into the prompt when
    # thinking is on (Fish/Qwen's assistant prefix). None means it does. False is
    # for templates that leave it to the model (Qwen3-style, e.g. MiniCPM-o):
    # a completion without <think> is then a direct answer, not hidden reasoning.
    thinking_prefilled: Optional[bool] = None
    max_tokens: Optional[int] = None
    # None leaves these out of the request (server defaults).
    presence_penalty: Optional[float] = None
    min_p: Optional[float] = None

    @property
    def completion_url(self) -> str:
        return f"{self.api_url}/v1/chat/completions"


def infer_with_vllm(
    items: Iterable[EvalItem],
    config: VllmAudioConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    _resolve_model(config)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        _run_in_new_loop(items, config, on_item_complete)
    else:
        asyncio.run(_infer_all(items, config, on_item_complete))


def _run_in_new_loop(
    items: Iterable[EvalItem],
    config: VllmAudioConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    result_holder: dict[str, Exception | None] = {"error": None}

    def _runner() -> None:
        try:
            asyncio.run(_infer_all(items, config, on_item_complete))
        except Exception as exc:  # pragma: no cover - defensive
            result_holder["error"] = exc

    thread = threading.Thread(target=_runner)
    thread.start()
    thread.join()
    if result_holder["error"]:
        raise result_holder["error"]


async def _infer_all(
    items: Iterable[EvalItem],
    config: VllmAudioConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    semaphore = asyncio.Semaphore(max(1, config.max_concurrent))

    # Set the default thread pool to match max_concurrent so that
    # asyncio.to_thread calls (e.g. on_item_complete fsync) don't get
    # bottlenecked by the default pool size of min(32, cpu_count+4).
    max_workers = max(1, config.max_concurrent)
    loop = asyncio.get_running_loop()
    loop.set_default_executor(
        concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    )

    # Convert to list to get total count for progress bar
    items_list: List[EvalItem] = list(items)
    desc = f"vLLM {config.task.upper()}"
    pbar = tqdm(total=len(items_list), desc=desc, unit="audio")

    async def _run_with_progress(item: EvalItem, client: httpx.AsyncClient) -> None:
        await _infer_one(item, client, config, semaphore, on_item_complete)
        pbar.update(1)

    # max_keepalive_connections=0: no socket reuse. Reused keep-alive sockets race the server's idle reap
    # (ServerDisconnected / ReadError); without reuse those errors are gone and high concurrency is faster.
    limits = httpx.Limits(max_connections=max(1, config.max_concurrent), max_keepalive_connections=0)
    async with httpx.AsyncClient(limits=limits, transport=keepalive_transport(limits)) as client:
        tasks = [_run_with_progress(item, client) for item in items_list]
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, Exception):
                    logging.error("Unexpected error in vLLM inference task: %s", r)
        finally:
            pbar.close()


async def _infer_one(
    item: EvalItem,
    client: httpx.AsyncClient,
    config: VllmAudioConfig,
    semaphore: asyncio.Semaphore,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    should_call_complete = False
    async with semaphore:
        start_time = time.time()
        attempts = 0
        total_retries = max(1, config.max_retries)
        system_prompt_resolution = SystemPromptResolution(prompt=None, source="none")
        try:
            for attempt in range(total_retries):
                attempts += 1
                try:
                    if config.task in {"audio_qa", "text_qa"}:
                        prompt_text = item.prompt_text or item.input_text or config.prompt or ""
                    else:
                        prompt_text = None
                    metadata = item.metadata if isinstance(item.metadata, dict) else {}
                    system_prompt_resolution = resolve_system_prompt(
                        metadata,
                        config.system_prompt,
                    )
                    # Build off the event loop: reading + base64-encoding audio
                    # (up to 6 files per few-shot item) is synchronous CPU/IO
                    # work. Done inline it blocks the single event loop thread,
                    # so the max_concurrent coroutines serialize on payload
                    # construction and the backend starves (Running: 0-4 reqs,
                    # GPU bubbles between prefills). to_thread frees the loop to
                    # issue other requests while one payload encodes; the loop's
                    # default executor is sized to max_concurrent in _infer_all.
                    payload = await asyncio.to_thread(
                        _build_payload,
                        item,
                        config,
                        prompt_text,
                        system_prompt_resolution,
                    )
                    headers = _build_headers(config)
                    # timeout_s only bounds the response read (a request queued
                    # behind a full vLLM batch legitimately takes a long time).
                    # connect/write/pool get tight bounds: an unreachable or
                    # freshly-restarted upstream should fail fast and retry on
                    # a new connection, not consume the full read budget.
                    # Serialize off the event loop too: one MMAU-Pro request is up to
                    # ~150 MB of JSON, and encoding many of them inline stalled the loop
                    # long enough for other requests' connects to time out.
                    body = await asyncio.to_thread(_json_body, payload)
                    response = await client.post(
                        config.completion_url,
                        headers={**headers, "Content-Type": "application/json"},
                        content=body,
                        timeout=httpx.Timeout(connect=10.0, read=config.timeout_s, write=120.0, pool=60.0),
                    )
                    response.raise_for_status()
                    result = response.json()
                    choice = result["choices"][0]
                    message = choice["message"]
                    raw_text = message.get("content") or ""
                    server_reasoning = message.get("reasoning") or message.get("reasoning_content")
                    text = raw_text.strip() if isinstance(raw_text, str) else ""
                    _store_success(
                        item,
                        source="vllm",
                        text=text,
                        raw_text=raw_text,
                        server_reasoning=server_reasoning,
                        enable_thinking=config.enable_thinking,
                        thinking_prefilled=config.thinking_prefilled,
                        finish_reason=choice.get("finish_reason"),
                        usage=result.get("usage"),
                        attempts=attempts,
                        latency_ms=_elapsed_ms(start_time),
                        model=config.model or "",
                        system_prompt=system_prompt_resolution.prompt,
                        system_prompt_source=system_prompt_resolution.source,
                        system_prompt_key=system_prompt_resolution.key,
                        prompt=config.prompt or "",
                        task=config.task,
                    )
                    should_call_complete = True
                    break
                except (KeyError, httpx.RequestError, httpx.HTTPStatusError, OSError) as exc:
                    error = _error_from_exception(exc)
                    if not error.retryable and isinstance(exc, OSError):


                        error = ErrorInfo(
                            type="io",
                            message=str(exc),
                            retryable=True,
                        )
                    logging.warning(
                        "vLLM request failed for %s (attempt %s/%s): %s",
                        item.key,
                        attempt + 1,
                        total_retries,
                        error.message,
                    )
                    if attempt < total_retries - 1 and error.retryable:

                        backoff = min(2 ** (attempt + 1), 120)
                        await asyncio.sleep(backoff)
                        continue
                    _store_error(
                        item,
                        source="vllm",
                        error=error,
                        attempts=attempts,
                        latency_ms=_elapsed_ms(start_time),
                        model=config.model or "",
                        system_prompt=system_prompt_resolution.prompt,
                        system_prompt_source=system_prompt_resolution.source,
                        system_prompt_key=system_prompt_resolution.key,
                        prompt=config.prompt or "",
                        task=config.task,
                    )
                    should_call_complete = True
                    break
                except ValueError as exc:
                    error = ErrorInfo(
                        type="io",
                        message=str(exc),
                        retryable=False,
                    )
                    _store_error(
                        item,
                        source="vllm",
                        error=error,
                        attempts=attempts,
                        latency_ms=_elapsed_ms(start_time),
                        model=config.model or "",
                        system_prompt=system_prompt_resolution.prompt,
                        system_prompt_source=system_prompt_resolution.source,
                        system_prompt_key=system_prompt_resolution.key,
                        prompt=config.prompt or "",
                        task=config.task,
                    )
                    should_call_complete = True
                    break
        except Exception as exc:
            # Safety net for unexpected exceptions (TypeError, RuntimeError,
            # json.JSONDecodeError, AttributeError, etc.) that escape the
            # narrow except blocks above.
            error = ErrorInfo(type="unexpected", message=str(exc), retryable=False)
            system_prompt_resolution = resolve_system_prompt(
                item.metadata if isinstance(item.metadata, dict) else {},
                config.system_prompt,
            )
            _store_error(
                item,
                source="vllm",
                error=error,
                attempts=attempts,
                latency_ms=_elapsed_ms(start_time),
                model=config.model or "",
                system_prompt=system_prompt_resolution.prompt,
                system_prompt_source=system_prompt_resolution.source,
                system_prompt_key=system_prompt_resolution.key,
                prompt=config.prompt or "",
                task=config.task,
            )
            should_call_complete = True
    if should_call_complete and on_item_complete is not None:
        try:
            await asyncio.to_thread(on_item_complete, item)
        except Exception:
            logging.exception("on_item_complete callback failed for %s", item.key)


def _detect_audio_mime(path: str, config: VllmAudioConfig) -> str:
    lower_path = path.lower()
    if lower_path.endswith(".mp3"):
        return "audio/mpeg"
    if lower_path.endswith(".flac"):
        return "audio/flac"
    return config.audio_mime


# Bounded LRU cache of audio path -> base64 data URL. speechmmlu's few-shot
# turns reuse a handful of prompt audios across all 8549 items, so without a
# cache the same file is read from disk and base64-encoded thousands of times.
# Keyed by (resolved_path, mime) because the mime is embedded in the data URL.
# maxsize bounds memory: a few hundred distinct few-shot/question audios at a
# few MB of base64 each stays well under 1GB. Larger files are not cached: MMAU-Pro has
# thousands of distinct clips up to ~110 MB, and caching them grew one runner to ~30 GB.
_CACHED_AUDIO_MAX_BYTES = 4 * 1024 * 1024


def _json_body(payload: dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _encode_audio_data_url(resolved_path: str, audio_mime: str) -> str:
    if os.path.getsize(resolved_path) > _CACHED_AUDIO_MAX_BYTES:
        return _encode_audio_data_url_uncached(resolved_path, audio_mime)
    return _encode_audio_data_url_cached(resolved_path, audio_mime)


def _encode_audio_data_url_uncached(resolved_path: str, audio_mime: str) -> str:
    audio_bytes = Path(resolved_path).read_bytes()
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
    return f"data:{audio_mime};base64,{audio_base64}"


_encode_audio_data_url_cached = functools.lru_cache(maxsize=512)(_encode_audio_data_url_uncached)


@functools.lru_cache(maxsize=512)
def _encode_pcm16_data_url(resolved_path: str, resample_hz: Optional[int] = None) -> str:
    """The audio as a 16-bit PCM WAV data URL (same rate and channels)."""
    import io
    import subprocess

    import soundfile as sf

    try:
        # read as float and let the PCM_16 writer scale: reading a float file with
        # dtype="int16" truncates its [-1, 1] samples to silence
        data, rate = sf.read(resolved_path, dtype="float32", always_2d=False)
        buffer = io.BytesIO()
        sf.write(buffer, data, rate, format="WAV", subtype="PCM_16")
        wav = buffer.getvalue()
    except (RuntimeError, sf.LibsndfileError):  # a format libsndfile cannot read
        wav = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", resolved_path, "-f", "wav", "-acodec", "pcm_s16le", "-"],
            check=True, capture_output=True,
        ).stdout
    if resample_hz:
        wav = _resample_pcm16_wav(wav, resample_hz)
    return "data:audio/wav;base64," + base64.b64encode(wav).decode("utf-8")


def _resample_pcm16_wav(wav: bytes, rate_out: int) -> bytes:
    """Mono 16-bit WAV at rate_out, converted as Sophon-Realtime's gateway does."""
    import io
    import wave

    import numpy as np

    with wave.open(io.BytesIO(wav)) as reader:
        channels, rate = reader.getnchannels(), reader.getframerate()
        raw = reader.readframes(reader.getnframes())
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    if channels > 1:
        x = x[: len(x) // channels * channels].reshape(-1, channels).mean(1)
    if rate != rate_out and len(x):
        x = np.interp(np.arange(0, len(x), rate / rate_out), np.arange(len(x)), x).astype(np.float32)
    pcm = np.clip(np.round(x * 32768), -32768, 32767).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate_out)
        writer.writeframes(pcm)
    return buffer.getvalue()


def _audio_data_url(audio_path: str, config: VllmAudioConfig) -> str:
    resolved = str(Path(audio_path).resolve())
    if config.audio_pcm16:
        return _encode_pcm16_data_url(resolved, config.audio_pcm16_rate)
    return _encode_audio_data_url(resolved, _detect_audio_mime(audio_path, config))


def _last_exchanges(turns: list[dict], keep: int) -> list[dict]:
    """The current user turns plus the last ``keep`` exchanges before them."""
    end = len(turns)
    while end and turns[end - 1]["role"] == "user":
        end -= 1
    starts = [i for i in range(end)
              if turns[i]["role"] == "user" and (i == 0 or turns[i - 1]["role"] != "user")]
    if len(starts) <= keep:
        return turns
    return turns[starts[-keep]:] if keep else turns[end:]


def _build_few_shot_messages(
    item: EvalItem,
    config: VllmAudioConfig,
    system_prompt_resolution: SystemPromptResolution,
) -> list[dict]:
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    messages = []
    system_prompt = system_prompt_resolution.prompt
    if system_prompt:
        messages.append(
            {
                "role": "system",
                "content": [{"type": "text", "text": system_prompt}],
            }
        )
    turns = list(metadata.get("few_shot_turns", []))
    if config.max_history_turns is not None:
        turns = _last_exchanges(turns, config.max_history_turns)
    for turn in turns:
        content = []
        audio_path = turn.get("audio_path")
        if audio_path:
            data_url = _audio_data_url(audio_path, config)
            content.append({"type": "audio_url", "audio_url": {"url": data_url}})
        text = turn.get("text")
        if text:
            content.append({"type": "text", "text": text})
        messages.append({"role": turn["role"], "content": content})
    return messages


def _audio_parts(item: EvalItem, audio_path: str) -> list[str]:
    """The audio files of one request, in order: ``metadata["input_audios"]``
    when an item lists several (MMAU-Pro's multi-audio items, one audio part
    each), else the single audio. The list must start with ``input_audio``."""
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    several = metadata.get("input_audios")
    if several is None:
        return [audio_path]
    if not isinstance(several, list) or not several or not all(isinstance(path, str) and path for path in several):
        raise ValueError(f"EvalItem '{item.key}': input_audios must be a non-empty list of paths")
    if several[0] != audio_path:
        raise ValueError(f"EvalItem '{item.key}': input_audios must start with the item's audio")
    return list(several)


def _build_payload(
    item: EvalItem,
    config: VllmAudioConfig,
    prompt_text: Optional[str] = None,
    system_prompt_resolution: Optional[SystemPromptResolution] = None,
) -> dict:
    if not config.model:
        raise ConfigurationError("vLLM model not configured", param="model")
    audio_path = item.input_audio or item.target_audio or item.hyp_audio
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    if system_prompt_resolution is None:
        system_prompt_resolution = resolve_system_prompt(metadata, config.system_prompt)
    if metadata.get("few_shot_turns"):
        messages = _build_few_shot_messages(item, config, system_prompt_resolution)
    else:
        content = []
        if audio_path:
            for path in _audio_parts(item, audio_path):
                data_url = _audio_data_url(path, config)
                content.append({"type": "audio_url", "audio_url": {"url": data_url}})
        text_content = prompt_text if prompt_text is not None else config.prompt
        if text_content:
            content.append({"type": "text", "text": text_content})
        if not content:
            raise ValueError(f"EvalItem '{item.key}' has neither audio nor text content")
        messages = []
        system_prompt = system_prompt_resolution.prompt
        if system_prompt:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_prompt}],
                }
            )
        messages.append(
            {
                "role": "user",
                "content": content,
            }
        )
    payload = {
        "messages": messages,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "top_k": config.top_k,
        "repetition_penalty": config.repetition_penalty,
        "frequency_penalty": config.frequency_penalty,
        "model": config.model,
    }
    for key in ("presence_penalty", "min_p"):
        value = getattr(config, key)
        if value is not None:
            payload[key] = value
    if config.enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": config.enable_thinking}
    if config.max_tokens is not None:
        payload["max_tokens"] = config.max_tokens
    return payload


def _build_headers(config: VllmAudioConfig) -> dict:
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    return headers


def _error_from_exception(exc: Exception) -> ErrorInfo:
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        retryable = status >= 500 or status == 429
        response_detail = exc.response.text.strip()[:1000] or None
        return ErrorInfo(
            type="http",
            message=str(exc),
            retryable=retryable,
            http_status=status,
            detail=response_detail,
        )
    if isinstance(exc, httpx.TimeoutException):
        return ErrorInfo(type="timeout", message=str(exc), retryable=True)
    if isinstance(exc, httpx.RequestError):
        return ErrorInfo(type="network", message=str(exc), retryable=True)
    return ErrorInfo(type="exception", message=str(exc), retryable=False)


_THINK_PATTERN = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


def _extract_thinking(
    text: str,
    *,
    expect_prefilled_thinking: bool = False,
    expect_open_tag: bool = False,
    stopped: bool = False,
) -> tuple[str, str | None]:
    """Extract and remove <think>...</think> blocks from model output.

    Returns (cleaned_text, thinking_content). Handles three cases:
      1. Well-formed `<think>…</think>` pairs (Qwen3-style thinking output).
      2. Orphan leading `</think>` (model skipped the opening tag — seen on
         fish-omni voice-in when thinking is partially suppressed).
      3. A prefixed `<think>` supplied by the chat template whose completion
         never writes `</think>`. Cut off by the token limit (``stopped``
         false): the entire completion is hidden reasoning and there is no
         visible answer to score. Ended by the model itself (``stopped``):
         the completion is its response (stray `<think>` tags dropped).
      4. With ``expect_open_tag`` (the model writes its own `<think>`), a
         `<think>` that is never closed. Cut off by the token limit
         (``stopped`` false): everything from it on is reasoning. Ended by the
         model itself (``stopped``: finish_reason "stop"): the text after it is
         the model's response, e.g. MiniCPM-o 4.5 writing `<think>` and then
         only its answer, or `<think><think>A` — stray `<think>` tags dropped.
    One rule for both: an unclosed think block is reasoning only when the
    token limit cut it off.
    """
    if expect_prefilled_thinking and "</think>" not in text:
        if stopped:
            return text.replace("<think>", "").strip(), None
        return "", text.strip() or None
    thinking_parts = _THINK_PATTERN.findall(text)
    cleaned = _THINK_PATTERN.sub("", text)
    # No complete pair is left, so every leftover `</think>` comes before every leftover `<think>`.
    # Orphan closing tags (opening tag skipped, or a block closed twice): everything up to the LAST one is
    # reasoning, as in scoring's strip_thinking; e.g. Sage writes `<think>…</think>\n\n</think>\n\n<think>\nC`.
    if "</think>" in cleaned:
        head, _, cleaned = cleaned.rpartition("</think>")
        orphan = head.replace("</think>", "\n").strip()
        if orphan:
            thinking_parts.append(orphan)
    # A `<think>` left after that is never closed: reasoning only when the token limit cut it off.
    if (expect_open_tag or expect_prefilled_thinking) and "<think>" in cleaned:
        cleaned, _, unclosed = cleaned.partition("<think>")
        if stopped:
            cleaned = f"{cleaned}\n{unclosed.replace('<think>', '')}"
        else:
            thinking_parts.append(unclosed)
    cleaned = cleaned.strip()
    thinking = "\n".join(part.strip() for part in thinking_parts).strip() or None
    return cleaned, thinking


def _parse_completion(
    text: str,
    *,
    enable_thinking: Optional[bool],
    thinking_prefilled: Optional[bool],
    finish_reason: Optional[str],
    server_reasoning: Optional[str] = None,
) -> tuple[str, Optional[str], str]:
    """(answer, thinking, thinking_state) for one completion; also used to re-parse saved raw outputs.

    A reasoning parser already separates the two channels, so content is the visible answer even though it
    contains no inline closing tag. Otherwise account for Fish/Qwen's assistant-prefix protocol (`<think>` is
    rendered in the prompt and is absent from the returned completion) and for templates that leave `<think>` to
    the model. With thinking off the template prefills an empty think block, so a `<think>` in the completion is
    the model opening one on its own (MiniCPM-o 4.5 / Venus / Sage do): same rules as a self-opened tag. One rule
    everywhere: an unclosed think block is reasoning only when the token limit cut it off (finish_reason
    "length"); when the model ended it itself, what it wrote is its answer.
    """
    if server_reasoning:
        return text.strip(), server_reasoning, "server_separated"
    prefilled = enable_thinking is True and thinking_prefilled is not False
    # Without a prefilled tag (thinking on with a template that leaves `<think>` to the model, thinking off, or
    # the switch not sent at all, e.g. a gateway backend), a `<think>` in the completion is the model's own.
    open_tag = not prefilled
    stopped = finish_reason == "stop"
    cleaned, thinking = _extract_thinking(
        text, expect_prefilled_thinking=prefilled, expect_open_tag=open_tag, stopped=stopped
    )
    rest = _THINK_PATTERN.sub("", text).rpartition("</think>")[2]
    prefill_open = prefilled and "</think>" not in text and bool(text.strip())  # the prefilled block never closed
    tail_open = "<think>" in rest  # a block opened after every closed one, never closed
    if stopped and (prefill_open or tail_open):
        state = "unclosed_stop_as_answer"
    elif tail_open:
        state = "unclosed"
    elif "</think>" in text:
        state = "closed"
    elif prefill_open:
        state = "unclosed_prefill"
    else:
        state = "none"
    return cleaned, thinking, state


def _elapsed_ms(start_time: float) -> int:
    return int((time.time() - start_time) * 1000)


def _resolve_audio_path(item: EvalItem) -> Path:
    audio_path = item.input_audio or item.target_audio or item.hyp_audio
    if not audio_path:
        raise ValueError(f"EvalItem '{item.key}' has no audio (input_audio, target_audio, hyp_audio all None)")
    return Path(audio_path).resolve()


def _store_success(
    item: EvalItem,
    *,
    source: str,
    text: str,
    raw_text: str,
    server_reasoning: Optional[str] = None,
    enable_thinking: Optional[bool] = None,
    thinking_prefilled: Optional[bool] = None,
    finish_reason: Optional[str] = None,
    usage: Optional[dict] = None,
    attempts: int,
    latency_ms: int,
    model: str,
    system_prompt: Optional[str],
    prompt: str,
    task: str,
    system_prompt_source: Optional[str] = None,
    system_prompt_key: Optional[str] = None,
) -> None:
    cleaned_text, thinking, thinking_state = _parse_completion(
        text,
        enable_thinking=enable_thinking,
        thinking_prefilled=thinking_prefilled,
        finish_reason=finish_reason,
        server_reasoning=server_reasoning,
    )
    item.hyp_text = cleaned_text
    item.metadata.pop("error", None)
    item.metadata.update(
        {
            "status": "ok" if cleaned_text else "empty",
            "source": source,
            "attempts": attempts,
            "latency_ms": latency_ms,
            "model": model,
            "system_prompt": system_prompt,
            "system_prompt_source": system_prompt_source,
            "system_prompt_key": system_prompt_key,
            "prompt": prompt,
            "task": task,
            "raw_text": raw_text,
            "thinking": thinking,
            "thinking_state": thinking_state,
            "finish_reason": finish_reason,
            "usage": usage,
        }
    )


def _store_error(
    item: EvalItem,
    *,
    source: str,
    error: ErrorInfo,
    attempts: int,
    latency_ms: int,
    model: str,
    system_prompt: Optional[str],
    prompt: str,
    task: str,
    system_prompt_source: Optional[str] = None,
    system_prompt_key: Optional[str] = None,
) -> None:
    item.hyp_text = None
    item.metadata.update(
        {
            "status": "error",
            "source": source,
            "attempts": attempts,
            "latency_ms": latency_ms,
            "model": model,
            "system_prompt": system_prompt,
            "system_prompt_source": system_prompt_source,
            "system_prompt_key": system_prompt_key,
            "prompt": prompt,
            "task": task,
            "error": str(error),
        }
    )


def _resolve_model(config: VllmAudioConfig) -> None:
    if config.model:
        return
    try:
        response = httpx.get(f"{config.api_url}/v1/models", timeout=5.0)
        response.raise_for_status()
        models = response.json().get("data", [])
        if models:
            model_id = models[0].get("id")
            if model_id:
                config.model = model_id
                return
    except httpx.HTTPError as exc:
        logging.warning("Failed to detect model from /v1/models: %s", exc)
    raise ConfigurationError(
        "Unable to detect model from vLLM server",
        hint="set client.model in the model config or make /v1/models reachable",
    )

