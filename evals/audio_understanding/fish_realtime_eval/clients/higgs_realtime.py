"""Higgs Realtime (Boson AI) client for audio question answering.

Higgs Realtime 1.5 is reachable only through a WebSocket voice session
(``wss://api.boson.ai/v1/realtime``, OpenAI GA Realtime compatible). Each
benchmark item gets its own fresh session, so nothing carries over between
items.

The session uses manual turn submission (``turn_detection: null``), which the
docs describe for exactly this case: audio accumulates until the client
commits it, and nothing is generated until ``response.create``. So the model
hears each clip whole before it may answer, as in the MOSS-Live and
Sage-Interaction protocols:

* History turns (AudioMC) are replayed in order: user audio is appended and
  committed, user text and the dataset's assistant replies are added as
  conversation items. No reply is generated during the replay.
* The final user turn's audio is committed, its text prompt (MMAU, MMAR,
  MMSU) follows as a user text item, and ``response.create`` asks for the
  answer. An audio-only item (Big Bench Audio, AudioMC) gets
  ``response.create`` right after its audio.

The answer is the transcript of the spoken reply (``output_modalities``
audio, the product's normal mode) or the text reply in text mode. With
reasoning on, the reply opens with a short spoken preamble ("Hang tight...");
it is part of the answer, as a listener hears it. The reasoning itself is
never sent by the API.

Real-time mode (``turn_detection: server_vad`` or ``semantic_vad``) plays an
item the way the MOSS-Live protocol does, with the server's own turn taking:

* Audio is streamed as a live microphone at 1x (``chunk_ms`` frames, silence
  between and after clips). The server's VAD turns detected speech into user
  items and starts a reply at every end of speech. Audio the VAD never takes
  as speech stays in the input buffer, and the server attaches it to the next
  user message.
* Replies started during history turns, and during the final clip, are
  cancelled and their items deleted, so the history keeps only the dataset's
  turns. An audio-only final turn holds the replies that started no more than
  ``EARLY_S`` (1 s) before its last voiced frame (a reply
  up to 1 s early counts, an earlier one does not), on the server's audio
  timeline: a reply's start is the ``audio_end_ms`` of the end of speech that
  triggered it, the clip's last voiced frame is its byte position in the audio
  sent since the session began. A held reply is withdrawn as soon as the server
  hears more speech, running or finished (it answered part of the clip), and a
  reply announced while speech is going on is cancelled. Once the turn has
  settled, the newest reply started after the last detected end of speech is
  the answer; a server reply that arrives later is held to the same 1 s rule.
* A typed question (MMAU, MMAR, MMSU, MMAU-Pro) follows the settled clip as a
  user text message, then ``response.create``.
* With no answer, reminders follow after ``auto_reply_wait_s`` of quiet: a
  ``response.create`` carrying ``trigger_instructions``, or, when the final
  clip was never detected as speech, a typed reminder that carries the
  buffered audio. After ``max_triggers`` requests the item fails with "no
  answer after N requests" and is not retried (model silence).
* Client delegation (``delegation: client``): the session declares a
  ``delegate`` function tool. A call is answered by ``delegate_model`` (the
  same backend contract as MOSS-Live client delegation), returned as a
  ``function_call_output``, and followed by ``response.create``; the answer is
  the completed replies after the results, else the accepted reply.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Optional

from tqdm import tqdm

from fish_realtime_eval.items import ErrorInfo, Item as EvalItem
from fish_realtime_eval.clients.common import resolve_system_prompt
from fish_realtime_eval.clients.moss_live import (
    BYTES_PER_MS,
    SAMPLE_RATE,
    FatalSessionError,
    MossLiveConfig,
    RetryableSessionError,
    _Mic,
    _redact,
    _safe_error,
    ask_delegate,
    item_turns,
    load_pcm16,
    voiced_end,
)

logger = logging.getLogger(__name__)

# Rule for all models: a reply that starts no more than 1 s before the end of the spoken question counts; one
# that starts earlier does not (gateways/sophon_rt_gateway.py EARLY_S).
EARLY_S = 1.0

# 10 s of 16 kHz PCM16 per append: 427 KB of base64, under the 1 MiB event cap.
APPEND_BYTES = SAMPLE_RATE * 2 * 10
ANSWER_TAG = "benchmark-answer"
FATAL_ERROR_TYPES = {"authentication_error", "permission_error"}
FATAL_CLOSE_CODES = {3000}  # invalid key


RATE_LIMIT_COOLDOWN_S = 30.0


def _rate_limited(exc: BaseException) -> bool:
    """Server throttling, seen as a 4429 close with reason "Rate limit exceeded",
    a rate_limit_exceeded error, or a session.update failing on an HTTP 429."""
    text = str(exc).lower()
    return "rate limit" in text or "rate_limit" in text or "http 429" in text


class QuotaExhausted(FatalSessionError):
    """The key has no balance left: the whole run stops, unanswered items stay
    unrecorded, and a rerun with another funded key resumes where it stopped."""


def key_fingerprint(api_key: str) -> str:
    import hashlib

    return hashlib.sha256(api_key.encode()).hexdigest()[:8]


@dataclass
class HiggsRealtimeConfig:
    api_key: str = ""
    url: str = "wss://api.boson.ai/v1/realtime"
    model: str = "higgs-realtime-1.5"
    # "on" (the API default) or "off"; None leaves the session default.
    reasoning: Optional[str] = None
    output_modality: str = "audio"
    max_concurrent: int = 4
    # Sessions per item: a failed or cancelled reply ends its session (its partial
    # output stays in that conversation), and the item is replayed in a fresh one.
    max_retries: int = 3
    system_prompt: Optional[str] = None
    answer_timeout_s: float = 300.0
    connect_timeout_s: float = 30.0
    # Session opens are spaced: simultaneous handshakes on one key make the
    # server refuse some as an invalid key (close 3000).
    connect_interval_s: float = 0.5
    # Throttled attempts (all sessions then pause RATE_LIMIT_COOLDOWN_S) do not
    # use up max_retries, up to this many per item.
    max_rate_limit_waits: int = 10
    request_timeout_s: float = 30.0
    ffmpeg_bin: Optional[str] = None
    task: str = "audio_qa"
    # Real-time mode: None submits each clip whole with manual turns (the
    # original protocol); "server_vad" or "semantic_vad" streams the audio at
    # 1x and lets the server take turns (documented defaults: threshold 0.85,
    # prefix_padding_ms 300, silence_duration_ms 500, min_speech_duration 0.125).
    turn_detection: Optional[str] = None
    chunk_ms: int = 100
    settle_s: float = 1.0
    auto_reply_wait_s: float = 4.0
    max_triggers: int = 2
    trigger_instructions: str = "Please answer the question."
    # "client" (real-time mode only): the model may call a delegate function
    # tool, answered by delegate_model (OpenAI-compatible chat API at delegate_url).
    delegation: Optional[str] = None
    delegate_url: str = "https://openrouter.ai/api/v1"
    delegate_model: str = "deepseek/deepseek-v4.1-flash"
    delegate_api_key: str = ""
    delegate_extra: Optional[Dict[str, Any]] = None
    delegate_max_chars: int = 180
    delegate_max_tokens: int = 16384
    delegate_timeout_s: float = 420.0
    max_delegations: int = 3
    delegate_reply_wait_s: float = 30.0
    delegate_start_wait_s: float = 5.0

    def __post_init__(self) -> None:
        if self.reasoning not in (None, "on", "off"):
            raise ValueError("reasoning must be 'on', 'off' or null")
        if self.output_modality not in ("audio", "text"):
            raise ValueError("output_modality must be 'audio' or 'text'")
        for name in ("max_concurrent", "max_retries"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.turn_detection not in (None, "server_vad", "semantic_vad"):
            raise ValueError("turn_detection must be null, 'server_vad' or 'semantic_vad'")
        if self.delegation not in (None, "client"):
            raise ValueError("delegation must be null or 'client'")
        if self.delegation and not self.turn_detection:
            raise ValueError("delegation needs the real-time mode (turn_detection)")


# Keys (by fingerprint) that have opened a session in this process. The server
# can refuse a valid key as invalid under a burst of handshakes, so a key
# refusal is fatal only until the key has worked once.
_VERIFIED_KEYS: set = set()


def _key_refused(config: HiggsRealtimeConfig, message: str) -> Exception:
    if key_fingerprint(config.api_key) in _VERIFIED_KEYS:
        return RetryableSessionError(f"{message} (the key has worked before; retrying)")
    return FatalSessionError(message)


def _closed(exc: Exception, config: HiggsRealtimeConfig) -> Exception:
    """Classify a closed connection by its close code."""
    rcvd = getattr(exc, "rcvd", None)
    code = getattr(rcvd, "code", None)
    if code == 4429 and "rate limit" in str(getattr(rcvd, "reason", "") or "").lower():
        # 4429 also closes throttled sessions; a billing refusal carries an
        # insufficient_quota error event (raised when read) and another reason.
        return RetryableSessionError(f"rate limited (close code 4429): {exc}")
    if code == 4429:
        return QuotaExhausted(f"billing refused (close code 4429): {exc}")
    if code in FATAL_CLOSE_CODES:
        return _key_refused(config, f"connection closed with code {code}: {exc}")
    return RetryableSessionError(f"connection closed (code {code})")


def _handshake_refused(exc: Exception, config: HiggsRealtimeConfig) -> Exception:
    """Classify an HTTP refusal of the WebSocket upgrade."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    body = bytes(getattr(getattr(exc, "response", None), "body", b"") or b"").decode("utf-8", "replace")
    if status == 429 and "insufficient_quota" in body:
        return QuotaExhausted(f"billing refused at connect (HTTP 429): {body[:200]}")
    if status in (401, 403):
        return _key_refused(config, f"connect refused (HTTP {status}): {body[:200]}")
    return RetryableSessionError(f"connect refused (HTTP {status}): {body[:200]}")


class _Pacer:
    """Spaces session opens by a minimum interval across concurrent items."""

    def __init__(self, interval_s: float) -> None:
        self.interval_s = interval_s
        self.lock = asyncio.Lock()
        self.last = float("-inf")
        self.resume_at = float("-inf")

    def cooldown(self, seconds: float) -> None:
        """Hold every session open for a while (the server is throttling)."""
        self.resume_at = max(self.resume_at, time.monotonic() + seconds)

    async def wait(self) -> None:
        async with self.lock:
            # A cooldown may be imposed while we sleep, so recheck after each wake.
            while (delay := max(self.last + self.interval_s, self.resume_at) - time.monotonic()) > 0:
                await asyncio.sleep(delay)
            self.last = time.monotonic()


class _Session:
    def __init__(self, ws: Any, config: HiggsRealtimeConfig) -> None:
        self.ws = ws
        self.config = config
        self.session_id: Optional[str] = None
        self.reasoning: Optional[str] = None
        self.events = 0
        self.usage: Dict[str, int] = {}
        self.errors: List[Dict[str, Any]] = []

    async def send(self, event: Dict[str, Any]) -> None:
        import websockets

        try:
            await self.ws.send(json.dumps(event))
        except websockets.ConnectionClosed as exc:
            # A billing refusal can close the socket before we read its error event.
            raise _closed(exc, self.config) from exc

    async def next_event(self, deadline: float) -> Dict[str, Any]:
        import websockets

        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise RetryableSessionError("timed out waiting for the server")
        try:
            message = await asyncio.wait_for(self.ws.recv(), timeout)
        except asyncio.TimeoutError as exc:
            raise RetryableSessionError("timed out waiting for the server") from exc
        except websockets.ConnectionClosed as exc:
            raise _closed(exc, self.config) from exc
        event = json.loads(message)
        self.events += 1
        if event.get("type") == "error":
            error = event.get("error") or {}
            self.errors.append({k: error.get(k) for k in ("type", "code", "message")})
            if error.get("type") == "insufficient_quota":
                raise QuotaExhausted(f"insufficient_quota: {error.get('message')}")
            if error.get("type") in FATAL_ERROR_TYPES:
                raise _key_refused(self.config, f"{error.get('type')}: {error.get('message')}")
        elif event.get("type") == "response.done":
            for key, value in ((event.get("response") or {}).get("usage") or {}).items():
                if isinstance(value, int):
                    self.usage[key] = self.usage.get(key, 0) + value
        return event

    async def wait_for(self, done: Callable[[Dict[str, Any]], bool], timeout: float,
                       fail: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            event = await self.next_event(deadline)
            if done(event):
                return event
            if fail is not None and fail(event):
                error = event.get("error") or {}
                raise RetryableSessionError(f"{error.get('type')}/{error.get('code')}: {error.get('message')}")

    async def configure(self, system_prompt: Optional[str]) -> None:
        config = self.config
        session: Dict[str, Any] = {
            "type": "realtime",
            "model": config.model,
            "output_modalities": [config.output_modality],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE}, "turn_detection": None}},
        }
        if config.reasoning is not None:
            session["reasoning"] = {"effort": config.reasoning}
        if system_prompt:
            session["instructions"] = system_prompt
        await self.send({"type": "session.update", "session": session})
        event = await self.wait_for(lambda e: e.get("type") == "session.created", config.request_timeout_s,
                                    fail=lambda e: e.get("type") == "error")
        created = event.get("session") or {}
        self.session_id = created.get("id")
        _VERIFIED_KEYS.add(key_fingerprint(config.api_key))
        self.reasoning = (created.get("reasoning") or {}).get("effort")
        if config.reasoning is not None and self.reasoning != config.reasoning:
            raise FatalSessionError(f"session reports reasoning {self.reasoning!r}, asked for {config.reasoning!r}")

    async def commit_audio(self, pcm: bytes) -> None:
        for start in range(0, len(pcm), APPEND_BYTES):
            chunk = pcm[start:start + APPEND_BYTES]
            await self.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode()})
        await self.send({"type": "input_audio_buffer.commit"})
        await self.wait_for(lambda e: e.get("type") == "input_audio_buffer.committed",
                            self.config.request_timeout_s, fail=lambda e: e.get("type") == "error")

    async def add_message(self, role: str, text: str, item_id: str) -> None:
        part = "input_text" if role == "user" else "text"
        await self.send({"type": "conversation.item.create",
                         "item": {"id": item_id, "type": "message", "role": role,
                                  "content": [{"type": part, "text": text}]}})
        await self.wait_for(lambda e: e.get("type") == "conversation.item.done"
                            and (e.get("item") or {}).get("id") == item_id,
                            self.config.request_timeout_s, fail=lambda e: e.get("type") == "error")

    async def answer(self, attempt: int) -> Dict[str, Any]:
        """Request one reply and read it to its response.done."""
        tag = f"{ANSWER_TAG}-{attempt}"
        await self.send({"type": "response.create", "event_id": tag, "response": {"metadata": {"request": tag}}})
        deadline = time.monotonic() + self.config.answer_timeout_s
        response_id = None
        parts: Dict[tuple, str] = {}
        deltas: Dict[tuple, List[str]] = {}
        while True:
            event = await self.next_event(deadline)
            kind = event.get("type")
            if kind == "response.created":
                response = event.get("response") or {}
                if (response.get("metadata") or {}).get("request") == tag:
                    response_id = response.get("id")
            elif kind == "error" and response_id is None:
                error = event.get("error") or {}
                raise RetryableSessionError(f"response.create rejected: {error.get('code')}: {error.get('message')}")
            elif response_id is None or event.get("response_id", (event.get("response") or {}).get("id")) != response_id:
                continue
            elif kind in ("response.output_audio_transcript.delta", "response.output_text.delta"):
                deltas.setdefault((event.get("output_index"), event.get("content_index")), []).append(event.get("delta") or "")
            elif kind == "response.output_audio_transcript.done":
                parts[(event.get("output_index"), event.get("content_index"))] = event.get("transcript") or ""
            elif kind == "response.output_text.done":
                parts[(event.get("output_index"), event.get("content_index"))] = event.get("text") or ""
            elif kind == "response.done":
                response = event.get("response") or {}
                for key, pieces in deltas.items():
                    parts.setdefault(key, "".join(pieces))
                text = " ".join(parts[key].strip() for key in sorted(parts, key=str) if parts[key].strip())
                return {"response_id": response_id, "status": response.get("status"),
                        "status_details": response.get("status_details"), "text": text}


async def run_item(item: EvalItem, config: HiggsRealtimeConfig, system_prompt: Optional[str],
                   pacer: Optional[_Pacer] = None) -> Dict[str, Any]:
    if config.turn_detection:
        return await run_item_live(item, config, system_prompt, pacer)
    from websockets.asyncio.client import connect

    turns = item_turns(item)
    # ffmpeg runs off the event loop that serves every open session.
    pcm = await asyncio.to_thread(
        lambda: {i: load_pcm16(t.audio_path, config.ffmpeg_bin) for i, t in enumerate(turns) if t.audio_path})
    url = f"{config.url}?model={config.model}"
    started = time.monotonic()
    from websockets.exceptions import InvalidStatus

    if pacer is not None:
        await pacer.wait()
    try:
        ws_cm = await connect(url, additional_headers={"Authorization": f"Bearer {config.api_key}"},
                              open_timeout=config.connect_timeout_s, max_size=None)
    except InvalidStatus as exc:
        raise _handshake_refused(exc, config) from exc
    async with ws_cm as ws:
        session = _Session(ws, config)
        await session.configure(system_prompt)
        for index, turn in enumerate(turns):
            if index in pcm:
                await session.commit_audio(pcm[index])
            if turn.text:
                await session.add_message(turn.role, turn.text, f"turn{index}")
        reply = await session.answer(1)
        replies = [{k: reply[k] for k in ("response_id", "status", "status_details")}]
        if reply["status"] != "completed":
            # Never ask again in this session: a partial reply would condition the next.
            raise RetryableSessionError(f"reply {reply['status']}: {reply.get('status_details')}")
    return {
        "text": reply["text"],
        "raw_text": reply["text"],
        "status": reply["status"],
        "session_id": session.session_id,
        "reasoning": session.reasoning,
        "replies": replies,
        "audio_s": round(sum(len(v) for v in pcm.values()) / (2 * SAMPLE_RATE), 3),
        "turns": len(turns),
        "seconds": round(time.monotonic() - started, 3),
        "events": session.events,
        "errors": session.errors,
        "usage": session.usage,
    }


# --- real-time mode ----------------------------------------------------------

DELEGATE_TAG = "benchmark-delegation"
SETTLE_TIMEOUT_S = 15.0
# Requests the server refuses outright; the request may be sent again.
REQUEST_REJECTIONS = {"user_speech_in_progress", "voice_output_task_ongoing",
                      "conversation_already_has_active_response"}


class NoAnswer(FatalSessionError):
    """The model gave no answer, reminders included: model silence, final, not retried."""


class SessionLimit(FatalSessionError):
    """The server closed the session for a product limit (no detected speech for its idle
    window, or the session's maximum duration): final for this clip, not retried."""


def delegate_tool(config: HiggsRealtimeConfig) -> Dict[str, Any]:
    return {
        "type": "function",
        "name": "delegate",
        "description": (
            "Hand a task to a stronger text-only expert that works in the background, for questions that "
            "need careful reasoning, knowledge or calculation. The expert cannot hear the audio: put the "
            "full question, any answer options, and everything relevant you heard into `objective`. Its "
            "short answer comes back as the result; then tell the user the answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {"objective": {"type": "string",
                                         "description": "The complete, self-contained task for the expert."}},
            "required": ["objective"],
        },
        # ask_delegate tries the backend up to 3 times.
        "timeout_sec": int(config.delegate_timeout_s * 3 + 60),
    }


def _delegate_config(config: HiggsRealtimeConfig) -> MossLiveConfig:
    """The MOSS-Live client-delegation backend settings, so both models share one contract."""
    return MossLiveConfig(
        delegate_url=config.delegate_url, delegate_model=config.delegate_model,
        delegate_api_key=config.delegate_api_key, delegate_extra=config.delegate_extra,
        delegate_max_chars=config.delegate_max_chars, delegate_max_tokens=config.delegate_max_tokens,
        delegate_timeout_s=config.delegate_timeout_s,
    )


class _Live:
    """One real-time session: event bookkeeping, reply acceptance, reminders, delegation."""

    def __init__(self, ws: Any, config: HiggsRealtimeConfig, system_prompt: Optional[str], mode: str) -> None:
        self.ws = ws
        self.config = config
        self.system_prompt = system_prompt
        self.mode = mode  # "question" (typed question after the clip) or "auto" (audio-only final turn)
        self.t0 = time.monotonic()
        self.session_id: Optional[str] = None
        self.reasoning: Optional[str] = None
        self.turn_detection: Any = None
        self.created = asyncio.Event()
        self.events = 0
        self.errors: List[Dict[str, Any]] = []
        self.usage: Dict[str, int] = {}
        self.fatal: Optional[BaseException] = None
        self.limit: Optional[str] = None
        self.closed = asyncio.Event()
        self.responses: Dict[str, Dict[str, Any]] = {}
        self.item_waiters: Dict[str, asyncio.Future] = {}
        self.speech_active = False
        self.last_stop: Optional[float] = None
        self.segments: List[List[Any]] = []
        self.final_started = False
        self.final_speech = False
        self.accepting = False
        self.holding = False
        self.held: List[str] = []
        # H5: positions on the server's audio timeline (ms of audio appended since the session began)
        self.sent_bytes = 0
        self.last_stop_ms: Optional[float] = None  # audio_end_ms of the latest end of speech
        self.stops_since_reply = 0  # ends of speech since the last server reply (audit: > 1 = a stop got no reply)
        self.final_clip_ms: Optional[float] = None  # where the final clip starts
        self.final_voiced_ms: Optional[float] = None  # its last voiced frame
        self.target: Optional[str] = None
        self.target_done = asyncio.Event()
        self.answer_tag: Optional[str] = None
        self.request_pending = False
        self.request_sent_at = 0.0
        self.requests = 0
        self.reminders: List[str] = []
        self.waiting_since = time.monotonic()
        self.cancelled = 0
        self.deleted: List[str] = []
        self.calls: Dict[str, Dict[str, Any]] = {}
        self.call_tasks: Dict[str, asyncio.Task] = {}
        self.deliveries = 0
        self.delivered_at: Optional[float] = None
        self.after_result: List[str] = []

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    async def send(self, event: Dict[str, Any]) -> None:
        import websockets

        try:
            await self.ws.send(json.dumps(event, ensure_ascii=False))
        except websockets.ConnectionClosed as exc:
            raise self.failure() or _closed(exc, self.config) from exc

    def _spawn(self, event: Dict[str, Any]) -> None:
        async def safe() -> None:
            try:
                await self.send(event)
            except Exception:  # noqa: BLE001 - the session loop reports closed sockets
                pass

        asyncio.create_task(safe())

    def failure(self) -> Optional[BaseException]:
        """Why the session can no longer go on, if it cannot."""
        if self.fatal is not None:
            return self.fatal
        if self.limit is not None:
            return SessionLimit(self.limit)
        return None

    async def receive(self) -> None:
        import websockets

        try:
            async for message in self.ws:
                if isinstance(message, (bytes, bytearray)):
                    continue
                try:
                    event = json.loads(message)
                except json.JSONDecodeError:
                    continue
                self.events += 1
                self._handle(event)
        except websockets.ConnectionClosed as exc:
            if self.fatal is None and self.limit is None:
                self.fatal = _closed(exc, self.config)
        finally:
            self.closed.set()

    def check(self) -> None:
        failure = self.failure()
        if failure is not None:
            raise failure
        if self.closed.is_set():
            raise RetryableSessionError("connection closed")

    # -- events ---------------------------------------------------------------

    def _handle(self, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        if kind in ("session.created", "session.updated"):
            session = event.get("session") or {}
            self.session_id = session.get("id") or self.session_id
            self.reasoning = (session.get("reasoning") or {}).get("effort")
            self.turn_detection = ((session.get("audio") or {}).get("input") or {}).get("turn_detection")
            self.created.set()
        elif kind == "error":
            self._on_error(event)
        elif kind == "input_audio_buffer.speech_started":
            self.speech_active = True
            if self.final_started:
                self.final_speech = True
            for rid in self.held:  # more speech: a held reply, running or finished, answered part of the clip
                self._cancel(rid)
            self.segments.append([self.now(), event.get("audio_start_ms"), None])
        elif kind == "input_audio_buffer.speech_stopped":
            self.speech_active = False
            self.last_stop = time.monotonic()
            self.last_stop_ms = event.get("audio_end_ms")
            self.stops_since_reply += 1
            if self.segments and self.segments[-1][2] is None:
                self.segments[-1][2] = event.get("audio_end_ms")
        elif kind == "conversation.item.done":
            waiter = self.item_waiters.pop(str((event.get("item") or {}).get("id")), None)
            if waiter is not None and not waiter.done():
                waiter.set_result(event)
        elif kind == "response.created":
            self._on_created(event.get("response") or {})
        elif kind == "response.output_item.added":
            info = self.responses.get(event.get("response_id"))
            item_id = (event.get("item") or {}).get("id")
            if info is not None and item_id and item_id not in info["items"]:
                info["items"].append(item_id)
        elif kind in ("response.output_audio_transcript.delta", "response.output_text.delta"):
            info = self.responses.get(event.get("response_id"))
            if info is not None:
                info["deltas"].setdefault((event.get("output_index"), event.get("content_index")), []).append(
                    event.get("delta") or "")
        elif kind in ("response.output_audio_transcript.done", "response.output_text.done"):
            info = self.responses.get(event.get("response_id"))
            if info is not None:
                text = event.get("transcript") if kind.endswith("transcript.done") else event.get("text")
                info["parts"][(event.get("output_index"), event.get("content_index"))] = text or ""
        elif kind == "response.done":
            self._on_done(event.get("response") or {})
        elif kind == "session.idle_timeout":
            self.limit = f"session idle timeout: no detected speech for {event.get('seconds_idle')} s"
        elif kind == "session.max_duration_reached":
            self.limit = f"session max duration reached ({event.get('max_duration_sec')} s)"

    def _on_error(self, event: Dict[str, Any]) -> None:
        error = event.get("error") or {}
        record = {"t": self.now(), **{k: error.get(k) for k in ("type", "code", "message", "event_id")}}
        self.errors.append(record)
        if "insufficient_quota" in (error.get("type"), error.get("code")):
            self.fatal = self.fatal or QuotaExhausted(f"insufficient_quota: {error.get('message')}")
        elif error.get("type") in FATAL_ERROR_TYPES:
            self.fatal = self.fatal or _key_refused(self.config, f"{error.get('type')}: {error.get('message')}")
        elif not self.created.is_set():
            self.fatal = self.fatal or RetryableSessionError(
                f"session.update failed: {error.get('type')}/{error.get('code')}: {error.get('message')}")
        event_id = error.get("event_id")
        waiter = self.item_waiters.pop(str(event_id), None) if event_id else None
        if waiter is not None and not waiter.done():
            waiter.set_exception(RetryableSessionError(f"{error.get('code')}: {error.get('message')}"))
        ours = event_id is not None and event_id == self.answer_tag
        if self.request_pending and (ours or (event_id is None and error.get("code") in REQUEST_REJECTIONS)):
            # The server refused the answer request; another may be sent after the wait.
            self.request_pending = False
            self.waiting_since = time.monotonic()

    def _on_created(self, response: Dict[str, Any]) -> None:
        rid = str(response.get("id"))
        tag = (response.get("metadata") or {}).get("request")
        info = {"created_t": self.now(), "created": time.monotonic(), "tag": tag, "status": None,
                "cancelled": False, "items": [], "parts": {}, "deltas": {}, "text": "", "calls": []}
        self.responses[rid] = info
        if self.accepting and (str(tag or "").startswith(DELEGATE_TAG) or self.delivered_at is not None):
            # Started after a hand-off's result was returned: it may speak the result.
            info["after_delivery"] = self.deliveries
            if self.target is None:
                self.target = rid
            else:
                self.after_result.append(rid)
            return
        ours = tag is not None and tag == self.answer_tag
        if ours:
            self.request_pending = False
        if tag is None and self.final_voiced_ms is not None:
            # A server reply to the final audio-only clip: judged by where it started on the server's audio timeline,
            # the end of speech that triggered it. The server replies to the latest end of speech it has (a stop with
            # no reply, because speech went on, is skipped rather than answered late), so that is
            # last_stop_ms; a reply announced after the speech went on again answered part of the clip.
            trigger = self.last_stop_ms
            info["trigger_ms"], info["stops_since_reply"] = trigger, self.stops_since_reply
            self.stops_since_reply = 0
            earliest = max(self.final_clip_ms, self.final_voiced_ms - EARLY_S * 1000)
            if self.speech_active or not isinstance(trigger, (int, float)) or trigger < earliest:
                self._cancel(rid)
                return
            info["early"] = trigger < self.final_voiced_ms
            if self.accepting and self.target is None:
                self.target = rid
            elif self.holding:
                self.held.append(rid)
            else:
                self._cancel(rid)
            return
        if self.accepting and self.target is None and (ours or (self.mode == "auto" and tag is None)):
            self.target = rid
            return
        self._cancel(rid)

    def _on_done(self, response: Dict[str, Any]) -> None:
        rid = str(response.get("id"))
        info = self.responses.get(rid)
        if info is None:
            return
        info["status"] = response.get("status")
        info["status_details"] = response.get("status_details")
        info["ended"] = time.monotonic()
        for key, pieces in info["deltas"].items():
            info["parts"].setdefault(key, "".join(pieces))
        info["text"] = " ".join(info["parts"][k].strip() for k in sorted(info["parts"], key=str)
                                if info["parts"][k].strip())
        for key, value in (response.get("usage") or {}).items():
            if isinstance(value, int):
                self.usage[key] = self.usage.get(key, 0) + value
        for output in response.get("output") or []:
            if output.get("id") and output["id"] not in info["items"]:
                info["items"].append(output["id"])
            if output.get("type") == "function_call" and output.get("executor", "client") == "client":
                info["calls"].append({k: output.get(k) for k in ("call_id", "name", "arguments")})
        if info["cancelled"]:
            for item_id in info["items"]:
                self._delete_item(item_id)
            return
        if info["status"] == "cancelled" and rid in self.held:
            # A held reply the server stopped (the clip's speech went on) can never be the answer: withdrawn now,
            # so the next reply is not generated with it in the history.
            self._cancel(rid)
            return
        if rid == self.target or rid in self.after_result:
            self._start_calls(rid)
        if rid == self.target:
            if info["status"] == "cancelled":
                # Withdrawn (barge-in) before it answered: take the next reply or ask again.
                self.target = None
                self.waiting_since = time.monotonic()
            else:
                self.target_done.set()

    def _cancel(self, rid: str) -> None:
        info = self.responses[rid]
        if info["cancelled"]:
            return
        info["cancelled"] = True
        self.cancelled += 1
        if info["status"] is None:
            self._spawn({"type": "response.cancel", "response_id": rid})
        else:
            for item_id in info["items"]:
                self._delete_item(item_id)

    def _delete_item(self, item_id: str) -> None:
        # A cancelled reply leaves its (partial) assistant item; remove it so the
        # history keeps only the dataset's turns.
        if item_id not in self.deleted:
            self.deleted.append(item_id)
            self._spawn({"type": "conversation.item.delete", "item_id": item_id})

    # -- turn control ---------------------------------------------------------

    async def configure(self) -> None:
        config = self.config
        turn_detection: Dict[str, Any] = {"type": config.turn_detection}
        session: Dict[str, Any] = {
            "type": "realtime",
            "model": config.model,
            "output_modalities": [config.output_modality],
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                                "turn_detection": turn_detection}},
        }
        if config.reasoning is not None:
            session["reasoning"] = {"effort": config.reasoning}
        if self.system_prompt:
            session["instructions"] = self.system_prompt
        if config.delegation:
            session["tools"] = [delegate_tool(config)]
        await self.send({"type": "session.update", "session": session})
        deadline = time.monotonic() + config.request_timeout_s
        while not self.created.is_set():
            self.check()
            if time.monotonic() > deadline:
                raise RetryableSessionError("no session.created after session.update")
            await asyncio.sleep(0.05)
        _VERIFIED_KEYS.add(key_fingerprint(config.api_key))
        if config.reasoning is not None and self.reasoning != config.reasoning:
            raise FatalSessionError(f"session reports reasoning {self.reasoning!r}, asked for {config.reasoning!r}")

    async def add_message(self, role: str, text: str, item_id: str) -> None:
        part = "input_text" if role == "user" else "text"
        waiter = asyncio.get_running_loop().create_future()
        self.item_waiters[item_id] = waiter
        await self.send({"type": "conversation.item.create", "event_id": item_id,
                         "item": {"id": item_id, "type": "message", "role": role,
                                  "content": [{"type": part, "text": text}]}})
        deadline = time.monotonic() + self.config.request_timeout_s
        while not waiter.done():
            self.check()
            if time.monotonic() > deadline:
                raise RetryableSessionError(f"no conversation.item.done for {item_id}")
            await asyncio.sleep(0.05)
        waiter.result()

    async def settle(self) -> None:
        """Wait until no speech is going on, and has not been for settle_s."""
        deadline = time.monotonic() + SETTLE_TIMEOUT_S
        while True:
            while self.speech_active:
                self.check()
                if time.monotonic() > deadline:
                    raise RetryableSessionError(f"speech still detected {SETTLE_TIMEOUT_S}s after the clip")
                await asyncio.sleep(0.1)
            await asyncio.sleep(self.config.settle_s)
            if not self.speech_active:
                return

    def start_final_clip(self, voiced_bytes: int, first_frame_bytes: int) -> None:
        """The final audio-only clip's first frame is out: from now on replies to it may be held."""
        start = self.sent_bytes - first_frame_bytes
        self.final_clip_ms = start / BYTES_PER_MS
        self.final_voiced_ms = (start + voiced_bytes) / BYTES_PER_MS
        self.stops_since_reply = 0  # the audit counts the final clip's own stops only
        self.holding = True

    def resolve_final_turn(self) -> None:
        """Accept the reply to the settled audio-only final turn; drop the others.

        The server starts a reply at every end of speech, so a reply started at
        a pause inside the clip answered part of it. The answer is the newest
        held reply started after the last detected end of speech.
        """
        self.holding = False
        live = [r for r in self.held
                if not self.responses[r]["cancelled"] and self.responses[r]["status"] in (None, "completed")]
        chosen = None
        if live and self.last_stop is not None:
            after = [r for r in live if self.responses[r]["created"] >= self.last_stop - 0.05]
            chosen = after[-1] if after else None
        for rid in self.held:
            if rid != chosen:
                self._cancel(rid)
        self.held = []
        self.accepting = True
        self.waiting_since = time.monotonic()
        if chosen is not None:
            self.target = chosen
            if self.responses[chosen]["status"] is not None:
                self._start_calls(chosen)
                self.target_done.set()

    async def request_answer(self, remind: bool) -> None:
        self.requests += 1
        tag = f"{ANSWER_TAG}-{self.requests}"
        response: Dict[str, Any] = {"metadata": {"request": tag}}
        if remind:
            if self.mode == "auto" and not self.final_speech:
                # The final clip was never detected as speech, so its audio is still in the input
                # buffer: a typed reminder carries it into the conversation.
                self.reminders.append("typed")
                await self.add_message("user", self.config.trigger_instructions, f"remind{self.requests}")
            else:
                self.reminders.append("instructions")
                trigger = self.config.trigger_instructions
                response["instructions"] = f"{self.system_prompt}\n\n{trigger}" if self.system_prompt else trigger
        self.answer_tag = tag
        self.request_pending = True
        self.request_sent_at = time.monotonic()
        self.waiting_since = time.monotonic()
        await self.send({"type": "response.create", "event_id": tag, "response": response})

    # -- delegation -----------------------------------------------------------

    def _start_calls(self, rid: str) -> None:
        if not self.config.delegation:
            return
        for call in self.responses[rid]["calls"]:
            call_id = str(call.get("call_id"))
            if not call_id or call_id in self.calls:
                continue
            try:
                objective = str(json.loads(call.get("arguments") or "{}").get("objective") or "")
            except (ValueError, AttributeError):
                objective = str(call.get("arguments") or "")
            record = {"t": self.now(), "name": call.get("name"), "objective": objective[:600], "status": "running"}
            self.calls[call_id] = record
            if call.get("name") != "delegate":
                coro = self._deliver(call_id, "Unknown tool.", "failed")
            elif len(self.calls) > self.config.max_delegations:
                record["executed"] = False
                coro = self._deliver(call_id, "I can't take on another task right now.", "capped")
            else:
                coro = self._delegate(call_id, objective)
            self.call_tasks[call_id] = asyncio.create_task(coro)

    async def _delegate(self, call_id: str, objective: str) -> None:
        record = self.calls[call_id]
        started = time.monotonic()
        try:
            content, attempts = await asyncio.to_thread(
                ask_delegate, _delegate_config(self.config), call_id, objective, [])
            record.update(content=content, attempts=attempts)
            status = "completed"
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - reported to the model as a failed task
            record["error"] = _redact(_safe_error(exc), self.config.delegate_api_key)
            content, status = "The task failed.", "failed"
        record["seconds"] = round(time.monotonic() - started, 3)
        await self._deliver(call_id, content, status)

    async def _deliver(self, call_id: str, content: str, status: str) -> None:
        record = self.calls[call_id]
        # Marked before the sends yield, so a reply the server starts meanwhile is kept.
        self.deliveries += 1
        self.delivered_at = time.monotonic()
        tag = f"{DELEGATE_TAG}-{self.deliveries}"
        try:
            await self.send({"type": "conversation.item.create",
                             "item": {"type": "function_call_output", "call_id": call_id, "output": content}})
            await self.send({"type": "response.create", "event_id": tag, "response": {"metadata": {"request": tag}}})
        except Exception as exc:  # noqa: BLE001 - the session loop reports closed sockets
            record.update(status="undelivered", error=f"send failed: {type(exc).__name__}")
            return
        record.update(status=status, delivered_t=self.now())

    def calls_pending(self) -> bool:
        return any(c["status"] == "running" for c in self.calls.values())

    async def await_delegations(self, answer: Dict[str, Any]) -> tuple:
        """Wait for hand-offs and the replies after their results (MOSS-Live client-delegation rule)."""
        config = self.config
        start_by = time.monotonic() + config.delegate_start_wait_s
        while not self.calls and time.monotonic() < start_by and not self.closed.is_set():
            await asyncio.sleep(0.2)
        if not self.calls:
            return answer["text"], None
        deadline = time.monotonic() + config.delegate_timeout_s * 3 + config.answer_timeout_s
        finished = False
        while time.monotonic() < deadline and not self.closed.is_set():
            replies = [self.responses[r] for r in self.after_result]
            speaking = any(r["status"] is None and not r["cancelled"] for r in replies)
            latest = [r for r in replies if r.get("after_delivery") == self.deliveries]
            spoken_since = any(r["status"] == "completed" for r in latest)
            quiet = self.delivered_at is not None and time.monotonic() - self.delivered_at >= config.delegate_reply_wait_s
            if not self.calls_pending() and not speaking and (spoken_since or quiet or self.delivered_at is None):
                finished = True
                break
            await asyncio.sleep(0.2)
        later = [self.responses[r]["text"].strip() for r in self.after_result
                 if self.responses[r]["status"] == "completed" and self.responses[r]["text"].strip()]
        if not finished:
            if isinstance(self.failure(), SessionLimit) and (later or answer["text"].strip()):
                # The server closed the session for a product limit (idle or maximum duration) before the hand-off
                # finished: what the model already said stands (the earlier-reply rule, as for silence after a result).
                # its own answer sources, so these rows are counted apart
                return ((" ".join(later), "after_delegation_result_session_limit") if later
                        else (answer["text"], "accepted_reply_session_limit"))
            self.check()
            raise RetryableSessionError("hand-off or its reply did not finish")
        if later:
            return " ".join(later), "after_delegation_result"
        return answer["text"], "accepted_reply"


async def run_item_live(item: EvalItem, config: HiggsRealtimeConfig, system_prompt: Optional[str],
                        pacer: Optional[_Pacer] = None) -> Dict[str, Any]:
    """Play one item into a fresh real-time session at 1x and return the accepted reply."""
    from websockets.asyncio.client import connect
    from websockets.exceptions import InvalidStatus

    turns = item_turns(item)
    pcm = await asyncio.to_thread(
        lambda: {i: load_pcm16(t.audio_path, config.ffmpeg_bin) for i, t in enumerate(turns) if t.audio_path})
    final = turns[-1]
    mode = "question" if final.text else "auto"
    url = f"{config.url}?model={config.model}"
    if pacer is not None:
        await pacer.wait()
    try:
        ws_cm = await connect(url, additional_headers={"Authorization": f"Bearer {config.api_key}"},
                              open_timeout=config.connect_timeout_s, max_size=None,
                              ping_interval=20, ping_timeout=60)
    except InvalidStatus as exc:
        raise _handshake_refused(exc, config) from exc
    async with ws_cm as ws:
        live = _Live(ws, config, system_prompt, mode)
        receiver = asyncio.create_task(live.receive())

        async def send_audio(frame: bytes) -> None:
            await live.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode()})
            live.sent_bytes += len(frame)

        mic = _Mic(send_audio, config.chunk_ms)
        try:
            await live.configure()
            mic.start()
            for index, turn in enumerate(turns):
                last = index == len(turns) - 1
                if index in pcm:
                    clip = pcm[index]
                    if last:
                        live.final_started = True
                    # Replies to the final audio-only clip that started more than EARLY_S before its last
                    # voiced frame answer part of it: cancelled; later ones are held until the turn settles.
                    mark = None
                    if last and mode == "auto":
                        voiced = voiced_end(clip)
                        mark = (1, lambda: live.start_final_clip(voiced, config.chunk_ms * BYTES_PER_MS))
                    try:
                        await mic.play(clip, mark=mark)
                    except RetryableSessionError:
                        # The microphone stopped because the server ended the session: a product limit
                        # (SessionLimit), a key out of credit (QuotaExhausted) or a refused key is raised as itself,
                        # as live.check() does after the clip. The receiver may still be reading the event that
                        # says why (the send can fail first): give it a moment to drain.
                        if not isinstance(mic.error, FatalSessionError):
                            try:
                                await asyncio.wait_for(live.closed.wait(), 2.0)
                            except asyncio.TimeoutError:
                                pass
                        failure = mic.error if isinstance(mic.error, FatalSessionError) else live.failure()
                        if isinstance(failure, FatalSessionError):
                            raise failure from None
                        raise
                    if mic.error is not None:
                        live.check()
                        raise RetryableSessionError(f"microphone stream failed: {mic.error!r}")
                    if not last:
                        await live.settle()
                if turn.text and not last:
                    await live.add_message(turn.role, turn.text, f"turn{index}")
            audio_end = live.now()
            await live.settle()
            if mode == "question":
                await live.add_message("user", final.text, f"turn{len(turns) - 1}")
                live.accepting = True
                await live.request_answer(remind=False)
            else:
                live.resolve_final_turn()
            deadline = time.monotonic() + config.answer_timeout_s
            while not live.target_done.is_set():
                live.check()
                if mic.error is not None:
                    raise RetryableSessionError(f"microphone stream failed: {mic.error!r}")
                if time.monotonic() > deadline:
                    raise RetryableSessionError(f"no answer within {config.answer_timeout_s}s")
                lost = live.request_pending and time.monotonic() - live.request_sent_at > config.request_timeout_s
                if lost:
                    live.request_pending = False
                    live.waiting_since = time.monotonic() - config.auto_reply_wait_s
                idle = live.target is None and not live.speech_active and not live.request_pending
                if idle and time.monotonic() - live.waiting_since >= config.auto_reply_wait_s:
                    if live.requests >= config.max_triggers:
                        # Silence counts only when the key is still good: an out-of-credit error that
                        # arrived during this iteration (or a refused reply) moves the item to another key.
                        live.check()
                        if any(e.get("type") == "insufficient_quota" or e.get("code") == "insufficient_quota"
                               for e in live.errors):
                            raise QuotaExhausted("insufficient_quota during the answer wait")
                        if any("insufficient_quota" in str(r.get("status_details") or "")
                               for r in live.responses.values()):
                            raise QuotaExhausted("insufficient_quota: a reply was refused")
                        raise NoAnswer(f"no answer after {live.requests} requests (reminders: {live.reminders})")
                    await live.request_answer(remind=True)
                try:
                    await asyncio.wait_for(live.target_done.wait(), 0.2)
                except asyncio.TimeoutError:
                    pass
            answer = live.responses[live.target]
            if answer["status"] == "failed":
                raise RetryableSessionError(f"the answering reply failed: {answer.get('status_details')}")
            answer_text, answer_source = answer["text"], None
            reply_end = live.now()
            if config.delegation:
                answer_text, answer_source = await live.await_delegations(answer)
            answered_at = live.now()
        finally:
            for task in live.call_tasks.values():
                task.cancel()
            await mic.stop()
            receiver.cancel()
    return {
        "text": answer_text.strip(),
        "raw_text": answer_text,
        "status": answer["status"],
        "session_id": live.session_id,
        "reasoning": live.reasoning,
        "turn_detection": live.turn_detection,
        "mode": mode,
        "triggers": live.requests,
        "reminders": live.reminders,
        "final_speech_detected": live.final_speech,
        "answer_source": answer_source or ("requested" if answer["tag"] and answer["tag"] == live.answer_tag
                                           else "auto"),
        "delegations": [{"call_id": k, **v} for k, v in live.calls.items()],
        "audio_s": round(sum(len(v) for v in pcm.values()) / BYTES_PER_MS / 1000, 3),
        "turns": len(turns),
        "audio_end_s": audio_end,
        "reply_end_s": reply_end,
        "answered_s": answered_at,
        "speech_segments": live.segments[:200],
        "final_clip_ms": live.final_clip_ms,
        "final_voiced_ms": live.final_voiced_ms,
        "cancelled_replies": live.cancelled,
        "deleted_items": len(live.deleted),
        "events": live.events,
        "errors": live.errors,
        "usage": live.usage,
        "responses": [
            {"id": rid, "tag": info["tag"], "created_t": info["created_t"], "status": info["status"],
             "cancelled": info["cancelled"], "text": info["text"][:300], "calls": len(info["calls"]),
             "early": info.get("early", False), "trigger_ms": info.get("trigger_ms"),
             "stops_since_reply": info.get("stops_since_reply")}
            for rid, info in live.responses.items()
        ],
    }


def infer_with_higgs_realtime(
    items: Iterable[EvalItem],
    config: HiggsRealtimeConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    items = list(items)
    if not items:
        return
    if not api_keys(config.api_key):
        raise FatalSessionError("Higgs Realtime api_key is empty; set HIGGS_API_KEY")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        holder: Dict[str, Optional[BaseException]] = {"error": None}

        def runner() -> None:
            try:
                asyncio.run(_infer_all(items, config, on_item_complete))
            except BaseException as exc:  # noqa: BLE001
                holder["error"] = exc

        thread = threading.Thread(target=runner)
        thread.start()
        thread.join()
        if holder["error"]:
            raise holder["error"]
    else:
        asyncio.run(_infer_all(items, config, on_item_complete))


def api_keys(value: str) -> List[str]:
    """The keys in a comma-separated api_key value (several accounts' keys pool their sessions)."""
    return [k.strip() for k in (value or "").split(",") if k.strip()]


async def _infer_all(items: List[EvalItem], config: HiggsRealtimeConfig,
                     on_item_complete: Optional[Callable[[EvalItem], None]]) -> None:
    keys = api_keys(config.api_key)
    # A pool of session slots, max_concurrent per key; each key has its own pacer.
    slots: asyncio.Queue = asyncio.Queue()
    for key in keys:
        for _ in range(config.max_concurrent):
            slots.put_nowait(key)
    pacers = {key: _Pacer(config.connect_interval_s) for key in keys}
    dead: set = set()
    progress = tqdm(total=len(items), desc="Higgs-Realtime", unit="item")
    stop: List[QuotaExhausted] = []

    async def one(item: EvalItem) -> None:
        while True:
            key = await slots.get()
            if key is None or stop:
                slots.put_nowait(None)
                return
            if key in dead:
                continue  # a slot of a key that ran out of credit is dropped
            try:
                await _infer_one(item, replace(config, api_key=key) if len(keys) > 1 else config, pacers[key])
            except QuotaExhausted as exc:
                dead.add(key)
                logger.warning("Higgs key %s is out of credit; %d of %d keys left",
                               key_fingerprint(key), len(keys) - len(dead), len(keys))
                if len(dead) == len(keys):
                    stop.append(exc)
                    slots.put_nowait(None)  # wakes every waiting item, which then stops
                    return
                continue  # this item goes to another key
            slots.put_nowait(key)
            break
        progress.update(1)
        if on_item_complete is not None:
            try:
                await asyncio.to_thread(on_item_complete, item)
            except Exception:  # noqa: BLE001
                logger.exception("on_item_complete callback failed for %s", item.key)

    await asyncio.gather(*(one(item) for item in items))
    progress.close()
    if stop:
        raise stop[0]


async def _infer_one(item: EvalItem, config: HiggsRealtimeConfig, pacer: Optional[_Pacer] = None) -> None:
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    item.metadata = metadata
    resolution = resolve_system_prompt(metadata, config.system_prompt)
    start = time.monotonic()
    attempts = failures = rate_limited = 0
    error: Optional[ErrorInfo] = None
    result: Optional[Dict[str, Any]] = None
    while True:
        attempts += 1
        try:
            result = await run_item(item, config, resolution.prompt, pacer)
            error = None
            break
        except QuotaExhausted:
            raise
        except FatalSessionError as exc:
            error = ErrorInfo(type="io", message=str(exc), retryable=False)
            break
        except Exception as exc:  # noqa: BLE001 - network and protocol failures retry
            error = ErrorInfo(type="api", message=f"{type(exc).__name__}: {exc}", retryable=True)
            if _rate_limited(exc) and rate_limited < config.max_rate_limit_waits:
                rate_limited += 1
                logger.warning("Higgs %s rate limited (%s); all sessions pause %.0fs: %s",
                               item.key, rate_limited, RATE_LIMIT_COOLDOWN_S, exc)
                if pacer is not None:
                    pacer.cooldown(RATE_LIMIT_COOLDOWN_S)
                else:
                    await asyncio.sleep(RATE_LIMIT_COOLDOWN_S)
                continue
            failures += 1
            logger.warning("Higgs %s failed (attempt %s/%s): %s", item.key, failures, config.max_retries, exc)
            if failures >= config.max_retries:
                break
            await asyncio.sleep(min(10 * 2 ** (failures - 1), 120))
    common = {
        "source": "higgs_realtime",
        "attempts": attempts,
        "rate_limited": rate_limited,
        "latency_ms": int((time.monotonic() - start) * 1000),
        "model": config.model,
        "system_prompt": resolution.prompt,
        "system_prompt_source": resolution.source,
        "system_prompt_key": resolution.key,
        "prompt": item.prompt_text or "",
        "task": config.task,
        "api_key_fingerprint": key_fingerprint(config.api_key),
    }
    if result is None:
        item.hyp_text = None
        metadata.update(common)
        metadata.update({"status": "error", "error": str(error)})
        return
    item.hyp_text = result["text"]
    metadata.pop("error", None)
    metadata.update(common)
    metadata.update({
        "status": "ok" if result["text"] else "empty",
        "raw_text": result["raw_text"],
        "thinking": None,  # the API never sends the reasoning
        "thinking_state": "hidden" if result["reasoning"] == "on" else "none",
        "finish_reason": result["status"],
        "usage": result["usage"],
        "higgs_realtime": {k: v for k, v in result.items() if k not in ("text", "raw_text", "usage")},
    })
