"""Generic OpenAI-Realtime session layer for audio question answering.

Each benchmark item is played into its own fresh WebSocket voice session
(OpenAI GA Realtime event names), so nothing carries over between items. The
item is played as a live microphone, with the server's own turn taking:

* Audio is streamed as a live microphone at 1x (``chunk_ms`` frames of 16 kHz
  PCM16, silence between and after clips). The server's VAD turns detected
  speech into user items and starts a reply at every end of speech. Audio the
  VAD never takes as speech stays in the input buffer, and the server attaches
  it to the next user message.
* History turns are replayed in order: user audio is streamed, user text and
  the dataset's assistant replies are added as conversation items.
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

A client builds on this module: it subclasses ``RealtimeConfig`` and ``_Live``,
supplies the connection (``send``, ``receive``) and the session setup
(``configure``), and runs the item loop.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from fish_realtime_eval.items import Item as EvalItem

SAMPLE_RATE = 16000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000
# A 20 ms frame quieter than this RMS (about -40 dBFS) counts as silence.
VOICED_RMS = 300.0

# Rule for all models: a reply that starts no more than 1 s before the end of the spoken question counts; one
# that starts earlier does not.
EARLY_S = 1.0

ANSWER_TAG = "benchmark-answer"
FATAL_ERROR_TYPES = {"authentication_error", "permission_error"}
FATAL_CLOSE_CODES = {3000}  # invalid key


RATE_LIMIT_COOLDOWN_S = 30.0

SETTLE_TIMEOUT_S = 15.0
# Requests the server refuses outright; the request may be sent again.
REQUEST_REJECTIONS = {"user_speech_in_progress", "voice_output_task_ongoing",
                      "conversation_already_has_active_response"}


class RetryableSessionError(RuntimeError):
    pass


class FatalSessionError(RuntimeError):
    pass


class QuotaExhausted(FatalSessionError):
    """The key has no balance left: the whole run stops, unanswered items stay
    unrecorded, and a rerun with another funded key resumes where it stopped."""


class NoAnswer(FatalSessionError):
    """The model gave no answer, reminders included: model silence, final, not retried."""


class SessionLimit(FatalSessionError):
    """The server closed the session for a product limit (no detected speech for its idle
    window, or the session's maximum duration): final for this clip, not retried."""


def _rate_limited(exc: BaseException) -> bool:
    """Server throttling, seen as a 4429 close with reason "Rate limit exceeded",
    a rate_limit_exceeded error, or a session.update failing on an HTTP 429."""
    text = str(exc).lower()
    return "rate limit" in text or "rate_limit" in text or "http 429" in text


def key_fingerprint(api_key: str) -> str:
    import hashlib

    return hashlib.sha256(api_key.encode()).hexdigest()[:8]


def api_keys(value: str) -> List[str]:
    """The keys in a comma-separated api_key value (several accounts' keys pool their sessions)."""
    return [k.strip() for k in (value or "").split(",") if k.strip()]


@dataclass
class RealtimeConfig:
    api_key: str = ""
    # The service's endpoint and model; a client sets its own.
    url: str = ""
    model: str = ""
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
    # The server's turn taking, "server_vad" or "semantic_vad": the audio is
    # streamed at 1x and the server takes turns. A client sets its own.
    turn_detection: Optional[str] = None
    chunk_ms: int = 100
    settle_s: float = 1.0
    auto_reply_wait_s: float = 4.0
    max_triggers: int = 2
    trigger_instructions: str = "Please answer the question."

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


# Keys (by fingerprint) that have opened a session in this process. The server
# can refuse a valid key as invalid under a burst of handshakes, so a key
# refusal is fatal only until the key has worked once.
_VERIFIED_KEYS: set = set()


def _key_refused(config: RealtimeConfig, message: str) -> Exception:
    if key_fingerprint(config.api_key) in _VERIFIED_KEYS:
        return RetryableSessionError(f"{message} (the key has worked before; retrying)")
    return FatalSessionError(message)


def _closed(exc: Exception, config: RealtimeConfig) -> Exception:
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


# --- audio input --------------------------------------------------------------

def load_pcm16(path: str, ffmpeg_bin: Optional[str] = None) -> bytes:
    """Decode any audio file to 16 kHz mono PCM S16LE without a header."""
    binary = ffmpeg_bin or os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if not binary:
        raise FatalSessionError("ffmpeg not found; set ffmpeg_bin or FFMPEG_BIN")
    result = subprocess.run(
        [binary, "-nostdin", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise FatalSessionError(f"ffmpeg failed for {path}: {result.stderr.decode(errors='replace')[:300]}")
    if not result.stdout:
        raise FatalSessionError(f"no audio decoded from {path}")
    return result.stdout


def voiced_end(pcm: bytes, frame_ms: int = 20, threshold: float = VOICED_RMS) -> int:
    """Byte offset just past the last non-silent frame (0 if all silent)."""
    import numpy as np

    frame = frame_ms * BYTES_PER_MS
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float64)
    per = frame // 2
    for end in range(len(samples), 0, -per):
        window = samples[max(0, end - per):end]
        if window.size and float(np.sqrt(np.mean(window * window))) >= threshold:
            return end * 2
    return 0


@dataclass
class Turn:
    role: str
    audio_path: Optional[str] = None
    text: Optional[str] = None


def item_turns(item: EvalItem) -> List[Turn]:
    """The conversation to play for one item; the last turn is the user's."""
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    few_shot = metadata.get("few_shot_turns")
    if few_shot:
        turns = [
            Turn(role=str(t["role"]), audio_path=t.get("audio_path") or None, text=t.get("text") or None)
            for t in few_shot
        ]
    else:
        audio = item.input_audio or item.target_audio or item.hyp_audio
        turns = [Turn(role="user", audio_path=audio, text=item.prompt_text or None)]
    if not turns or turns[-1].role != "user":
        raise FatalSessionError(f"item {item.key} does not end with a user turn")
    for turn in turns:
        if turn.role not in ("user", "assistant"):
            raise FatalSessionError(f"item {item.key} has an unsupported role {turn.role!r}")
        if turn.audio_path is None and turn.text is None:
            raise FatalSessionError(f"item {item.key} has an empty {turn.role} turn")
        if turn.role == "assistant" and turn.audio_path:
            raise FatalSessionError(f"item {item.key} has an assistant audio turn")
    return turns


class _Mic:
    """Streams queued PCM at real-time pace, and silence when nothing is queued."""

    def __init__(self, send: Callable[[bytes], Any], chunk_ms: int) -> None:
        self._send = send
        self._chunk = chunk_ms * BYTES_PER_MS
        self._interval = chunk_ms / 1000
        self._buffer = bytearray()
        self._drained = asyncio.Event()
        self._drained.set()
        self._task: Optional[asyncio.Task] = None
        self._sent = 0
        self._mark: Optional[tuple] = None
        self.error: Optional[BaseException] = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def play(self, pcm: bytes, mark: Optional[tuple] = None) -> None:
        """Send pcm; mark=(offset, callback) fires once offset bytes have gone out."""
        if mark is not None and mark[0] <= 0:
            mark[1]()
            mark = None
        if not pcm:
            return
        self._sent = 0
        self._mark = mark
        self._drained.clear()
        self._buffer.extend(pcm)
        while not self._drained.is_set():
            if self._task is not None and self._task.done():
                raise RetryableSessionError(f"microphone stream stopped: {self.error!r}")
            try:
                await asyncio.wait_for(self._drained.wait(), 1.0)
            except asyncio.TimeoutError:
                pass

    async def _run(self) -> None:
        silence = bytes(self._chunk)
        next_at = time.monotonic()
        try:
            while True:
                if self._buffer:
                    frame = bytes(self._buffer[: self._chunk])
                    del self._buffer[: self._chunk]
                    sent = len(frame)
                    frame += bytes(self._chunk - len(frame))
                else:
                    frame, sent = silence, 0
                await self._send(frame)
                self._sent += sent
                if self._mark is not None and self._sent >= self._mark[0]:
                    callback = self._mark[1]
                    self._mark = None
                    callback()
                if not self._buffer:
                    self._drained.set()
                now = time.monotonic()
                next_at = max(next_at + self._interval, now - 1.0)
                await asyncio.sleep(max(0.0, next_at - now))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - surfaced through play()
            self.error = exc

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass


# --- session -------------------------------------------------------------------

class _Live:
    """One real-time session: event bookkeeping, reply acceptance, reminders.

    A client subclass supplies ``send(event)`` (one JSON event to the server), ``receive()`` (feeds every server
    event to ``_handle``, sets ``fatal`` on a dropped connection and ``closed`` when it ends) and ``configure()``
    (sends ``session.update`` and waits until ``created`` is set)."""

    def __init__(self, ws: Any, config: RealtimeConfig, system_prompt: Optional[str], mode: str) -> None:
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
        # Positions on the server's audio timeline (ms of audio appended since the session began)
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

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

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
