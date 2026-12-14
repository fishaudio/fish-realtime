"""MOSS-Live realtime client for audio question answering.

MOSS-Live is only reachable through a WebSocket voice session
(``wss://api.mosi.cn/v1/realtime``): audio goes in as a live 16 kHz PCM16
microphone stream, and the answer comes back as speech plus a transcript.
Each benchmark item gets its own fresh session, so nothing carries over
between items.

How an item is played into the session:

* History turns (AudioMC) are replayed in order. A user audio turn is streamed
  as microphone audio and an assistant or user text turn is written with
  ``conversation.item.create``. Every reply the model starts during the replay
  is cancelled, so the history holds the dataset's own assistant turns.
* The final user turn is streamed the same way. Replies started while it
  plays are cancelled too, because a duplex model may start talking at any
  pause inside a clip.
* An item with a text prompt (MMAU, MMAR, MMSU) then gets that prompt as a
  user text message, followed by ``response.create``: audio first, then the
  question, the order the HTTP backend uses inside one user turn.
* An audio-only item (Big Bench Audio, the last AudioMC turn) waits for the
  model to answer on its own after the clip. If it stays silent, a short
  ``response.create`` asks it to answer.

The answer is the ``output.transcript.done`` text of the accepted reply. The
microphone keeps sending silence at real-time pace for the whole session, as
the protocol requires.

Client delegation (``delegation: client``): the session is attached with
``delegation: {type: client}``. When the model hands a task off
(``session.delegation.created``), the client asks the configured backend model
and returns its answer with ``session.commentary.append`` (status completed,
or failed). A ``reasoning`` hand-off makes the accepted reply wait for the
result, so that reply speaks it; replies the model starts after a result was
returned are kept too. The answer is the accepted reply followed by those
replies' completed speech.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import threading
import time
import hashlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, List, Optional

from tqdm import tqdm

from fish_realtime_eval.items import ErrorInfo, Item as EvalItem
from fish_realtime_eval.clients.common import resolve_system_prompt

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_MS = SAMPLE_RATE * 2 // 1000
ANSWER_EVENT_PREFIX = "benchmark-answer"
MAX_MESSAGE_CHARS = 8000
MAX_INSTRUCTIONS_CHARS = 16000
# A 20 ms frame quieter than this RMS (about -40 dBFS) counts as silence.
VOICED_RMS = 300.0
SETTLE_TIMEOUT_S = 15.0
DELEGATE_EVENT_PREFIX = "benchmark-delegation"
MAX_COMMENTARY_CHARS = 2000
# The backend's instructions: the Sage-Interaction demo's backend prompt with the
# host model left unnamed, plus the hand-off's context, which MOSS-Live provides.
DELEGATE_PROMPT = """You are the specialist behind a real-time voice assistant.
The assistant listens, delegates difficult tasks, and speaks your result. Solve the
task in the incoming JSON: {"type":"delegate","task_id":"...","objective":"...","context":[...]}.
context holds recent turns of the conversation, for reference.

Return exactly one JSON object: {"content":"FINAL ANSWER"}.
content is spoken aloud. Give the conclusion FIRST in ONE short sentence,
at most {MAX_CHARS} characters total. For math, give the final value; add a
single short reason only if it fits. Check the calculation in your private
reasoning first; never put that reasoning or a derivation inside content.
Use the objective's language and speakable wording. No Markdown or action tokens.
Example: {"content":"Condensation is water vapor turning into liquid."}

You have no external tools, live data, or action executor. If essential data is
missing, briefly ask for it. Do not invent facts or claim to have executed actions."""


@dataclass
class MossLiveConfig:
    # One key, or several comma-separated keys of different accounts: each key
    # gets max_concurrent sessions, so accounts add up.
    api_key: str = ""
    url: str = "wss://api.mosi.cn/v1/realtime"
    # The snapshot id pins the model version a run measured.
    model: str = "moss-live-1.1-2026-12-03"
    # Sessions per key: the platform allows 3 connections per user for this model.
    max_concurrent: int = 3
    max_retries: int = 3
    system_prompt: Optional[str] = None
    reply_language: Optional[str] = "en"
    scenario_preset: Optional[str] = "eager"
    trigger_instructions: str = "Please answer the question."
    chunk_ms: int = 100
    settle_s: float = 1.0
    auto_reply_wait_s: float = 4.0
    max_triggers: int = 2
    answer_timeout_s: float = 300.0
    connect_timeout_s: float = 30.0
    request_timeout_s: float = 20.0
    output_speed: Optional[float] = None
    ffmpeg_bin: Optional[str] = None
    task: str = "audio_qa"
    # "client": the model may hand tasks to delegate_model (OpenAI-compatible
    # chat API at delegate_url); None attaches sessions without delegation.
    delegation: Optional[str] = None
    delegate_url: str = "https://openrouter.ai/api/v1"
    delegate_model: str = "deepseek/deepseek-v4.1-flash"
    delegate_api_key: str = ""
    # The Sage-Interaction condition's backend settings: thinking on, a short
    # spoken answer, at most 3 hand-offs per item.
    delegate_extra: Optional[Dict[str, Any]] = None
    delegate_max_chars: int = 180
    delegate_max_tokens: int = 16384
    delegate_timeout_s: float = 420.0
    max_delegations: int = 3
    # After a result is returned, how long to wait for the model to start speaking it.
    delegate_reply_wait_s: float = 30.0
    # A hand-off can arrive after the reply that announced it has ended: how long
    # to wait for one after the accepted reply before closing the session.
    delegate_start_wait_s: float = 5.0


def api_keys(value: str) -> List[str]:
    """The keys in a comma-separated api_key value."""
    return [key.strip() for key in (value or "").split(",") if key.strip()]


def key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()[:8]


class RetryableSessionError(RuntimeError):
    pass


class FatalSessionError(RuntimeError):
    pass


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


class _Session:
    def __init__(self, ws: Any, config: MossLiveConfig) -> None:
        self.ws = ws
        self.config = config
        self.t0 = time.monotonic()
        self.waiters: Dict[str, List[asyncio.Future]] = {}
        self.responses: Dict[str, Dict[str, Any]] = {}
        self.inputs: List[Dict[str, Any]] = []
        self.errors: List[Dict[str, Any]] = []
        self.speech_active = False
        self.accepting = False
        # The reply the final spoken turn's input.completed named, if any.
        self.final_run_id: Optional[str] = None
        self.completions: Dict[str, Dict[str, Any]] = {}
        self.turn_order: List[str] = []
        self.transcript_at: Dict[str, float] = {}
        # Only the newest answer request may produce the answer, and only one
        # is in flight until its response.created arrives.
        self.answer_event_id: Optional[str] = None
        self.request_pending = False
        self.request_sent_at = 0.0
        self.requests = 0
        # While holding, unrequested replies are kept until the user's final
        # spoken turn closes, then the one that turn answered is accepted.
        self.holding = False
        self.held: List[str] = []
        self.target: Optional[str] = None
        self.waiting_since: Optional[float] = None
        self.target_done = asyncio.Event()
        self.session_id: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.closed = asyncio.Event()
        self.cancelled = 0
        self.deleted_items: List[str] = []
        # Client delegation: hand-offs by id, their executor tasks, the time the
        # latest result was returned, and the replies started after it.
        self.delegations: Dict[str, Dict[str, Any]] = {}
        self.delegate_tasks: Dict[str, asyncio.Task] = {}
        self.delivered_at: Optional[float] = None
        self.deliveries = 0
        self.last_purpose: Optional[str] = None
        self.after_result: List[str] = []

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    async def send(self, obj: Dict[str, Any]) -> None:
        await self.ws.send(json.dumps(obj, ensure_ascii=False))

    async def request(self, obj: Dict[str, Any], reply: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        future = asyncio.get_running_loop().create_future()
        self.waiters.setdefault(reply, []).append(future)
        await self.send(obj)
        try:
            return await asyncio.wait_for(future, timeout or self.config.request_timeout_s)
        except asyncio.TimeoutError:
            raise RetryableSessionError(
                f"no {reply} after {obj.get('action')}; recent errors: {self.errors[-3:]}"
            ) from None

    def _spawn(self, obj: Dict[str, Any]) -> None:
        asyncio.create_task(self._safe_send(obj))

    async def _safe_send(self, obj: Dict[str, Any]) -> None:
        try:
            await self.send(obj)
        except Exception:  # noqa: BLE001 - the session loop reports closed sockets
            pass

    def accept_from_now(self) -> None:
        self.accepting = True
        self.waiting_since = time.monotonic()

    async def receive(self) -> None:
        async for message in self.ws:
            if isinstance(message, (bytes, bytearray)):
                continue
            try:
                event = json.loads(message)
            except json.JSONDecodeError:
                continue
            self._handle(event)

    def _handle(self, event: Dict[str, Any]) -> None:
        action = event.get("action")
        data = event.get("data") or {}
        pending = self.waiters.get(action)
        while pending:
            future = pending.pop(0)
            if not future.done():
                future.set_result(event)
                break
        run_id = data.get("run_id")
        if action == "session_attached":
            self.session_id = data.get("session_id")
        elif action == "error":
            error = data.get("error") or {}
            self.errors.append({"t": self.now(), **error})
            failed_id = error.get("client_event_id") or data.get("client_event_id")
            if self.request_pending and failed_id == self.answer_event_id:
                # The server rejected our answer request; another may be sent.
                self.request_pending = False
                self.waiting_since = time.monotonic()
        elif action == "input.speech.started":
            self.speech_active = True
        elif action == "input.speech.stopped":
            self.speech_active = False
        elif action == "input.transcript.updated":
            # A turn being transcribed stays open until its completion.
            if data.get("turn") is not None:
                self.transcript_at.setdefault(str(data["turn"]), time.monotonic())
        elif action == "input.transcript.done":
            self.inputs.append({"t": self.now(), "text": data.get("text", ""), "turn": data.get("turn")})
            self._see_turn(data.get("turn"))
            if data.get("turn") is not None:
                self.transcript_at.setdefault(str(data["turn"]), time.monotonic())
        elif action == "input.completed":
            self.inputs.append({"t": self.now(), "outcome": data.get("outcome"), "turn": data.get("turn"),
                                "run_id": data.get("run_id")})
            turn = data.get("turn")
            if turn is not None:
                self._see_turn(turn)
                self.completions[str(turn)] = {"outcome": data.get("outcome"), "run_id": data.get("run_id")}
        elif action == "response.created" and run_id:
            self._on_created(run_id, data)
        elif action in ("output.transcript.updated", "output.transcript.done") and run_id in self.responses:
            self.responses[run_id]["text"] = data.get("text") or ""
        elif action in ("response.ended", "response.interrupted") and run_id in self.responses:
            self._on_ended(run_id, action, data)
        elif action == "session.closed":
            self.usage = data.get("usage")
            self.closed.set()
        elif action == "session.delegation.created":
            self._on_delegation(data)
        elif action == "session.delegation.cancelled":
            delegation_id = data.get("delegation_id")
            if delegation_id in self.delegations:
                self.delegations[delegation_id]["status"] = "cancelled"
                self.delegations[delegation_id]["reason"] = data.get("reason")
                task = self.delegate_tasks.get(delegation_id)
                if task is not None:
                    task.cancel()

    def _see_turn(self, turn: Any) -> None:
        if turn is not None and str(turn) not in self.turn_order:
            self.turn_order.append(str(turn))

    def latest_turn(self) -> Optional[str]:
        if not self.turn_order:
            return None
        if all(t.isdigit() for t in self.turn_order):
            return max(self.turn_order, key=int)
        return self.turn_order[-1]

    def start_holding(self) -> None:
        self.holding = True

    def _on_created(self, run_id: str, data: Dict[str, Any]) -> None:
        info = {
            "kind": data.get("kind"),
            "created_t": self.now(),
            "client_event_id": data.get("client_event_id"),
            "text": "",
            "status": None,
            "cancelled": False,
            "item_id": None,
        }
        self.responses[run_id] = info
        if self.delivered_at is not None and self.accepting:
            # Started after a hand-off's result was returned: it may speak the result.
            info["after_delivery"] = self.deliveries
            if self.target is None:
                self.target = run_id  # the accepted reply was withdrawn; this one answers
            else:
                self.after_result.append(run_id)
            return
        ours = self.answer_event_id is not None and info["client_event_id"] == self.answer_event_id
        if ours:
            self.request_pending = False
        named = self.final_run_id is not None and run_id == self.final_run_id and info["kind"] == "speech"
        if self.target is None and self.accepting and (ours or named):
            self.target = run_id
            return
        if self.holding and not ours:
            self.held.append(run_id)
            return
        self._cancel(run_id)

    def _cancel(self, run_id: str) -> None:
        info = self.responses[run_id]
        if info["cancelled"]:
            return
        info["cancelled"] = True
        self.cancelled += 1
        if info["status"] is None:
            self._spawn({"action": "response.cancel", "run_id": run_id})
        elif info["item_id"]:
            self._delete_item(info["item_id"])

    def _delete_item(self, item_id: str) -> None:
        # A reply that spoke left an assistant message; remove it so the
        # history keeps only the dataset's turns.
        if item_id not in self.deleted_items:
            self.deleted_items.append(item_id)
            self._spawn({"action": "conversation.item.delete", "item_id": item_id})

    def _on_ended(self, run_id: str, action: str, data: Dict[str, Any]) -> None:
        info = self.responses[run_id]
        info["status"] = "interrupted" if action == "response.interrupted" else data.get("status")
        info["ended_at"] = time.monotonic()
        if action == "response.interrupted" and "text" in data:
            info["text"] = data.get("text") or ""
        item_id = data.get("item_id")
        info["item_id"] = item_id
        if info["cancelled"] and item_id:
            self._delete_item(item_id)
        if run_id != self.target:
            return
        if info["status"] == "aborted":
            # Withdrawn before it spoke; wait for the next reply or ask again.
            self.target = None
            self.waiting_since = time.monotonic()
        else:
            self.target_done.set()

    def _on_delegation(self, data: Dict[str, Any]) -> None:
        delegation_id = (data.get("delegation") or {}).get("id")
        if not delegation_id or delegation_id in self.delegations:
            return
        record = {
            "t": self.now(), "purpose": data.get("purpose"), "timeout_ms": data.get("timeout_ms"),
            "objective": str(data.get("objective") or "")[:600], "status": "running",
        }
        self.delegations[delegation_id] = record
        if len([d for d in self.delegations.values() if d.get("executed", True)]) > self.config.max_delegations:
            record.update(executed=False)
            self.delegate_tasks[delegation_id] = asyncio.create_task(
                self._deliver(delegation_id, "I can't take on another task right now.", "capped"))
            return
        context = [{"role": c.get("role"), "content": c.get("content")} for c in data.get("context") or []
                   if isinstance(c, dict)]
        self.delegate_tasks[delegation_id] = asyncio.create_task(
            self._delegate(delegation_id, str(data.get("objective") or ""), context))

    def _commentary(self, delegation_id: str, content: str, status: str) -> Dict[str, Any]:
        return {"action": "session.commentary.append", "event_id": f"{DELEGATE_EVENT_PREFIX}-{delegation_id}",
                "delegation_id": delegation_id, "content": content[:MAX_COMMENTARY_CHARS], "status": status}

    async def _delegate(self, delegation_id: str, objective: str, context: List[Dict[str, Any]]) -> None:
        record = self.delegations[delegation_id]
        started = time.monotonic()
        try:
            content, attempts = await asyncio.to_thread(ask_delegate, self.config, delegation_id, objective, context)
            record.update(content=content, attempts=attempts)
            status = "completed"
        except asyncio.CancelledError:
            return
        except Exception as exc:  # noqa: BLE001 - reported to the model as a failed task
            record["error"] = _redact(_safe_error(exc), self.config.delegate_api_key)
            content, status = "The task failed.", "failed"
        record["seconds"] = round(time.monotonic() - started, 3)
        await self._deliver(delegation_id, content, status)

    async def _deliver(self, delegation_id: str, content: str, status: str) -> None:
        """Return a result (or a failure) to the model; replies after it may speak it."""
        record = self.delegations[delegation_id]
        if record["status"] == "cancelled":
            return
        # Marked before the send yields, so a reply the server starts meanwhile is kept.
        self.deliveries += 1
        self.delivered_at = time.monotonic()
        self.last_purpose = record.get("purpose")
        try:
            await self.send(self._commentary(delegation_id, content, "completed" if status == "completed" else "failed"))
        except Exception as exc:  # noqa: BLE001 - the session loop reports closed sockets
            record.update(status="undelivered", error=f"send failed: {type(exc).__name__}")
            return
        record.update(status=status, delivered_t=self.now())

    def delegations_pending(self) -> bool:
        return any(d["status"] == "running" for d in self.delegations.values())

    async def request_answer(self) -> None:
        self.requests += 1
        self.answer_event_id = f"{ANSWER_EVENT_PREFIX}-{self.requests}"
        self.request_pending = True
        self.request_sent_at = time.monotonic()
        self.final_run_id = None
        self.waiting_since = time.monotonic()
        await self.send({"action": "response.create", "event_id": self.answer_event_id,
                         "response": {"instructions": self.config.trigger_instructions, "interrupt": True}})

    def _turn_open(self) -> bool:
        """Someone is speaking, or a transcribed turn still awaits its completion.

        Every input.transcript.done is followed by an input.completed for the
        same turn. A segment's transcript can arrive just after its speech
        stops, so settle() also requires the turn to stay closed for settle_s.
        """
        if self.speech_active:
            return True
        return any(turn not in self.completions for turn in self.transcript_at)

    def resolve_final_turn(self) -> None:
        """Accept the reply the closed final turn asked for; drop the rest.

        A duplex model may start replies at pauses inside the clip. The
        server's ``input.completed`` for the turn that closed last names the
        reply it triggered; any other held reply answered only part of it.
        """
        self.holding = False
        latest = self.latest_turn()
        link = self.completions.get(latest) if latest is not None else None
        named = link["run_id"] if link and link["outcome"] == "response" and link["run_id"] else None
        linked = None
        if named in self.held:
            info = self.responses[named]
            if info["kind"] == "speech" and info["status"] in (None, "completed"):
                linked = named
        for run_id in self.held:
            if run_id != linked:
                self._cancel(run_id)
        self.held = []
        self.accepting = True
        # A named reply not created yet is accepted when it arrives.
        self.final_run_id = named if linked is None and named not in self.responses else None
        self.waiting_since = time.monotonic()
        if linked is not None:
            self.target = linked
            if self.responses[linked]["status"] is not None:
                self.target_done.set()

    async def settle(self) -> None:
        # Let the server close the user's spoken turn before anything is
        # written after it, so history keeps the dataset's turn order. The
        # turn must stay closed through settle_s, so a late transcript reopens it.
        deadline = time.monotonic() + SETTLE_TIMEOUT_S
        while True:
            while self._turn_open():
                if time.monotonic() > deadline:
                    raise RetryableSessionError(f"user turn still open after {SETTLE_TIMEOUT_S}s")
                await asyncio.sleep(0.1)
            await asyncio.sleep(self.config.settle_s)
            if not self._turn_open():
                return


def _safe_error(exc: BaseException) -> str:
    """An error description that cannot carry request headers (the backend key)."""
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None):
        return f"{type(exc).__name__}: HTTP {response.status_code}"
    if isinstance(exc, (ValueError, KeyError)) and str(exc).startswith(("no final answer", "empty content")):
        return f"{type(exc).__name__}: {str(exc)[:200]}"
    if isinstance(exc, RuntimeError) and str(exc).startswith("delegation backend failed"):
        return str(exc)[:1000]
    return type(exc).__name__


def _redact(text: str, secret: str) -> str:
    secret = (secret or "").strip()
    return text.replace(secret, "***") if secret else text


def ask_delegate(config: MossLiveConfig, task_id: str, objective: str,
                 context: List[Dict[str, Any]]) -> tuple:
    """The backend's spoken answer to a hand-off, and the attempts it took."""
    import httpx

    request = {
        "model": config.delegate_model,
        "messages": [
            {"role": "system", "content": DELEGATE_PROMPT.replace("{MAX_CHARS}", str(config.delegate_max_chars))},
            {"role": "user", "content": json.dumps(
                {"type": "delegate", "task_id": task_id, "objective": objective, "context": context},
                ensure_ascii=False)},
        ],
        "max_tokens": config.delegate_max_tokens, "temperature": 0.3, **(config.delegate_extra or {}),
    }
    errors = []
    for attempt in range(3):
        try:
            response = httpx.post(config.delegate_url.rstrip("/") + "/chat/completions", json=request,
                                  headers={"Authorization": "Bearer " + config.delegate_api_key.strip()},
                                  timeout=config.delegate_timeout_s)
            response.raise_for_status()
            choice = response.json()["choices"][0]
            raw = (choice["message"].get("content") or "").strip()
            if choice.get("finish_reason") == "length" or not raw:
                raise ValueError(f"no final answer (finish_reason={choice.get('finish_reason')})")
            try:
                content = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["content"]
            except (ValueError, KeyError, TypeError):
                content = raw  # the answer is still the backend's text
            content = str(content).strip()[:config.delegate_max_chars]
            if not content:
                raise ValueError("empty content")
            return content, attempt + 1
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            errors.append(_redact(_safe_error(exc), config.delegate_api_key))
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"delegation backend failed: {errors}")


def _session_settings(config: MossLiveConfig, system_prompt: Optional[str]) -> Dict[str, Any]:
    session: Dict[str, Any] = {"idle_timeout_s": None, "wake_policy": {"type": "none"}}
    if config.reply_language:
        session["reply_language"] = config.reply_language
    if config.scenario_preset:
        session["scenario"] = {"preset": config.scenario_preset}
    if system_prompt:
        if len(system_prompt) > MAX_INSTRUCTIONS_CHARS:
            raise FatalSessionError(f"system prompt exceeds {MAX_INSTRUCTIONS_CHARS} characters")
        session["instructions"] = system_prompt
    return session


async def run_item(item: EvalItem, config: MossLiveConfig, system_prompt: Optional[str]) -> Dict[str, Any]:
    """Play one item into a fresh session and return the accepted reply."""
    try:
        from websockets.asyncio.client import connect
    except ImportError as exc:  # websockets < 13 lacks the asyncio client
        raise FatalSessionError("MOSS-Live needs websockets>=13") from exc

    turns = item_turns(item)
    pcm = {}
    for turn in turns:
        if turn.audio_path and turn.audio_path not in pcm:
            pcm[turn.audio_path] = await asyncio.to_thread(load_pcm16, turn.audio_path, config.ffmpeg_bin)
    truncated = 0
    url = f"{config.url}?model={config.model}"
    headers = {"Authorization": f"Bearer {config.api_key}"}
    try:
        connection = connect(
            url, additional_headers=headers, max_size=None,
            open_timeout=config.connect_timeout_s, ping_interval=20, ping_timeout=60,
        )
        ws = await connection.__aenter__()
    except Exception as exc:  # noqa: BLE001 - every connect failure is worth a retry
        raise RetryableSessionError(f"connect failed: {exc!r}") from exc
    session = _Session(ws, config)
    receiver = asyncio.create_task(session.receive())
    mic = _Mic(ws.send, config.chunk_ms)
    final = turns[-1]
    mode = "question" if final.text else "auto"
    try:
        attach: Dict[str, Any] = {"action": "attach_session", "session_id": None}
        if config.delegation:
            attach["delegation"] = {"type": config.delegation}
        attached = await session.request(attach, "session_attached")
        if (attached.get("data") or {}).get("error"):
            raise FatalSessionError(f"attach_session rejected: {attached['data']['error']}")
        configured = await session.request(
            {"action": "media.configure", "playback": "server",
             "output_audio": {"format": "mp3", "sample_rate": 16000}},
            "media.configured",
        )
        if (configured.get("data") or {}).get("error"):
            raise FatalSessionError(f"media.configure rejected: {configured['data']['error']}")
        if config.output_speed:
            await session.send({"action": "media.output.configure", "speed": config.output_speed})
        updated = await session.request(
            {"action": "session.update", "session": _session_settings(config, system_prompt)},
            "session.updated",
        )
        if (updated.get("data") or {}).get("error"):
            raise FatalSessionError(f"session.update rejected: {updated['data']['error']}")
        await session.send({"action": "mic_state", "enabled": True})
        mic.start()

        clip_sends = []  # per-clip send window on the session clock (pacing audit of multi-clip items)
        for index, turn in enumerate(turns):
            last = index == len(turns) - 1
            if turn.audio_path:
                clip = pcm[turn.audio_path]
                # Replies started before the clip's last speech has been sent
                # answer part of it: cancel them. After that, hold replies
                # until the server closes the turn (audio-only final turns).
                mark = (voiced_end(clip), session.start_holding) if last and mode == "auto" else None
                sent_from = session.now()
                await mic.play(clip, mark=mark)
                # end_s: the clip's last chunk handed to the socket, so a 1x stream has end_s - start_s = audio_s - chunk_s
                clip_sends.append({"start_s": sent_from, "end_s": session.now(),
                                   "audio_s": round(len(clip) / BYTES_PER_MS / 1000, 3), "chunk_s": config.chunk_ms / 1000})
                if not last:
                    await session.settle()
            if turn.text and not last:
                text = turn.text
                if len(text) > MAX_MESSAGE_CHARS:
                    text, truncated = text[:MAX_MESSAGE_CHARS], truncated + 1
                await session.request(
                    {"action": "conversation.item.create",
                     "item": {"type": "message", "role": turn.role, "content": text}},
                    "conversation.item.created",
                )
        audio_end = session.now()

        if mode == "question":
            await session.settle()
            question = final.text
            if len(question) > MAX_MESSAGE_CHARS:
                raise FatalSessionError(f"question exceeds {MAX_MESSAGE_CHARS} characters")
            await session.request(
                {"action": "conversation.item.create",
                 "item": {"type": "message", "role": "user", "content": question}},
                "conversation.item.created",
            )
            session.accept_from_now()
            await session.request_answer()
        else:
            await session.settle()
            session.resolve_final_turn()

        deadline = time.monotonic() + config.answer_timeout_s
        while not session.target_done.is_set():
            if receiver.done():
                raise RetryableSessionError(f"connection closed while waiting: {receiver.exception()!r}")
            if mic.error is not None:
                raise RetryableSessionError(f"microphone stream failed: {mic.error!r}")
            if time.monotonic() > deadline:
                raise RetryableSessionError(f"no answer within {config.answer_timeout_s}s")
            # A request with no response.created and no error after
            # request_timeout_s is treated as lost, so another may be sent.
            lost = session.request_pending and time.monotonic() - session.request_sent_at > config.request_timeout_s
            if lost:
                session.request_pending = False
                session.waiting_since = time.monotonic() - config.auto_reply_wait_s
            idle = session.target is None and not session.speech_active and not session.request_pending
            if idle and time.monotonic() - session.waiting_since >= config.auto_reply_wait_s:
                if session.requests >= config.max_triggers:
                    raise RetryableSessionError(f"model did not answer after {session.requests} requests")
                await session.request_answer()
            try:
                await asyncio.wait_for(session.target_done.wait(), 0.2)
            except asyncio.TimeoutError:
                pass
        answer = session.responses[session.target]
        if answer["status"] in ("failed", "interrupted"):
            raise RetryableSessionError(f"the answering reply {answer['status']}")
        answer_text = answer["text"]
        answer_source = None
        reply_end = session.now()
        if config.delegation:
            answer_text, answer_source = await _await_delegations(session, receiver, config, answer)
        answered_at = session.now()
    finally:
        for task in session.delegate_tasks.values():
            task.cancel()
        await mic.stop()
        try:
            await session.send({"action": "session.close"})
            await asyncio.wait_for(session.closed.wait(), 5.0)
        except Exception:  # noqa: BLE001 - usage is optional diagnostics
            pass
        receiver.cancel()
        try:
            await connection.__aexit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass

    return {
        "text": answer_text.strip(),
        "raw_text": answer_text,
        "status": answer["status"],
        "session_id": session.session_id,
        "mode": mode,
        "triggers": session.requests,
        "answer_source": answer_source or ("requested" if (answer["client_event_id"] is not None
                                                           and answer["client_event_id"] == session.answer_event_id)
                                           else "auto"),
        "delegations": [{"id": k, **v} for k, v in session.delegations.items()],
        "reply_end_s": reply_end,
        "audio_end_s": audio_end,
        "clip_sends": clip_sends,
        "answered_s": answered_at,
        "audio_s": round(sum(len(pcm[t.audio_path]) for t in turns if t.audio_path) / BYTES_PER_MS / 1000, 3),
        "cancelled_replies": session.cancelled,
        "deleted_items": len(session.deleted_items),
        "truncated_turns": truncated,
        "usage": session.usage,
        "inputs": session.inputs,
        "errors": session.errors,
        "responses": [
            {k: v for k, v in info.items()} | {"run_id": rid, "text": info["text"][:300]}
            for rid, info in session.responses.items()
        ],
    }


async def _await_delegations(session: "_Session", receiver: asyncio.Task, config: MossLiveConfig,
                             answer: Dict[str, Any]) -> tuple:
    """Wait for hand-offs to return and for the replies that speak their results.

    A ``reasoning`` hand-off holds the accepted reply until its result returns,
    so that reply speaks it. Otherwise a result is spoken, if at all, by a
    later reply. The answer is the completed speech replies started after a
    result returned; with none, it is the accepted reply.
    """
    start_by = time.monotonic() + config.delegate_start_wait_s
    while not session.delegations and time.monotonic() < start_by and not receiver.done():
        await asyncio.sleep(0.2)
    if not session.delegations:
        return answer["text"], None
    deadline = time.monotonic() + config.delegate_timeout_s * 3 + config.answer_timeout_s
    finished = False
    while time.monotonic() < deadline and not receiver.done():
        replies = [session.responses[r] for r in session.after_result]
        speaking = any(r["status"] is None and not r["cancelled"] for r in replies)
        latest = [r for r in replies if r.get("after_delivery") == session.deliveries]
        spoken_since = any(r["status"] == "completed" for r in latest)
        # A reasoning hand-off held the accepted reply until the latest result came back.
        covered = (session.delivered_at is not None and session.last_purpose == "reasoning"
                   and answer.get("ended_at", 0) >= session.delivered_at)
        quiet = session.delivered_at is not None and time.monotonic() - session.delivered_at >= config.delegate_reply_wait_s
        nothing_returned = session.delivered_at is None  # every hand-off was cancelled
        if not session.delegations_pending() and not speaking and (spoken_since or covered or quiet or nothing_returned):
            finished = True
            break
        await asyncio.sleep(0.2)
    if not finished and (session.delegations_pending() or any(
            session.responses[r]["status"] is None for r in session.after_result)):
        raise RetryableSessionError("hand-off or its reply did not finish")
    later = [session.responses[r]["text"].strip() for r in session.after_result
             if session.responses[r]["kind"] == "speech" and session.responses[r]["status"] == "completed"
             and session.responses[r]["text"].strip()]
    if later:
        return " ".join(later), "after_delegation_result"
    return answer["text"], "accepted_reply"


def infer_with_moss_live(
    items: Iterable[EvalItem],
    config: MossLiveConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]] = None,
) -> None:
    items = list(items)
    if not items:
        return
    if not api_keys(config.api_key):
        raise FatalSessionError("MOSS-Live api_key is empty; set MOSS_API_KEY")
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


async def _infer_all(
    items: Iterable[EvalItem],
    config: MossLiveConfig,
    on_item_complete: Optional[Callable[[EvalItem], None]],
) -> None:
    items_list = list(items)
    # A pool of session slots, max_concurrent per key; an item runs on the key of its slot.
    slots: asyncio.Queue = asyncio.Queue()
    for key in api_keys(config.api_key):
        for _ in range(max(1, config.max_concurrent)):
            slots.put_nowait(key)
    progress = tqdm(total=len(items_list), desc="MOSS-Live", unit="item")

    async def one(item: EvalItem) -> None:
        key = await slots.get()
        try:
            await _infer_one(item, replace(config, api_key=key))
        finally:
            slots.put_nowait(key)
        progress.update(1)
        if on_item_complete is not None:
            try:
                await asyncio.to_thread(on_item_complete, item)
            except Exception:  # noqa: BLE001
                logger.exception("on_item_complete callback failed for %s", item.key)

    await asyncio.gather(*(one(item) for item in items_list))
    progress.close()


async def _infer_one(item: EvalItem, config: MossLiveConfig) -> None:
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    item.metadata = metadata
    resolution = resolve_system_prompt(metadata, config.system_prompt)
    start = time.monotonic()
    attempts = 0
    error: Optional[ErrorInfo] = None
    result: Optional[Dict[str, Any]] = None
    for attempt in range(max(1, config.max_retries)):
        attempts = attempt + 1
        try:
            result = await run_item(item, config, resolution.prompt)
            error = None
            break
        except FatalSessionError as exc:
            error = ErrorInfo(type="io", message=str(exc), retryable=False)
            break
        except Exception as exc:  # noqa: BLE001 - network and protocol failures retry
            error = ErrorInfo(type="api", message=f"{type(exc).__name__}: {exc}", retryable=True)
            logger.warning("MOSS-Live %s failed (attempt %s/%s): %s", item.key, attempts, config.max_retries, exc)
            if attempt < config.max_retries - 1:
                await asyncio.sleep(min(10 * 2 ** attempt, 120))
    common = {
        "source": "moss_live",
        "api_key_fingerprint": key_fingerprint(config.api_key),
        "attempts": attempts,
        "latency_ms": int((time.monotonic() - start) * 1000),
        "model": config.model,
        "system_prompt": resolution.prompt,
        "system_prompt_source": resolution.source,
        "system_prompt_key": resolution.key,
        "prompt": item.prompt_text or "",
        "task": config.task,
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
        "thinking": None,
        "thinking_state": "none",
        "finish_reason": result["status"],
        "usage": result["usage"],
        "moss_live": {k: v for k, v in result.items() if k not in ("text", "raw_text", "usage")},
    })
