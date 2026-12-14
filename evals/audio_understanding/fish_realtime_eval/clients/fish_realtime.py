"""Fish Realtime (``realtime-1-mini``) client for audio question answering.

Fish's realtime agent is reachable only through a WebSocket voice session
(``wss://api.fish.audio/v1/realtime?model=realtime-1-mini``, OpenAI GA Realtime
event names). Its protocol is the one the Higgs Realtime real-time mode already
speaks, so an item is played exactly as in
``higgs_realtime.py`` ("Real-time mode"): audio streamed
as a live microphone at 1x, the server's own turn taking, replies started inside
the clip cancelled, the 1 s early-reply rule for audio-only final turns, a typed
question after the settled clip for MMAU/MMAR/MMSU/MMAU-Pro, reminders, and "no
answer after N requests" as final model silence. This module only adapts the
session setup and the connection errors to Fish:

* Turn taking: Fish has one server mode, semantic VAD (any ``type`` is taken as
  semantic VAD; ``eagerness`` defaults to "auto", the product default used here).
* The server sends ``session.created`` (with defaults) on connect, before our
  ``session.update``; the session is ready at ``session.updated``.
* ``fish.clock`` is "wall" (real time), as for the other real-time models.
* There is no reasoning switch (the agent always thinks) and no official
  delegation: the session declares no tools.
* Connection errors: HTTP 402 (no credit) and close 4002 (spend limit) stop the
  run; HTTP 429 is the account's concurrency limit (sessions pause and retry);
  close 1012 (service restart) and HTTP 503 retry.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional

from tqdm import tqdm

from fish_realtime_eval.items import ErrorInfo, Item as EvalItem
from fish_realtime_eval.clients.common import resolve_system_prompt
from fish_realtime_eval.clients import higgs_realtime as H
from fish_realtime_eval.clients.moss_live import (
    BYTES_PER_MS,
    SAMPLE_RATE,
    FatalSessionError,
    RetryableSessionError,
    _Mic,
    item_turns,
    load_pcm16,
    voiced_end,
)

logger = logging.getLogger(__name__)

# Pacing rule (a starved CPU once slowed real-time clients to ~0.7x): a row
# passes if (wall s - audio s) <= PACING_SLACK_S + PACING_LIMIT * audio s while its clips stream; otherwise it is
# asked again; after MAX_PACING_REASKS slow attempts the row is left as a retryable error ("slow pacing"), so the
# bench stays unfinished until it is asked again.
PACING_LIMIT = 0.10
PACING_SLACK_S = 1.5
# Longest wait for a reply in progress to end before the typed question is asked; past it the session is
# retried (Fish silently ignores response.create while the agent talks).
SETTLE_QUIET_S = 20.0


class _SlowPacing(Exception):
    """The clips were not streamed at real-time pace (checked as soon as streaming ends)."""

    def __init__(self, excess_s: float, audio_s: float) -> None:
        super().__init__(f"slow pacing: {excess_s:.2f} s over {audio_s:.1f} s of audio "
                         f"(limit {PACING_SLACK_S} s + {PACING_LIMIT:.0%})")
        self.excess_s = excess_s
        self.ratio = round(excess_s / audio_s, 4) if audio_s > 0 else None
MAX_PACING_REASKS = 3

QuotaExhausted = H.QuotaExhausted
NoAnswer = H.NoAnswer


class RunRefused(QuotaExhausted):
    """The service refuses this key or this configuration (HTTP 400/401/403): the run stops like an
    out-of-credit key (unanswered items stay unrecorded and a rerun resumes), instead of filling rows with errors."""
key_fingerprint = H.key_fingerprint


@dataclass
class FishRealtimeConfig(H.HiggsRealtimeConfig):
    api_key: str = field(default="", repr=False)
    url: str = "wss://api.fish.audio/v1/realtime"
    model: str = "realtime-1-mini"
    turn_detection: Optional[str] = "semantic_vad"
    # semantic VAD eagerness: auto (default), low, medium, high
    eagerness: str = "auto"
    # Fish voice id (32 hex characters); None keeps the default voice.
    voice: Optional[str] = None
    max_concurrent: int = 5
    # None (default): wait for Fish's response.done of every reply we cancel. A number: a reply we cancelled before it
    # produced any output, with no response.done this many seconds after the cancel, counts as ended. With eagerness
    # "low" Fish sometimes never confirms such a cancel (the reply is dropped when speech resumes), and
    # the session would wait on it forever. Counted per row as unconfirmed_cancels.
    stale_cancel_s: Optional[float] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.turn_detection != "semantic_vad":
            raise ValueError("Fish realtime takes turns by semantic VAD ('semantic_vad')")
        if self.eagerness not in ("auto", "low", "medium", "high"):
            raise ValueError("eagerness must be auto, low, medium or high")
        if self.delegation is not None:
            raise ValueError("Fish realtime has no official delegation: delegation must be null")
        if self.reasoning is not None:
            raise ValueError("Fish realtime has no reasoning switch: reasoning must be null")
        if self.output_modality != "audio":
            raise ValueError("Fish realtime always answers in audio (plus transcript): output_modality must be 'audio'")


def _closed(exc: Exception, config: FishRealtimeConfig) -> Exception:
    code = getattr(getattr(exc, "rcvd", None), "code", None)
    if code == 4002:
        return QuotaExhausted(f"spend limit reached (close code 4002): {exc}")
    return H._closed(exc, config)


def _handshake_refused(exc: Exception, config: FishRealtimeConfig) -> Exception:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    body = bytes(getattr(getattr(exc, "response", None), "body", b"") or b"").decode("utf-8", "replace")
    if status == 402:
        return QuotaExhausted(f"no credit or spend limit at connect (HTTP 402): {body[:200]}")
    if status in (400, 401, 403):
        return RunRefused(f"connect refused (HTTP {status}): {body[:200]}")
    # 429 is the account's concurrency limit: "HTTP 429" in the message makes the item pause and retry.
    return RetryableSessionError(f"connect refused (HTTP {status}): {body[:200]}")


def _capacity_refused(exc: BaseException) -> Optional[str]:
    """No session slot: the account's concurrency limit (HTTP 429), or the service has no free session
    (in-band no_free_session / atd_unavailable instead of session.created; seen at ~47-52 open
    sessions). Returns the kind (counted per row for disclosure) or None. The item pauses and retries
    without using up max_retries."""
    text = str(exc)
    for kind in ("no_free_session", "atd_unavailable"):
        if kind in text:
            return kind
    return "http_429" if H._rate_limited(exc) else None


class _FishLive(H._Live):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.connected = asyncio.Event()
        self.input_rate: Optional[int] = None
        self.unconfirmed_cancels = 0
        self.updated_session: Dict[str, Any] = {}

    def _cancel(self, rid: str) -> None:
        info = self.responses[rid]
        if not info["cancelled"] and info["status"] is None:
            info["cancel_sent"] = time.monotonic()
        super()._cancel(rid)

    def drop_unconfirmed_cancels(self) -> None:
        """With stale_cancel_s set: a reply cancelled before any output whose cancel Fish never confirmed has ended."""
        limit = self.config.stale_cancel_s
        if limit is None:
            return
        now = time.monotonic()
        for info in self.responses.values():
            sent = info.get("cancel_sent")
            if (info["status"] is None and info["cancelled"] and sent is not None and now - sent >= limit
                    and not info["items"] and not info["deltas"]):
                info["status"], info["ended"] = "unconfirmed_cancel", now
                self.unconfirmed_cancels += 1

    def _handle(self, event: Dict[str, Any]) -> None:
        if event.get("type") == "session.created":
            # Sent on connect with the defaults, before our session.update is applied.
            self.session_id = (event.get("session") or {}).get("id") or self.session_id
            self.connected.set()
            return
        if event.get("type") == "session.updated":
            fmt = (((event.get("session") or {}).get("audio") or {}).get("input") or {}).get("format") or {}
            self.input_rate = fmt.get("rate")
            self.updated_session = event.get("session") or {}
        super()._handle(event)

    async def wait_quiet(self, timeout_s: float) -> None:
        """Wait until no reply is in progress: Fish silently ignores response.create while the agent is talking,
        so a reply started (and cancelled) during the clip must have ended before the question is asked."""
        deadline = time.monotonic() + timeout_s
        while self.drop_unconfirmed_cancels() or any(info["status"] is None for info in self.responses.values()):
            self.check()
            if time.monotonic() > deadline:
                raise RetryableSessionError(f"a reply was still in progress {timeout_s:.0f}s after the clip")
            await asyncio.sleep(0.05)

    async def send(self, event: Dict[str, Any]) -> None:
        import json

        import websockets

        try:
            await self.ws.send(json.dumps(event, ensure_ascii=False))
        except websockets.ConnectionClosed as exc:
            raise self.failure() or _closed(exc, self.config) from exc

    async def receive(self) -> None:
        import json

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

    async def configure(self) -> None:
        config = self.config
        # session.created first (or the in-band no_free_session / atd_unavailable error that replaces it), so
        # session.updated is the answer to our update and a refusal is read before we send.
        deadline = time.monotonic() + config.request_timeout_s
        while not self.connected.is_set():
            self.check()
            if time.monotonic() > deadline:
                raise RetryableSessionError("no session.created after connect")
            await asyncio.sleep(0.05)
        audio: Dict[str, Any] = {"input": {"format": {"type": "audio/pcm", "rate": SAMPLE_RATE},
                                           "turn_detection": {"type": "semantic_vad", "eagerness": config.eagerness}}}
        if config.voice:
            audio["output"] = {"voice": config.voice}
        session: Dict[str, Any] = {"type": "realtime", "audio": audio, "fish": {"clock": "wall"}}
        if self.system_prompt:
            session["instructions"] = self.system_prompt
        await self.send({"type": "session.update", "session": session})
        deadline = time.monotonic() + config.request_timeout_s
        while not self.created.is_set():
            self.check()
            if time.monotonic() > deadline:
                raise RetryableSessionError("no session.updated after session.update")
            await asyncio.sleep(0.05)
        H._VERIFIED_KEYS.add(key_fingerprint(config.api_key))
        kind = (self.turn_detection or {}).get("type") if isinstance(self.turn_detection, dict) else None
        if kind != "semantic_vad":
            raise RunRefused(f"session reports turn_detection {self.turn_detection!r}, asked for semantic_vad")
        if self.turn_detection.get("eagerness") != config.eagerness:
            # every session of a run, including ones that end in model silence, ran with the configured eagerness
            raise RunRefused(f"session reports eagerness {self.turn_detection.get('eagerness')!r}, "
                             f"asked for {config.eagerness!r}")
        if self.input_rate != SAMPLE_RATE:
            raise RunRefused(f"session reports input rate {self.input_rate!r}, asked for {SAMPLE_RATE}")


async def run_item(item: EvalItem, config: FishRealtimeConfig, system_prompt: Optional[str],
                   pacer: Optional[H._Pacer] = None) -> Dict[str, Any]:
    """Play one item into a fresh real-time session at 1x and return the accepted reply
    (higgs_realtime.run_item_live, without delegation)."""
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
    started = time.monotonic()
    try:
        ws_cm = await connect(url, additional_headers={"Authorization": f"Bearer {config.api_key}"},
                              open_timeout=config.connect_timeout_s, max_size=None,
                              ping_interval=20, ping_timeout=60)
    except InvalidStatus as exc:
        raise _handshake_refused(exc, config) from exc
    async with ws_cm as ws:
        live = _FishLive(ws, config, system_prompt, mode)
        receiver = asyncio.create_task(live.receive())

        async def send_audio(frame: bytes) -> None:
            await live.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode()})
            live.sent_bytes += len(frame)

        mic = _Mic(send_audio, config.chunk_ms)
        chunk_bytes = config.chunk_ms * BYTES_PER_MS
        play_s = expected_s = 0.0
        try:
            await live.configure()
            mic.start()
            for index, turn in enumerate(turns):
                last = index == len(turns) - 1
                if index in pcm:
                    clip = pcm[index]
                    if last:
                        live.final_started = True
                    final_auto = last and mode == "auto"
                    voiced = voiced_end(clip) if final_auto else 0
                    first_frame: List[float] = []

                    def on_first_frame(final_auto: bool = final_auto, voiced: int = voiced,
                                       first_frame: List[float] = first_frame) -> None:
                        first_frame.append(time.monotonic())
                        if final_auto:
                            live.start_final_clip(voiced, chunk_bytes)

                    try:
                        await mic.play(clip, mark=(1, on_first_frame))
                        if first_frame:
                            # The mic marks the drain right after sending the last frame: n frames span n-1 intervals.
                            play_s += time.monotonic() - first_frame[0]
                            expected_s += (-(-len(clip) // chunk_bytes) - 1) * config.chunk_ms / 1000
                    except RetryableSessionError:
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
                        if isinstance(mic.error, FatalSessionError):
                            raise mic.error
                        live.check()
                        raise RetryableSessionError(f"microphone stream failed: {mic.error!r}")
                    if not last:
                        await live.settle()
                if turn.text and not last:
                    await live.add_message(turn.role, turn.text, f"turn{index}")
            audio_end = live.now()
            pacing_excess_s = round(play_s - expected_s, 3)
            pacing_ratio = round(pacing_excess_s / expected_s, 4) if expected_s > 0 else None
            if pacing_excess_s > PACING_SLACK_S + PACING_LIMIT * expected_s:
                raise _SlowPacing(pacing_excess_s, expected_s)
            await live.settle()
            if mode == "question":
                await live.wait_quiet(SETTLE_QUIET_S)
                await live.add_message("user", final.text, f"turn{len(turns) - 1}")
                await live.wait_quiet(SETTLE_QUIET_S)  # a reply may have started while the question was added
                live.accepting = True
                await live.request_answer(remind=False)
            else:
                live.resolve_final_turn()
            deadline = time.monotonic() + config.answer_timeout_s
            while not live.target_done.is_set():
                live.check()
                if mic.error is not None:
                    if isinstance(mic.error, FatalSessionError):
                        raise mic.error
                    raise RetryableSessionError(f"microphone stream failed: {mic.error!r}")
                if time.monotonic() > deadline:
                    raise RetryableSessionError(f"no answer within {config.answer_timeout_s}s")
                lost = live.request_pending and time.monotonic() - live.request_sent_at > config.request_timeout_s
                if lost:
                    live.request_pending = False
                    live.waiting_since = time.monotonic() - config.auto_reply_wait_s
                live.drop_unconfirmed_cancels()
                talking = any(info["status"] is None for info in live.responses.values())
                idle = live.target is None and not live.speech_active and not live.request_pending and not talking
                if idle and time.monotonic() - live.waiting_since >= config.auto_reply_wait_s:
                    if live.requests >= config.max_triggers:
                        live.check()
                        raise NoAnswer(f"no answer after {live.requests} requests (reminders: {live.reminders})")
                    await live.request_answer(remind=True)
                try:
                    await asyncio.wait_for(live.target_done.wait(), 0.2)
                except asyncio.TimeoutError:
                    pass
            answer = live.responses[live.target]
            if answer["status"] == "failed":
                raise RetryableSessionError(f"the answering reply failed: {answer.get('status_details')}")
            answered_at = live.now()
        finally:
            await mic.stop()
            receiver.cancel()
    return {
        "text": answer["text"].strip(),
        "raw_text": answer["text"],
        "status": answer["status"],
        "session_id": live.session_id,
        "turn_detection": live.turn_detection,
        "mode": mode,
        "triggers": live.requests,
        "reminders": live.reminders,
        "final_speech_detected": live.final_speech,
        "answer_source": "requested" if answer["tag"] and answer["tag"] == live.answer_tag else "auto",
        "audio_s": round(sum(len(v) for v in pcm.values()) / BYTES_PER_MS / 1000, 3),
        "turns": len(turns),
        "audio_end_s": audio_end,
        "answered_s": answered_at,
        "session_s": round(time.monotonic() - started, 3),
        # (wall s - audio s) / audio s while the clips were streamed: above PACING_LIMIT the client fell behind
        # real time (e.g. a starved CPU), and the row is asked again.
        "pacing_ratio": pacing_ratio,
        "pacing_excess_s": pacing_excess_s,
        "paced_audio_s": round(expected_s, 3),
        "speech_segments": live.segments[:200],
        "final_clip_ms": live.final_clip_ms,
        "final_voiced_ms": live.final_voiced_ms,
        "cancelled_replies": live.cancelled,
        "unconfirmed_cancels": live.unconfirmed_cancels,
        "deleted_items": len(live.deleted),
        "events": live.events,
        "errors": live.errors,
        "usage": live.usage,
        "responses": [
            {"id": rid, "tag": info["tag"], "created_t": info["created_t"], "status": info["status"],
             "cancelled": info["cancelled"], "text": info["text"][:300],
             "early": info.get("early", False), "trigger_ms": info.get("trigger_ms"),
             "stops_since_reply": info.get("stops_since_reply")}
            for rid, info in live.responses.items()
        ],
    }


def infer_with_fish_realtime(items: Iterable[EvalItem], config: FishRealtimeConfig,
                             on_item_complete: Optional[Callable[[EvalItem], None]] = None) -> None:
    items = list(items)
    if not items:
        return
    if not H.api_keys(config.api_key):
        raise FatalSessionError("Fish realtime api_key is empty; set FISH_API_KEY")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        import threading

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


async def _infer_all(items: List[EvalItem], config: FishRealtimeConfig,
                     on_item_complete: Optional[Callable[[EvalItem], None]]) -> None:
    keys = H.api_keys(config.api_key)
    slots: asyncio.Queue = asyncio.Queue()
    for key in keys:
        for _ in range(config.max_concurrent):
            slots.put_nowait(key)
    pacers = {key: H._Pacer(config.connect_interval_s) for key in keys}
    dead: set = set()
    progress = tqdm(total=len(items), desc="Fish-Realtime", unit="item")
    stop: List[QuotaExhausted] = []

    async def one(item: EvalItem) -> None:
        while True:
            key = await slots.get()
            if key is None or stop:
                slots.put_nowait(None)
                return
            if key in dead:
                continue
            try:
                await _infer_one(item, replace(config, api_key=key) if len(keys) > 1 else config, pacers[key])
            except QuotaExhausted as exc:
                dead.add(key)
                logger.warning("Fish key %s is out of credit; %d of %d keys left",
                               key_fingerprint(key), len(keys) - len(dead), len(keys))
                if len(dead) == len(keys):
                    stop.append(exc)
                    slots.put_nowait(None)
                    return
                continue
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


async def _infer_one(item: EvalItem, config: FishRealtimeConfig, pacer: Optional[H._Pacer] = None) -> None:
    metadata = item.metadata if isinstance(item.metadata, dict) else {}
    item.metadata = metadata
    resolution = resolve_system_prompt(metadata, config.system_prompt)
    start = time.monotonic()
    attempts = failures = rate_limited = slow = 0
    refusals: Dict[str, int] = {}
    slow_ratios: List[float] = []
    error: Optional[ErrorInfo] = None
    result: Optional[Dict[str, Any]] = None
    while True:
        attempts += 1
        try:
            result = await run_item(item, config, resolution.prompt, pacer)
            error = None
            break
        except _SlowPacing as exc:
            # The clips were not streamed at real-time pace: ask again in a fresh session.
            slow += 1
            slow_ratios.append(exc.excess_s)
            logger.warning("Fish %s %s; asking again (%s/%s)", item.key, exc, slow, MAX_PACING_REASKS)
            error = ErrorInfo(type="api", message=str(exc), retryable=True)
            if slow >= MAX_PACING_REASKS:
                break
            await asyncio.sleep(min(10 * slow, 30))
        except QuotaExhausted:
            raise
        except FatalSessionError as exc:
            error = ErrorInfo(type="io", message=str(exc), retryable=False)
            break
        except Exception as exc:  # noqa: BLE001 - network and protocol failures retry
            error = ErrorInfo(type="api", message=f"{type(exc).__name__}: {exc}", retryable=True)
            kind = _capacity_refused(exc)
            if kind:
                refusals[kind] = refusals.get(kind, 0) + 1
            if kind and rate_limited < config.max_rate_limit_waits:
                rate_limited += 1
                logger.warning("Fish %s refused (%s #%s, no session slot); sessions pause %.0fs: %s",
                               item.key, kind, rate_limited, H.RATE_LIMIT_COOLDOWN_S, exc)
                if pacer is not None:
                    pacer.cooldown(H.RATE_LIMIT_COOLDOWN_S)
                else:
                    await asyncio.sleep(H.RATE_LIMIT_COOLDOWN_S)
                continue
            failures += 1
            logger.warning("Fish %s failed (attempt %s/%s): %s", item.key, failures, config.max_retries, exc)
            if failures >= config.max_retries:
                break
            await asyncio.sleep(min(10 * 2 ** (failures - 1), 120))
    common = {
        "source": "fish_realtime",
        "attempts": attempts,
        "rate_limited": rate_limited,
        "capacity_refusals": refusals,
        "pacing_reasks": slow,
        "slow_pacing_excess_s": slow_ratios,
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
        "thinking": None,  # the agent's thinking is never sent
        "thinking_state": "hidden",
        "finish_reason": result["status"],
        "usage": result["usage"],
        "fish_realtime": {k: v for k, v in result.items() if k not in ("text", "raw_text", "usage")},
    })
