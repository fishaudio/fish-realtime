"""One real-time session: stream an input file to the API on a wall clock and record the reply on the same timeline.

The input is resampled to the API's input rate and sent as PCM16 chunks of ``chunk_ms`` (the last chunk is padded
with zeros), chunk ``i`` at ``t0 + i * chunk_ms``. After the last chunk the client keeps listening until the end of
the input timeline; audio after it would be cut anyway. On any session failure nothing is returned (the caller
retries); a session that finishes returns the time-aligned reply buffer and its stats.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr

from fish_realtime_interaction_eval.clients.base import (
    BUSY_MARKERS,
    FatalRunError,
    Provider,
    QuotaExhausted,
    SessionError,
    SessionSettings,
)
from fish_realtime_interaction_eval.clients.moss import MossProvider
from fish_realtime_interaction_eval.clients.openai_compatible import (
    FishProvider,
    HiggsProvider,
    OpenAIProvider,
    SophonProvider,
)
from fish_realtime_interaction_eval.clients.timeline import Timeline

PROVIDERS = {"openai": OpenAIProvider, "higgs": HiggsProvider, "fish": FishProvider, "moss": MossProvider,
             "sophon": SophonProvider}

# Session settings echoed by the server that are worth keeping in infer_meta.json.
ECHO_KEYS = ("instructions", "reasoning", "audio", "output_modalities", "voice", "turn_detection", "reply_language",
             "scenario", "wake_policy", "idle_timeout_s", "persona", "model")


def load_input(path: Path, rate: int) -> Tuple[bytes, float]:
    """Mono PCM16 bytes at ``rate`` (soxr resampling, channels averaged) and the input duration in seconds."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    duration = len(data) / sr
    if sr != rate:
        data = soxr.resample(data, sr, rate)
    pcm = (np.clip(data, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    return pcm, duration


class Pacer:
    """Spaces session opens across concurrent workers (bursts of handshakes get refused)."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.lock = asyncio.Lock()
        self.last = 0.0
        self.resume_at = 0.0

    async def wait(self) -> None:
        async with self.lock:
            while (d := max(self.last + self.interval, self.resume_at) - time.monotonic()) > 0:
                await asyncio.sleep(d)
            self.last = time.monotonic()


async def run_session(settings: SessionSettings, key: Optional[str], in_path: Path,
                      pacer: Pacer) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Run one session. Returns (reply buffer, stats); raises SessionError / QuotaExhausted / FatalRunError."""
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    s = settings
    pcm, duration = await asyncio.to_thread(load_input, in_path, s.in_rate)
    n_out = int(round(duration * s.out_rate))
    tl = Timeline(s.out_rate, n_out)
    chunk = s.in_rate * 2 * s.chunk_ms // 1000
    chunks = [pcm[i:i + chunk] for i in range(0, len(pcm), chunk)]
    chunk_s = s.chunk_ms / 1000
    await pacer.wait()
    url = f"{s.url}?model={s.model}"
    try:
        conn = connect(url, additional_headers={"Authorization": f"Bearer {key}"} if key else None, max_size=None,
                       open_timeout=30, ping_interval=20, ping_timeout=60, close_timeout=5)
        ws = await conn.__aenter__()
    except InvalidStatus as exc:
        status = getattr(exc.response, "status_code", None)
        body = bytes(getattr(exc.response, "body", b"") or b"")[:200].decode("utf-8", "replace")
        if status in (401, 403):
            raise FatalRunError(f"connect refused HTTP {status}: {body}") from None
        if "insufficient_quota" in body:
            raise QuotaExhausted(f"connect refused HTTP {status}: {body}") from None
        raise SessionError(f"connect refused HTTP {status}: {body}", busy=status in (429, 503)) from None
    except Exception as exc:  # noqa: BLE001
        raise SessionError(f"connect failed: {type(exc).__name__}: {exc}") from None
    prov: Provider = PROVIDERS[s.provider](ws, s, tl)
    t_open = time.monotonic()
    receiver = asyncio.create_task(prov.receive())

    def check() -> None:
        if prov.fatal:
            low = prov.fatal.lower()
            if "insufficient_quota" in low:
                raise QuotaExhausted(prov.fatal)
            if any(m in low for m in ("authentication", "invalid_api_key", "permission")):
                raise FatalRunError(prov.fatal)
            raise SessionError(prov.fatal, busy=any(m in low for m in BUSY_MARKERS))
        if receiver.done():
            exc = receiver.exception()
            if isinstance(exc, ConnectionClosed):
                rc = exc.rcvd
                code, reason = getattr(rc, "code", None), str(getattr(rc, "reason", "") or "")
                msg = f"connection closed by server: code={code} reason={reason!r} {prov.closed_by_server or ''}"
                if code == 4429 and "rate limit" not in reason.lower():
                    raise QuotaExhausted(msg)
                if code == 3000:
                    raise FatalRunError(msg)
                raise SessionError(msg, busy=code in (1013, 4429) or any(m in reason.lower() for m in BUSY_MARKERS))
            raise SessionError(f"receive loop ended: {exc!r} {prov.closed_by_server or ''}")

    try:
        cfg = asyncio.create_task(prov.configure())
        while not cfg.done():
            await asyncio.wait({cfg, receiver}, return_when=asyncio.FIRST_COMPLETED)
            if not cfg.done():
                check()
                raise SessionError("server closed during configuration")
        try:
            cfg.result()
        except SessionError:
            check()  # raises the classified error (quota, auth, busy) if the server sent one
            raise
        check()
        setup_s = time.monotonic() - t_open
        tl.t0 = time.monotonic()
        for i, c in enumerate(chunks):
            delay = tl.t0 + i * chunk_s - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            check()
            if len(c) < chunk:
                c = c + bytes(chunk - len(c))
            await prov.send_audio(c)
        # Keep listening until the end of the input timeline; audio after it would be cut anyway.
        while (rest := tl.t0 + duration - time.monotonic()) > 0:
            await asyncio.sleep(min(rest, 0.1))
            check()
        check()
        await prov.finish()
    finally:
        receiver.cancel()
        try:
            await conn.__aexit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass
    meta = {
        "provider": s.provider, "model": s.model, "session_id": prov.session_id,
        "input": str(in_path), "duration_s": round(duration, 3), "in_rate": s.in_rate, "out_rate": s.out_rate,
        "chunk_ms": s.chunk_ms, "setup_s": round(setup_s, 3), "first_audio_s": tl.first_audio_s,
        "audio_bytes_received": tl.bytes_in, "audio_s_received": round(tl.bytes_in / 2 / s.out_rate, 3),
        "audio_s_placed": round(tl.samples_placed / s.out_rate, 3),
        "audio_s_past_end": round(tl.samples_past_end / s.out_rate, 3),
        "audio_bytes_dropped_after_interrupt": prov.dropped_bytes,
        "interruptions": tl.interruptions, "events": prov.events, "errors": prov.errors,
        "event_counts": prov.counts, **prov.summary(),
        "session": {k: prov.session_echo.get(k) for k in ECHO_KEYS if k in prov.session_echo},
    }
    return tl.buf, meta
