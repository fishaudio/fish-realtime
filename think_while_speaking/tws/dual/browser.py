"""The browser as the voice service's microphone and player.

``BrowserMic`` turns the browser's microphone stream (PCM16 little-endian, 16 kHz mono, in packets
of any length) into the session's 320 ms ``UserChunk``s. A chunk's time is its end on a sample-count
clock anchored once: ``t0`` is the session time the first packet arrived minus that packet's
duration, at least 0 (it includes the first packet's transit; it is never re-anchored), and chunk k (from 0)
ends at ``t0 + (k + 1) * 0.32``. A network pause fabricates no silence: no chunk is made, the turn
taking does not tick. The microphone ends the session (``ended``) for one of three reasons:

- ``no_audio``: no packet within ``no_audio`` seconds of the start (checked only before the first);
- ``stall``: after the first packet, nothing arrived for ``stall`` seconds (checked with an empty
  queue too: the stream stopped);
- ``lagging``: the oldest complete chunk still waiting for the turn taking ended more than ``lag``
  seconds ago (audio that old is not handed on); ``stale`` lets the session check each chunk again
  right before its turn-taking call, since earlier calls of the same batch take time.

``due`` hands at most ``max_chunks`` chunks at a time, so one loop pass never runs a long batch of
turn-taking calls before playback and stop checks. ``expired`` applies the same end rules without
taking chunks, so a supervisor on another thread still ends the session while the coordinating
thread is stuck in a turn-taking call. Every accepted sample is also kept as received
(``recording``, from ``t0``), apart from how far the turn taking got: the record's user channel holds
the chunk in a turn-taking call, chunks still waiting and a partial last chunk too.

``BrowserPlayer`` is the session player (``media.PCMPlayer``) with the browser's playback as the
truth. It keeps the parent's two coordinates: the ledger coordinate (cumulative seconds of a
generation's audio: ``enqueue`` returns it, ``consumed`` is in it) and the session-time coordinate
(``spans``, the timeline). ``enqueue`` queues a piece and sends it to the browser with its
generation, segment and sample offset; sending is not playing, so ``unplayed`` keeps sent but
unconfirmed audio. ``ack`` (any thread) only queues how many samples of a generation the browser
has rendered (its playback worklet copied them to the output; underrun zeros do not count).
``advance`` runs on the coordinating thread under the session lock: it applies the queued acks
first (one counts only when it is an integer, non-negative, monotonic, within what was sent and
not for a cancelled generation) and consumes the queue only as far as they reach. Newly confirmed samples are placed on the
timeline from ``max(cursor, now - n / RATE)``, so pieces never overlap and a segment confirmed by
one ack keeps its length; without a new ack the cursor stays put (it may run slightly past
``now``, so a recording is saved up to the cursor). ``cancel`` is the parent's (a span is cut at the
cursor, the end of the last confirmed sample), freezes the generation and tells the browser to
drop it.
"""

from __future__ import annotations

import math
import threading
from collections import defaultdict, deque
from typing import Any, Callable

import numpy as np

from tws.dual.media import CHUNK_SECONDS, RATE, PCMPlayer, Timeline, _Queued
from tws.runtime.events import UserChunk

STEP = int(round(CHUNK_SECONDS * RATE))  # samples per chunk (5,120)


def pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(np.asarray(samples, np.float32), -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class BrowserMic:
    def __init__(self, clock, no_audio: float = 5.0, stall: float = 3.0, lag: float = 2.0,
                 max_chunks: int = 4, voice_rms: float = 0.01) -> None:
        self.clock, self.no_audio, self.stall, self.lag = clock, no_audio, stall, lag
        self.max_chunks, self.voice_rms = max_chunks, voice_rms
        self.lock = threading.Lock()
        self.started = clock.now()
        self.t0: float | None = None
        self.last_arrival: float | None = None
        self.last_voice: float | None = None  # session time of the last chunk with voice energy (idle check)
        self.carry = np.zeros(0, np.float32)
        self.heard: list[np.ndarray] = []  # every accepted packet, in order (the record's user channel)
        self.ready: deque[UserChunk] = deque()
        self.made = 0
        self.ended: str | None = None

    @property
    def exhausted(self) -> bool:
        return self.ended is not None

    def push(self, data: bytes) -> None:
        x = np.frombuffer(data[: len(data) & ~1], dtype="<i2").astype(np.float32) / 32768.0
        with self.lock:
            if self.ended is not None or not x.size:
                return
            now = self.clock.now()
            if self.t0 is None:
                self.t0 = max(0.0, now - x.size / RATE)
            self.last_arrival = now
            self.heard.append(x)
            self.carry = np.concatenate([self.carry, x])
            while self.carry.size >= STEP:
                samples, self.carry = self.carry[:STEP], self.carry[STEP:]
                self.made += 1
                if float(np.sqrt(np.mean(samples ** 2))) >= self.voice_rms:
                    self.last_voice = now
                self.ready.append(UserChunk(self.t0 + self.made * CHUNK_SECONDS, samples))

    def recording(self) -> np.ndarray:
        with self.lock:
            return np.concatenate(self.heard) if self.heard else np.zeros(0, np.float32)

    def close(self, reason: str = "disconnected") -> None:
        with self.lock:
            self.ended = self.ended or reason

    def stale(self, chunk: UserChunk, now: float) -> bool:
        return now - chunk.t > self.lag

    def _check(self, now: float) -> str | None:
        if self.t0 is None:
            return "no_audio" if now - self.started > self.no_audio else None
        if now - self.last_arrival > self.stall:
            return "stall"
        if self.ready and self.stale(self.ready[0], now):
            return "lagging"
        return None

    def expired(self, now: float) -> str | None:
        with self.lock:
            if self.ended is None:
                self.ended = self._check(now)
            return self.ended

    def due(self, now: float) -> list[UserChunk]:
        with self.lock:
            if self.ended is None:
                self.ended = self._check(now)
            if self.ended is not None:
                return []
            return [self.ready.popleft() for _ in range(min(self.max_chunks, len(self.ready)))]


class BrowserPlayer(PCMPlayer):
    def __init__(self, timeline: Timeline, send_pcm: Callable[[int, int, int, np.ndarray], None],
                 send_cancel: Callable[[int], None]) -> None:
        super().__init__(timeline)
        self.send_pcm, self.send_cancel = send_pcm, send_cancel
        self.acks: deque[tuple[int, int, Any]] = deque()  # (generation, cumulative_samples, optional hw intervals)
        self.sent: dict[int, int] = defaultdict(int)  # samples sent per generation
        self.target: dict[int, int] = defaultdict(int)  # samples the browser confirmed per generation
        self.done: dict[int, int] = defaultdict(int)  # samples consumed per generation (``consumed`` * RATE)
        self._pending: dict[int, deque[tuple[int, list[tuple[float, float]]]]] = defaultdict(deque)
        self._hw_off: dict[int, float] = {}  # audio-worklet clock -> session clock offset per generation
        self.frozen: set[int] = set()
        self.rejected = 0  # acks that did not count

    def enqueue(self, generation: int, segment_id: int, pcm: np.ndarray, now: float) -> tuple[float, float]:
        start = self.queued_end[generation]
        self.queued_end[generation] = start + len(pcm) / RATE
        first = (generation, segment_id) not in self.seen
        self.seen.add((generation, segment_id))
        self.queue.append(_Queued(generation, segment_id, pcm, first))
        offset = self.sent[generation]
        self.sent[generation] = offset + len(pcm)
        self.send_pcm(generation, segment_id, offset, pcm)
        return start, self.queued_end[generation]

    def ack(self, generation: int, samples: int, intervals=None) -> None:
        self.acks.append((generation, samples, intervals))

    @staticmethod
    def _clean_intervals(raw) -> list[tuple[float, float]]:
        if not isinstance(raw, list):
            return []
        out = []
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2 \
                    and isinstance(item[0], (int, float)) and isinstance(item[1], (int, float)) \
                    and not isinstance(item[0], bool) and not isinstance(item[1], bool):
                a, b = float(item[0]), float(item[1])
                if math.isfinite(a) and math.isfinite(b) and b > a:
                    out.append((a, b))
        return out

    def _consume(self, g: int, samples: int, moved: dict[int, float]) -> None:
        rem = samples
        while rem > 0 and self.queue:
            head = self.queue[0]
            if head.generation != g:
                break
            n = min(len(head.pcm) - head.offset, rem)
            if n <= 0:
                break
            if head.offset == 0 and head.first:
                self.spans.append({"generation": g, "segment": head.segment_id,
                                   "start": self.cursor, "end": None, "cut": False, "intervals": []})
            t0 = self.cursor
            self.timeline.write(1, t0, head.pcm[head.offset: head.offset + n])
            head.offset += n
            self.cursor += n / RATE
            self._record_interval(self.spans[-1], t0, self.cursor)
            rem -= n
            self.done[g] += n
            self.consumed[g] = self.done[g] / RATE
            moved[g] = self.consumed[g]
            if head.offset >= len(head.pcm):
                self.queue.popleft()
                self.spans[-1]["end"] = self.cursor

    def advance(self, now: float) -> dict[int, float]:
        while self.acks:
            g, n, raw_ivs = self.acks.popleft()
            if type(g) is int and type(n) is int and g not in self.frozen \
                    and 0 <= self.target.get(g, 0) <= n <= self.sent.get(g, 0):
                delta = n - self.target[g]
                self.target[g] = n
                if delta > 0:
                    self._pending[g].append((delta, self._clean_intervals(raw_ivs)))
            else:
                self.rejected += 1
        moved: dict[int, float] = {}
        while self.queue:
            g = self.queue[0].generation
            steps = self._pending.get(g)
            if not steps:
                break
            if g not in self._hw_off:
                last_end = None
                for _, ivs in steps:
                    if ivs:
                        last_end = ivs[-1][1]
                if last_end is not None:
                    self._hw_off[g] = now - last_end
            pending_no_ivs = sum(d for d, ivs in steps if not ivs)
            while steps and self.queue and self.queue[0].generation == g:
                delta, ivs = steps.popleft()
                if ivs:
                    off, rem = self._hw_off[g], delta
                    total_dur = sum(b - a for a, b in ivs)
                    for k, (a, b) in enumerate(ivs):
                        if rem <= 0:
                            break
                        self.cursor = max(self.cursor, a + off)
                        take = rem if k == len(ivs) - 1 else min(rem, max(1, round(delta * (b - a) / total_dur)))
                        self._consume(g, take, moved)
                        rem -= take
                else:
                    self.cursor = max(self.cursor, now - pending_no_ivs / RATE)
                    self._consume(g, delta, moved)
                    pending_no_ivs -= delta
            if not steps:
                self._pending.pop(g, None)
        return moved

    def cancel(self, generation: int, unfinished: set[int] = frozenset()) -> None:
        super().cancel(generation, unfinished)
        self._pending.pop(generation, None)
        self._hw_off.pop(generation, None)
        self.frozen.add(generation)
        self.send_cancel(generation)
