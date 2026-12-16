"""Audio side of the live dual-stream loop: clock, microphone replay, speech synthesis worker,
PCM player and the conversation timeline.

Two time coordinates are kept apart. The ledger coordinate of a generation is cumulative
seconds of its audio (queued or consumed); ``AudioQueued.start/end`` and
``TTSProgress.played`` use it, as the playback ledger expects. The timeline coordinate is
the session clock; it only places audio in the conversation recording and the event log.
The player consumes PCM against the clock: while nothing is queued (underrun) the clock
keeps running and consumption stays put.
"""

from __future__ import annotations

import queue
import random
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import soundfile as sf

from tws.runtime.events import UserChunk

RATE = 16000
CHUNK_SECONDS = 0.32


class Clock:
    """Session clock in seconds; ``scale`` > 1 runs it faster than wall time (mock runs)."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale, self.t0 = scale, time.monotonic()

    def now(self) -> float:
        return (time.monotonic() - self.t0) * self.scale

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds) / self.scale)


class Timeline:
    """Two-channel recording (0 = user, 1 = assistant) placed by session time; with
    ``record=False`` nothing is kept (long interactive sessions)."""

    def __init__(self, record: bool = True) -> None:
        self.record = record
        self.audio = np.zeros((2, 0), dtype=np.float32)

    def write(self, channel: int, t: float, samples: np.ndarray) -> None:
        if not self.record:
            return
        start = int(round(t * RATE))
        end = start + len(samples)
        if end > self.audio.shape[1]:
            self.audio = np.pad(self.audio, ((0, 0), (0, end - self.audio.shape[1] + RATE)))
        self.audio[channel, start:end] += samples

    def replace(self, channel: int, t: float, samples: np.ndarray) -> None:
        """The channel becomes ``samples`` from ``t`` (and silence elsewhere)."""
        if self.record:
            self.audio[channel] = 0.0
            self.write(channel, t, samples)

    def save(self, path: str, until: float) -> None:
        sf.write(path, self.audio[:, : int(np.ceil(until * RATE))].T, RATE, subtype="PCM_16")


@dataclass
class _Queued:
    generation: int
    segment_id: int
    pcm: np.ndarray
    first: bool  # the segment's first piece (a streamed segment comes in several)
    offset: int = 0


class PCMPlayer:
    def __init__(self, timeline: Timeline) -> None:
        self.timeline = timeline
        self.queue: deque[_Queued] = deque()
        self.cursor = 0.0  # session time up to which playback has been simulated
        self.consumed: dict[int, float] = defaultdict(float)  # ledger coordinate
        self.queued_end: dict[int, float] = defaultdict(float)
        self.spans: list[dict] = []  # timeline coordinate, one per segment that started playing
        self.seen: set[tuple[int, int]] = set()  # (generation, segment) with a piece queued

    def enqueue(self, generation: int, segment_id: int, pcm: np.ndarray, now: float) -> tuple[float, float]:
        """Queue audio (a whole segment or its next piece) that arrived at ``now``; it never plays
        before it arrived. Settle the player with ``advance(now)`` first, so earlier audio and
        underruns are accounted."""
        if not self.queue:
            self.cursor = max(self.cursor, now)
        start = self.queued_end[generation]
        self.queued_end[generation] = start + len(pcm) / RATE
        first = (generation, segment_id) not in self.seen
        self.seen.add((generation, segment_id))
        self.queue.append(_Queued(generation, segment_id, pcm, first))
        return start, self.queued_end[generation]

    def unplayed(self, generation: int) -> float:
        return self.queued_end[generation] - self.consumed[generation]

    @staticmethod
    def _record_interval(span: dict, start: float, end: float) -> None:
        ivs = span.setdefault("intervals", [])
        if ivs and abs(start - ivs[-1][1]) <= 1e-6:
            ivs[-1][1] = end
        else:
            ivs.append([start, end])

    def advance(self, now: float) -> dict[int, float]:
        """Consume queued PCM up to ``now``; returns {generation: consumed seconds} that moved."""
        moved: dict[int, float] = {}
        while self.cursor < now:
            if not self.queue:
                self.cursor = now  # underrun: time passes, nothing is consumed
                break
            head = self.queue[0]
            n = min(len(head.pcm) - head.offset, int((now - self.cursor) * RATE))
            if n <= 0:
                break
            if head.offset == 0 and head.first:
                self.spans.append({"generation": head.generation, "segment": head.segment_id,
                                   "start": self.cursor, "end": None, "cut": False, "intervals": []})
            t0 = self.cursor
            self.timeline.write(1, t0, head.pcm[head.offset: head.offset + n])
            head.offset += n
            self.cursor += n / RATE
            self._record_interval(self.spans[-1], t0, self.cursor)
            self.consumed[head.generation] += n / RATE
            moved[head.generation] = self.consumed[head.generation]
            if head.offset >= len(head.pcm):
                self.queue.popleft()
                self.spans[-1]["end"] = self.cursor
        return moved

    def cancel(self, generation: int, unfinished: set[int] = frozenset()) -> None:
        """Drop the generation's remaining audio; what was consumed stays in the timeline. The
        playing segment, and the started ``unfinished`` ones (their audio was still coming),
        are marked cut; a span ends at its last played sample."""
        head = self.queue[0] if self.queue else None
        if head is not None and head.generation == generation and (head.offset or not head.first):
            self.spans[-1]["cut"] = True
            if head.offset:  # a piece not started yet leaves the end of the last played one
                self.spans[-1]["end"] = self.cursor
        for span in self.spans:
            if span["generation"] == generation and span["segment"] in unfinished:
                span["cut"] = True
        self.queue = deque(q for q in self.queue if q.generation != generation)


class SpeechWorker:
    """Synthesizes committed segments one at a time on its own thread. ``synthesize`` returns
    the segment's PCM, or an iterator of pieces (streaming synthesis). Results go to ``results``
    in submission order as ``(generation, segment, pcm, "", False)`` per non-empty piece, then
    ``(generation, segment, None, error, True)`` once the segment is over (``error`` is "" when
    it succeeded). Requests of a cancelled generation that have not started are skipped; a
    stream starts no further read once its generation is cancelled. Audio already obtained (a
    read that was running at the cancel, or a whole-segment call that returned after it) is still
    delivered: the receiver keeps it for the record and drops it from playback (its generation is
    no longer live)."""

    def __init__(self, synthesize: Callable[[str], np.ndarray | Iterator[np.ndarray]],
                 results: queue.Queue) -> None:
        self.synthesize, self.results = synthesize, results
        self.requests: queue.Queue = queue.Queue()
        self.cancelled: set[int] = set()
        self._closed = False
        self._active_lock = threading.Lock()
        self._active_gen: int | None = None
        self._active_stream = None
        self.thread = threading.Thread(target=self._run, name="speech", daemon=True)
        self.thread.start()

    def submit(self, generation: int, segment_id: int, text: str) -> None:
        self.requests.put((generation, segment_id, text))

    def cancel(self, generation: int) -> None:
        self.cancelled.add(generation)
        with self._active_lock:
            stream = self._active_stream if self._active_gen == generation else None
        if stream is not None and hasattr(stream, "abort"):
            stream.abort()

    def close(self) -> None:
        with self._active_lock:
            self._closed = True
            stream = self._active_stream
            if self._active_gen is not None:
                self.cancelled.add(self._active_gen)
        if stream is not None and hasattr(stream, "abort"):
            stream.abort()
        self.requests.put(None)

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    def _run(self) -> None:
        while (item := self.requests.get()) is not None:
            generation, segment_id, text = item
            if generation in self.cancelled:
                continue
            samples, error = 0, ""
            try:
                out = self.synthesize(text)
                whole = isinstance(out, np.ndarray)  # already synthesized: delivered whatever happens
                pieces = iter([out]) if whole else iter(out)
                with self._active_lock:
                    self._active_gen, self._active_stream = generation, out
                    abort_now = self._closed or generation in self.cancelled
                if abort_now and hasattr(out, "abort"):
                    out.abort()
                try:
                    while whole or generation not in self.cancelled:  # a stream: checked before every read
                        try:
                            piece = next(pieces)
                        except StopIteration:
                            break
                        piece = np.asarray(piece, dtype=np.float32).reshape(-1)
                        if piece.size:
                            samples += piece.size
                            self.results.put((generation, segment_id, piece, "", False))
                finally:
                    with self._active_lock:
                        self._active_gen, self._active_stream = None, None
                    getattr(pieces, "close", lambda: None)()  # a stream cut short closes its request
                if samples == 0 and generation not in self.cancelled:
                    error = "empty audio"
            except Exception as e:  # the generation fails; the session goes on
                error = f"{type(e).__name__}: {e}"
            self.results.put((generation, segment_id, None, error, True))


class MockSpeech:
    """Test double: a tone of ``seconds_per_char`` per character after a seeded random delay
    (session seconds). Never evidence about real TTS."""

    def __init__(self, clock: Clock, seconds_per_char: float = 0.2, delay: tuple[float, float] = (0.1, 0.6),
                 seed: int = 0) -> None:
        self.clock, self.spc, self.delay = clock, seconds_per_char, delay
        self.rng = random.Random(seed)

    def __call__(self, text: str) -> np.ndarray:
        self.clock.sleep(self.rng.uniform(*self.delay))
        n = int(len(text) * self.spc * RATE)
        return (0.1 * np.sin(np.arange(n) * 2 * np.pi * 220 / RATE)).astype(np.float32)


@dataclass
class Clip:
    """User speech released at session time ``at``, or once ``when()`` turns true."""

    samples: np.ndarray
    at: float = 0.0
    when: Callable[[], bool] | None = None


class FileMic:
    """Replays clips as a live microphone: one 320 ms chunk per chunk period of the clock,
    silence between clips, and ``tail_seconds`` of silence after the last one."""

    def __init__(self, clips: list[Clip], tail_seconds: float = 2.0) -> None:
        self.pending, self.tail = list(clips), tail_seconds
        self.current: np.ndarray | None = None
        self.next_t = CHUNK_SECONDS
        self.silent_since = 0.0
        self.step = int(CHUNK_SECONDS * RATE)

    @property
    def exhausted(self) -> bool:
        return not self.pending and self.current is None and self.next_t - self.silent_since > self.tail

    def due(self, now: float) -> list[UserChunk]:
        chunks = []
        while self.next_t <= now:
            start = self.next_t - CHUNK_SECONDS
            if self.current is None and self.pending:
                clip = self.pending[0]
                if (clip.when() if clip.when else start >= clip.at):
                    self.current = self.pending.pop(0).samples
            if self.current is not None:
                samples, self.current = self.current[: self.step], self.current[self.step:]
                samples = np.pad(samples, (0, self.step - len(samples)))
                if not len(self.current):
                    self.current, self.silent_since = None, self.next_t
            else:
                samples = np.zeros(self.step, np.float32)
            chunks.append(UserChunk(self.next_t, samples.astype(np.float32)))
            self.next_t += CHUNK_SECONDS
        return chunks
