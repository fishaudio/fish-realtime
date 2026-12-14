"""Time-aligned recording of a real-time session's reply audio.

``t0`` is the moment the first input chunk is sent; user audio at input position ``p`` is sent at wall time
``t0 + p``. Model audio that arrives at wall time ``t`` is played by a virtual real-time player: it starts at
``max(t - t0, end of audio already queued)``, so queued audio plays back to back and silence appears whenever nothing
is queued. On an interruption, every queued sample that lies after "now" is erased, so only the audio a listener
would have heard remains. The buffer has exactly the input's length (mono PCM16 at the API's output rate).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np


class Timeline:
    """Virtual real-time player writing into a fixed-length buffer."""

    def __init__(self, sr: int, n_samples: int) -> None:
        self.sr = sr
        self.n = n_samples
        self.buf = np.zeros(n_samples, dtype=np.int16)
        self.cursor = 0
        self.segs: List[List[Any]] = []  # [start, end, key]
        self.t0: Optional[float] = None
        self.first_audio_s: Optional[float] = None
        self.bytes_in = 0
        self.samples_placed = 0
        self.samples_past_end = 0
        self.interruptions: List[Dict[str, Any]] = []

    def now_s(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def now_pos(self) -> int:
        return max(0, int(round(self.now_s() * self.sr)))

    def add(self, pcm: bytes, key: Any) -> None:
        arr = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2")
        if not arr.size:
            return
        self.bytes_in += len(pcm)
        if self.first_audio_s is None:
            self.first_audio_s = round(self.now_s(), 3)
        start = max(self.cursor, self.now_pos())
        end = start + arr.size
        if start < self.n:
            k = min(end, self.n) - start
            self.buf[start:start + k] = arr[:k]
            self.samples_placed += k
        self.samples_past_end += max(0, end - max(start, self.n))
        if self.segs and self.segs[-1][2] == key and self.segs[-1][1] == start:
            self.segs[-1][1] = end
        else:
            self.segs.append([start, end, key])
        self.cursor = end

    def interrupt(self, key: Any = None, reason: str = "") -> Dict[Any, float]:
        """Erase not-yet-played audio (of one key, or all). Returns {key: played_ms} for every key that lost audio."""
        now = self.now_pos()
        touched: Dict[Any, float] = {}
        erased = 0
        for seg in self.segs:
            start, end, k = seg
            if end <= now or (key is not None and k != key):
                continue
            cut = max(start, now)
            if cut < self.n:
                lo, hi = cut, min(end, self.n)
                placed = hi - lo
                self.buf[lo:hi] = 0
                self.samples_placed -= placed
            erased += end - cut
            seg[1] = cut
            touched[k] = 0.0
        self.segs = [s for s in self.segs if s[1] > s[0]]
        self.cursor = max([now] + [s[1] for s in self.segs])
        for k in touched:
            touched[k] = round(sum(min(s[1], now) - s[0] for s in self.segs if s[2] == k and s[0] < now) * 1000 / self.sr)
        if erased:
            self.interruptions.append({"t": round(self.now_s(), 3), "reason": reason, "erased_s": round(erased / self.sr, 3)})
        return touched
