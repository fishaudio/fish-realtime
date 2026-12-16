"""Latency of one assistant turn, read from a live session's events and player spans.

Clock: the event time ``t`` of the ``TurnEnd`` that committed the turn (its draft), or of the
turn's ``turn_start`` when it was not drafted. Successful ``segment_submitted`` and
``answer_emit`` events of the generation pair up in submission order (one worker submits
them one by one), which tells which segments are the opening. Playing times are the player
spans' ``start`` / ``end``.
"""

from __future__ import annotations

from typing import Sequence


def turn_latency(events: Sequence[dict], spans: Sequence[dict], generation: int) -> dict:
    g = generation
    start = None
    for i, e in enumerate(events):
        if e.get("generation") == g and e["event"] == "draft_committed":
            start = next((p["t"] for p in reversed(events[:i]) if p["event"] == "TurnEnd"), e["t"])
            break
    if start is None:
        start = next((e["t"] for e in events if e.get("generation") == g and e["event"] == "turn_start"), None)
    segments = [e["segment"] for e in events if e["event"] == "segment_submitted" and e.get("generation") == g]
    emits = [e for e in events if e["event"] == "answer_emit" and e.get("generation") == g]
    opening = {s: e["opening"] for s, e in zip(segments, emits)}
    played = [s for s in spans if s["generation"] == g]
    first_audio = played[0]["start"] if played else None
    substantive = next((s["start"] for s in played if not opening.get(s["segment"], False)), None)
    intervals: list[tuple[float, float]] = []
    for s in played:
        if s.get("intervals"):
            intervals.extend((a, b) for a, b in s["intervals"])
        elif s.get("end") is not None:
            intervals.append((s["start"], s["end"]))
    intervals.sort()
    gaps = [b[0] - a[1] for a, b in zip(intervals, intervals[1:]) if b[0] > a[1] + 1e-6]
    last_end = intervals[-1][1] if intervals else (played[-1]["end"] if played else None)
    rel = (lambda x: None if x is None or start is None else round(x - start, 3))
    return {"from_t": start, "first_audio": rel(first_audio), "first_substantive_audio": rel(substantive),
            "opening_text": "".join(e["text"] for e in emits if e["opening"]),
            "max_gap": round(max(gaps), 3) if gaps else 0.0,
            "last_audio_end": rel(last_end)}
