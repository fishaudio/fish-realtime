"""Scripted-event smoke of the conversation runtime (CPU, mock TTS and player).

Run from the repo root: python -m tests.runtime_events
"""

from __future__ import annotations

from tws.runtime.events import Backchannel, BargeIn, TurnEnd, UserChunk
from tws.runtime.ledger import SegmentState
from tws.runtime.loop import ConversationLoop
from tws.runtime.tts import MockTTS
from tws.runtime.turntaking import ScriptedTurnTaking

TICK = 0.32
CONTROL = ["<think>", "</think>", "<|im_start|>", "<|im_end|>"]
ANSWERS = {
    1: ["你好，", "今天天气不错，", "适合出去走走。"],
    2: ["我们先看第一点，", "然后是第二点，", "最后是第三点。"],
    3: ["好的。"],
}


class ScriptedResponder:
    def respond(self, generation, history):
        yield from ANSWERS[generation]


def at(k: int) -> float:
    return round(k * TICK, 2)


def underrun_is_not_playback() -> float:
    """Waiting for synthesis on an empty queue must not count as playing the new audio."""
    tts = MockTTS(CONTROL, seconds_per_char=0.1, latency=0.15)
    tts.submit(0.0, 1, 0, "ab")  # 0.2 s, ready at 0.15, fully played by 0.35
    tts.advance(1.0)
    tts.submit(1.0, 1, 1, "cd")  # ready at 1.15
    played = tts.advance(1.2)[-1].played
    assert abs(played - 0.25) < 1e-9, played
    return played


def barge_in_after_playback_ends() -> list:
    """A segment that finished before the barge-in time is committed, not cancelled."""
    tts = MockTTS(CONTROL, seconds_per_char=0.1, latency=0.0)
    loop = ConversationLoop(OneShot("好的好的"), tts, ScriptedTurnTaking([TurnEnd(0.0), BargeIn(0.64)]))
    for t in (0.0, 0.32, 0.64):
        loop.tick(UserChunk(t))
    seg = loop.ledger.of(1)[0]
    assert seg.state == SegmentState.PLAYED and not seg.interrupted, seg
    assert (loop.history[-1].text, loop.history[-1].interrupted) == ("好的好的", False), loop.history
    return [(t.role, t.text, t.interrupted) for t in loop.history]


class OneShot:
    def __init__(self, text: str) -> None:
        self.text = text

    def respond(self, generation, history):
        yield self.text


def main() -> None:
    timing = {"underrun_played": underrun_is_not_playback(), "barge_in_after_end": barge_in_after_playback_ends()}
    script = [TurnEnd(at(3)), Backchannel(at(6)), TurnEnd(at(20)), BargeIn(at(27)), TurnEnd(at(31))]
    tts = MockTTS(CONTROL)
    loop = ConversationLoop(ScriptedResponder(), tts, ScriptedTurnTaking(script))
    ledger = loop.ledger
    for k in range(40):
        loop.tick(UserChunk(at(k)))
        roles = [t.role for t in loop.history]
        if k == 6:  # backchannel: the first answer keeps going, nothing committed yet
            assert loop.active == 1 and roles == ["user"], roles
        if k == 13:  # generation done, audio still playing: not committed yet
            assert loop.stream is None and roles == ["user"], (loop.played, roles)
        if k == 26:
            first = loop.history[1]
            assert first.text == "".join(ANSWERS[1]) and not first.interrupted, first
        if k == 27:  # barge-in during the second segment of answer 2
            segs = ledger.of(2)
            assert [s.state for s in segs] == [SegmentState.PLAYED] + [SegmentState.CANCELLED] * 2, segs
            assert [s.interrupted for s in segs] == [False, True, False], segs
            assert loop.history[-1].text == ANSWERS[2][0] and loop.history[-1].interrupted
            # Late results of the cancelled generation are dropped everywhere.
            assert not loop.on_segment(2, "迟到的结果", at(k))
            assert ledger.add(2, "迟到的结果") is None and not ledger.queued(2, 1, 0.0, 1.0)
            assert ledger.progress(2, 99.0) == [] and ledger.played_text(2) == ANSWERS[2][0]

    # The user audio of the interruption is kept in the next user turn.
    third_user = loop.history[4]
    assert third_user.role == "user" and any(c.t == at(27) for c in third_user.audio), third_user
    assert [t.role for t in loop.history] == ["user", "assistant", "user", "assistant", "user", "assistant"]
    assert loop.history[-1].text == "好的。"
    assert all(gen != 2 or text in ANSWERS[2] for gen, text in tts.spoken)
    try:
        tts.submit(0.0, 9, 0, "<think>私有推理</think>")
    except ValueError:
        pass
    else:
        raise AssertionError("control strings reached TTS")
    print("runtime events smoke: ok", [(t.role, t.text, t.interrupted) for t in loop.history if t.role == "assistant"], timing)


if __name__ == "__main__":
    main()
