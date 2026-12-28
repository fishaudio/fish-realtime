"""Offline CPU self-test of answer-text handling at its edges, and of the realtime server
switches an evaluation run sets.

1. A number that opens a line is a list marker only in a confirmed numbered list.
2. A call cut at its token limit inside a word does not send half the word to TTS.
3. After a ``speak_first`` opener, a continuation with nothing that can be spoken (a lone
   punctuation mark) gets the one-shot rescue like an empty one.
4. ``tws.dual.realtime_server``: ``--max-continuation`` and ``--language``.
"""

from __future__ import annotations

import asyncio
import contextlib
import io

import numpy as np
from aiohttp import web

from tws.dual.config import ENGINE, load_dual
from tws.dual.demo import silent_speech
from tws.dual.pace import FINAL_NOTE_AFTER_OPENER, OPEN_THINK_GUARD
from tws.dual.realtime_server import CONFIG, create_app, parser
from tws.dual.realtime_session import RealtimeSession
from tws.dual.speak import word_tail
from tws.dual.spoken import SpokenText
from tws.dual.turn import DualTurn
from tws.model.chat_format import THINK_CLOSE_TAG
from tws.model.mock import MockAdapter
from tws.model.openai_chat import OpenAIChatAdapter
from tests.dual_joint import ByteTape, PausingTape
from tests.dual_speak_first import _start_sse_server
from tests.dual_stream import USER, ScriptedThinker, config


def _spoken(text: str, piece: int = 0) -> str:
    """``text`` through the spoken-text processor, whole or in pieces of ``piece`` characters."""
    sp = SpokenText(48, spoken_v2=True)
    parts = [text] if not piece else [text[i:i + piece] for i in range(0, len(text), piece)]
    return "".join(sp.push(p) for p in parts) + sp.finish()


def check_line_numbers() -> dict:
    cases = {
        "7. That is the total.": "7. That is the total.",  # the answer itself, not a list marker
        "42. The count is forty-two.": "42. The count is forty-two.",
        "3) apples": "3) apples",
        "1. Only one is left.": "1. Only one is left.",  # no second item follows: not a list
        "1. First\n2. Second": "First, Second",
        "1. First\n2. Second\n3. Third": "First, Second, Third",
        "Steps:\n1. Mix\n2. Bake\nDone. 5 minutes.": "Steps: Mix, Bake, Done. 5 minutes.",
        "1. A\n\n2. B": "A, B",
        "1. First\nand more\n2. Second": "1. First, and more, 2. Second",
        "2. B\n3. C": "2. B, 3. C",  # a list does not start at 2
        "- item one\n- item two": "item one, item two",
        "The answer is 7. That is all.": "The answer is 7. That is all.",
        # blank lines between items: the list goes on with the next number
        "1. First\n\n2. Second\n\n3. Third": "First, Second, Third",
        "1. First\n2. Second\n\n3. Third": "First, Second, Third",
        # a number that is not the next item ends the list and stays
        "1. First\n2. Second\n\n7. That is the total.": "First, Second, 7. That is the total.",
        "1. A\n2. B\n1. Only one.": "A, B, 1. Only one.",
        "1. A\n2. B\n1. C\n2. D": "A, B, C, D",  # a second list
        "1. A\n2. B\nSo:\n3. C": "A, B, So: 3. C",  # a line of text ends the list
        "1. A\n2. B\n- x\n3. C": "A, B, x, 3. C",  # so does another kind of marker
        "1. A\n2. B\n| x | y |\n|---|---|\n| 1 | 2 |\n3. Three.": "A, B, x, y, 1, 2, 3. Three.",  # and a table
        "Hi\n  7. That is the total.": "Hi, 7. That is the total.",  # indentation before a kept number is not text
    }
    # the "1." line is held to its end only up to a length cap, measured without its indentation
    at_cap, over = "Hi\n  1. " + "a" * 253 + "\n2. B", "Hi\n  1. " + "a" * 254 + "\n2. B"  # 256 and 257 characters
    cases.update({at_cap: "Hi, " + "a" * 253 + ", B", over: "Hi, 1. " + "a" * 254 + ", 2. B"})
    for text, want in cases.items():
        for piece in (0, 1, 2, 3, 7):  # whole, or arriving in small pieces: the same text
            assert _spoken(text, piece) == want, (text[:60], piece, _spoken(text, piece)[:80])
    return {"line_numbers": len(cases)}


def _sent_per_call(turn: DualTurn) -> list[str]:
    sent = []
    for _ in range(4000):
        if turn.done:
            return [s for s in sent if s]
        if turn.can_speak():
            sent.append(turn.step_answer())
        elif turn.thinking:
            turn.step_think()
    raise AssertionError("turn did not end")


class WaitingTape(ByteTape):
    """``ByteTape`` that decodes a turn end the second time it is asked at ``stop`` answer bytes.
    The first time is the look-ahead of the call that wrote byte ``stop`` and was cut there, so
    it is the next call that ends at once, with no token: the model waits for more thinking."""

    def __init__(self, tape: str, stop: int) -> None:
        super().__init__(tape)
        self.stop, self.asked = stop, 0

    def _next(self, ids: list[int]):
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        _, closed, answer = seq[seq.rfind(head) + len(head):].partition(b"</think>")
        if closed and len(answer.lstrip(b"\n")) == self.stop:
            self.asked += 1
            if self.asked == 2:
                return self._logits(self.special.im_end)
        return super()._next(ids)


def check_word_stays_whole() -> dict:
    assert [word_tail(t) for t in ("The big Star", "It ends. ", "don't", "state-of", "价格是", "x 12", "")] == [4, 0, 5, 8, 0, 0, 0]
    out = {}
    cut = dict(first_segment="think_first", first_think_tokens=1, think_first_tokens=1, min_segment_tokens=6,
               first_min_segment_tokens=6, max_segment_tokens=12, emit_min_chars=4)
    for name, think in (("while_thinking", True), ("answer_only", False)):
        # 12 tokens (bytes here) end the first call inside the word: "The big Star" | "burst wins."
        turn = DualTurn(ByteTape("The big Starburst wins. Done."), config(**cut), USER, think=think)
        sent = _sent_per_call(turn)
        assert turn.committed == "The big Starburst wins. Done." and "".join(sent) == turn.committed, (turn.committed, sent)
        assert any(c.tokens == 12 and c.text.endswith("Star") for c in turn.calls), [c.text for c in turn.calls]
        assert sent[0] == "The big " and any("Starburst" in s for s in sent), sent
        assert not any(s.endswith("Star") or s.startswith("burst") for s in sent), sent
        out[name] = sent
    # a call the model ended itself (a turn end while F thinks) is a finished unit: sent as it is
    paused = DualTurn(PausingTape("Let me think about it.", {12}), config(**{**cut, "max_segment_tokens": 30}),
                      USER, think=True)
    sent = _sent_per_call(paused)
    assert sent[0] == "Let me think" and "".join(sent) == paused.committed == "Let me think about it.", sent
    # a held call (the content gate) that passes its check keeps the word whole as well
    gated = DualTurn(ByteTape("The big Starburst wins. Done."), config(**cut, content_gate=True), USER, think=True)
    gated._gate = lambda call: True
    sent = _sent_per_call(gated)
    assert "".join(sent) == gated.committed == "The big Starburst wins. Done.", (gated.committed, sent)
    assert any(c.kind == "think" and c.tokens == 12 and c.text.endswith("Star") for c in gated.calls), gated.calls
    assert not any(s.endswith("Star") or s.startswith("burst") for s in sent), sent
    # a call that adds nothing (the model waits for more thinking) says nothing about the word: it stays held
    for gate in (False, True):
        waiting = DualTurn(WaitingTape("The big Starburst wins. Done.", 12), config(**cut, content_gate=gate), USER, think=True)
        if gate:
            waiting._gate = lambda call: True
        sent = _sent_per_call(waiting)
        assert "".join(sent) == waiting.committed == "The big Starburst wins. Done.", (waiting.committed, sent)
        assert [(c.tokens, c.text) for c in waiting.calls[:3]] == [(12, "The big Star"), (0, ""), (11, "burst wins.")], waiting.calls[:3]
        assert not any(s.endswith("Star") or s.startswith("burst") for s in sent), (gate, sent)
    # a correction is written whole, its token limit is its own length: its last word is not held back
    turn = DualTurn(ByteTape("One two. " + "and so on " * 6), config(**{**cut, "max_segment_tokens": 30}), USER, think=False)
    first = turn.step_answer()
    turn.correction, turn.said_check = {"text": "Actually it is nine", "how": "sentence", "last": "."}, {}
    second = turn.step_answer()
    assert (first, second) == ("One two.", " Actually it is nine"), (first, second)
    assert turn.calls[-1].reason == "correction" and not turn.done, turn.calls[-1]
    # the word a turn ends in is sent: nothing is left behind when the answer is over
    turn = DualTurn(ByteTape("The big Star"), config(**cut), USER, think=False)
    sent = _sent_per_call(turn)
    assert "".join(sent) == turn.committed == "The big Star", (turn.committed, sent)
    return {"word_stays_whole": out}


def check_punctuation_only_continuation() -> dict:
    def server(primary: str):
        def reply(body, _idx):
            if THINK_CLOSE_TAG in set(body.get("stop") or ()):
                return [{"choices": [{"index": 0, "delta": {"content": "Step 1 done." + THINK_CLOSE_TAG},
                                      "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
            last = body["messages"][-1]["content"]
            if OPEN_THINK_GUARD in last:
                return [{"choices": [{"index": 0, "delta": {"content": "Let me check that."}, "finish_reason": "stop"}]}]
            if last.endswith("Let me check that."):  # the primary final continuation
                return [{"choices": [{"index": 0, "delta": {"content": primary}, "finish_reason": "stop"}]}]
            # the rescue: its prefix ends where the thinking closes, with nothing of the dropped call after it
            assert FINAL_NOTE_AFTER_OPENER in last and "Let me check that." not in last, last[-140:]
            assert last.endswith(THINK_CLOSE_TAG + "\n\n"), last[-40:]
            return [{"choices": [{"index": 0, "delta": {"content": "The answer is 42."}, "finish_reason": "stop"}]}]
        return _start_sse_server(reply)

    cfg = load_dual(**{**ENGINE, "first_segment": "speak_first", "first_think_tokens": 200, "think_first_tokens": 300})
    out = {}
    # "?" * 9 and "?!" * 40 span several calls: marks one call committed at a segment end, then a turn end
    for primary, rescued in (("。", True), ("...", True), ("*", True), ("**", True), ("?" * 9, True), ("?!" * 40, True),
                             (" Yes.", False)):
        srv, url, _ = server(primary)
        adapter = OpenAIChatAdapter(url, text=ScriptedThinker())
        try:
            turn = DualTurn(adapter, cfg, USER, think=True)
            sent = _sent_per_call(turn)
            assert turn.final_rescued == rescued, (primary, turn.describe())
            if rescued:  # only the opening and the retry: nothing of the dropped call is kept or spoken
                assert turn.committed == "Let me check that.The answer is 42.", (primary, turn.committed)
                assert sent == ["Let me check that.", "The answer is 42."], (primary, sent)
                reasons = [c.reason for c in turn.calls]
                assert (reasons[0], reasons[-1], set(reasons[1:-1])) == ("speak_first", "final_rescue", {"final"}), turn.calls
                assert (len(reasons) > 3) == (len(primary) > 8), reasons  # the long ones took more than one call
                dropped = turn.calls[1:-1]  # the replaced calls' records: they wrote tokens, none of their text is in the answer
                assert all(c.text == "" for c in dropped) and sum(c.tokens for c in dropped) > 0, dropped
            else:
                assert "".join(sent) == turn.committed == "Let me check that. Yes.", (primary, turn.committed, sent)
            assert "".join(c.text for c in turn.calls) == turn.committed, [c.text for c in turn.calls]
            out[primary.strip()[:9]] = "rescued" if rescued else "kept"
        finally:
            adapter.close(); srv.shutdown(); srv.server_close()
    return {"punctuation_only_continuation": out}


def check_realtime_switches() -> dict:
    with contextlib.redirect_stderr(io.StringIO()):  # argparse prints its usage there
        try:
            parser().parse_args(["--language", "fr"])
        except SystemExit:
            pass
        else:
            raise AssertionError("an unsupported --language must be rejected")
    assert parser().parse_args([]).language is None and parser().parse_args([]).max_continuation is None

    async def started(*argv: str):
        runner = web.AppRunner(create_app(parser().parse_args(["--mock", *argv])))
        await runner.setup()
        try:
            return runner.app[CONFIG]
        finally:
            await runner.cleanup()

    default = asyncio.run(started())
    assert default.policy.max_continuation_tokens == load_dual().policy.max_continuation_tokens  # unchanged
    assert asyncio.run(started("--max-continuation", "4096")).policy.max_continuation_tokens == 4096
    try:
        asyncio.run(started("--max-continuation", "0"))
    except ValueError:
        pass
    else:
        raise AssertionError("a zero answer budget must be rejected, not replaced by the default")

    async def turn_languages() -> list:
        seen: list = []
        for language in (None, "en", "zh"):
            sess = RealtimeSession(None, None, MockAdapter(), load_dual(think_mode="always", joint="serial"),
                                   silent_speech(0.05), language=language)
            sess.engine.close()
            sess.engine.start = lambda *a, **kw: seen.append(kw.get("language"))
            reply = sess._begin(np.zeros(1600, dtype=np.float32))
            reply.task.cancel()
            await asyncio.gather(reply.task, return_exceptions=True)
        return seen

    assert asyncio.run(turn_languages()) == [None, "en", "zh"]
    return {"realtime_switches": "ok"}


def main() -> None:
    out = {**check_line_numbers(), **check_word_stays_whole(), **check_punctuation_only_continuation(),
           **check_realtime_switches()}
    print("dual_spoken_text smoke: ok", out)


if __name__ == "__main__":
    main()
