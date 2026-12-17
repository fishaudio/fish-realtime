"""Dual-stream turn smoke: one assistant turn driven step by step on scripted models.

Covers the opening paths (speak-first with a fixed opening, think-first, thinking that
closes before the first word, no thinking, the thinking limit), speak-first without an
opening (the first segment cut early, no turn end before anything is said), context
building, the one-feed prefill, segment boundaries, the final-continuation hook, the
spoken-text processor across segments, and the rule routing. Evidence comes from scripted
models only. The live loop (worker thread, synthesis, playback,
cancellation) is covered by ``tests.dual_live``.

The scripted thinker reasons through numbered steps and, when speaking, reports the latest
step visible in its context, so a step written after an earlier segment and spoken later
proves new thinking reached later segments.

    python -m tests.dual_stream
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import torch

from tws.dual.config import load_dual
from tws.dual.pace import (FINAL_NOTE, FINAL_NOTE_AFTER_OPENER, LIMIT_NOTE, LIMIT_NOTE_AFTER_OPENER,
                           MID_FIRST, MID_NEXT, OPEN_NOTE, OPEN_THINK_GUARD, SPOKEN_STYLE)
from tws.dual.speak import CLOSE_THINK as CLOSE
from tws.dual.spoken import SpokenText
from tws.dual.turn import CLOSE_THINK, DualTurn, render_context, wants_thinking
from tws.model.adapter import Piece, TextPiece
from tws.model.mock import MockAdapter
from tws.model.template import THINK_OPEN
from tws.policy.config import register_final_continuation
from tws.runtime.loop import Turn

STEPS = ["读题", "列出已知量", "设未知数", "列方程", "解方程", "验算"]
THINK = "".join(f"步骤{i + 1}：{s}。" for i, s in enumerate(STEPS)) + "结论：答案是42。\n"
RECHECK = "再检查一遍。"
OPENER = "好的我先把这个问题从头到尾仔细地想一想。"
FILLER = "嗯，"
CONCLUSION = "所以答案是42。"
CLAUSES = [OPENER] + [f"第{i + 1}步是{s}，" for i, s in enumerate(STEPS)] + [FILLER, CONCLUSION]
CONTROL = list(MockAdapter().token_to_id)  # every registered token of the mock vocabulary
USER = [Turn("user", text="解一道题。")]


@dataclass
class ScriptCache:
    ids: list[int] = field(default_factory=list)


class ScriptedThinker(MockAdapter):
    """Next token is a function of the whole visible sequence (byte-level tokens)."""

    def __init__(self, closes_thinking: bool = True) -> None:
        super().__init__()
        self.closes_thinking = closes_thinking

    def new_cache(self) -> ScriptCache:
        return ScriptCache()

    def copy_cache(self, cache: ScriptCache) -> ScriptCache:
        return copy.deepcopy(cache)

    def cache_length(self, cache: ScriptCache) -> int:
        return len(cache.ids)

    def _ids(self, pieces) -> list[int]:
        out: list[int] = []
        for p in pieces:
            out += p.ids if isinstance(p, TextPiece) else [self.special.audio_pad] * int(p.embeds.shape[0])
        return out

    def extend(self, cache: ScriptCache, pieces: list[Piece]) -> torch.Tensor:
        cache.ids += self._ids(pieces)
        return self._next(cache.ids)

    def full_logits(self, pieces: list[Piece]) -> torch.Tensor:
        ids = self._ids(pieces)
        return torch.stack([self._next(ids[: i + 1]) for i in range(len(ids))])

    def _bytes(self, ids: list[int]) -> bytes:
        return b"".join(bytes([i]) if i < 256 else self.id_to_token.get(i, "").encode() for i in ids)

    def _logits(self, *ranked: int) -> torch.Tensor:
        logits = torch.zeros(self.vocab_size)
        for rank, token in enumerate(ranked):
            logits[token] = 10.0 - rank
        return logits

    def _next(self, ids: list[int]) -> torch.Tensor:
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        at = seq.rfind(head)
        if at < 0:
            return self._logits(self.special.im_end)
        body = seq[at + len(head):]
        think, closed, answer = body.partition(b"</think>")
        if not closed:  # thinking: follow the script, then close (or re-check forever)
            script = (THINK if self.closes_thinking else THINK + RECHECK * 200).encode()
            if len(body) < len(script) and script.startswith(body):
                return self._logits(script[len(body)])
            return self._logits(self.special.think_close)
        return self._speak(think.decode(errors="ignore"), answer.lstrip(b"\n"))

    def _speak(self, think: str, answer: bytes) -> torch.Tensor:
        cut = max(answer.rfind("，".encode()), answer.rfind("。".encode()))
        partial = answer[cut + 3:] if cut >= 0 else answer
        intended = _choose(think, answer[: len(answer) - len(partial)].decode(errors="ignore"))
        if partial:  # finish the clause in progress, preferring the one the current state calls for
            for clause in [c.encode() for c in [intended or FILLER] + CLAUSES]:
                if clause.startswith(partial) and len(partial) < len(clause):
                    return self._logits(clause[len(partial)])
            return self._logits(self.special.im_end)
        if intended is None:  # nothing new to say: end the turn, or stall when ending is masked
            return self._logits(self.special.im_end, FILLER.encode()[0])
        return self._logits(intended.encode()[0])


def _choose(think: str, said: str) -> str | None:
    """The next clause given the visible thinking and the answer said so far (None: done)."""
    if OPENER not in said:
        return OPENER
    seen = len(re.findall(r"步骤\d+：[^。]*。", think))
    todo = [n for n in range(1, seen + 1) if f"第{n}步" not in said]
    if todo:
        return CLAUSES[todo[0]]
    if "结论：答案是42。" in think and CONCLUSION not in said:
        return CONCLUSION
    return None


class ReplacingThinker(ScriptedThinker):
    """Detokenizes like the real tokenizer: an unfinished UTF-8 sequence becomes U+FFFD."""

    def detokenize(self, ids) -> str:
        out, raw = [], bytearray()
        for i in ids:
            if i < 256:
                raw.append(i)
                continue
            out.append(raw.decode("utf-8", errors="replace"))
            raw = bytearray()
            out.append(self.id_to_token.get(i, ""))
        return "".join(out) + raw.decode("utf-8", errors="replace")


class TapeAdapter(ScriptedThinker):
    """Answers with a fixed byte tape after the assistant prefix, then the turn end."""

    PROMPT = "<|im_start|>assistant\n"

    def __init__(self, tape: str) -> None:
        super().__init__()
        self.tape = tape.encode()

    def _next(self, ids: list[int]) -> torch.Tensor:
        k = len(ids) - len(self.tokenize(self.PROMPT))
        return self._logits(self.tape[k] if 0 <= k < len(self.tape) else self.special.im_end)


def config(**kw):
    base = {"min_segment_tokens": 6, "max_segment_tokens": 30, "think_step_tokens": 6, "think_mode": "always",
            "pace_tokens": 12, "pace_max_tokens": 24, "opener_max_tokens": 64, "opener_grace_tokens": 16}
    return load_dual(None, **{**base, **kw})


def drive(adapter, cfg, think: bool = True, checks: bool = True) -> DualTurn:
    """Alternate one answer step and one thinking step, checking after every answer step that
    contexts hold exactly the committed answer plus its uncommitted rest."""
    turn = DualTurn(adapter, cfg, USER, think)
    for _ in range(5000):
        if turn.done:
            return turn
        if turn.can_speak():
            pending = turn.committed + turn.answer.uncommitted
            unfinished = bool(turn.answer.pending)
            was_thinking = turn.thinking
            turn.step_answer()
            call = turn.calls[-1]
            assert not (was_thinking and turn.done), "the answer ended while thinking"
            if checks and call.context:
                check_context(call, pending, unfinished)
            if checks and turn.speaker is not None and not turn.done:
                answer = adapter.detokenize(turn.speaker.token_ids()).rstrip("�")
                assert answer.endswith(turn.committed + turn.answer.uncommitted), (answer[-80:], turn.committed)
        if turn.thinking:
            turn.step_think()
    raise AssertionError("turn did not end")


def check_context(call, pending: str, unfinished: bool) -> None:
    """Assistant block: think, one closing tag, then the answer as it stood before this call
    (unfinished character bytes, if any, decode as U+FFFD). Every call (including mid-thought
    Way A ``think`` calls) closes F's own think block in place with its note + spoken style;
    the MPS v2 ``opener`` puts ``OPEN_NOTE`` in a trailing user turn and ``OPEN_THINK_GUARD``
    inside its closed ``<think>`` block."""
    tail = call.context[call.context.rindex("<|im_start|>assistant\n"):]
    assert tail.count("</think>") == 1, tail
    m = re.fullmatch(r"<\|im_start\|>assistant\n<think>\n(.*?)\n?</think>\n\n(.*)", tail, re.S)
    answer = m.group(2).rstrip("\ufffd") if m and unfinished else m and m.group(2)
    assert m and answer == pending, (tail[-200:], pending)
    if call.kind == "opener":
        assert f"<|im_start|>user\n{OPEN_NOTE}<|im_end|>\n" in call.context, call.context[-260:]
        assert m.group(1) == f"{OPEN_THINK_GUARD}\n{SPOKEN_STYLE}", m.group(1)
        return
    if call.kind == "think":
        ask = MID_NEXT if pending.strip() else MID_FIRST
        assert m.group(1).endswith(ask + SPOKEN_STYLE), m.group(1)[-160:]
        return
    if call.kind == "answer":
        assert m.group(1) == SPOKEN_STYLE, m.group(1)
        return
    allowed = (LIMIT_NOTE, LIMIT_NOTE_AFTER_OPENER) if call.reason == "limit_final" else (FINAL_NOTE, FINAL_NOTE_AFTER_OPENER)
    assert any(m.group(1).endswith(n + SPOKEN_STYLE) for n in allowed), m.group(1)[-160:]


def kinds(turn: DualTurn) -> list[str]:
    return [c.kind for c in turn.calls]


def check_paths() -> dict:
    out = {}
    cfg = config()
    turn = drive(ScriptedThinker(), cfg)
    assert kinds(turn)[0] == "opener" and turn.calls[0].text == OPENER, kinds(turn)
    assert turn.committed.count(OPENER) == 1 and kinds(turn).count("opener") == 1
    early = [c for c in turn.calls if c.kind == "think"]
    assert len(early) >= 2 and turn.closed_by == "model" and turn.final_contexts == 1, turn.describe()
    assert turn.ended_by == "turn_end" and turn.committed.endswith(CONCLUSION), turn.describe()
    # A step that F wrote only after an earlier segment was spoken shows up in a later segment.
    first_think = early[0].think_tokens
    seen_then = THINK.encode()[:first_think].decode(errors="ignore")
    late = [n for n in range(1, len(STEPS) + 1) if f"步骤{n}：" not in seen_then]
    assert any(f"第{n}步" in c.text for c in early[1:] for n in late), (seen_then, turn.describe())
    # A neither pads nor repeats, and every call after the first saw new thinking (pacing).
    body = turn.committed[len(OPENER):]
    assert FILLER not in body and all(body.count(c) == 1 for c in CLAUSES if c not in (FILLER, OPENER)), body
    assert all(c.new_tokens >= cfg.pace_tokens and c.reason in ("boundary", "cap") for c in early[1:]), \
        [(c.think_tokens, c.new_tokens, c.reason) for c in early]
    out["speak_first"] = kinds(turn)

    turn = drive(ScriptedThinker(), config(first_segment="think_first", think_first_tokens=40))
    assert turn.calls[0].kind == "think" and turn.calls[0].think_tokens >= 40, turn.describe()
    assert "opener" not in kinds(turn) and turn.final_contexts == 1, turn.describe()
    out["think_first"] = kinds(turn)[:3]

    turn = drive(ScriptedThinker(), config(first_segment="think_first", first_think_tokens=10_000, think_first_tokens=10_000))
    assert kinds(turn)[0] == "final" and turn.final_contexts == 1 and turn.closed_by == "model", turn.describe()
    out["closed_before_speaking"] = kinds(turn)[:2]

    turn = drive(ScriptedThinker(), config(), think=False)
    assert set(kinds(turn)) == {"answer"} and turn.thinker is None and turn.final_contexts == 0, turn.describe()
    assert turn.ended_by == "turn_end", turn.describe()
    out["no_think"] = kinds(turn)[:2]

    turn = drive(ScriptedThinker(closes_thinking=False),
                 config(max_think_tokens=200, max_continuation_tokens=9, first_segment="think_first",
                        think_first_tokens=40, think_step_tokens=60))
    assert turn.closed_by == "limit" and len(turn.think_ids) == 200 and turn.final_contexts == 1, turn.describe()
    assert turn.ended_by == "limit" and turn.continuation_tokens == 9, turn.describe()
    out["think_limit"] = turn.describe()["ended_by"]
    return out


class OpeningEchoThinker(ScriptedThinker):
    """Would end the turn right after the opener, or before saying anything when none was spoken."""

    def __init__(self, opening: str) -> None:
        super().__init__()
        self.opening = opening

    def _speak(self, think: str, answer: bytes) -> torch.Tensor:
        logits = super()._speak(think, answer)
        if answer.decode(errors="ignore") == self.opening:
            logits[self.special.im_end] = 20.0
        return logits


def check_opening_is_not_an_answer() -> dict:
    out = {}
    for name, cfg in (("speak_first", config()), ("closed_first", config(think_step_tokens=400)),
                      ("think_first", config(first_segment="think_first")), ("no_think", config())):
        want_open = OPENER if name in ("speak_first", "closed_first") else ""
        turn = drive(OpeningEchoThinker(want_open), cfg, think=(name != "no_think"))
        body = turn.committed[turn.opening_chars:]
        assert turn.committed.startswith(want_open) and body.strip() and turn.ended_by == "turn_end", turn.describe()
        out[name] = [c.kind for c in turn.calls[:3]]
    return {"opening_is_not_an_answer": out}


def check_first_segment() -> dict:
    """In speak_first A opens with a dynamic generated opener before any thought, sealed as the opening."""
    turn = drive(ScriptedThinker(), config())
    first = turn.calls[0]
    assert first.kind == "opener" and first.think_tokens == 0 and first.text and first.reason == "speak_first", \
        turn.describe()
    assert turn.committed.startswith(first.text) and turn.opening_chars == len(first.text), turn.describe()
    assert turn.calls[1].kind == "think" and turn.calls[1].reason in ("boundary", "cap"), turn.describe()
    return {"first_segment": [c.kind for c in turn.calls[:2]]}


def check_one_feed_prefill() -> dict:
    """The prompt and the opening of the think block (or the empty block) go in one feed whose
    ids equal ``render_context`` plus that tail; that session is F's (or A's without thinking)."""
    out = {}
    for think in (True, False):
        adapter, cfg = ScriptedThinker(), config()
        turn = DualTurn(adapter, cfg, USER, think)
        feeds: list[int] = []

        def counted(cache, pieces, extend=adapter.extend):
            feeds.append(sum(len(p.ids) for p in pieces))
            return extend(cache, pieces)

        adapter.extend = counted
        turn._prefill()
        session = turn.thinker if think else turn.speaker
        want = [i for p in render_context(adapter, USER, cfg.system_prompt) for i in p.ids]
        want += adapter.tokenize(THINK_OPEN if think else THINK_OPEN + SPOKEN_STYLE + CLOSE_THINK)
        assert session.token_ids() == want and [n for n in feeds if n] == [len(want)], (feeds, len(want))
        assert (turn.speaker is None) == think, think
        out["think" if think else "no_think"] = len(want)
    return {"one_feed_prefill": out}


class ControlThinker(ScriptedThinker):
    """Ranks a newly registered token first wherever it speaks, and once, right after the
    opener clause, spells a registered token with ordinary byte tokens."""

    EXTRA = "<|speaker:0|>"
    SPELLED = "<|audio_start|>"

    def __init__(self) -> None:
        super().__init__()
        self.register_tokens([self.EXTRA])
        self.spelled = False

    def _speak(self, think: str, answer: bytes) -> torch.Tensor:
        text = answer.decode(errors="ignore")
        at = text.rfind("<")
        done = "" if text.endswith(OPENER) else text[at:] if at >= 0 else None
        self.spelled = self.spelled or done == self.SPELLED
        if not self.spelled and done is not None and self.SPELLED.startswith(done):
            logits = self._logits(self.SPELLED.encode()[len(done.encode())])
        else:
            logits = super()._speak(think, answer)
        logits[self.token_to_id[self.EXTRA]] = 30.0
        return logits


def check_controls() -> dict:
    """Registered tokens are never decoded as speech, and a spelled one never reaches TTS."""
    adapter = ControlThinker()
    turn = drive(adapter, config(), checks=False)
    texts = [c.text for c in turn.calls]
    assert ControlThinker.SPELLED not in turn.committed and ControlThinker.EXTRA not in turn.committed, texts
    assert not any(c in turn.committed for c in list(adapter.token_to_id)), texts
    assert adapter.spelled and turn.committed.endswith(CONCLUSION) and OPENER in turn.committed, turn.committed
    return {"controls": "ok"}


def check_hook() -> dict:
    """A registered final-continuation hook runs once and obeys both length limits; it
    continues the committed answer, never an unfinished character."""
    calls, out = [], {}
    for name, text, cont, seg, total, ended_by in (("words", "word " * 30, 5, 8, 5, "limit"),
                                                   ("letters", "a" * 20, 25, 4, 20, "hook")):
        register_final_continuation(f"smoke-{name}", lambda r, t=text: calls.append(r.max_tokens) or t)
        turn = drive(ScriptedThinker(), config(final_continuation=f"smoke-{name}", max_think_tokens=1,
                                               max_continuation_tokens=cont, max_segment_tokens=seg,
                                               min_segment_tokens=2), checks=False)
        final = [len(MockAdapter().tokenize(c.text)) for c in turn.calls if c.kind == "final"]
        assert calls[-1] == cont and turn.final_contexts == 1, (calls, turn.describe())
        assert sum(final) == total == turn.continuation_tokens and max(final) <= seg, (final, turn.describe())
        assert turn.ended_by == ended_by, turn.describe()
        out[name] = final
    assert len(calls) == 2, calls
    kept = []
    register_final_continuation("smoke-utf8", lambda r: kept.append(r.kept_answer) or "word " * 30)
    turn = drive(ReplacingThinker(), config(final_continuation="smoke-utf8", first_segment="think_first",
                                            first_think_tokens=1, think_first_tokens=1, max_think_tokens=2,
                                            think_step_tokens=1, max_continuation_tokens=5, max_segment_tokens=8),
                 checks=False)
    final = [c.text for c in turn.calls if c.kind == "final"]
    assert kept == ["好的"] and final == ["word "] and turn.committed == "好的word ", (kept, final, turn.committed)
    # The hook says the first words: its first segment ends early, later ones keep the minimum.
    register_final_continuation("smoke-first", lambda r: "ab,cd,efghij,klmnop")
    turn = drive(ScriptedThinker(), config(final_continuation="smoke-first", first_segment="think_first",
                                           max_think_tokens=1, first_min_segment_tokens=2, min_segment_tokens=8,
                                           max_segment_tokens=20), checks=False)
    first = [c.text for c in turn.calls if c.kind == "final"]
    assert first == ["ab,", "cd,efghij,", "klmnop"] and turn.ended_by == "hook", first
    return {"hook_segments": out, "hook_after_split_char": turn.committed, "hook_first_segment": first}


MARKUP = "答案是**重点**。\n# 标题\n- 列表一\n- 列表二\n圆周率是3.14，2**3等于8，变量叫snake_case，用`print`输出。"
SPOKEN = "答案是重点。标题，列表一，列表二，圆周率是3.14，2**3等于8，变量叫snake_case，用print输出。"


class MarkupThinker(ReplacingThinker):
    """Thinks briefly, then writes ``MARKUP`` continuing from whatever answer prefix it sees,
    which may already be the processed (spoken) form of what it wrote before. Detokenizes like
    the real tokenizer (an unfinished character becomes U+FFFD)."""

    def __init__(self, opener: str = "", think: str = "先想。先想。") -> None:
        super().__init__()
        self.opener, self.think_text = opener.encode(), think.encode()

    def _next(self, ids: list[int]) -> torch.Tensor:
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        body = seq[seq.rfind(head) + len(head):]
        think, closed, answer = body.partition(b"</think>")
        if not closed:
            return self._logits(self.think_text[len(body)] if len(body) < len(self.think_text)
                                else self.special.think_close)
        answer = answer.lstrip(b"\n")
        if self.opener and OPEN_THINK_GUARD.encode() in think:
            return self._logits(self.opener[len(answer)] if len(answer) < len(self.opener) else self.special.im_end)
        answer = answer[len(self.opener):] if self.opener and answer.startswith(self.opener) else answer
        # Visible answer = processed form of MARKUP[:j] (committed text plus pending tail),
        # followed by raw MARKUP[j:] decoded since the last commit.
        for j in range(len(MARKUP), -1, -1):
            processor = SpokenText()
            seen = (processor.push(MARKUP[:j]) + processor.tail).encode()
            raw = MARKUP[j:].encode()
            if answer.startswith(seen) and raw.startswith(answer[len(seen):]):
                rest = answer[len(seen):]
                return self._logits(raw[len(rest)] if len(rest) < len(raw) else self.special.im_end)
        return self._logits(self.special.im_end)


def check_spoken() -> dict:
    out = {}
    for name, think, opener in (("no_think", False, ""), ("speak_first", True, "嗯，我想一下。")):
        cfg = config(max_segment_tokens=10, min_segment_tokens=4, think_step_tokens=2,
                     first_think_tokens=3)  # a substantive call before F closes (after 9 of its 12 bytes)
        turn = drive(MarkupThinker(opener), cfg, think=think)
        texts = [c.text for c in turn.calls]
        assert turn.committed == opener + SPOKEN and "".join(texts) == turn.committed, (turn.committed, texts)
        assert not any(c in turn.committed for c in CONTROL) and "" in texts, texts
        out[name] = {"rollbacks": turn.rollbacks, "segments": len(texts),
                     "think_segments": sum(c.kind == "think" for c in turn.calls)}
    assert out["no_think"]["rollbacks"] > 0 and out["speak_first"]["think_segments"] > 0, out
    return {"spoken": out}


def check_routing() -> dict:
    auto = config(think_mode="auto")
    audio_only = Turn("user", text="", audio=[object()])
    assert not wants_thinking(auto, Turn("user", text="你好！")) and not wants_thinking(auto, Turn("user", text="Thanks."))
    assert wants_thinking(auto, Turn("user", text="一个水池两根管子，几小时能注满？")) and wants_thinking(auto, audio_only)
    assert wants_thinking(config(think_mode="always"), Turn("user", text="你好"))
    assert not wants_thinking(config(think_mode="never"), Turn("user", text="很难的题"))
    return {"routing": "ok"}


def check_after_cut() -> dict:
    """After a cut-off answer, the kept played prefix carries [interrupted by user] and the next
    turn still thinks while speaking."""
    history = [*USER, Turn("assistant", text="第1步是读题，", interrupted=True), Turn("user", text="换个问题。")]
    turn = DualTurn(ScriptedThinker(), config(first_segment="think_first"), history, True)
    for _ in range(5000):
        if turn.done:
            break
        if turn.can_speak():
            turn.step_answer()
        elif turn.thinking:
            turn.step_think()
    assert turn.done and turn.calls, kinds(turn)
    assert any(c.kind == "think" for c in turn.calls) and turn.calls[-1].kind == "final", kinds(turn)
    think_call = next(c for c in turn.calls if c.kind == "think")
    assert "第1步是读题， [interrupted by user]" in think_call.context, think_call.context[:300]
    assert MID_FIRST in think_call.context, think_call.context[-200:]
    assert turn.committed, turn.describe()
    return {"after_cut": kinds(turn)[:3]}


def main() -> None:
    out = {**check_paths(), **check_opening_is_not_an_answer(), **check_first_segment(), **check_one_feed_prefill(),
           **check_controls(), **check_hook(), **check_spoken(), **check_routing(), **check_after_cut()}
    print("dual stream smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
