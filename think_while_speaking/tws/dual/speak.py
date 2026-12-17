"""Articulation (A) calls of a dual-stream turn, one token at a time, and the text that
reaches TTS (mixed into ``turn.DualTurn``).

A call begins when the caller decides A may speak (pacing, playback, queue); its kind,
reason, context, cut rule and token cap are fixed then. The caller chooses its tokens one
by one (``choose_answer``), feeds them (alone, interleaved with Formulation, or in one
batch-2 forward with it: ``dual.joint``) and accepts them (``accept_answer``); a decoded
turn end is never fed (``end_answer``). The call is done at its cut rule (the first clause
mark completed after ``least`` tokens; the opener only at a sentence end), at its cap or
at the turn end.

Kinds:

- ``opening``: a fixed ``opening`` (speak_first), no model call;
- ``opener`` (speak_first without a fixed opening): forked from F with ``OPEN_NOTE`` and
  written into its own answer stream; when it is done that stream is sealed (held text
  released, an unfinished registered-token prefix dropped) and becomes the turn's answer, its
  text the opening (``opening_chars``), so nothing of it is held to count later as a
  substantive answer, nor joins later text. A fixed opening is sealed the same way;
- ``think`` (F still thinking): forked from F, its thinking closed in place with ``pace.MID_FIRST`` /
  ``pace.MID_NEXT`` (Way A: stays inside the final assistant turn so default chat templates keep F's
  thinking and prefix-cache hits stay 100%) and the answer spoken so far; a turn end means "wait for
  more thinking"; the answer stream is not finished between calls (held text and unfinished bytes carry over). With
  ``content_gate`` the call writes into a copy of the answer stream and releases nothing while
  it runs; when it is done a check forked from F per entry of ``CHECKS`` (closed in place, one greedy token)
  decides: the paired word to every question makes the copy the answer and sends its text, anything else drops it;
- ``final`` / ``answer``: the final continuation (F closed: ``FINAL_NOTE`` / ``LIMIT_NOTE``
  ending its thinking in place, A in F's own answer turn: the conclusion) or the answer without
  thinking, on the turn's persistent speaker session, checked against the commit path
  (``_resync``) when the call is done; its turn end, its budget or a hook's last piece ends
  the turn.

On a chat-engine adapter (``model.openai_chat``) tokens come from streaming completions with no mask: a banned
id a stream produces ends the call as a turn end would (counted in ``unmasked``); a fork's
stream is released when its call is done.

Text leaves as it is committed: whenever the committed, unsent text holds a clause mark
(the opener: a sentence end) and at least ``emit_min_chars`` characters up to the last one,
that much becomes one TTS chunk; a call's rest leaves when it is done. Text with nothing to
say on its own (whitespace, punctuation, emoji) waits for the next text, so words stay apart and
TTS never gets a chunk it cannot speak; at the end of the turn it is not sent. Chunks wait in
``outbox`` until the caller submits them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

from tws.dual.answer import AnswerText
from tws.dual.correct import Correction
from tws.dual.pace import (CHECK_SAID, CHECKS, FINAL_NOTE, FINAL_NOTE_TOOLS, LIMIT_NOTE, LIMIT_NOTE_TOOLS,
                           MID_FIRST, MID_NEXT, MID_NO_TOOL, OPEN_NOTE, SPOKEN_STYLE)
from tws.policy.config import FINAL_CONTINUATIONS, FinalContinuationRequest
from tws.runtime.session import Session, SessionSnapshot

CLOSE_THINK = "\n</think>\n\n"
SEGMENT_PUNCT = "，。！？；：,!?;:"  # plus "." when it does not follow a digit (3.14, "1.")
SENTENCE_END = "。！？!?"  # the same "." rule
BANNED = -1  # what ``DualTurn._choose`` returns for a banned id an engine stream produced
GATE_SAID_CHARS = 120  # the content gate shows this much of the answer already said


def completes_boundary(detokenize: Callable[[Sequence[int]], str], ids: Sequence[int],
                       marks: str = SEGMENT_PUNCT) -> bool:
    """Whether the last of ``ids`` completes one of ``marks`` (a mark spread over several
    tokens counts at the token that finishes it)."""
    before = detokenize(ids[:-1]).rstrip("�")
    text = detokenize(ids).rstrip("�")
    new = text[len(before):] if text.startswith(before) else text[-1:]
    if "," in marks and len(before) >= 2 and before[-1] == "," and before[-2].isdigit() and new and not new[0].isdigit():
        return True
    return last_mark(new, before, marks) > 0


def fork(session: Session) -> Session:
    """An independent copy of ``session``: ``Session.clone`` with one cache copy, not two (it
    snapshots, then restores the snapshot, copying each time). An engine session
    (``model.remote``) copies its ids only."""
    if hasattr(session, "fork"):
        return session.fork()
    live = SessionSnapshot(cache=session.cache, pieces=session.pieces, logits=session.logits, length=session.length)
    return Session.from_snapshot(session.adapter, live)


def speakable(text: str) -> bool:
    """Something TTS can say: a letter, digit or CJK character (not only spaces, punctuation or
    emoji, which a speech service may refuse on their own)."""
    return any(ch.isalnum() for ch in text)


def close_session(session) -> None:
    """Release what stands behind a session that is dropped (an engine stream); local: nothing."""
    close = getattr(session, "close", None)
    if close is not None:
        close()


def last_mark(text: str, before: str, marks: str) -> int:
    """Index just after the last mark in ``text`` (0 if none); ``before`` precedes it."""
    cut = 0
    full = before + text
    off = len(before)
    for i, ch in enumerate(text):
        if ch not in marks and ch != ".":
            continue
        prev_digit = off + i > 0 and full[off + i - 1].isdigit()
        if ch == "." and prev_digit:
            continue
        if ch == "," and prev_digit:
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if not nxt or nxt.isdigit():
                continue  # hold back at "3," until next char proves it isn't a number like "3,000"
        cut = i + 1
    return cut


@dataclass
class Call:
    id: int
    kind: str  # "opening", "opener", "think", "final", "answer"
    reason: str  # speak_first / boundary / cap (pacing), final / limit_final / answer
    think_tokens: int  # F tokens visible to this call
    new_tokens: int  # of which the previous call did not see
    session: Session | None  # None: no model call (fixed opening, hook)
    context: str  # detokenized context at begin ("" when not built for this call)
    least: int  # tokens before a clause mark may cut the call
    limit: int  # token cap
    wait_ok: bool  # a turn end is always allowed (it means: wait for more thinking)
    stream: AnswerText  # the answer stream this call writes (the opener: its own)
    marks: str  # marks that cut it and release its text
    start: int = 0  # committed characters of ``stream`` when it began
    began: float = field(default_factory=time.perf_counter)
    ids: list[int] = field(default_factory=list)
    ended: bool = False  # decoded the turn end (not fed)
    done: bool = False
    sent: int = 0  # characters of an opener's own stream released as chunks
    chunks: int = 0
    staged: bool = False  # content gate: the call writes into a copy of the answer, sent only if it passes
    gate: str = ""  # pass / reject / empty (nothing to say: kept without a check)
    gate_s: float = 0.0  # time the check took
    candidate: str = ""  # the text the check judged
    verdict: str = ""  # the token the check produced


@dataclass
class Chunk:
    text: str
    call: Call
    index: int  # chunk number within its call

    @property
    def opening(self) -> bool:
        return self.call.kind in ("opening", "opener")


class Articulation(Correction):
    """A calls of ``turn.DualTurn`` (see the module docstring)."""

    # ------------------------------------------------------------------ begin

    def begin_call(self) -> Call:
        """Begin the next A call (the caller checked ``can_speak``)."""
        assert self.call is None or self.call.done, "a call is still running"
        self.call_count += 1
        self.began = time.perf_counter()  # the call's lead time includes building its context
        pol = self.config.policy
        if self.thinking and not self.pace.opened:  # speak_first: the opening comes first
            self.pace.open(len(self.think_ids))
            if self.config.opening:  # needs no model call, so it does not wait for the prefill
                call = self._call("opening", "", None, "", 0, 0, False, self._stream(), SENTENCE_END)
                call.stream.push_text(self.config.opening)
                call.done = True
                self._finish(call)
                return call
            self._prefill()
            session = self._fork(self._close_ids(OPEN_NOTE))
            call = self._call("opener", "speak_first", session, self._detok(session), 1, pol.max_segment_tokens,
                              True, self._stream(), SENTENCE_END)
        elif self.thinking:
            self._prefill()
            thought = len(self.think_ids)
            reason = self.pace.reason(thought) or "unpaced"  # a caller that did not ask can_speak
            new = self.pace.consume(thought)
            note = (MID_NEXT if self._said() else MID_FIRST) + (MID_NO_TOOL if self.tools else "")
            session = self._fork(self._close_ids(note) + self.answer.context_ids())
            staged = self.config.content_gate
            call = self._call("think", reason, session, self._detok(session), self._least(), pol.max_segment_tokens,
                              True, self.answer.copy() if staged else self.answer, SEGMENT_PUNCT, new)
            call.staged = staged
        else:
            self._prefill()  # without thinking it builds the speaker
            first = not self.rest_started
            self.rest_started = True
            if first and self.think:
                self._open_rest()
            kind = "final" if self.think else "answer"
            new = self.pace.consume(len(self.think_ids)) if first and self.think else 0
            reason = "answer" if not self.think else "final" if self.closed_by == "model" else "limit_final"
            if self.hook_ids is not None:
                return self._hook_call(kind, reason, new)
            if self.correction is not None and self.correction["how"] is not None:
                call = self._correction_call(kind, new)  # the correction's turn has come (``correct``)
                if call is not None:
                    return call
            budget = pol.max_continuation_tokens - self.continuation_tokens
            context = self._detok(self.speaker) if first else ""
            call = self._call(kind, reason, self.speaker, context, self._least(), min(pol.max_segment_tokens, budget),
                              False, self.answer, SEGMENT_PUNCT, new)
        self.call = call
        return call

    def _call(self, kind, reason, session, context, least, limit, wait_ok, stream, marks, new=0) -> Call:
        call = Call(self.call_count, kind, reason, len(self.think_ids), new, session, context, least, limit,
                    wait_ok, stream, marks, start=len(stream.committed), began=self.began)
        self.call = call
        return call

    def _stream(self) -> AnswerText:
        return AnswerText(list(self.vocab.controls), self.config.hold_chars, self.vocab)

    def _detok(self, session: Session) -> str:
        return self.adapter.detokenize(session.token_ids())

    def _close_ids(self, note: str, style: bool = True) -> list[int]:
        """Close F's thinking in place (Way A): ``note`` (+ optional spoken style) then ``</think>``."""
        suffix = SPOKEN_STYLE if style else ""
        return self.adapter.tokenize("\n") + self.vocab.safe_ids(note + suffix) + self.adapter.tokenize(CLOSE_THINK)

    def _fork(self, ids: list[int]) -> Session:
        """A clone of F's cache (``fork``), then ``ids``, in one feed."""
        session = fork(self.thinker)
        self._feed(session, ids)
        return session

    def _ask_once(self, question: str) -> int | None:
        """One greedy token answering ``question``, closed in place at the end of F's thinking."""
        session = self._fork(self._close_ids(question, style=False))
        try:  # greedy whatever the sampling temperature
            return session.once(self._check) if hasattr(session, "once") else int(session.logits.argmax())
        finally:
            close_session(session)

    def _said(self) -> bool:
        """The answer holds text (committed or held): A's request is then the "go on" form."""
        return bool((self.committed + self.answer.uncommitted).strip())

    def _least(self) -> int:
        """Shortest call before a clause mark may cut it, fixed when the call begins."""
        return self.config.min_segment_tokens if self.spoken() else self.config.first_min_segment_tokens

    def _open_rest(self) -> None:
        """The final continuation once F has closed (without thinking, ``_prefill`` already
        built A's session)."""
        self.final_contexts += 1
        hook = FINAL_CONTINUATIONS[self.config.policy.final_continuation]
        if hook is not None:
            self.answer.push_text("")  # a non-model continuation: unfinished model bytes are dropped
            budget = self.config.policy.max_continuation_tokens
            kept = self.committed + self.answer.uncommitted
            rest = hook(FinalContinuationRequest(self.generation, self.thought(), kept, budget))
            ids = self.vocab.safe_ids(rest)
            self.continuation_tokens = min(len(ids), budget)
            self.hook_ids = ids[:budget]
            self.hook_limited = len(ids) > budget
            return
        if self.tools:
            note = FINAL_NOTE_TOOLS if self.closed_by == "model" else LIMIT_NOTE_TOOLS
        else:
            note = FINAL_NOTE if self.closed_by == "model" else LIMIT_NOTE
        self.speaker = self._fork(self._close_ids(note) + self.vocab.safe_ids(self.committed))  # F's own answer turn
        if self.tools and hasattr(self.speaker, "enable_tools"):
            self.speaker.enable_tools(True)
        self._recommit()
        if self.config.correct_said:
            self._check_said()

    def _hook_call(self, kind: str, reason: str, new: int) -> Call:
        """The next piece of the hook's continuation, cut by the segment rule as it stands now;
        the last one ends the turn. No model call: the call is done at once."""
        call = self._call(kind, reason, None, "", self._least(), self.config.policy.max_segment_tokens, False,
                          self.answer, SEGMENT_PUNCT, new)
        ids, n = self.hook_ids, 0
        while n < len(ids):
            n += 1
            if n >= call.limit or (n >= call.least and completes_boundary(self.adapter.detokenize, ids[:n])):
                break
        call.ids, self.hook_ids = ids[:n], ids[n:]
        self.answer.push_ids(call.ids)
        if not self.hook_ids:
            self.ended_by = "limit" if self.hook_limited else "hook"
        call.done = True
        self._finish(call)
        return call

    # ------------------------------------------------------------------ tokens

    def choose_answer(self) -> int | None:
        """The call's next token (not fed yet); None for the turn end (or a banned id an engine
        stream produced, ``DualTurn._choose``)."""
        call = self.call
        token = self._choose(call.session, self.banned if call.wait_ok or self._end_ok() else self.banned_end)
        return None if token in (self.adapter.special.im_end, BANNED) else token

    def _end_ok(self) -> bool:
        """The turn end may be decoded once the model has said something beyond the opening,
        judged on what the commit path would release if the answer ended now."""
        return self.spoken() or bool(self.answer.preview(b"")[self.opening_chars:].strip())

    def accept_answer(self, token: int) -> None:
        """``token`` was fed to the call's session."""
        call = self.call
        call.ids.append(token)
        if call.kind in ("final", "answer"):
            self.since_ids.append(token)
        call.stream.push_ids([token])
        due = call.kind == "final" and self._correction_due(token)  # every final token is scanned (``correct``)
        if due or len(call.ids) >= call.limit or (
                len(call.ids) >= call.least and completes_boundary(self.adapter.detokenize, call.ids, call.marks)):
            call.done = True
        if call.done:
            self._finish(call)
        elif not call.staged:
            self._release(call, drain=False)

    def end_answer(self) -> None:
        """The call decoded the turn end (not fed)."""
        self.call.ended = self.call.done = True
        self._finish(self.call)

    # ------------------------------------------------------------------ done

    def _finish(self, call: Call) -> None:
        if call.kind in ("opener", "think"):
            close_session(call.session)  # a fork: an engine stream behind it is released now
        if call.kind in ("opening", "opener"):
            call.stream.seal()
            self._release(call, drain=True)
            self.answer, self.sent = call.stream, call.sent  # sealed: the turn's answer now starts with it
            self.opening_chars = len(self.committed)
        elif call.kind in ("final", "answer"):
            pol = self.config.policy
            if call.session is not None:
                self.continuation_tokens += len(call.ids) + int(call.ended)
                calls = tuple(getattr(call.session, "tool_calls", ())) if call.ended else ()
                if calls:
                    self.tool_calls = calls
                    self.ended_by = "turn_end"
                    self._skip_correction()
                elif call.ended and self.correction is not None and self._correction_ids():
                    self.correction["how"] = self.correction["how"] or "forced_eos"  # it comes first, after a dash
                elif call.ended:
                    self.ended_by = "turn_end"
                    self._skip_correction()
                elif self.continuation_tokens >= pol.max_continuation_tokens:
                    self.ended_by = "limit"
                    self._skip_correction()
            if self.done:
                self.answer.finish()
            elif call.session is not None:
                self._resync()
            self._release(call, drain=True)
        elif call.staged:
            if self._gate(call):
                self.answer = call.stream  # supported: the copy becomes the answer, its text leaves
                self._release(call, drain=True)
        else:
            self._release(call, drain=True)
        self.calls.append(self._record(call))

    def _gate(self, call: Call) -> bool:
        """Whether the held text of a call made while F thinks may be spoken (see the docstring)."""
        cand = call.candidate = call.stream.committed[call.start:] + call.stream.uncommitted
        if not speakable(cand):
            call.gate = "empty"
            return True
        began = time.perf_counter()
        said = self.committed[-GATE_SAID_CHARS:].strip()
        said = CHECK_SAID.format(said=said) if said else ""
        verdicts, ok = [], True
        for question, word in CHECKS[:self.config.gate_checks]:  # stops at the first answer not the paired word
            want = self.adapter.tokenize(word)
            token = self._ask_once(question.format(cand=cand.strip(), said=said))
            verdicts.append("" if token is None else self.adapter.detokenize([token]))
            if not (len(want) == 1 and token == want[0]):
                ok = False
                break
        call.gate, call.gate_s = ("pass" if ok else "reject"), time.perf_counter() - began
        call.verdict = "/".join(verdicts)
        return ok

    def _release(self, call: Call, drain: bool) -> None:
        """Move committed, unsent text of ``call``'s stream to ``outbox`` (see the docstring)."""
        own = call.stream is not self.answer
        sent = call.sent if own else self.sent
        committed = call.stream.committed
        pending = committed[sent:]
        if drain:
            cut = len(pending)
        elif sent > 0 and call.marks != SENTENCE_END:
            # Audio is already playing: split on full sentences early, or hold commas until a natural phrase forms.
            cut = last_mark(pending, committed[:sent], SENTENCE_END)
            if cut < self.config.emit_min_chars:
                clause = last_mark(pending, committed[:sent], call.marks)
                cut = clause if clause >= max(self.config.emit_min_chars, 16) else 0
        else:
            cut = last_mark(pending, committed[:sent], call.marks)
        if not cut or not (drain or cut >= self.config.emit_min_chars) or not speakable(pending[:cut]):
            return  # nothing to say alone stays unsent: it leaves with the next text (word spacing)
        if own:
            call.sent += cut
        else:
            self.sent += cut
        self.outbox.append(Chunk(pending[:cut], call, call.chunks))
        call.chunks += 1

    def _recommit(self) -> None:
        """Mark the cache end as the commit point, then feed the uncommitted rest."""
        self.commit_snap, self.snap_at = self.speaker.snapshot(), len(self.committed)
        self.since_ids = self.answer.context_ids(self.snap_at)
        self._feed(self.speaker, self.since_ids)

    def _resync(self) -> None:
        """Keep the speaker's cache equal to the answer as committed plus its uncommitted rest."""
        if self.vocab.token_bytes(self.since_ids) == self.answer.visible_bytes(self.snap_at):
            if self.answer.settled:
                self.commit_snap, self.snap_at, self.since_ids = self.speaker.snapshot(), len(self.committed), []
            return
        self.rollbacks += 1
        self.speaker.restore(self.commit_snap)
        self._feed(self.speaker, self.vocab.safe_ids(self.committed[self.snap_at:]))
        self._recommit()

    def take_outbox(self) -> str:
        """All released text at once (callers without a sink: smokes, warm-up)."""
        text = "".join(c.text for c in self.outbox)
        self.outbox.clear()
        return text
