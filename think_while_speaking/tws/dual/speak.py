"""Articulation (A) calls of a dual-stream turn, one token at a time, and the text that
reaches TTS (mixed into ``turn.DualTurn``).

Kinds:
- ``opener`` (``speak_first``, zero hardcoded scripts): built from base history + trailing user
  ``OPEN_NOTE`` + closed ``<think>`` guard (``OPEN_THINK_GUARD`` + ``SPOKEN_STYLE``), running in
  parallel with Formulation (F). Uses a soft token target (``opener_max_tokens``) + punctuation
  grace window (``opener_grace_tokens``), Stage A+ boundary detection, an A2 no-boundary guard
  (never emits unpunctuated stubs to TTS), and hard tool suppression.
- ``think`` (F still thinking): forked from F, its thinking closed in place with ``pace.MID_FIRST`` /
  ``pace.MID_NEXT`` (Way A) and the answer spoken so far; a turn end means "wait for more thinking".
- ``final`` / ``answer``: the final continuation once F closes (``FINAL_NOTE`` / ``LIMIT_NOTE``,
  or ``FINAL_NOTE_AFTER_OPENER`` / ``LIMIT_NOTE_AFTER_OPENER`` when only an opener was spoken, plus
  a one-shot ``final_rescue`` preserving tool calls if the primary final hits immediate empty EOS),
  or direct answer without thinking.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from tws.dual.answer import AnswerText
from tws.dual.boundary import (
    SEGMENT_PUNCT, SENTENCE_END, completes_boundary, find_opener_clause_end,
    find_opener_sentence_end, last_mark, speakable,
)
from tws.dual.correct import Correction
from tws.dual.pace import CHECK_SAID, CHECKS, prompt_note
from tws.policy.config import FINAL_CONTINUATIONS, FinalContinuationRequest
from tws.runtime.session import Session, SessionSnapshot

CLOSE_THINK = "\n</think>\n\n"
BANNED = -1  # what ``DualTurn._choose`` returns for a banned id an engine stream produced
GATE_SAID_CHARS = 120  # the content gate shows this much of the answer already said

__all__ = [
    "BANNED", "CLOSE_THINK", "GATE_SAID_CHARS", "SEGMENT_PUNCT", "SENTENCE_END",
    "Articulation", "Call", "Chunk", "close_session", "completes_boundary",
    "fork", "last_mark", "speakable",
]


def fork(session: Session) -> Session:
    """An independent copy of ``session`` (engine sessions copy ids/audio refs only)."""
    if hasattr(session, "fork"):
        return session.fork()
    live = SessionSnapshot(cache=session.cache, pieces=session.pieces, logits=session.logits, length=session.length)
    return Session.from_snapshot(session.adapter, live)


def word_tail(text: str) -> int:
    """Length of the ASCII word (letters, inner ``'`` and ``-``) that ``text`` ends in, 0 if none:
    the next token may still continue it."""
    n = 0
    while n < len(text) and text[-1 - n].isascii() and (text[-1 - n].isalpha() or text[-1 - n] in "'-"):
        n += 1
    return n


def close_session(session) -> None:
    """Release an engine stream behind a dropped session; local sessions are no-ops."""
    close = getattr(session, "close", None)
    if close is not None:
        close()


@dataclass
class Call:
    id: int
    kind: str  # "opener", "think", "final", "answer"
    reason: str  # speak_first / boundary / cap / final / limit_final / final_rescue / answer / no_boundary / tool_suppressed
    think_tokens: int  # F tokens visible to this call
    new_tokens: int  # of which the previous call did not see
    session: Session | None  # None: no model call (hook)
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
    in_grace: bool = False  # opener soft cap reached; waiting in grace window for safe boundary
    opener_cut: int = 0  # confirmed Stage A+ boundary index in opener preview


@dataclass
class Chunk:
    text: str
    call: Call
    index: int  # chunk number within its call

    @property
    def opening(self) -> bool:
        return self.call.kind == "opener"


class Articulation(Correction):
    """A calls of ``turn.DualTurn`` (see the module docstring)."""

    # ------------------------------------------------------------------ begin

    def begin_call(self) -> Call:
        """Begin the next A call (the caller checked ``can_speak``)."""
        assert self.call is None or self.call.done, "a call is still running"
        self.call_count += 1
        self.began = time.perf_counter()  # the call's lead time includes building its context
        pol = self.config.policy
        if self.thinking and not self.pace.opened:  # speak_first: dynamic model-generated opener
            self.pace.open(len(self.think_ids))
            self._prefill()
            if hasattr(self.thinker, "pump"):
                self.thinker.pump(self.config.f_temp(), self._check)  # start F in parallel at t=0
            session = self._opener_session()
            hard_cap = self.config.opener_max_tokens + self.config.opener_grace_tokens
            call = self._call("opener", "speak_first", session, self._detok(session), 1, hard_cap,
                              True, self._stream(), SENTENCE_END)
        elif self.thinking:
            self._prefill()
            thought = len(self.think_ids)
            reason = self.pace.reason(thought) or "unpaced"  # a caller that did not ask can_speak
            new = self.pace.consume(thought)
            lang = self._prompt_lang()
            note = (prompt_note("MID_NEXT" if self._said() else "MID_FIRST", lang)
                    + (prompt_note("MID_NO_TOOL", lang) if self.tools else ""))
            session = self._fork(self._close_ids(note, lang=lang) + self.answer.context_ids())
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
            rescue = self.rescue_next
            self.rescue_next = False
            reason = "final_rescue" if rescue else (
                "answer" if not self.think else "final" if self.closed_by == "model" else "limit_final"
            )
            if self.hook_ids is not None:
                return self._hook_call(kind, reason, new)
            if self.correction is not None and self.correction["how"] is not None:
                call = self._correction_call(kind, new)  # the correction's turn has come (``correct``)
                if call is not None:
                    return call
            budget = pol.max_continuation_tokens - self.continuation_tokens
            context = self._detok(self.speaker) if (first or rescue) else ""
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

    def _close_ids(self, note: str, style: bool = True, lang: str | None = None) -> list[int]:
        """Close F's thinking in place (Way A): ``note`` (+ optional spoken style) then ``</think>``."""
        use_lang = self._prompt_lang() if lang is None else lang
        if not style:
            suffix = ""
        else:
            st = prompt_note("SPOKEN_STYLE", use_lang)
            suffix = ("" if (use_lang == "en" and note.startswith("(")) else (" " if use_lang == "en" and note else "") + st)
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

    def _final_note(self, after_opener: bool, lang: str | None = None) -> str:
        use_lang = self._prompt_lang() if lang is None else lang
        if self.tools:
            return prompt_note("FINAL_NOTE_TOOLS" if self.closed_by == "model" else "LIMIT_NOTE_TOOLS", use_lang)
        if after_opener:
            return prompt_note("FINAL_NOTE_AFTER_OPENER" if self.closed_by == "model" else "LIMIT_NOTE_AFTER_OPENER", use_lang)
        return prompt_note("FINAL_NOTE" if self.closed_by == "model" else "LIMIT_NOTE", use_lang)

    def _open_rest(self) -> None:
        """The final continuation once F has closed (without thinking, ``_prefill`` already built A's session)."""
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
        note = self._final_note(after_opener=(self.opening_chars > 0 and not self.spoken()))
        self.speaker = self._fork(self._close_ids(note) + self.vocab.safe_ids(self.committed))  # F's own answer turn
        if self.tools and hasattr(self.speaker, "enable_tools"):
            self.speaker.enable_tools(True)
        self._recommit()
        if self.config.correct_said:
            self._check_said()

    def _start_final_rescue(self) -> None:
        """One-shot retry without repeating the opener prefix when primary final ended empty after an opener.
        What that call left after the opening (a lone mark, an unclosed run) is dropped with it:
        the answer goes back to the sealed opening, so the retry's prefix ends at ``</think>``."""
        self.final_rescued = True
        self.rescue_next = True
        self.final_contexts += 1
        self.answer, self.sent = self.opening_answer, min(self.sent, self.opening_chars)
        after = next(i for i, rec in enumerate(self.calls) if rec.kind == "opener") + 1
        for rec in self.calls[after:]:  # earlier calls after the opening: their records keep no text either
            rec.text = ""
        close_session(self.speaker)
        self.speaker = self._fork(self._close_ids(self._final_note(after_opener=True)))
        if self.tools and hasattr(self.speaker, "enable_tools"):
            self.speaker.enable_tools(True)
        self._recommit()

    def _hook_call(self, kind: str, reason: str, new: int) -> Call:
        """The next piece of the hook's continuation, cut by the segment rule as it stands now."""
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
        """The call's next token (not fed yet); None for the turn end (or a banned id on an engine stream)."""
        call = self.call
        token = self._choose(call.session, self.banned if call.wait_ok or self._end_ok() else self.banned_end,
                             self.config.a_temp())
        return None if token in (self.adapter.special.im_end, BANNED) else token

    def _end_ok(self) -> bool:
        """The turn end may be decoded once the model has said something beyond the opening."""
        return self.spoken() or bool(self.answer.preview(b"")[self.opening_chars:].strip())

    def _continued(self) -> bool:
        """The answer holds text after the opening that can be spoken: the test a TTS chunk
        passes (``speakable``). A lone punctuation mark is nothing said."""
        return speakable(self.answer.preview(b"")[self.opening_chars:])

    def _opener_clause_min(self) -> int:
        return max(4, self.config.emit_min_chars // 2)

    def accept_answer(self, token: int) -> None:
        """``token`` was fed to the call's session."""
        call = self.call
        call.ids.append(token)
        if call.kind in ("final", "answer"):
            self.since_ids.append(token)
        call.stream.push_ids([token])
        if call.kind == "opener":
            cur = call.stream.preview(b"")
            cut = find_opener_sentence_end(cur, final=False)
            if cut > 0:
                call.opener_cut, call.done = cut, True
            elif len(call.ids) >= self.config.opener_max_tokens:
                clause = find_opener_clause_end(cur, final=False, min_chars=self._opener_clause_min(),
                                                prefer_last=not call.in_grace)
                if clause > 0:
                    call.opener_cut, call.done = clause, True
                else:
                    call.in_grace = True
            if not call.done and len(call.ids) >= call.limit:
                call.done = True
            if call.done:
                self._finish(call)
            return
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

    def _finish_opener(self, call: Call) -> None:
        tool_blocked = bool(getattr(call.session, "tool_blocked", False))
        close_session(call.session)
        if tool_blocked:
            call.reason = "tool_suppressed"
            call.stream, call.start, call.sent = self._stream(), 0, 0
            return
        call.stream.seal()
        full = call.stream.committed
        cut = call.opener_cut
        if cut <= 0:
            cut = find_opener_sentence_end(full, final=True)
            if cut <= 0:
                cut = find_opener_clause_end(full, final=True, min_chars=self._opener_clause_min(), prefer_last=True)
        trimmed = full[:cut].strip() if cut > 0 else ""
        if trimmed and speakable(trimmed):
            sealed = self._stream()
            sealed.push_text(trimmed)
            sealed.seal()
            call.stream, call.start, call.sent = sealed, 0, 0
            self._release(call, drain=True)
            self.answer, self.sent = sealed, call.sent
            self.opening_chars, self.opening_answer = len(self.committed), sealed.copy()
        else:
            # A2 guard: never send an unpunctuated opener stub into TTS; let think/final take over cleanly.
            call.reason = "no_boundary" if speakable(full) else "empty"
            call.stream, call.start, call.sent = self._stream(), 0, 0

    def _finish(self, call: Call) -> None:
        if call.kind == "opener":
            self._finish_opener(call)
            self.calls.append(self._record(call))
            return
        # stopped by its token limit, anywhere (a correction is written whole: its limit is its own length)
        cut_short = call.reason != "correction" and not call.ended and len(call.ids) >= call.limit
        open_word = cut_short or not call.ids  # a call with no token says nothing about a word held back before it
        if call.kind == "think":
            close_session(call.session)  # a fork: an engine stream behind it is released now
        if call.kind in ("final", "answer"):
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
                elif (call.ended and call.kind == "final" and self.opening_chars > 0 and not self._continued()
                      and not self.final_rescued and self.continuation_tokens < pol.max_continuation_tokens):
                    self._start_final_rescue()
                    call.stream, call.start = self.answer, len(self.committed)  # its record: nothing of it is kept
                elif call.ended:
                    self.ended_by = "turn_end"
                    self._skip_correction()
                elif self.continuation_tokens >= pol.max_continuation_tokens:
                    self.ended_by = "limit"
                    self._skip_correction()
            if self.done:
                self.answer.finish()
            elif call.session is not None and not self.rescue_next:
                self._resync()
            if not self.rescue_next:  # the call a rescue replaces said nothing: none of its text leaves
                self._release(call, drain=True, more=cut_short and not self.done)
        elif call.staged:
            if self._gate(call):
                self.answer = call.stream  # supported: the copy becomes the answer, its text leaves
                self._release(call, drain=True, more=open_word)
        else:
            self._release(call, drain=True, more=open_word)  # made while F thinks: the answer goes on
        self.calls.append(self._record(call))

    def _gate(self, call: Call) -> bool:
        """Whether the held text of a call made while F thinks may be spoken."""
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

    def _release(self, call: Call, drain: bool, more: bool = False) -> None:
        """Move committed, unsent text of ``call``'s stream to ``outbox``. ``more``: the answer
        goes on after a call that was cut at its token limit or added no token, so a word the text
        ends in may be unfinished: it stays back and leaves whole with the next call's text."""
        own = call.stream is not self.answer
        sent = call.sent if own else self.sent
        committed = call.stream.committed
        pending = committed[sent:]
        if drain:
            cut = len(pending) - (word_tail(pending) if more else 0)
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
