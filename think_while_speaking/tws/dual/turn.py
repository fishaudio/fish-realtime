"""One assistant turn of the dual-stream route on one model: Formulation thinks, Articulation speaks.

Formulation (F) decodes the private reasoning after ``<|im_start|>assistant\n<think>\n``
and never waits for speech; its cache only ever holds its own thinking (a ``</think>`` it
decodes is not fed: F is closed). Articulation (A) produces the answer in calls
(``dual.speak``): the caller decides when one begins (playback, pacing ``dual.pace``: while
F thinks, A may only begin a call after F has formed new thinking since A last looked) and
drives it token by token, alone or together with F (``dual.joint``); committed text leaves
for TTS clause by clause through ``outbox``. ``step_answer`` runs one whole call alone.

Contexts are built in four ways:

- the opener (``speak_first``, zero hardcoded scripts): base history (100% audio + KV prefix
  cache) plus a trailing user turn carrying ``OPEN_NOTE`` and a closed assistant ``<think>``
  guard (``OPEN_THINK_GUARD`` + ``SPOKEN_STYLE``), running concurrently with F;
- while F still thinks, every A call starts from a clone of F's current cache, closes the
  thinking in place with ``pace.MID_FIRST`` / ``pace.MID_NEXT`` and ``\n</think>\n\n``, and feeds
  the whole answer so far (Way A: keeps the default chat template and hits prefix cache on all audio
  and F thinking tokens); A may end such a call at any token, even with nothing said: that only
  means it waits for more thinking, never that the answer is over;
- once F has closed its thinking (the model decoded ``</think>``, or ``max_think_tokens``
  was reached), one final-continuation session closes F's own block with the "finished"
  (``pace.FINAL_NOTE`` / ``FINAL_NOTE_AFTER_OPENER``) or "cut off" (``LIMIT_NOTE`` /
  ``LIMIT_NOTE_AFTER_OPENER``) note, feeds the answer so far and decodes the rest in F's own
  answer turn, call after call (with a one-shot ``final_rescue`` if an opener-only EOS occurs
  without substantive speech or tool calls); its turn end ends the turn;
- without thinking, one session whose think block holds only the spoken style decodes the
  whole answer.

Every A token's bytes go through the answer's commit path (``answer.AnswerText``: strict
UTF-8, spoken-text processor, control filter); committed text is what reaches TTS and what
later contexts contain, and the uncommitted rest (held text, unfinished bytes) is fed back
safely, so an A context rebuilt from F continues exactly where the answer stands. No id
without speech bytes except the turn end is ever decoded as answer. When the commit path
changed bytes the persistent session already holds, the session is restored to the last
commit point and fed the committed text instead.

The opening (the opener, or a fixed ``opening`` that replaces it) is sealed when it ends and
is not an answer: in the final continuation (or without thinking), while the model has said
nothing after it, the turn end is masked token by token, so the turn cannot end without some
text after the opening. Until then a call is cut at the first punctuation after only
``first_min_segment_tokens`` tokens, so the first substantive audio comes early.

The prompt is prefilled in one feed that already ends with ``<think>\n`` (thinking) or the
think block holding only the spoken style (no thinking); that session is F's, or A's for a
turn without thinking. There is no system turn unless ``system_prompt`` is set.

A clone copies F's cache once (``fork``). A decoded turn end is never fed to its session:
the session is dropped (a clone) or the turn is over.

Cancellation is checked before and after every model call (audio encoder, prefill, feed,
decode step, batched pair step): a call already running finishes, its result is dropped,
and no further call starts.

On an OpenAI chat adapter (``model.openai_chat``: ``new_session``) sessions are streaming chat
completions: prefill is F's first request, a fork copies ids and WAV refs, and cancelling a stream
closes its HTTP connection immediately; ``release`` aborts every open stream.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from tws.dual.answer import AnswerText, vocab_of
from tws.dual.boundary import SEGMENT_PUNCT, completes_boundary
from tws.dual.config import DualConfig
from tws.dual.pace import Pace, detect_lang, prompt_note
from tws.dual.speak import BANNED, CLOSE_THINK, Articulation, Call, close_session, fork
from tws.model.adapter import AudioPiece, ModelAdapter, Piece, TextPiece
from tws.model.template import THINK_OPEN
from tws.runtime.loop import Turn
from tws.runtime.session import Session

__all__ = ["CLOSE_THINK", "INTERRUPTED_TAG", "SEGMENT_PUNCT", "Call", "Cancelled", "DualTurn",
           "completes_boundary", "fork", "render_context", "render_turns", "wants_thinking"]
USER_OPEN = "<|im_start|>user\n"
ASSISTANT_OPEN = "<|im_start|>assistant\n"
INTERRUPTED_TAG = " [interrupted by user]"
PUNCT = re.compile(r"[\s\W_]+")


class Cancelled(Exception):
    """The turn was cancelled; raised before or after a model call (see the module docstring)."""


def render_context(adapter: ModelAdapter, history: Sequence[Turn], system_prompt: str,
                   check: Callable[[], None] = lambda: None, encoded: dict | None = None) -> list[Piece]:
    """System turn, earlier turns (assistant turns hold only played text; a user turn is its
    audio followed by its text, if any), then ``<|im_start|>assistant\\n``. ``check`` runs
    before and after every audio-encoder call (cancellation). ``encoded`` (``id(turn)`` ->
    ``(turn, patches)``) caches each user turn's audio patches across calls."""
    return render_turns(adapter, history, system_prompt, check, encoded) + [TextPiece(adapter.tokenize(ASSISTANT_OPEN))]


def render_turns(adapter: ModelAdapter, history: Sequence[Turn], system_prompt: str,
                 check: Callable[[], None] = lambda: None, encoded: dict | None = None) -> list[Piece]:
    """``render_context`` without the opening of the assistant turn."""
    sp = adapter.special
    pieces: list[Piece] = []
    if system_prompt:  # none: no system turn at all (as the checkpoint's own chat template)
        pieces.append(TextPiece(adapter.tokenize(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")))
    for turn in history:
        if turn.role != "user":
            text = f"{turn.text}{INTERRUPTED_TAG}" if (turn.role == "assistant" and turn.interrupted and turn.text) else turn.text
            pieces.append(TextPiece(adapter.tokenize(f"<|im_start|>{turn.role}\n{text}<|im_end|>\n")))
            continue
        pieces.append(TextPiece(adapter.tokenize(USER_OPEN)))
        audio = [torch.as_tensor(c.samples) for c in turn.audio if c.samples is not None]
        hit = encoded.get(id(turn)) if encoded is not None else None
        if hit is not None and hit[0] is turn:
            pieces += [TextPiece([sp.audio_start]), AudioPiece(hit[1]), TextPiece([sp.audio_end])]
        elif audio:
            stream, patches = adapter.audio_stream(), []
            for a in audio:
                check()
                patches.append(stream.push(a))
                check()
            check()
            patches.append(stream.flush())
            check()
            whole = torch.cat(patches)
            if encoded is not None:
                encoded[id(turn)] = (turn, whole)
            pieces += [TextPiece([sp.audio_start]), AudioPiece(whole), TextPiece([sp.audio_end])]
        pieces.append(TextPiece(adapter.tokenize(turn.text + "<|im_end|>\n")))
    return pieces


def wants_thinking(config: DualConfig, user: Turn) -> bool:
    """Rule routing, no model call: ``auto`` skips thinking only for a short user text that is
    one of the configured simple turns; audio without a transcript always thinks."""
    if config.think_mode != "auto":
        return config.think_mode == "always"
    text = PUNCT.sub("", user.text).lower()
    return not (text and any(text == PUNCT.sub("", s).lower() for s in config.simple_turns))


@dataclass
class SpeechCall:
    kind: str  # "opening", "opener", "think" (F still thinking), "final" or "answer" (no thinking)
    think_tokens: int  # thinking tokens visible in this context
    context: str  # detokenized context the call was decoded from ("" when none was built)
    text: str  # committed text of this call
    tokens: int = 0  # ids decoded by this call
    new_tokens: int = 0  # thinking tokens this call saw that the previous one did not
    reason: str = ""  # why it ran: speak_first / boundary / cap (pacing), final / limit_final / answer
    gate: str = ""  # content gate: pass / reject / empty ("" when the call was not gated)
    candidate: str = ""  # a rejected call's text (never spoken; ``text`` is then empty)


class DualTurn(Articulation):
    def __init__(self, adapter: ModelAdapter, config: DualConfig, history: Sequence[Turn], think: bool,
                 generation: int = 0, stop: Callable[[], bool] = lambda: False,
                 generator: torch.Generator | None = None, listener=None, encoded: dict | None = None,
                 tools: Sequence[dict] = (), language: str | None = None) -> None:
        self.adapter, self.config, self.think, self.generation = adapter, config, think, generation
        self.tools: list[dict] = list(tools)
        self.tool_calls: tuple = ()
        self.listener = listener  # ``dual.listen.Listener`` already holding this context, or None
        self.prefill: dict | None = None  # how the context was prefilled (for the log)
        self.encoded = encoded  # user-turn audio patches shared across turns (see ``render_context``)
        self.stop, self.generator = stop, generator
        sp = adapter.special
        self.vocab = vocab_of(adapter)
        self.banned_end = self.vocab.non_speech  # the turn end included
        self.banned = [i for i in self.banned_end if i != sp.im_end]
        self.think_banned = list(getattr(adapter, "unused_ids", ())) + [sp.im_end]
        self.banned_sets = {id(b): frozenset(b) for b in (self.banned_end, self.banned, self.think_banned)}
        self.unmasked = 0  # banned ids an engine stream produced (each ended its stream's turn)
        self.history = list(history)
        self.thinker: Session | None = None
        self.think_ids: list[int] = []
        self.closed_by: str | None = None  # "model" (</think>), "limit" (max_think) or "unmasked" (engine)
        self.answer = AnswerText(list(self.vocab.controls), config.hold_chars, self.vocab)
        self.opening_chars = 0  # length of the sealed opening in ``committed``
        self.opening_answer: AnswerText | None = None  # the answer as the opening left it (a rescue restarts there)
        tool_followup = bool(self.history and self.history[-1].role == "tool")
        # Tool-result continuations resume the same user turn and must not speak a second opener.
        self.pace = Pace(config, config.policy.first_segment == "speak_first" and not tool_followup)
        self.call: Call | None = None  # the A call running or last run (``dual.speak``)
        self.call_count = 0
        self.began = 0.0  # when the last call began (before its context was built)
        self.outbox: list = []  # ``speak.Chunk`` released for TTS, not submitted yet
        self.sent = 0  # characters of ``committed`` released to ``outbox``
        self.calls: list[SpeechCall] = []
        self.final_contexts = 0
        self.continuation_tokens = 0
        self.rollbacks = 0
        self.ended_by: str | None = None  # "turn_end", "limit" or "hook"
        self.speaker: Session | None = None  # final continuation / no-think session
        self.rest_started = False  # the final continuation (or the no-think answer) has begun
        self.final_rescued = False  # one-shot rescue after opener-only empty final EOS
        self.rescue_next = False  # next final call is the one-shot rescue continuation
        self.language: str | None = language  # optional explicit prompt language ("zh" / "en"); auto-detected if None
        self.correction: dict | None = None  # a correction waiting to be spoken (``correct``)
        self.said_check: dict | None = None  # what the check found and did (``correct``)
        self.commit_snap = None
        self.snap_at = 0  # committed characters in ``speaker`` at ``commit_snap``
        self.since_ids: list[int] = []  # ids in ``speaker`` after ``commit_snap``
        self.hook_ids: list[int] | None = None  # a hook's continuation not committed yet

    # ------------------------------------------------------------------ state

    @property
    def committed(self) -> str:
        return self.answer.committed

    @property
    def thinking(self) -> bool:
        return self.think and self.closed_by is None

    @property
    def done(self) -> bool:
        return self.ended_by is not None

    @property
    def calling(self) -> bool:
        """An A call has begun and is not done."""
        return self.call is not None and not self.call.done

    def can_speak(self) -> bool:
        """A new A call may begin (pacing only; playback and the queue are the caller's)."""
        if self.done or self.calling:
            return False
        if not self.thinking:
            return True
        return self.pace.reason(len(self.think_ids)) is not None

    def thought(self) -> str:
        return self.adapter.detokenize(self.think_ids)

    def spoken(self) -> bool:
        """The model has committed some answer text after the opening."""
        return bool(self.committed[self.opening_chars:].strip())

    def report(self) -> dict:
        """Plain data describing the turn (no caches)."""
        return {**self.describe(), "thought": self.thought(), "committed": self.committed}

    def release(self) -> None:
        """Drop every cache and snapshot (engine streams are released); only the report data
        stays usable."""
        for session in (self.thinker, self.speaker, self.call.session if self.call is not None else None):
            close_session(session)
        self.thinker = self.speaker = self.commit_snap = self.listener = None
        if self.call is not None:
            self.call.session = None

    # ------------------------------------------------------------------ model calls

    def _check(self) -> None:
        if self.stop():
            raise Cancelled(self.generation)

    def _feed(self, session: Session, ids: Sequence[int]) -> None:
        self._check()
        session.feed_ids(ids)
        self._check()

    def _prompt_lang(self) -> str:
        user_txt = next((t.text for t in reversed(self.history) if t.role == "user" and t.text), "")
        return detect_lang(self.language, user_txt, self.thought() if self.think_ids else "")

    def _opener_session(self) -> Session:
        """MPS v2 opener session: base history (shared audio + KV prefix cache) + trailing user
        ``OPEN_NOTE`` + closed ``<think>`` guard (``OPEN_THINK_GUARD`` + ``SPOKEN_STYLE``)."""
        lang = self._prompt_lang()
        pieces = render_turns(self.adapter, self.history, self.config.system_prompt, self._check, self.encoded)
        tail = (self.adapter.tokenize(USER_OPEN) + self.vocab.safe_ids(prompt_note("OPEN_NOTE", lang))
                + self.adapter.tokenize("<|im_end|>\n" + ASSISTANT_OPEN + THINK_OPEN)
                + self.vocab.safe_ids(prompt_note("OPEN_THINK_GUARD", lang) + "\n" + prompt_note("SPOKEN_STYLE", lang))
                + self.adapter.tokenize(CLOSE_THINK))
        session = self.adapter.new_session() if hasattr(self.adapter, "new_session") else Session(self.adapter)
        if hasattr(session, "configure_tools"):
            session.configure_tools(self.tools, self.history, bool(self.config.system_prompt))
        if hasattr(session, "configure_sampling"):
            session.configure_sampling(top_p=self.config.top_p, seed=self.config.seed)
        self._check()
        session.feed(pieces + [TextPiece(tail)])
        self._check()
        return session

    def _prefill(self) -> None:
        """One feed of the whole prompt, ending with the opening of the think block (or the
        empty block); the session becomes F's, or A's when the turn does not think."""
        if self.prefill is not None:
            return
        start, listened = time.perf_counter(), self.listener is not None
        backlog = len(self.listener.pending) if listened else 0
        lang = self._prompt_lang()
        tail = self.adapter.tokenize(
            THINK_OPEN if self.think else THINK_OPEN + prompt_note("SPOKEN_STYLE", lang) + CLOSE_THINK
        )
        self._check()
        if listened:  # history and user audio are already in its cache
            session = self.listener.finish(self.history[-1], self._check, tail)
        else:
            pieces = render_context(self.adapter, self.history, self.config.system_prompt, self._check, self.encoded)
            session = self.adapter.new_session() if hasattr(self.adapter, "new_session") else Session(self.adapter)
            if hasattr(session, "configure_tools"):
                session.configure_tools(self.tools, self.history, bool(self.config.system_prompt))
            if hasattr(session, "configure_sampling"):
                session.configure_sampling(top_p=self.config.top_p, seed=self.config.seed)
            self._check()
            session.feed(pieces + [TextPiece(tail)])
            self._check()
        self.listener = None
        self.prefill = {"listened": listened, "backlog_chunks": backlog, "positions": session.length,
                        "seconds": round(time.perf_counter() - start, 3)}
        if self.think:
            self.thinker = session
        else:
            self.speaker = session
            if self.tools and hasattr(self.speaker, "enable_tools"):
                self.speaker.enable_tools(True)
            self._recommit()

    def _choose(self, session: Session, banned: Sequence[int], temperature: float | None = None) -> int:
        """The next token from ``session``'s logits (greedy, or sampled at ``temperature``); not fed.
        An engine session (``model.openai_chat``) has no logits to mask: its stream's next id, or
        ``BANNED`` when that id is banned here (the caller treats it as its stream's end)."""
        t = self.config.temperature if temperature is None else temperature
        if hasattr(session, "choose"):
            token = session.choose(t, self._check)
            if token == self.adapter.special.im_end and getattr(session, "tool_calls", ()):
                return token
            if token in self.banned_sets.get(id(banned), frozenset(banned)):
                self.unmasked += 1
                return BANNED
            return token
        logits = session.logits.float().clone()
        if banned:
            logits[sorted(set(banned))] = float("-inf")
        return int(torch.multinomial(torch.softmax(logits / t, dim=-1), 1, generator=self.generator)) if t > 0 \
            else int(logits.argmax())

    def choose_think(self) -> int | None:
        """F's next token (not fed yet); None when F stops, with ``closed_by`` set: "model" when it
        decodes ``</think>`` (never fed), "unmasked" when an engine stream produced a banned id
        (the answer then ends like a cut-off thinking: ``limit_final``)."""
        token = self._choose(self.thinker, self.think_banned, self.config.f_temp())
        if token in (self.adapter.special.think_close, BANNED):
            self.closed_by = "model" if token == self.adapter.special.think_close else "unmasked"
            return None
        return token

    def accept_think(self, token: int) -> None:
        """``token`` was fed to F; F is cut off at ``max_think_tokens``."""
        self.think_ids.append(token)
        self.pace.observe(self.adapter.detokenize, self.think_ids)
        if len(self.think_ids) >= self.config.policy.max_think_tokens:
            self.closed_by = "limit"

    def step_think(self, k: int | None = None) -> int:
        """Advance F alone by up to ``k`` tokens, stopping early at the token that lets A speak
        (a sentence end), so A sees it before a new half sentence."""
        self._prefill()
        n = 0
        for _ in range(min(k or self.config.think_step_tokens, self.config.policy.max_think_tokens - len(self.think_ids))):
            ready = self.pace.reason(len(self.think_ids)) is not None
            token = self.choose_think()
            if token is None:  # closed_by set
                return n
            self._feed(self.thinker, [token])
            self.accept_think(token)
            n += 1
            if self.closed_by or (not ready and self.pace.reason(len(self.think_ids)) is not None):
                break
        return n

    # ------------------------------------------------------------------ answering

    def step_answer(self) -> str:
        """Run one whole A call alone; returns the text it released (all of it at once)."""
        if self.done:
            return ""
        call = self.begin_call()
        while not call.done:
            token = self.choose_answer()
            if token is None:
                self.end_answer()
                break
            self._feed(call.session, [token])
            self.accept_answer(token)
        return self.take_outbox()

    def _record(self, call: Call) -> SpeechCall:
        text = call.stream.committed[call.start:]
        rejected = call.gate == "reject"
        return SpeechCall(call.kind, call.think_tokens, call.context, "" if rejected else text,
                          len(call.ids), call.new_tokens, call.reason, call.gate, call.candidate if rejected else "")

    def describe(self) -> dict:
        return {
            "think": self.think, "think_tokens": len(self.think_ids), "think_closed_by": self.closed_by,
            "calls": [(c.kind, c.think_tokens, c.text) for c in self.calls],
            "final_contexts": self.final_contexts, "continuation_tokens": self.continuation_tokens,
            "rollbacks": self.rollbacks, "ended_by": self.ended_by, "said_check": self.said_check,
            **({"engine": {**self.adapter.stats(), "unmasked": self.unmasked}} if hasattr(self.adapter, "stats") else {}),
        }
