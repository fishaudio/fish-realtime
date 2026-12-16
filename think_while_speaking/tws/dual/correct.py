"""Taking back what A said while F thought, once F's finished thinking contradicts it (``correct_said``).

The final continuation sees F's whole thinking and the answer so far, and ``FINAL_NOTE`` asks it to correct a
wrong claim, yet it goes on from the answer instead (jobs 4589, 4606: none of 97 replies with a wrong claim took
it back). A one-token check (``pace.CONFLICT_CHECK``) detects factual conflicts against the
finished thinking, and a short correction sentence written as a user turn (``pace.CORRECTION_ASK``)
explicitly takes back what was contradicted before the final continuation runs.
was spoken after the current sentence ended (jobs 4640, 4644). Here, as there:

- when the final continuation opens (``speak._open_rest``) after F closed by itself (``closed_by == "model"``; a
  cut-off thinking, a hook, a turn without thinking or nothing said is skipped), the check asks, on a fork of F,
  whether the answer so far contradicts F's final conclusion; on "是" another fork writes one correction
  sentence (greedy, to its turn end, ``CORRECTION_TOKENS`` at most; an empty, cut or control-ended one is
  dropped) in the user's language;
- the correction waits for the first sentence end the model writes after the check (``accept_answer`` scans
  each final token's own characters, decoded on their own, and cuts the call there whatever its shortest
  length; ``FINISH_TOKENS`` final tokens without one, or the turn end, force it in after a dash);
- then one call seals the answer so far (its held tail is committed and leaves first, unfinished bytes are
  dropped), feeds the correction's ids to the speaker like model tokens, seals again so the correction leaves
  whole, and ``_finish`` counts, re-syncs (a filtered tail rebuilds the speaker's cache) and releases them as
  usual; the answer goes on after it (the model may end at once). It is spoken once, and skipped when the
  continuation budget cannot hold it.

``said_check`` records all of it for the report.
"""

from __future__ import annotations

import codecs
import time

from tws.dual.pace import CONFLICT_CHECK, CORRECTION_ASK, CORRECTION_TOKENS, FINISH_TOKENS

SENTENCE_END = "。！？!?"  # plus "." not after a digit; commas, semicolons and colons are not


def sentence_end(text: str, before: str = "") -> int:
    """Index just after the first sentence end in ``text`` (-1 if none); ``before`` precedes it."""
    for i, ch in enumerate(text):
        if ch in SENTENCE_END or (ch == "." and not (before + text[:i])[-1:].isdigit()):
            return i + 1
    return -1


class Correction:
    """Mixed into ``speak.Articulation`` (state on ``turn.DualTurn``: ``correction``, ``said_check``)."""

    def _check_said(self) -> None:
        """Check the answer so far against F's finished thinking; on a conflict, write the correction."""
        said = self.committed + self.answer.uncommitted
        rec = self.said_check = {"status": "checked", "said": said, "language": self.language,
                                 "began": time.perf_counter()}  # the engine logs it on its own clock
        if self.closed_by != "model":
            rec["status"] = f"skipped:{self.closed_by}"
            return
        if not said[self.opening_chars:].strip():
            rec["status"] = "skipped:empty"
            return
        question, word = CONFLICT_CHECK
        token = self._ask_once(question.format(said=said.strip()))
        rec["check_s"] = round(time.perf_counter() - rec["began"], 3)
        rec["verdict"] = {self.adapter.tokenize(w)[0]: w for w in ("是", "否")}.get(token, "invalid")
        if rec["verdict"] != word:
            return
        began = time.perf_counter()
        rec["language"] = self._language()
        text, end = self._ask_text(CORRECTION_ASK[rec["language"]].format(said=said.strip()), CORRECTION_TOKENS)
        rec |= {"correction": text, "correction_end": end, "correction_s": round(time.perf_counter() - began, 3)}
        if end != "end" or not text.strip():
            return
        tail = said.rstrip()
        at_end = not self.answer.pending and sentence_end(tail[-1:], tail[:-1]) >= 0
        scan = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        scan.decode(self.answer.pending)  # the model's next bytes may finish a character begun before the check
        self.correction = {"text": text.strip(), "how": "sentence" if at_end else None, "scan": scan,
                           "last": said[-1:], "tokens": 0}

    def _ask_text(self, question: str, limit: int) -> tuple[str, str]:
        """Greedy reply to ``question`` as a user turn after F's closed thinking, to its turn end ("end"), another
        non-speech id ("control", not kept) or ``limit`` ids ("limit"); the fork is closed whatever happens."""
        session = self._fork(self._ask_ids(question))
        non_speech = self.banned_sets[id(self.banned_end)]
        ids, end = [], "limit"
        try:
            while len(ids) < limit:
                self._check()
                token = session.choose(0.0, self._check) if hasattr(session, "choose") else int(session.logits.argmax())
                if token in non_speech:
                    end = "end" if token == self.adapter.special.im_end else "control"
                    break
                ids.append(token)
                self._feed(session, [token])
        finally:
            close = getattr(session, "close", None)  # an engine stream behind the fork is released
            if close is not None:
                close()
        return self.adapter.detokenize(ids), end

    def _correction_due(self, token: int) -> bool:
        """With a correction waiting, whether the final call ends after ``token`` (accepted, a speech id): its
        characters end a sentence ("spill" when text follows in the same token), or it is the
        ``FINISH_TOKENS``-th final token since the check without one ("forced_cap")."""
        c = self.correction
        if c is None or c["how"] is not None:
            return False
        new = c["scan"].decode(self.vocab.token_bytes([token]))
        cut = sentence_end(new, c["last"])
        c["last"], c["tokens"] = (c["last"] + new)[-1:], c["tokens"] + 1
        if cut >= 0:
            c["how"] = "spill" if new[cut:].strip() else "sentence"
        elif c["tokens"] >= FINISH_TOKENS:
            c["how"] = "forced_cap"
        return c["how"] is not None

    def _correction_ids(self) -> list[int]:
        """The waiting correction's ids (after a dash unless it follows a sentence end; English text is spaced
        from what precedes it); [] when the continuation budget cannot hold them and a turn end."""
        c = self.correction
        forced = c["how"] not in ("sentence", "spill")
        if self.said_check.get("language") == "en":
            sep = " — " if forced else "" if c["last"].isspace() else " "
        else:
            sep = "——" if forced else ""
        ids = self.vocab.safe_ids(sep + c["text"])
        return ids if len(ids) + 1 <= self.config.policy.max_continuation_tokens - self.continuation_tokens else []

    def _skip_correction(self) -> None:
        """The turn ends with a correction still waiting: the budget could not hold it."""
        if self.correction is not None:
            self.said_check["inserted"], self.correction = "budget_skip", None

    def _correction_call(self, kind: str, new: int):
        """Speak the waiting correction now: its ids go to the speaker as model tokens would (after a dash
        when forced); ``_finish`` counts, re-syncs and releases them. None when the budget cannot hold it."""
        ids = self._correction_ids()
        if not ids:
            self._skip_correction()
            return None
        c, self.correction = self.correction, None
        rec = self.said_check
        call = self._call(kind, "correction", self.speaker, "", 0, len(ids), False, self.answer, "", new)
        self.answer.seal()  # the answer so far ends here: no open formula, bold or held suffix takes the correction
        self._release(call, drain=True)  # its tail leaves first (unless nothing in it can be said alone)
        rec |= {"inserted": c["how"], "call": call.id, "emit": call.chunks, "pos": len(self.committed),
                "lead": self.committed[self.sent:]}  # emit ``emit`` of the call: ``lead``, then the correction
        self._feed(self.speaker, ids)
        call.ids += ids
        self.since_ids += ids
        self.answer.push_ids(ids)
        self.answer.seal()  # the correction leaves whole
        call.done = True
        self._finish(call)
        return call
