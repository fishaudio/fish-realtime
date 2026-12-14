"""From decoded turn tokens to the events a voice agent acts on.

The model repository's decode chain gives one valid turn token per 320 ms chunk. An agent needs a little more: when the turn
that just started began, and what to do with tokens that mean something else depending on whether the agent is talking.
"""
from __future__ import annotations

SHORT = {"<|background_user_silent|>": "silent", "<|background_user_speak|>": "speak",
         "<|background_third_party|>": "third_party", "<|user_turn_taken|>": "taken", "<|user_backchannel|>": "backchannel",
         "<|user_turn_end_eager|>": "eager", "<|user_turn_resumed|>": "resumed", "<|user_turn_end|>": "turn_end"}
VOICE = ("speak", "taken", "backchannel", "resumed")            # the caller is speaking in this chunk
TRIGGER = {"eager_confirm_turn_end": "derived", "silence_timeout_turn_end": "timeout"}      # else the model said so
CHUNK_MS = 320
TIMEOUT_CHUNKS = 6


class TurnEvents:
    """The turns of one call. ``step`` takes the decoded token of chunk ``k`` and returns the events of this chunk."""

    def __init__(self):
        self.open = self.eager = False              # a turn is open; its end has been announced but not confirmed
        self.silent = 0                             # chunks without speech
        self.speech: int | None = None              # first chunk of the speech going on now ...
        self.last_speech: int | None = None         # ... and of the latest speech since the last turn ended
        self.last_end = -1

    def step(self, k: int, token: str, rule: str | None, playing: bool) -> list[dict]:
        events: list[dict] = []
        if token in VOICE:
            self.speech = k if self.speech is None else self.speech
            self.last_speech, self.silent = self.speech, 0
        else:
            self.speech, self.silent = None, self.silent + 1

        how = None
        if not self.open:
            if token == "taken":
                how = "taken"
            elif token == "backchannel" and not playing:
                how = "recovered_bc"                # "mm-hm" to an agent that is not talking takes the turn
            elif token in ("eager", "resumed", "turn_end") and self.last_speech is not None:
                how = "recovered"                   # the beginning of the turn was missed: it began with the latest speech
        if how is not None:
            self.open = True
            events.append({"type": "turn_start", "start_ms": max(self.last_speech, self.last_end + 1) * CHUNK_MS, "how": how})

        if self.open:
            if token == "eager" and not self.eager:
                self.eager = True
                events.append({"type": "eager"})
            elif token == "resumed" and self.eager:
                self.eager = False
                events.append({"type": "resumed", "how": "model"})
            elif token == "turn_end":
                events.append(self._end(k, TRIGGER.get(rule, "model")))
            elif not self.eager and self.silent >= TIMEOUT_CHUNKS:
                events.append(self._end(k, "timeout"))          # a turn the decode chain does not know of (recovered_bc)
        return events

    def _end(self, k: int, trigger: str) -> dict:
        self.open = self.eager = False
        self.silent, self.last_end = 0, k
        self.speech = self.last_speech = None
        return {"type": "turn_end", "trigger": trigger}

    def context_reset(self, reason: str, chunks: int) -> dict:
        """The model's context was restarted after this chunk; an open turn goes on."""
        if not self.open:
            self.last_speech = None
        return {"type": "context_reset", "reason": reason, "ctx_ticks": chunks}
