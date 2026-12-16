"""Listen ahead: encode and prefill the user's audio while the user is still speaking.

Once the user starts speaking and no answer is active, the worker prefills the settled
history plus the opening of the user turn. Chunks are queued as they arrive (no model call)
and encoded and prefilled together whenever the worker is idle (``catch_up``: one encoder
pass and one forward for everything queued), so a slow pass never builds up a backlog. When
a command is already waiting after the encoder pass (a turn starts), the new patches are
kept for ``finish`` instead of being fed, so the turn does not wait for that forward.

At the turn end (``finish``) the chunks queued since, and the encoder's flush, take one
encoder pass; the patches not fed yet, the turn's closing tokens and the caller's tail (the
opening of the assistant's think block) take one forward. So the first model call no longer
waits for the whole utterance to be encoded and prefilled. Each user turn's patches are kept
in ``encoded`` so later turns do not encode it again.

The pieces are the ones ``render_context`` builds (only the audio is split into several
pieces, which the adapter embeds identically), so the model input does not change. A
listener is used only when it was built on exactly the turns and chunks of the turn that
starts; otherwise the turn renders its context from scratch as before.
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

from tws.dual.turn import ASSISTANT_OPEN, USER_OPEN, render_turns
from tws.model.adapter import AudioPiece, ModelAdapter, TextPiece
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn
from tws.runtime.session import Session


def push_and_flush(stream, audio: torch.Tensor) -> torch.Tensor:
    """The stream's remaining patches for ``audio`` plus its flush: one encoder pass when the
    stream exposes its log-mel front end (``FishOmniAudioStream``), else push then flush."""
    if hasattr(stream, "push_frames"):
        frames = torch.cat([stream.mel.push(audio), stream.mel.flush()], dim=1)
        return stream.push_frames(frames, done=True)
    return torch.cat([stream.push(audio), stream.flush()])


class Listener:
    def __init__(self, adapter: ModelAdapter, key: int, history: Sequence[Turn], system_prompt: str,
                 encoded: dict | None = None) -> None:
        self.adapter, self.key, self.encoded = adapter, key, encoded
        self.prefix = [id(t) for t in history]  # the settled turns the cache was built on
        self.turns = list(history)  # keeps those objects alive, so their ids stay unique
        self.session = Session(adapter)
        self.session.feed(render_turns(adapter, history, system_prompt, encoded=encoded)
                          + [TextPiece(adapter.tokenize(USER_OPEN)), TextPiece([adapter.special.audio_start])])
        self.stream = adapter.audio_stream()
        self.chunks: list[UserChunk] = []
        self.pending: list[UserChunk] = []  # heard, not encoded yet
        self.patches: list[torch.Tensor] = []  # every patch of the turn so far
        self.unfed: list[torch.Tensor] = []  # encoded, not in the cache yet

    def hear(self, chunk: UserChunk) -> None:
        """Queue a chunk (no model call)."""
        self.chunks.append(chunk)
        self.pending.append(chunk)

    def _take_pending(self) -> torch.Tensor:
        audio = torch.cat([torch.as_tensor(c.samples).flatten() for c in self.pending]) if self.pending \
            else torch.zeros(0)
        self.pending = []
        return audio

    def _keep(self, patches: torch.Tensor) -> None:
        if len(patches):
            self.patches.append(patches)
            self.unfed.append(patches)

    def catch_up(self, busy: Callable[[], bool] = lambda: False) -> None:
        """Encode every queued chunk in one encoder pass and prefill the patches in one forward,
        unless ``busy()`` says a command is waiting by then (the patches wait for ``finish``)."""
        if not self.pending:
            return
        self._keep(self.stream.push(self._take_pending()))
        if self.unfed and not busy():
            self.session.feed([AudioPiece(torch.cat(self.unfed))])
            self.unfed = []

    def matches(self, key: int, history: Sequence[Turn]) -> bool:
        """Built for this generation, on these earlier turns, from this user turn's chunks."""
        if key != self.key or not history or [id(t) for t in history[:-1]] != self.prefix:
            return False
        audio = [c for c in history[-1].audio if c.samples is not None]
        return len(audio) == len(self.chunks) and all(a is b for a, b in zip(audio, self.chunks))

    def finish(self, user: Turn, check: Callable[[], None], tail: Sequence[int] = ()) -> Session:
        """Encode the rest with the encoder's flush (one pass), then feed the unfed patches,
        the turn's closing tokens and ``tail`` (one forward); the session then ends where
        ``render_context`` plus ``tail`` ends."""
        audio = self._take_pending()
        check()
        self._keep(push_and_flush(self.stream, audio))
        check()
        if self.encoded is not None and self.patches:
            self.encoded[id(user)] = (user, torch.cat(self.patches))
        pieces = [AudioPiece(torch.cat(self.unfed))] if self.unfed else []
        self.unfed = []
        pieces += [TextPiece([self.adapter.special.audio_end]),
                   TextPiece(self.adapter.tokenize(user.text + "<|im_end|>\n")),
                   TextPiece(self.adapter.tokenize(ASSISTANT_OPEN))]
        if tail:
            pieces.append(TextPiece(list(tail)))
        self.session.feed(pieces)
        check()
        return self.session
