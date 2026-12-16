"""Realtime1-Mini behind an SGLang native ``/generate`` inference engine: sessions whose next
tokens come from engine-side streams instead of local forwards.

A ``RemoteSession`` holds its context as token ids plus the log-mel features of every audio run
in it (an audio run is a ``<|audio_pad|>`` run of ``get_feat_extract_output_lengths(frames)``
ids; the engine encodes the mels). ``feed`` only appends. The first ``choose`` after the context
changed starts one streamed generation from the whole context (greedy, or the engine's sampling
at ``temperature``); later ``choose`` calls read that stream ahead. While every id fed is the id
the stream produced at that position the stream stays valid, so a session that only takes what
it chose (Formulation, a final continuation) costs one engine request; feeding anything else (a
fork's note, the answer so far, a restored snapshot) aborts it and the next ``choose`` starts
over from the new context. Forks and snapshots copy the id list only. ``close`` aborts the
stream (engine resources are released at once).

The engine applies no per-request token mask and returns no alternatives: ``choose`` returns
what the stream produced, and the caller decides what a banned id means (``DualTurn._choose``).
Every stream stops at the turn end and ``</think>``; a stream cut at ``max_new_tokens`` is
continued by a new one from the context. A request the engine aborts is an error.

The adapter does text and audio front end only (tokenizer from the checkpoint, causal log-mel
like the local runtime); it has no cache and no forward. Engine streams run on reader threads;
everything else is called from one thread (the dual engine's worker).
"""

from __future__ import annotations

import base64
import json
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Sequence

import requests
import torch

from tws.model.adapter import AudioStream, ModelAdapter, Piece, SpecialTokens, TextPiece
from tws.model.audio import HOP, SAMPLE_RATE, CausalLogMel, get_feat_extract_output_lengths


def audio_ids(frames: int) -> int:
    return int(get_feat_extract_output_lengths(frames))


class CheckpointText:
    """Tokenizer and special ids of a checkpoint or Hugging Face repo, without loading weights."""

    def __init__(self, checkpoint: str) -> None:
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        cfg_path = Path(checkpoint) / "config.json"
        if not cfg_path.is_file():
            from huggingface_hub import hf_hub_download

            cfg_path = Path(hf_hub_download(checkpoint, "config.json"))
        config = json.loads(cfg_path.read_text())
        text = config.get("text_config", config)
        self.vocab_size, self.hidden_size = text["vocab_size"], text["hidden_size"]
        ids = self.tokenizer.convert_tokens_to_ids
        self.special = SpecialTokens(ids("<|im_start|>"), ids("<|im_end|>"), ids("<think>"), ids("</think>"),
                                     ids("<|audio_start|>"), ids("<|audio_pad|>"), ids("<|audio_end|>"))
        self.unused_ids = range(len(self.tokenizer), self.vocab_size)

    def tokenize(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def detokenize(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


class MelStream(AudioStream):
    """Causal log-mel frames [k, n_mels] (time first), so pieces concatenate along time."""

    sample_rate = SAMPLE_RATE

    def __init__(self) -> None:
        self.mel = CausalLogMel()

    @property
    def patches_per_second(self) -> float:
        return SAMPLE_RATE / HOP  # mel frames, not patches

    def push(self, waveform: torch.Tensor) -> torch.Tensor:
        return self.mel.push(waveform).T.contiguous()

    def flush(self) -> torch.Tensor:
        return self.mel.flush().T.contiguous()


class Stream:
    """One streamed ``/generate`` request; ids arrive on a reader thread."""

    def __init__(self, adapter: "RemoteAdapter", ids: list[int], audio: list[torch.Tensor], temperature: float,
                 max_new_tokens: int | None = None) -> None:
        self.adapter, self.rid = adapter, f"tws-{uuid.uuid4().hex}"
        self.ids: list[int] = []
        self.finished = False
        self.ended_at: float | None = None  # time.monotonic() when the engine's stream ended (or failed)
        self.length_cut = False  # ended at max_new_tokens: the context may continue in a new stream
        self.error: str | None = None
        self.aborted = False
        self.cond = threading.Condition()
        payload = {"rid": self.rid, "input_ids": ids, "stream": True,
                   "sampling_params": {"max_new_tokens": max_new_tokens or adapter.max_new_tokens,
                                       "temperature": float(temperature),
                                       "stop_token_ids": [adapter.special.im_end, adapter.special.think_close]}}
        if audio:
            payload["audio_features"] = [
                {"shape": list(f.shape), "dtype": "float32",
                 "data": base64.b64encode(f.float().contiguous().numpy().tobytes()).decode()} for f in audio]
        adapter.streams_started += 1
        self.thread = threading.Thread(target=self._read, args=(payload,), daemon=True)
        self.thread.start()

    def _read(self, payload: dict) -> None:
        try:
            if self.aborted:
                return
            with requests.post(self.adapter.url + "/generate", json=payload, stream=True,
                               timeout=self.adapter.timeout) as r:
                r.raise_for_status()
                for line in r.iter_lines(chunk_size=None):
                    if self.aborted:  # an abort sent before the engine knew the rid is resent now
                        self._post_abort()
                        break
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    d = json.loads(line[6:])
                    if "error" in d:
                        raise RuntimeError(str(d["error"])[:500])
                    finish = (d.get("meta_info") or {}).get("finish_reason") or {}
                    if finish.get("type") == "abort" and not self.aborted:
                        raise RuntimeError(f"engine aborted the request: {str(finish)[:500]}")
                    with self.cond:
                        self.ids += d.get("output_ids") or []
                        self.length_cut = finish.get("type") == "length"
                        self.cond.notify_all()
        except Exception as e:  # reported to the reader of the stream
            if not self.aborted:
                self.error = f"{type(e).__name__}: {e}"
        finally:
            with self.cond:
                self.finished, self.ended_at = True, time.monotonic()
                self.cond.notify_all()

    def get(self, i: int, check: Callable[[], None]) -> int | None:
        """Id ``i`` of the stream, waiting for it; None if the stream ended before it (see
        ``length_cut`` for why)."""
        with self.cond:
            while len(self.ids) <= i and not self.finished:
                self.cond.wait(0.005)
                check()
            if self.error:
                raise RuntimeError(f"engine stream failed: {self.error}")
            return self.ids[i] if i < len(self.ids) else None

    def abort(self) -> None:
        """Stop the request by rid; the engine ends its stream and the reader closes the
        connection itself (closing it from here would wait on the reader's lock). If the engine
        has not seen the rid yet, the reader resends the abort at the first chunk."""
        if self.aborted:
            return
        self.aborted = True
        if not self.finished:
            self._post_abort()

    def _post_abort(self) -> None:
        try:
            requests.post(self.adapter.url + "/abort_request", json={"rid": self.rid}, timeout=5)
        except requests.RequestException:
            pass


class RemoteSession:
    """Session API of ``runtime.session.Session`` over engine streams (see the module docstring)."""

    def __init__(self, adapter: "RemoteAdapter", ids: list[int] | None = None,
                 audio: list[torch.Tensor] | None = None) -> None:
        self.adapter = adapter
        self.ids: list[int] = list(ids or [])
        self.audio: list[torch.Tensor] = list(audio or [])  # [n_mels, frames] per audio run, in order
        self.stream: Stream | None = None
        self.base = 0  # context length when the stream started

    # ---- context
    @property
    def length(self) -> int:
        return len(self.ids)

    def feed(self, pieces: Sequence[Piece]) -> None:
        for piece in pieces:
            if isinstance(piece, TextPiece):
                self._append(piece.ids)
            elif piece.embeds.shape[0]:
                frames = piece.embeds.T.contiguous()  # MelStream output: [frames, n_mels]
                self._invalidate()
                self.audio.append(frames)
                self.ids += [self.adapter.special.audio_pad] * audio_ids(frames.shape[1])

    def feed_text(self, text: str) -> None:
        self._append(self.adapter.tokenize(text))

    def feed_ids(self, ids: Sequence[int]) -> None:
        self._append(list(ids))

    def _append(self, ids: list[int]) -> None:
        for token in ids:
            s = self.stream
            if s is not None and not (len(self.ids) - self.base < len(s.ids) and s.ids[len(self.ids) - self.base] == token):
                self._invalidate()  # not what the stream produced (or not produced yet)
            self.ids.append(token)

    def _invalidate(self) -> None:
        if self.stream is not None:
            self.stream.abort()
            self.adapter.restarts += 1
            self.stream = None

    def token_ids(self) -> list[int]:
        return list(self.ids)

    # ---- decoding
    def choose(self, temperature: float, check: Callable[[], None] = lambda: None) -> int:
        """The next id of this context (not fed); the turn end if the stream ended without one."""
        while True:
            if self.stream is None:
                self.stream, self.base = Stream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
            token = self.stream.get(len(self.ids) - self.base, check)
            if token is not None or not self.stream.length_cut:
                return self.adapter.special.im_end if token is None else token
            if not self.stream.ids:  # cut at the length cap with nothing generated: no progress
                raise RuntimeError("engine stream ended at its length cap without a token")
            self.stream = None  # the engine's length cap, not the model: go on from the context
            check()

    def once(self, check: Callable[[], None] = lambda: None) -> int | None:
        """The next id of this context from a one-token greedy request of its own (the session
        is not changed); None if the request ended without one (a stop id)."""
        stream = Stream(self.adapter, list(self.ids), list(self.audio), 0.0, max_new_tokens=1)
        try:
            return stream.get(0, check)
        except BaseException:  # cancelled while waiting: release the request
            stream.abort()
            raise

    def ready(self) -> int:
        """Ids the stream has delivered beyond this context, now (no waiting, no new request)."""
        s = self.stream
        if s is None:
            return 0
        with s.cond:
            return max(0, len(s.ids) - (len(self.ids) - self.base))

    def pump(self, temperature: float, check: Callable[[], None] = lambda: None) -> bool:
        """Non-blockingly ensure a stream is running: start one if absent, or continue one cut at ``max_new_tokens``."""
        s = self.stream
        if s is not None:
            with s.cond:
                if not (s.finished and len(self.ids) - self.base >= len(s.ids)):
                    return False
                error, cut, empty = s.error, s.length_cut, not s.ids
            if error:
                raise RuntimeError(f"engine stream failed: {error}")
            if not cut:
                return False
            if empty:
                raise RuntimeError("engine stream ended at its length cap without a token")
        check()
        self.stream, self.base = Stream(self.adapter, self.ids, self.audio, temperature), len(self.ids)
        return True

    def close(self) -> None:
        if self.stream is not None:
            self.stream.abort()
            self.stream = None

    # ---- copies (ids only; the stream stays with this session)
    def fork(self) -> "RemoteSession":
        return RemoteSession(self.adapter, self.ids, self.audio)

    def snapshot(self) -> "RemoteSession":
        return self.fork()

    def restore(self, snap: "RemoteSession") -> None:
        self._invalidate()
        self.ids, self.audio = list(snap.ids), list(snap.audio)

    def clone(self) -> "RemoteSession":
        return self.fork()


class RemoteAdapter(ModelAdapter):
    """Text and audio front end of ``text`` (``CheckpointText``, or a mock adapter in smokes) with
    decoding on the engine at ``url``; sessions only (``new_session``), no cache or forward."""

    def __init__(self, url: str, text, max_new_tokens: int = 2048, timeout: float = 600.0) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.url, self.text, self.max_new_tokens, self.timeout = url.rstrip("/"), text, max_new_tokens, timeout
        self.special, self.vocab_size = text.special, text.vocab_size
        self.hidden_size = getattr(text, "hidden_size", 0)
        self.tokenizer = getattr(text, "tokenizer", None)  # answer.Vocab reads the byte table from it
        self.token_to_id = getattr(text, "token_to_id", {})  # the mock's registered tokens
        self.unused_ids = getattr(text, "unused_ids", ())
        self.streams_started = self.restarts = 0

    @classmethod
    def connect(cls, url: str, checkpoint: str, **kw) -> "RemoteAdapter":
        return cls(url, CheckpointText(checkpoint), **kw)

    def tokenize(self, text: str) -> list[int]:
        return self.text.tokenize(text)

    def detokenize(self, ids: Sequence[int]) -> str:
        return self.text.detokenize(ids)

    def new_session(self) -> RemoteSession:
        return RemoteSession(self)

    def audio_stream(self) -> MelStream:
        return MelStream()

    def stats(self) -> dict:
        return {"streams": self.streams_started, "restarts": self.restarts}

    def _local_only(self, *_args, **_kwargs):
        raise NotImplementedError("engine-backed adapter: decode through new_session(), no local cache or forward")

    new_cache = copy_cache = cache_length = extend = full_logits = register_tokens = save = _local_only

