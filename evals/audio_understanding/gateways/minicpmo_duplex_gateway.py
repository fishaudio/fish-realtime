"""MiniCPM-o 4.5 / Realtime-Venus-Audio full-duplex evaluation gateway (OpenAI chat-completions face).

MiniCPM-o 4.5 (openbmb/MiniCPM-o-4_5) and Realtime-Venus-Audio (inclusionAI/Realtime-Venus, a lightly
modified MiniCPM-o 4.5) share one duplex API: the model consumes one-second input units and, after
each, either listens (<|listen|>) or speaks a chunk of text (<|speak|> ... <|chunk_eos|>). This gateway
plays each chat request through one fresh duplex session of the checkpoint's own implementation
(model.as_duplex(generate_audio=False): prepare / streaming_prefill / streaming_generate), so fish-rt-eval's
openai_chat client (an HTTP backend) can drive it. Speech synthesis is off; it runs after the text is chosen
and does not change it.

How a request is played (the protocol of sage_interaction_gateway.py, plain mode):

* User audio is fed in one-second units while the model is forced to listen
  (force_listen_count), so it cannot answer part of a clip.
* An assistant text turn in the history (AudioMC) is written verbatim as the model's own speech
  units: <|speak|> + up to 18 tokens + <|chunk_eos|>, the last unit ending in <|turn_eos|>, each after
  one silent input unit.
* Text in a user turn (the MMAU, MMAR, MMSU question) goes into the first unit after the turn's audio,
  together with that unit's silent audio, in one streaming_prefill call ("mixed mode", as the Venus
  offline script feeds its prompt with the last chunk). The two checkpoints differ here and each keeps
  its own behaviour: MiniCPM-o 4.5 takes that unit's listen/speak decision from the audio and reads the
  text for the next units; Venus takes it after the text (its modeling change, "so injected text can
  trigger this second's speak, matching the training format").
* An audio-only final turn (Big Bench Audio, AudioMC) gets free silent units; if the model stays
  silent for --auto-wait-units, "Please answer the question." is given as text.
* Decoding is greedy (the model's own decoder, its default text repetition penalty 1.05).
* Venus can also emit <delegate> (background delegation). Plain mode measures the model alone, so
  <delegate> is masked; how often it had the highest score is logged. MiniCPM-o 4.5 has no delegate
  token.
* Delegation mode (opt-in, Venus only): a request whose model ends in "+delegate", sent to a worker
  started with --backend-url, runs with <delegate> unmasked (DuplexSession.run_delegate). The
  protocol is the official Realtime-Venus-Harness one (github.com/inclusionAI/Realtime-Venus,
  harness/core/venus.py and demos/model/adapter.py): the model writes <delegate>QUERY</delegate>
  inside its speech (a generated <|turn_eos|> also closes the span); the query goes to the backend
  (the same DeepSeek-V4.1-Flash backend and settings as the other delegation runs), and the result
  comes back as one text-only prefill unit "<backend>RESULT</backend>", after the model's current
  turn has ended, once the call's duration has passed as silent listening units. The answer is what
  the model says after the latest result (as in the Sage delegation-mode gateway). As in plain mode,
  speech in a unit that ends <|turn_eos|><|listen|> is not part of the answer: the checkpoint's own
  streaming_generate returns such a unit as listening, without its text or audio.
* System prompt: the checkpoints' default duplex prompt, "Streaming Omni Conversation." (the
  request's system message, if any, is ignored and counted). No reference voice.

The answer is the text spoken after the final user turn, up to <|turn_eos|> (or until the model
falls silent after speaking).

* A speaking unit whose text decodes to nothing, before any text has been spoken, counts as silence
  (empty_speak_units in the stats): the gateway keeps listening, gives the spoken triggers, and if no
  text follows the request ends in "no answer" (Venus does this on hundreds of MMSU items); the rule is the same
  for both checkpoints.

    python minicpmo_duplex_gateway.py worker --checkpoint DIR --model-kind minicpmo --port 19710
    python minicpmo_duplex_gateway.py proxy --workers http://h:19710,http://h:19711 --port 19700
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import subprocess
import threading
import time
import uuid
from typing import Any

LOG = logging.getLogger("minicpmo_gateway")
SR = 16000
UNIT = SR  # one-second input units (CHUNK_MS 1000; the first unit is padded to 1035 ms by the model)
SPEAK_TOKENS_PER_UNIT = 18  # max_new_speak_tokens_per_chunk 20 = action + 18 text + chunk_eos
WORDS_PER_UNIT = 3  # the models speak ~2.7 words per one-second unit
TRIGGER = "Please answer the question."
SYSTEM_PROMPT = "Streaming Omni Conversation."
MODEL_IDS = {"minicpmo": "minicpm-o-4.5", "venus": "realtime-venus-audio"}

# Delegation mode. The backend prompt is the one the Sage-Interaction gateway sends (its demo's backend
# prompt, same {"type":"delegate","task_id","query"} envelope), with the frontend's name left out.
BACKEND_PROMPT = """You are the specialist behind a real-time voice assistant.
The assistant listens, delegates difficult tasks, and speaks your result. Solve the
task in the incoming JSON: {"type":"delegate","task_id":"...","query":"..."}.

Return exactly one JSON object: {"content":"FINAL ANSWER"}.
content is spoken aloud. Give the conclusion FIRST in ONE short sentence,
at most {MAX_CHARS} characters total. For math, give the final value; add a
single short reason only if it fits. Check the calculation in your private
reasoning first; never put that reasoning or a derivation inside content.
Use the query's language and speakable wording. No Markdown or action tokens.
Example: {"content":"Condensation is water vapor turning into liquid."}

You have no external tools, live data, or action executor. If essential data is
missing, briefly ask for it. Do not invent facts or claim to have executed actions."""
# The official harness's reserved markers (harness/core/venus.py VENUS_PROTOCOL_TOKENS).
VENUS_PROTOCOL_TOKENS = ("<|speak|>", "<|listen|>", "<|turn_eos|>", "<|chunk_eos|>", "<unit>", "</unit>",
                         "<image>", "</image>", "<delegate>", "</delegate>", "<backend>", "</backend>")


def backend_text(content: str) -> str:
    """The prefill text for one result, as the official VenusOmniDelegateBridge.backend_text builds it:
    reserved markers removed (repeatedly), then wrapped in one <backend> block."""
    safe = content
    while True:
        cleaned = safe
        for token in VENUS_PROTOCOL_TOKENS:
            cleaned = cleaned.replace(token, "")
        if cleaned == safe:
            break
        safe = cleaned
    return "<backend>{}</backend>".format(safe.strip())


class DelegateTracker:
    """Splits the model's generated token ids into visible speech and private <delegate> queries, as the
    official VenusOmniDelegateBridge.feed does: a span opens at <delegate> and closes at </delegate> or a
    generated <|turn_eos|>; chunk boundaries inside a span are skipped; any other protocol token inside
    it, or a nested <delegate>, makes the span invalid (no query). A span can run over several units."""

    def __init__(self, ids: dict[str, int]) -> None:
        self.open_id, self.close_id, self.turn_eos = ids["<delegate>"], ids["</delegate>"], ids["<|turn_eos|>"]
        self.boundary = {ids[t] for t in ("<|speak|>", "<|chunk_eos|>", "<unit>", "</unit>")}
        self.protocol = {ids[t] for t in VENUS_PROTOCOL_TOKENS if t not in ("<delegate>", "</delegate>")}
        self.inside = False
        self.invalid = False
        self.body: list[int] = []
        self.first_dropped = 0

    def feed(self, token_ids: list[int], unvoiced_first: bool = False) -> tuple[list[int], list[list[int]], bool, int]:
        """(visible ids, closed query bodies, whether a delegate token was seen, invalid spans closed).
        unvoiced_first: token_ids is one unit's generated ids and its first one (j=0) is never voiced, as in the
        model's streaming_generate (text and TTS keep only j >= 1): it still opens or closes a span, or joins a
        query body, but is not visible speech (self.first_dropped counts it)."""
        visible: list[int] = []
        queries: list[list[int]] = []
        saw = self.inside
        invalid = 0
        for j, token in enumerate(token_ids):
            if token == self.open_id:
                saw = True
                if self.inside:  # nested: the whole span is malformed
                    self.invalid, self.body = True, []
                    continue
                self.inside, self.invalid, self.body = True, False, []
                continue
            if token in (self.close_id, self.turn_eos) and self.inside:
                saw = True
                if self.invalid:
                    invalid += 1
                else:
                    queries.append(self.body)
                self.inside, self.invalid, self.body = False, False, []
                continue
            if token == self.close_id:  # a stray closing token is never speech
                saw = True
                continue
            if self.inside:
                if token in self.boundary:
                    continue
                if token in self.protocol:
                    self.invalid, self.body = True, []
                elif not self.invalid:
                    self.body.append(token)
            elif unvoiced_first and j == 0:
                self.first_dropped += token not in self.protocol and token not in self.boundary  # a text token
            else:
                visible.append(token)
        return visible, queries, saw, invalid

    def abandon(self) -> bool:
        """The model stopped speaking with a span still open: discarded, as the harness does at a turn's end."""
        was = self.inside
        self.inside, self.invalid, self.body = False, False, []
        return was


def ask_backend(cfg: dict, task_id: str, query: str, post=None) -> tuple[str, dict]:
    """The spoken result of one delegated query and its stats. Three attempts, then RuntimeError (the
    session fails with a 5xx instead of being scored without the result). After all passes, an item still failing
    this way counts as follows: a backend give-up is an
    infrastructure failure (retried; blocks publishing if it never clears) only for transport or provider failures
    (network errors, provider 5xx, timeouts with no completion); a response the provider completed with
    finish_reason=length and no final answer on every attempt is the delegated system's own behaviour under the
    shared delegation-mode limits, so an item still ending that way after all passes counts as delegation_not_delivered
    (no answer)."""
    import httpx

    post = post or httpx.post
    request = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": BACKEND_PROMPT.replace("{MAX_CHARS}", str(cfg["max_chars"]))},
            {"role": "user", "content": json.dumps({"type": "delegate", "task_id": task_id, "query": query},
                                                   ensure_ascii=False)},
        ],
        "max_tokens": cfg["max_tokens"], "temperature": 0.3, **cfg.get("extra", {}),
    }
    errors = []
    for attempt in range(3):
        started = time.monotonic()
        try:
            response = post(cfg["url"].rstrip("/") + "/chat/completions", json=request,
                            headers={"Authorization": "Bearer " + cfg["key"]}, timeout=cfg["timeout_s"])
            response.raise_for_status()
            choice = response.json()["choices"][0]
            raw = (choice["message"].get("content") or "").strip()
            if choice.get("finish_reason") == "length" or not raw:
                raise ValueError(f"no final answer (finish_reason={choice.get('finish_reason')})")
            try:
                content, form = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["content"], "json"
            except (ValueError, KeyError, TypeError):
                content, form = raw, "raw_text"  # the answer is still the backend's text
            content = ("" if content is None else str(content)).strip()[:cfg["max_chars"]]  # JSON null = no answer
            if not content:
                raise ValueError("empty content")
            return content, {"query": query[:300], "content": content, "format": form, "attempts": attempt + 1,
                             "call_seconds": round(time.monotonic() - started, 3)}
        except Exception as exc:  # noqa: BLE001 - retried, then reported
            message = f"{type(exc).__name__}: {exc}"
            if cfg.get("key"):
                message = message.replace(cfg["key"], "<key>")  # redact before truncating
            errors.append(message[:200])
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"delegation backend failed: {errors}")


def _cjk(ch: str) -> bool:
    return "\u3000" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" or "\uff00" <= ch <= "\uffef"


def join_units(parts: list[str]) -> str:
    """Join per-unit texts. Each unit's text is tokenized on its own (no leading space), as in the models'
    training data, so English units are joined with a space."""
    out = ""
    for part in parts:
        if not part.strip():
            continue
        if out and not part[0].isspace() and not out[-1].isspace() and not _cjk(out[-1]) and not _cjk(part[0]) \
                and part[0] not in ",.!?;:)]}%":
            out += " "
        out += part
    return out.strip()


def decode_audio(url: str, ffmpeg: str) -> "Any":
    import numpy as np

    if not url.startswith("data:") or ";base64," not in url:
        raise ValueError("audio_url must be a base64 data URL")
    raw = base64.b64decode(url.split(";base64,", 1)[1])
    out = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
        input=raw, capture_output=True,
    )
    if out.returncode != 0 or not out.stdout:
        raise ValueError(f"ffmpeg could not decode audio: {out.stderr.decode(errors='replace')[:200]}")
    return np.frombuffer(out.stdout, dtype="<f4").copy()


def parse_turns(messages: list[dict], ffmpeg: str) -> tuple[str | None, list[dict]]:
    system = None
    turns = []
    for message in messages:
        role = message.get("role")
        content = message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        texts, audio = [], None
        for part in parts:
            if part.get("type") == "text" and part.get("text"):
                texts.append(part["text"])
            elif part.get("type") in ("audio_url", "input_audio"):
                if audio is not None:
                    raise ValueError("one audio clip per message is supported")
                url = part["audio_url"]["url"] if part.get("type") == "audio_url" else (
                    f"data:audio/{part['input_audio'].get('format', 'wav')};base64,{part['input_audio']['data']}")
                audio = decode_audio(url, ffmpeg)
        text = "\n".join(texts) or None
        if role == "system":
            system = text
            continue
        if role not in ("user", "assistant"):
            raise ValueError(f"unsupported role {role!r}")
        if role == "assistant" and audio is not None:
            raise ValueError("assistant audio turns are not supported")
        if audio is None and text is None:
            raise ValueError(f"empty {role} turn")
        turns.append({"role": role, "audio": audio, "text": text})
    if not turns or turns[-1]["role"] != "user":
        raise ValueError("the conversation must end with a user turn")
    return system, turns


class DuplexSession:
    """One loaded checkpoint; sessions run one at a time."""

    def __init__(self, checkpoint: str, model_kind: str, auto_wait_units: int, max_answer_units: int,
                 max_triggers: int, post_answer_wait_units: int = 0, backend: dict | None = None) -> None:
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.kind = model_kind
        # Delegation mode only: the delegation backend (None keeps <delegate> masked, the default).
        self.backend = backend
        self.delegate_enabled = False
        base = AutoModel.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True, attn_implementation="sdpa",
            torch_dtype=torch.bfloat16, init_vision=False, init_audio=True, init_tts=True,
        ).eval().to("cuda:0")
        self.base = base
        self.duplex = base.as_duplex(generate_audio=False)
        self.tok = self.duplex.tokenizer
        self.ids = {name: int(self.tok.convert_tokens_to_ids(f"<|{name}|>"))
                    for name in ("listen", "speak", "turn_eos", "chunk_eos")}
        self.unit_end = int(self.tok.convert_tokens_to_ids("</unit>"))
        delegate = self.tok.convert_tokens_to_ids("<delegate>")
        unk = self.tok.unk_token_id
        self.delegate_id = int(delegate) if delegate is not None and delegate != unk and model_kind == "venus" else None
        self.delegate_top = False
        self._mask_delegate()
        self.auto_wait_units = auto_wait_units
        self.max_answer_units = max_answer_units
        self.max_triggers = max_triggers
        # Experiment only (default 0 = the evaluation protocol): after the answer turn, keep feeding silence for up
        # to this many units and append any further speech (does the model continue after a first sentence?).
        self.post_answer_wait_units = post_answer_wait_units
        self.last_failed: dict | None = None  # stats of the last failed session, for the stats log
        self.lock = threading.Lock()

    def _mask_delegate(self) -> None:
        if self.delegate_id is None:
            return
        decoder = self.duplex.decoder
        native = decoder.decode
        delegate = self.delegate_id

        def decode(*args, **kwargs):
            logits = kwargs["logits"] if "logits" in kwargs else args[0]
            self.delegate_top = self.delegate_top or int(self.torch.argmax(logits[0]).item()) == delegate
            if self.delegate_enabled:  # delegation mode (run_delegate): the model's own choice
                return native(*args, **kwargs)
            logits = logits.clone()
            logits[..., delegate] = float("-inf")
            if "logits" in kwargs:
                kwargs["logits"] = logits
            else:
                args = (logits, *args[1:])
            return native(*args, **kwargs)

        decoder.decode = decode

    # -- one session -----------------------------------------------------
    def _begin(self) -> None:
        self.base.audio_past_key_values = None
        self.duplex.prepare(prefix_system_prompt=SYSTEM_PROMPT)
        self.base.audio_past_key_values = None
        self.torch.cuda.synchronize()

    def _end(self) -> None:
        self.duplex.set_session_stop()
        self.duplex._reset_streaming_state()
        self.base.audio_past_key_values = None

    def _prefill(self, waveform, text: str | None) -> None:
        result = self.duplex.streaming_prefill(audio_waveform=waveform, text_list=[text] if text else None)
        if not result.get("success"):
            raise RuntimeError(f"prefill failed: {result}")

    def _step(self, waveform, text: str | None, force_listen: bool) -> dict:
        duplex = self.duplex
        self._prefill(waveform, text)
        duplex.force_listen_count = duplex._streaming_generate_count + 1 if force_listen else 0
        self.delegate_top = False
        before = len(duplex.total_ids)
        out = duplex.streaming_generate(
            prompt_wav_path=None, max_new_speak_tokens_per_chunk=SPEAK_TOKENS_PER_UNIT + 2,
            decode_mode="greedy", temperature=0.0, top_k=100, top_p=1.0,
        )
        speak = not out.get("is_listen")
        ids = []
        if speak and duplex.total_hidden and duplex.total_hidden[-1]:
            ids = [int(item[0]) for item in duplex.total_hidden[-1]]
        raw = [int(t) for t in duplex.total_ids[before:]]
        return {"action": "speak" if speak else "listen", "ids": ids, "raw": raw, "end_of_turn": bool(out.get("end_of_turn")),
                "text": out.get("text") or "", "delegate_top": self.delegate_top}

    def _teacher_force(self, text: str, silence) -> int:
        """Write an assistant reply as the model's own speech units, in the format the models emit:
        ~3 words per one-second unit, each unit's text tokenized on its own."""
        duplex = self.duplex
        words = text.split()
        chunks = []
        for i in range(0, len(words), WORDS_PER_UNIT):
            ids = self.tok.encode(" ".join(words[i:i + WORDS_PER_UNIT]), add_special_tokens=False)
            chunks.extend(ids[j:j + SPEAK_TOKENS_PER_UNIT] for j in range(0, len(ids), SPEAK_TOKENS_PER_UNIT))
        chunks = chunks or [[]]
        for index, chunk in enumerate(chunks):
            last = index == len(chunks) - 1
            self._prefill(silence, None)
            duplex.pending_logits = None
            body = [self.ids["speak"], *chunk] + ([self.ids["turn_eos"]] if last else [])
            unit = body + [self.ids["chunk_eos"], self.unit_end]
            duplex.decoder.feed(duplex.decoder.embed_tokens(unit))
            # The native decoder records every token it emits for its repetition penalty;
            # record the replayed ones the same way.
            special = duplex.decoder.special_token_ids
            for token in body:  # decode() returns chunk_eos before recording it
                history = duplex.decoder.generated_special_tokens if token in special else duplex.decoder.generated_tokens
                history.append(token)
            duplex.total_ids.extend(unit)
            duplex.total_hidden.append([])
            duplex.current_turn_ended = last
            duplex._streaming_generate_count += 1
            duplex.decoder.register_unit_end(
                input_type="audio", generated_tokens=body[1:], is_listen=False,
                generated_text=self.tok.decode(chunk, skip_special_tokens=True),
            )
        return len(chunks)

    def run(self, turns: list[dict]) -> tuple[str, dict]:
        import numpy as np

        silence = np.zeros(UNIT, dtype=np.float32)
        raw_units: list[list[int]] = []
        stats = {"model_kind": self.kind, "units": 0, "forced_listen_units": 0, "teacher_forced_units": 0,
                 "triggers": 0, "delegate_top_units": 0, "answer_units": 0, "ended": False,
                 "free_units_before_answer": 0, "empty_speak_units": 0}

        def play(audio) -> None:
            for start in range(0, len(audio), UNIT):
                chunk = audio[start:start + UNIT]
                if len(chunk) < UNIT:
                    chunk = np.concatenate([chunk, np.zeros(UNIT - len(chunk), dtype=np.float32)])
                result = self._step(chunk, None, force_listen=True)
                stats["units"] += 1
                stats["forced_listen_units"] += 1
                stats["delegate_top_units"] += result["delegate_top"]

        with self.lock, self.torch.inference_mode():
            self._begin()
            try:
                for turn in turns[:-1]:
                    if turn["role"] == "user":
                        if turn["audio"] is not None:
                            play(turn["audio"])
                        # One silent unit closes the utterance (and carries the turn's text, if any).
                        self._step(silence, turn["text"], force_listen=True)
                        stats["units"] += 1
                        stats["forced_listen_units"] += 1
                    else:
                        n = self._teacher_force(turn["text"], silence)
                        stats["units"] += n
                        stats["teacher_forced_units"] += n
                final = turns[-1]
                if final["audio"] is not None:
                    play(final["audio"])
                pending = final["text"]
                answer: list[str] = []
                idle = 0
                for _ in range(self.max_answer_units):
                    result = self._step(silence, pending, force_listen=False)
                    pending = None
                    stats["units"] += 1
                    stats["delegate_top_units"] += result["delegate_top"]
                    raw_units.append(result["raw"])
                    if result["action"] == "speak":
                        piece = self.tok.decode(result["ids"], skip_special_tokens=True)
                        if stats["answer_units"] or piece.strip():
                            answer.append(piece)
                            stats["answer_units"] += 1
                            idle = 0
                            if result["end_of_turn"]:
                                stats["ended"] = True
                                break
                            continue
                        stats["empty_speak_units"] += 1  # no text yet: counts as silence (see the docstring)
                    if stats["answer_units"]:
                        break  # the model stopped its turn without turn_eos
                    stats["free_units_before_answer"] += 1
                    idle += 1
                    if idle >= self.auto_wait_units and stats["triggers"] < self.max_triggers:
                        pending, idle = TRIGGER, 0
                        stats["triggers"] += 1
                if not stats["answer_units"]:
                    self.last_failed = {**stats, "raw_units": raw_units[:40]}
                    raise NoAnswer(f"no answer after {stats['triggers']} requests")
                quiet = 0
                wait_units = getattr(self, "post_answer_wait_units", 0)
                while wait_units and quiet < wait_units:
                    result = self._step(silence, None, force_listen=False)
                    stats["units"] += 1
                    piece = self.tok.decode(result["ids"], skip_special_tokens=True) if result["action"] == "speak" else ""
                    if piece.strip():
                        answer.append(piece)
                        stats["post_answer_units"] = stats.get("post_answer_units", 0) + 1
                        quiet = 0
                    else:
                        quiet += 1
                text = join_units(answer)
            finally:
                self._end()
        return text, stats

    def run_delegate(self, turns: list[dict]) -> tuple[str, dict]:
        """Delegation mode (see the module docstring): run() with <delegate> unmasked and results delivered."""
        import math
        import numpy as np

        if self.backend is None or self.kind != "venus":
            raise ValueError("delegation needs a Venus worker started with --backend-url")
        silence = np.zeros(UNIT, dtype=np.float32)
        raw_units: list[list[int]] = []
        stats = {"model_kind": self.kind, "units": 0, "forced_listen_units": 0, "teacher_forced_units": 0,
                 "triggers": 0, "delegate_top_units": 0, "answer_units": 0, "ended": False,
                 "free_units_before_answer": 0, "empty_speak_units": 0, "delegate_mode": True, "delegations": [],
                 "delivered": 0, "answer_source": "all_speech", "delegations_capped": False,
                 "delegate_invalid": 0, "delegate_empty": 0, "delegate_abandoned": 0, "delegate_over_cap": 0,
                 "listen_text_dropped": 0, "first_token_dropped": 0}
        ids = {t: int(self.tok.convert_tokens_to_ids(t)) for t in VENUS_PROTOCOL_TOKENS}
        tracker = DelegateTracker(ids)

        def play(audio) -> None:
            for start in range(0, len(audio), UNIT):
                chunk = audio[start:start + UNIT]
                if len(chunk) < UNIT:
                    chunk = np.concatenate([chunk, np.zeros(UNIT - len(chunk), dtype=np.float32)])
                result = self._step(chunk, None, force_listen=True)
                stats["units"] += 1
                stats["forced_listen_units"] += 1
                stats["delegate_top_units"] += result["delegate_top"]

        with self.lock, self.torch.inference_mode():
            self._begin()
            self.delegate_enabled = True
            try:
                for turn in turns[:-1]:
                    if turn["role"] == "user":
                        if turn["audio"] is not None:
                            play(turn["audio"])
                        self._step(silence, turn["text"], force_listen=True)
                        stats["units"] += 1
                        stats["forced_listen_units"] += 1
                    else:
                        n = self._teacher_force(turn["text"], silence)
                        stats["units"] += n
                        stats["teacher_forced_units"] += n
                final = turns[-1]
                if final["audio"] is not None:
                    play(final["audio"])
                pending = final["text"]
                answer: list[str] = []  # everything spoken after the final user turn
                after: list[str] = []  # what was spoken after the latest delegation result
                queue: list[tuple[int, str]] = []  # (unit due, <backend> prefill text), in order
                spoke_since_delivery = False
                reply_closed = False  # the reply so far ended with <|turn_eos|> (an earlier reply's "ended")
                idle = 0
                limit = self.max_answer_units  # grows by each delegation's wait
                unit = -1
                while unit + 1 < limit:
                    unit += 1
                    # A result waits for the model's current turn to end (it is never injected
                    # mid-utterance or inside an open span) and goes in alone, as a text-only unit.
                    deliver = None
                    if queue and queue[0][0] <= unit and self.duplex.current_turn_ended and not tracker.inside:
                        deliver = queue.pop(0)[1]
                    if deliver is not None:
                        result = self._step(None, deliver, force_listen=False)
                        stats["delivered"] += 1
                        after, spoke_since_delivery, idle = [], False, 0
                    else:
                        result = self._step(silence, pending, force_listen=False)
                        pending = None
                    stats["units"] += 1
                    stats["delegate_top_units"] += result["delegate_top"]
                    raw_units.append(result["raw"])
                    # The raw ids are read whatever the unit's final action: a unit can speak, close a span
                    # with <|turn_eos|> and then pick <|listen|> (returned as is_listen), as in the harness.
                    # j=0 is never voiced by the model (streaming_generate keeps j >= 1), and plain mode reads
                    # the voiced ids, so no unvoiced leading word is kept.
                    visible, queries, saw, invalid = tracker.feed(result["raw"], unvoiced_first=True)
                    # The model's own turn state after this unit: a <|turn_eos|> sets it, later speech in the
                    # same unit clears it again, and it survives a closing <|listen|> (is_listen units report
                    # end_of_turn False).
                    end_of_turn = bool(self.duplex.current_turn_ended)
                    if result["action"] != "speak" and tracker.inside:
                        stats["delegate_abandoned"] += tracker.abandon()
                    stats["delegate_invalid"] += invalid
                    for body in queries:
                        query = self.tok.decode(body, skip_special_tokens=True).strip()
                        if not query:
                            stats["delegate_empty"] += 1  # the harness rejects an empty request
                            continue
                        if len(stats["delegations"]) >= self.backend["max_delegations"]:
                            stats["delegate_over_cap"] += 1
                            continue
                        task_id = f"t{len(stats['delegations']) + 1}"
                        asked = time.monotonic()
                        content, info = ask_backend(self.backend, task_id, query)
                        info["seconds"] = round(time.monotonic() - asked, 3)  # retries and backoff included
                        info["unit"] = unit
                        # The model keeps listening (in silence) for as long as the call took.
                        wait = max(1, math.ceil(info["seconds"]))
                        queue.append((unit + 1 + wait, backend_text(content)))
                        limit += wait
                        stats["delegations"].append(info)
                        idle = 0
                        if len(stats["delegations"]) >= self.backend["max_delegations"]:
                            # A hard bound: each delegation extends the answer budget.
                            self.delegate_enabled = False
                            stats["delegations_capped"] = True
                    piece = self.tok.decode(visible, skip_special_tokens=True)
                    if result["action"] != "speak" and piece.strip():
                        # Speech in a unit that ends <|turn_eos|><|listen|> is never voiced: the native
                        # streaming_generate returns the unit as listening (no text, no audio), and run()
                        # (plain mode) drops it too. Only its delegate span, if any, is kept (as above).
                        stats["listen_text_dropped"] += 1
                        piece = ""

                    def started() -> bool:  # the current answer has begun (after the latest result, if any)
                        return spoke_since_delivery if stats["delivered"] else bool(stats["answer_units"])

                    # Only a speaking unit can extend or end the answer. A listening unit, even one that carried
                    # a delegate span, is listening as in plain mode: a query it queued is waited for below, and
                    # an abandoned, invalid, empty or over-cap span changes nothing.
                    if result["action"] == "speak":
                        if saw or tracker.inside or started() or piece.strip():
                            if piece.strip() or (started() and not saw and not tracker.inside):
                                answer.append(piece)
                                after.append(piece)
                                spoke_since_delivery = spoke_since_delivery or bool(piece.strip())
                                stats["answer_units"] += 1
                            if stats["answer_units"]:  # as plain mode, which stops at the reply's first turn_eos:
                                # new speech sets it from this unit, a unit that voices nothing (empty, or only a
                                # span) can only close it; a listening unit never counts (plain mode: no turn_eos)
                                reply_closed = end_of_turn if piece.strip() else (reply_closed or end_of_turn)
                            idle = 0
                            if end_of_turn and not queue and not tracker.inside and started():
                                stats["ended"] = True
                                break
                            continue
                        stats["empty_speak_units"] += 1  # no text yet: counts as silence (see the docstring)
                    if queue or tracker.inside:
                        continue  # waiting for a delegation result
                    if started():
                        break  # the model stopped its turn without turn_eos
                    if not stats["answer_units"]:
                        stats["free_units_before_answer"] += 1
                    idle += 1
                    if idle >= self.auto_wait_units and stats["triggers"] < self.max_triggers:
                        pending, idle = TRIGGER, 0
                        stats["triggers"] += 1
                stats["first_token_dropped"] = tracker.first_dropped
                # No speech after the latest result, or the session ended before a result was delivered: the
                # answer is the turn's earlier reply (everything said before it), as MOSS-Live, Higgs and
                # AmphionLive delegation mode keep theirs; with none it is an empty answer (422, final: no retry after
                # silence, as in plain mode).
                if queue or (stats["delivered"] and not join_units(after)):
                    stats["answer_source"] = "earlier_reply_" + ("result_not_delivered" if queue else "silent_after_result")
                    # finish_reason "stop" iff that reply ended with <|turn_eos|>, as plain mode's answer (an
                    # unclosed <think> is the answer then, else reasoning).
                    stats["ended"] = reply_closed
                    if not join_units(answer):
                        self.last_failed = {**stats, "raw_units": raw_units[:40]}
                        raise NoAnswer("no answer: silent after the delegation result and nothing said before it"
                                       if not queue else "no answer: the session ended before a delegation "
                                       "result was delivered and nothing was said before it")
                elif stats["delivered"]:
                    answer, stats["answer_source"] = after, "after_delegation_result"
                if not join_units(answer):
                    self.last_failed = {**stats, "raw_units": raw_units[:40]}
                    raise NoAnswer(f"no answer after {stats['triggers']} requests")
                text = join_units(answer)
            finally:
                self.delegate_enabled = False
                self._end()
        return text, stats


class NoAnswer(RuntimeError):
    """The model stayed silent through every trigger. Decoding is greedy, so a retry would replay the same
    session: the worker answers 422 (not retried by the client) instead of 5xx."""


def worker_app(session: DuplexSession, ffmpeg: str, log_path: str | None):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()
    log_lock = threading.Lock()
    model_id = MODEL_IDS[session.kind]

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": model_id, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:12]
        started = time.time()
        try:
            system, turns = parse_turns(body.get("messages") or [], ffmpeg)
            # Delegation mode only when asked for by name (configs/duplex/venus_duplex_delegation.yaml).
            delegate = str(body.get("model") or "").endswith("+delegate")
            if delegate and (session.backend is None or session.kind != "venus"):
                raise ValueError("delegation was requested but this worker has no --backend-url (or is not Venus)")
            text, stats = await asyncio.to_thread(session.run_delegate if delegate else session.run, turns)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - a 5xx lets the client retry; NoAnswer is 422
            LOG.exception("session %s failed", request_id)
            failed = getattr(session, "last_failed", None)
            session.last_failed = None
            if log_path and failed:
                with log_lock, open(log_path, "a") as handle:
                    handle.write(json.dumps({**failed, "request_id": request_id, "error": str(exc)}) + "\n")
            raise HTTPException(status_code=422 if isinstance(exc, NoAnswer) else 500,
                                detail=f"{type(exc).__name__}: {exc}")
        stats.update(request_id=request_id, seconds=round(time.time() - started, 3),
                     system_prompt_ignored=bool(system), answer_chars=len(text), answer=text[:500])
        if log_path:
            with log_lock, open(log_path, "a") as handle:
                handle.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop" if stats["ended"] else "length"}],
            "usage": {"duplex_units": stats["units"]},
            "minicpmo_duplex": stats,
        }

    return app


def proxy_app(workers: list[str]):
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI()
    free: asyncio.Queue = asyncio.Queue()
    for url in workers:
        free.put_nowait(url.rstrip("/"))
    client = httpx.AsyncClient(timeout=httpx.Timeout(7200.0, connect=30.0))

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": "minicpmo-duplex", "object": "model"}], "workers": len(workers)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        url = await free.get()
        alive = True
        try:
            response = await client.post(f"{url}/v1/chat/completions", content=body,
                                         headers={"Content-Type": "application/json"})
            return JSONResponse(status_code=response.status_code, content=response.json())
        except httpx.ConnectError as exc:
            # The worker is gone (e.g. the job holding its GPU ended): drop it for good and answer 503,
            # which the client retries, on the remaining workers.
            alive = False
            LOG.warning("dropping unreachable worker %s: %s", url, exc)
            return JSONResponse(status_code=503, content={"detail": f"worker {url} unreachable: {exc}"})
        except httpx.TransportError as exc:  # the session broke mid-way: a 5xx the client retries
            return JSONResponse(status_code=502, content={"detail": f"worker {url}: {type(exc).__name__}: {exc}"})
        finally:
            if alive:
                free.put_nowait(url)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--checkpoint", required=True)
    w.add_argument("--model-kind", choices=sorted(MODEL_IDS), required=True)
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    w.add_argument("--auto-wait-units", type=int, default=4)
    w.add_argument("--max-answer-units", type=int, default=120)
    w.add_argument("--max-triggers", type=int, default=2)
    w.add_argument("--log", default=None, help="append per-request session stats (JSONL)")
    w.add_argument("--post-answer-wait-units", type=int, default=0,
                   help="experiment only: after the answer, keep listening this many silent units for more speech")
    # Delegation mode (Venus): the same backend and settings as the Sage-Interaction and MOSS-Live runs.
    w.add_argument("--backend-url", default=None,
                   help="OpenAI-compatible base URL of the delegation backend; requests whose model ends in "
                        "'+delegate' then run with <delegate> unmasked (Venus only)")
    w.add_argument("--backend-model", default="deepseek/deepseek-v4.1-flash")
    w.add_argument("--backend-key-file", default=os.path.expanduser("~/.openrouter_key"),
                   help="file holding the backend API key (read once, never logged)")
    w.add_argument("--backend-extra", default='{"reasoning": {"enabled": true}}',
                   help="extra JSON fields for the backend request (thinking on)")
    w.add_argument("--backend-max-chars", type=int, default=180)
    w.add_argument("--backend-max-tokens", type=int, default=16384)
    w.add_argument("--backend-timeout", type=float, default=420.0)
    w.add_argument("--backend-max-delegations", type=int, default=3,
                   help="delegations per request; <delegate> is masked again after the last")
    p = sub.add_parser("proxy")
    p.add_argument("--workers", required=True, help="comma-separated worker base URLs")
    p.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.mode == "worker":
        backend = None
        if args.backend_url:
            with open(args.backend_key_file) as handle:
                key = handle.read().strip()
            if not key:
                raise SystemExit(f"{args.backend_key_file} is empty")
            backend = {"url": args.backend_url, "model": args.backend_model, "key": key,
                       "extra": json.loads(args.backend_extra), "max_chars": args.backend_max_chars,
                       "max_tokens": args.backend_max_tokens, "timeout_s": args.backend_timeout,
                       "max_delegations": args.backend_max_delegations}
        session = DuplexSession(args.checkpoint, args.model_kind, args.auto_wait_units,
                                args.max_answer_units, args.max_triggers, args.post_answer_wait_units, backend)
        uvicorn.run(worker_app(session, args.ffmpeg, args.log), host="0.0.0.0", port=args.port, log_level="warning")
    else:
        uvicorn.run(proxy_app(args.workers.split(",")), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
