"""Sage-Interaction full-duplex evaluation gateway with an OpenAI chat-completions face.

Sage-Interaction (InternLM, built on MiniCPM-o 4.5) is a full-duplex model: it
consumes one-second input units and, after each, chooses <|listen|>,
<|speak|> or <|delegate|>. This gateway plays each chat request through one
fresh duplex session, so fish-rt-eval's openai_chat client (an HTTP backend) can drive it.
The session reuses the official demo's runtime (InternLM/Sage-Interaction
demo/sage_demo): its model loader, its voice-unit alignment, its action
decoder and its greedy decoding settings. Speech synthesis is off; it runs
after the text is chosen and does not change it.

How a request is played (the same protocol as the MOSS-Live backend):

* User audio is fed in one-second units while the model is forced to listen,
  so it cannot answer part of a clip.
* An assistant text turn in the history (AudioMC) is written verbatim as the
  model's own speech units, the pace the model itself speaks at: 3 words per
  unit (--history-words-per-unit), each unit's text tokenized on its own,
  <|speak|> + tokens + <|chunk_eos|>, the last unit ending in <|turn_eos|>,
  each after one silent input unit. --history-words-per-unit 0 restores the
  older packing of up to 18 tokens per unit.
* The final user turn's text (MMAU, MMAR, MMSU questions) is given after its
  audio, at the first free unit. An audio-only final turn (Big Bench Audio,
  AudioMC) gets free silent units; if the model stays silent for
  --auto-wait-units, "Please answer the question." is given as text.
* <|delegate|> is masked: the benchmark measures the model, not a backend
  agent. How often delegate had the highest raw score is logged.

The answer is the text of the first spoken turn after the final user turn.

Environment: Python 3.12 with Sage-Interaction/demo/requirements.txt installed
and scripts/prepare_environment.py applied; ffmpeg on PATH. Run one worker per
GPU (CUDA_VISIBLE_DEVICES=i) and a proxy in front:

    python sage_interaction_gateway.py worker --checkpoint DIR --sage-demo DIR --port 19400
    python sage_interaction_gateway.py proxy --workers http://h:19400,http://h:19401 --port 19390
"""

import argparse
import asyncio
import base64
import copy
import json
import logging
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

LOG = logging.getLogger("sage_gateway")
SR = 16000
UNIT = SR  # one-second input units, as in the demo (chunk_samples=16000)
SPEAK_TOKENS_PER_UNIT = 18  # max_new_speak_tokens 20 = action + 18 text + chunk_eos
TRIGGER = "Please answer the question."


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
    """One loaded Sage-Interaction model; sessions run one at a time."""

    def __init__(self, checkpoint: str, sage_demo: str, auto_wait_units: int, max_answer_units: int,
                 max_triggers: int, backend: dict | None = None, history_words_per_unit: int = 3) -> None:
        import torch

        self.history_words_per_unit = history_words_per_unit
        sys.path.insert(0, sage_demo)
        from sage_demo import protocol, streaming_actions as actions
        from sage_demo.model import NativeDuplexModel

        self.torch = torch
        self.actions = actions
        self.protocol = protocol
        demo = Path(sage_demo)
        self.prompt = (demo / "sage_demo/prompts/frontend.txt").read_text()
        # Delegation backend (the demo's reasoning backend), or None to keep delegate masked.
        self.backend = backend
        if backend is not None:
            self.backend_prompt = (demo / "sage_demo/prompts/backend.txt").read_text().replace(
                "{{MAX_CHARS}}", str(backend["max_chars"]))
        self.delegate_enabled = False
        # The demo loader, but with speech synthesis off (text is unchanged).
        model = NativeDuplexModel.__new__(NativeDuplexModel)
        self._load(model, checkpoint)
        self.model = model
        self.duplex = model._duplex
        self.tok = self.duplex.tokenizer
        self.ids = {name: int(self.tok.convert_tokens_to_ids(f"<|{name}|>"))
                    for name in ("listen", "speak", "delegate", "turn_eos", "chunk_eos")}
        self.unit_end = int(self.tok.convert_tokens_to_ids("</unit>"))
        self.native_prefill = self.duplex.streaming_prefill
        self.native_feed = self.duplex.decoder.feed
        self._mask_delegate()
        self.auto_wait_units = auto_wait_units
        self.max_answer_units = max_answer_units
        self.max_triggers = max_triggers
        self.cached_prepare = True
        self.prompt_cache = None
        self.lock = threading.Lock()

    def _load(self, model: Any, checkpoint: str) -> None:
        import json as _json
        from transformers import AutoModel
        from sage_demo.model import _patch_whisper_attention

        torch = self.torch
        _patch_whisper_attention()
        base = AutoModel.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True, attn_implementation="sdpa",
            torch_dtype=torch.bfloat16, init_tts=True,
        ).eval().to("cuda:0")
        weights = _json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())["weight_map"]
        if not any(key.startswith("tts.") for key in weights):
            raise ValueError("checkpoint lacks TTS weights; the demo loader expects them")
        assets = Path(checkpoint) / "assets/token2wav"
        original_init = base.init_tts

        def initialize_speech(**kwargs):
            return original_init(**dict(kwargs, model_dir=str(assets)))

        base.init_tts = initialize_speech
        try:
            model._duplex = base.as_duplex(generate_audio=False)
        finally:
            base.init_tts = original_init
        model._base_model = base
        model._prompt_wav_path = None

    def _mask_delegate(self) -> None:
        decoder = self.duplex.decoder
        native = decoder.decode
        delegate = self.ids["delegate"]

        def decode(*args, **kwargs):
            if self.delegate_enabled:
                return native(*args, **kwargs)
            if "logits" in kwargs:
                kwargs["logits"] = kwargs["logits"].clone()
                kwargs["logits"][..., delegate] = float("-inf")
            else:
                args = (args[0].clone(), *args[1:])
                args[0][..., delegate] = float("-inf")
            return native(*args, **kwargs)

        decoder.decode = decode

    # -- one session -----------------------------------------------------
    def _begin(self) -> None:
        torch = self.torch
        duplex = self.duplex
        duplex.streaming_prefill = self.native_prefill
        duplex.decoder.feed = self.native_feed
        self.model._base_model.audio_past_key_values = None
        if self.cached_prepare:
            self._prepare()
        else:
            duplex.prepare(prefix_system_prompt=self.prompt, prompt_wav_path=None)
        self.model._base_model.audio_past_key_values = None
        self.actions.align_voice_prefill(duplex, self.tok, False)
        torch.cuda.synchronize()

    def _prepare(self) -> None:
        """MiniCPMODuplex.prepare without a reference voice or sliding window.

        The native prepare feeds the system prompt one token per forward pass
        (309 passes, most of a short request's time). The first session does
        exactly that; later ones restore a copy of the resulting KV cache,
        the only state those passes change, so every session starts the same.
        """
        duplex = self.duplex
        decoder = duplex.decoder
        if decoder._window_config.sliding_window_mode != "off":
            raise RuntimeError("batched prepare supports sliding_window_mode=off only")
        duplex.clear_break_event()
        duplex.clear_session_stop()
        duplex._reset_streaming_state()
        decoder.reset()
        duplex.model.init_streaming_processor()
        if self.prompt_cache is None:
            for text in ("<|im_start|>system\n" + self.prompt, "<|im_end|>"):
                for token_id in self.tok.encode(text, add_special_tokens=False):
                    decoder.feed(decoder.embed_token(token_id))
            self.prompt_cache = copy.deepcopy(decoder.cache)
        else:
            decoder.cache = copy.deepcopy(self.prompt_cache)
        decoder.register_system_prompt()

    def _end(self) -> None:
        duplex = self.duplex
        duplex.set_session_stop()
        duplex._reset_streaming_state()
        self.model._base_model.audio_past_key_values = None
        duplex.streaming_prefill = self.native_prefill
        duplex.decoder.feed = self.native_feed

    def _prefill(self, waveform, text: str | None, deliveries=()) -> None:
        duplex = self.duplex
        for event in deliveries:  # the demo injects tool results first, then text, then audio
            self.actions.inject_tool_result(duplex, event, batch=True)
        if text:
            # The demo feeds a step's text before its audio, as its own prefill.
            result = self.native_prefill(text_list=[text], max_slice_nums=1)
            if not result.get("success"):
                raise RuntimeError(f"text prefill failed: {result}")
        result = duplex.streaming_prefill(audio_waveform=waveform)
        if not result.get("success"):
            raise RuntimeError(f"audio prefill failed: {result}")

    def _step(self, waveform, text: str | None, force_listen: bool, deliveries=()) -> dict:
        duplex = self.duplex
        self._prefill(waveform, text, deliveries)
        duplex.force_listen_count = duplex._streaming_generate_count + 1 if force_listen else 0
        out = self.actions.generate_control_action(
            duplex, duplex.streaming_generate,
            dict(prompt_wav_path=None, max_new_speak_tokens_per_chunk=SPEAK_TOKENS_PER_UNIT + 2,
                 decode_mode="greedy", temperature=0.0, top_k=100, top_p=1.0),
            self.backend["max_query_tokens"] if self.backend else 256,
            allow_interruption=True, native_action_policy=True,
        )
        action = out.get("action", "listen" if out.get("is_listen") else "speak")
        ids = []
        if action == "speak" and duplex.total_hidden and duplex.total_hidden[-1]:
            ids = [int(item[0]) for item in duplex.total_hidden[-1]]
        scores = out.get("action_scores") or {}
        return {"action": action, "ids": ids, "end_of_turn": bool(out.get("end_of_turn")),
                "text": out.get("text") or "",
                "delegate_top": bool(scores) and max(scores, key=scores.get) == "delegate"}

    def _ask_backend(self, task_id: str, query: str) -> tuple[str, dict]:
        """The demo's ask_backend (same prompt, model, envelope), over an
        OpenAI-compatible endpoint; the answer must be {"content": ...}."""
        import httpx

        cfg = self.backend
        request = {
            "model": cfg["model"],
            "messages": [
                {"role": "system", "content": self.backend_prompt},
                {"role": "user", "content": json.dumps({"type": "delegate", "task_id": task_id, "query": query},
                                                       ensure_ascii=False)},
            ],
            "max_tokens": cfg["max_tokens"], "temperature": 0.3, **cfg.get("extra", {}),
        }
        errors = []
        for attempt in range(3):
            started = time.monotonic()
            try:
                response = httpx.post(cfg["url"].rstrip("/") + "/chat/completions", json=request,
                                      headers={"Authorization": "Bearer " + cfg["key"]}, timeout=cfg["timeout_s"])
                response.raise_for_status()
                choice = response.json()["choices"][0]
                raw = (choice["message"].get("content") or "").strip()
                if choice.get("finish_reason") == "length" or not raw:
                    raise ValueError(f"no final answer (finish_reason={choice.get('finish_reason')})")
                try:
                    content = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["content"]
                    form = "json"
                except (ValueError, KeyError, TypeError):
                    content, form = raw, "raw_text"  # the answer is still the backend's text
                content = str(content).strip()[:cfg["max_chars"]]
                if not content:
                    raise ValueError("empty content")
                _, envelope = self.protocol.tool_event(task_id, query, content)
                return envelope, {"query": query[:300], "content": content, "seconds": round(time.monotonic() - started, 3),
                                  "format": form, "attempts": attempt + 1}
            except Exception as exc:  # noqa: BLE001 - retried, then reported
                errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"delegation backend failed: {errors}")

    def _teacher_force(self, text: str, silence) -> int:
        """Write an assistant reply as the model's own speech units (see the module docstring)."""
        duplex = self.duplex
        n = self.history_words_per_unit
        if n > 0:
            words, chunks = text.split(), []
            for i in range(0, len(words), n):
                ids = self.tok.encode(" ".join(words[i:i + n]), add_special_tokens=False)
                chunks.extend(ids[j:j + SPEAK_TOKENS_PER_UNIT] for j in range(0, len(ids), SPEAK_TOKENS_PER_UNIT))
        else:
            ids = self.tok.encode(text.strip(), add_special_tokens=False)
            chunks = [ids[i:i + SPEAK_TOKENS_PER_UNIT] for i in range(0, len(ids), SPEAK_TOKENS_PER_UNIT)]
        chunks = chunks or [[]]
        for index, chunk in enumerate(chunks):
            last = index == len(chunks) - 1
            self._prefill(silence, None)
            duplex.pending_logits = None
            body = [self.ids["speak"], *chunk] + ([self.ids["turn_eos"]] if last else [])
            unit = body + [self.ids["chunk_eos"], self.unit_end]
            duplex.decoder.feed(duplex.decoder.embed_tokens(unit))
            # The native decoder records every token it emits for its
            # repetition penalty; record the replayed ones the same way.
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

    def run(self, turns: list[dict], delegate: bool = False) -> tuple[str, dict]:
        import math
        import numpy as np

        if delegate and self.backend is None:
            raise ValueError("delegation was requested but the worker has no backend")
        silence = np.zeros(UNIT, dtype=np.float32)
        stats = {"units": 0, "forced_listen_units": 0, "teacher_forced_units": 0, "triggers": 0,
                 "delegate_top_units": 0, "answer_units": 0, "ended": False, "free_units_before_answer": 0,
                 "delegate_mode": delegate, "delegations": [], "delivered": 0, "answer_source": "all_speech",
                 "delegations_capped": False}

        def play(audio) -> None:
            for start in range(0, len(audio), UNIT):
                chunk = audio[start:start + UNIT]
                if len(chunk) < UNIT:
                    chunk = np.concatenate([chunk, np.zeros(UNIT - len(chunk), dtype=np.float32)])
                self._step(chunk, None, force_listen=True)
                stats["units"] += 1
                stats["forced_listen_units"] += 1

        with self.lock, self.torch.inference_mode():
            self.delegate_enabled = delegate
            self._begin()
            try:
                for turn in turns[:-1]:
                    if turn["role"] == "user":
                        if turn["audio"] is not None:
                            play(turn["audio"])
                        # One silent unit closes the utterance (VAD end silence).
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
                answer: list[int] = []  # everything spoken after the final user turn
                after: list[int] = []  # what was spoken after the latest delegation result
                queue: list[tuple[int, str]] = []  # (unit due, tool event) awaiting delivery
                spoke_since_delivery = False
                idle = 0
                limit = self.max_answer_units  # grows by each delegation's wait
                unit = -1
                while unit + 1 < limit:
                    unit += 1
                    # As in the demo (delivery_safe), a result waits for the current
                    # spoken turn to finish; it is never injected mid-utterance.
                    due = [event for at, event in queue if at <= unit] if self.duplex.current_turn_ended else []
                    queue = [(at, event) for at, event in queue if at > unit] if due else queue
                    if due:
                        stats["delivered"] += len(due)
                        after, spoke_since_delivery, idle = [], False, 0
                    result = self._step(silence, pending, force_listen=False, deliveries=due)
                    pending = None
                    stats["units"] += 1
                    stats["delegate_top_units"] += result["delegate_top"]
                    if result["action"] == "delegate":
                        task_id = f"t{len(stats['delegations']) + 1}"
                        try:
                            query = self.protocol.delegate_query(result["text"])
                        except ValueError as exc:  # the demo answers a malformed delegation with an error
                            _, event = self.protocol.tool_event(task_id, "", f"Invalid delegation: {exc}", "error")
                            info = {"query": result["text"][:300], "error": str(exc), "seconds": 0.0}
                        else:
                            asked = time.monotonic()
                            event, info = self._ask_backend(task_id, query)
                            info["seconds"] = round(time.monotonic() - asked, 3)  # retries and backoff included
                        # The model keeps listening (in silence) for as long as the delegation took.
                        wait = max(1, math.ceil(info["seconds"]))
                        queue.append((unit + 1 + wait, event))
                        limit += wait
                        stats["delegations"].append(info)
                        idle = 0
                        if len(stats["delegations"]) >= self.backend["max_delegations"]:
                            # A hard bound: each delegation extends the answer budget, so the
                            # delegate action is masked once the cap is reached.
                            self.delegate_enabled = False
                            stats["delegations_capped"] = True
                        continue
                    if result["action"] == "speak":
                        answer.extend(result["ids"])
                        after.extend(result["ids"])
                        spoke_since_delivery = True
                        stats["answer_units"] += 1
                        idle = 0
                        if result["end_of_turn"] and not queue:
                            stats["ended"] = True
                            break
                        continue
                    if queue:
                        continue  # waiting for a delegation result
                    if stats["answer_units"] and (spoke_since_delivery or not stats["delivered"]):
                        break  # the model stopped its turn without turn_eos
                    if not stats["answer_units"]:
                        stats["free_units_before_answer"] += 1
                    idle += 1
                    if idle >= self.auto_wait_units and stats["triggers"] < self.max_triggers:
                        pending, idle = TRIGGER, 0
                        stats["triggers"] += 1
                if not stats["answer_units"]:
                    raise RuntimeError(f"no answer after {stats['triggers']} requests")
                if queue:
                    raise RuntimeError("the session ended before a delegation result was delivered")
                if stats["delivered"]:
                    if not after:  # an earlier waiting preamble is not an answer to the result
                        raise RuntimeError("no speech after the delegation result")
                    answer, stats["answer_source"] = after, "after_delegation_result"
                text = self.tok.decode(answer, skip_special_tokens=True).strip()
            finally:
                self._end()
                self.delegate_enabled = False
        return text, stats


def worker_app(session: DuplexSession, ffmpeg: str, log_path: str | None):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()
    log_lock = threading.Lock()

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": "sage-interaction", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:12]
        started = time.time()
        try:
            system, turns = parse_turns(body.get("messages") or [], ffmpeg)
            delegate = str(body.get("model") or "").endswith("+delegate")
            text, stats = await asyncio.to_thread(session.run, turns, delegate)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - a 5xx lets the client retry
            LOG.exception("session %s failed", request_id)
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")
        stats.update(request_id=request_id, seconds=round(time.time() - started, 3),
                     system_prompt_ignored=bool(system), answer_chars=len(text))
        if log_path:
            with log_lock, open(log_path, "a") as handle:
                handle.write(json.dumps(stats) + "\n")
        return {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": "sage-interaction",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop" if stats["ended"] else "length"}],
            "usage": {"duplex_units": stats["units"]},
            "sage_duplex": stats,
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
        return {"object": "list", "data": [{"id": "sage-interaction", "object": "model"}], "workers": len(workers)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        url = await free.get()
        try:
            response = await client.post(f"{url}/v1/chat/completions", content=body,
                                         headers={"Content-Type": "application/json"})
            return JSONResponse(status_code=response.status_code, content=response.json())
        finally:
            free.put_nowait(url)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--checkpoint", required=True)
    w.add_argument("--sage-demo", required=True, help="Sage-Interaction/demo directory")
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    w.add_argument("--auto-wait-units", type=int, default=4)
    w.add_argument("--max-answer-units", type=int, default=120)
    w.add_argument("--max-triggers", type=int, default=2)
    w.add_argument("--history-words-per-unit", type=int, default=3,
                   help="assistant history words per one-second unit; 0 = up to 18 tokens per unit (first runs)")
    w.add_argument("--log", default=None, help="append per-request session stats (JSONL)")
    w.add_argument("--backend-url", default=None,
                   help="OpenAI-compatible base URL of the delegation backend; requests whose model ends "
                        "in '+delegate' then run with delegation on (the demo's DeepSeek-V4.1-Flash backend)")
    w.add_argument("--backend-model", default="deepseek/deepseek-v4.1-flash")
    w.add_argument("--backend-key-env", default="SAGE_BACKEND_API_KEY")
    w.add_argument("--backend-extra", default='{"reasoning": {"enabled": true}}',
                   help="extra JSON fields for the backend request (thinking on, as in the demo config)")
    w.add_argument("--backend-max-chars", type=int, default=180)
    w.add_argument("--backend-max-tokens", type=int, default=16384)
    w.add_argument("--backend-timeout", type=float, default=420.0)
    w.add_argument("--backend-max-delegations", type=int, default=3,
                   help="delegations per request; the delegate action is masked after the last")
    p = sub.add_parser("proxy")
    p.add_argument("--workers", required=True, help="comma-separated worker base URLs")
    p.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.mode == "worker":
        backend = None
        if args.backend_url:
            key = os.environ.get(args.backend_key_env, "").strip()
            if not key:
                raise SystemExit(f"set {args.backend_key_env} for the delegation backend")
            backend = {"url": args.backend_url, "model": args.backend_model, "key": key,
                       "extra": json.loads(args.backend_extra), "max_chars": args.backend_max_chars,
                       "max_tokens": args.backend_max_tokens, "timeout_s": args.backend_timeout,
                       "max_query_tokens": 256, "max_delegations": args.backend_max_delegations}
        session = DuplexSession(args.checkpoint, args.sage_demo, args.auto_wait_units,
                                args.max_answer_units, args.max_triggers, backend, args.history_words_per_unit)
        uvicorn.run(worker_app(session, args.ffmpeg, args.log), host="0.0.0.0", port=args.port, log_level="warning")
    else:
        uvicorn.run(proxy_app(args.workers.split(",")), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
