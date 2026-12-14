"""PersonaPlex (NVIDIA personaplex-7b-v1) / PersonaPlex-RL full-duplex evaluation gateway (OpenAI chat face).

PersonaPlex is a Moshi-architecture speech-to-speech model: every 80 ms frame it reads the user's audio
codes and emits its own text token (inner monologue) and audio codes. Its only input is the user's audio
stream (plus a voice prompt and a text "persona" prompt before the conversation). This gateway plays
each chat request through one fresh session of the official PersonaPlex inference code
(github.com/NVIDIA/personaplex, moshi/ LMGen, as in moshi.offline) so fish-rt-eval's openai_chat client (an
HTTP backend) can drive it.

How a request is played (plain mode, no thinking):

* System prompt: voice prompt NATF2 (the official offline example's) and the official "Assistant role"
  text prompt (README Prompting Guide; FullDuplexBench user-interruption setting):
  "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
  The request's own system message, if any, is ignored and counted.
* The model has no text input, so the text of a user turn (the MMAU, MMAR, MMSU question and options) is
  SPOKEN, exactly as for VoiceChat (voicechat_gateway.py): spoken_text.py
  (Fish Audio s2-pro, fixed voice "Adrian", shared cache; empty padded option lines such as "C. " are
  not spoken), played after the turn's audio with a 0.4 s gap; user turns are 0.48 s apart. This is a
  protocol difference from the text-question models (the question is heard, not read).
* An assistant turn in the history (AudioMC) is written as the model's own speech: the text is
  synthesized with the same TTS voice, encoded with Mimi and forced into the agent audio channels, and
  its text tokens are forced into the text channel, spread over the speech frames (pad tokens between
  them); the user channel hears silence meanwhile. (VoiceChat teacher-forces the text only; a Moshi
  model's history lives in its own audio channels, so it gets audio as well.)
* While the user speaks (benchmark audio, spoken question, the trigger prompt) the model is forced to
  listen: its text channel is forced to the pad token and its audio channels to Mimi codes of silence,
  so it cannot answer part of a clip or talk over the question (the protocol of the Sage and MiniCPM-o
  gateways). It answers after the user's last speech ends.
* After the final user turn the user channel is silent. The answer ends when the model has spoken and
  then stays silent (pad tokens only) for --end-silence-s, or at --max-answer-s. If it says nothing for
  --auto-wait-s, the spoken prompt "Please answer the question." is played (at most --max-triggers times).
* Sampling: the model's own defaults (text temperature 0.7 top-k 25, audio temperature 0.8 top-k 250),
  seeded per request (--seed) so a rerun gives the same answer.

Moshika-RL (kyutai/moshika-rl-seamless) is a plain Moshi model (no voice or text prompt; context 3000):
--plain-moshi loads it with the PersonaPlex loader (its depformer is widened to the user codebooks by
copying, as PersonaPlex was initialised from Moshi; those extra steps only predict user tokens, which are
always given) and, as its model card does, starts each session with 3 s of silence so it can say its
opening line (discarded) before the user speaks. Everything else is as above.

    python personaplex_gateway.py worker --hf-dir /path/to/personaplex-7b-v1 --port 19810
    python personaplex_gateway.py proxy --workers http://h:19810,http://h:19811 --port 19800
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spoken_text import CACHE_DIR, FishTTS, render_for_speech  # noqa: E402  (shared with voicechat_gateway.py)

LOG = logging.getLogger("personaplex_gateway")
SR = 24000  # Mimi sample rate
TEXT_PROMPT = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
TRIGGER = "Please answer the question."
PAD, EPAD = 3, 0


# --------------------------------------------------------------------------------------- audio helpers
def decode_audio(raw: bytes, ffmpeg: str):
    import numpy as np

    out = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
        input=raw, capture_output=True,
    )
    if out.returncode != 0 or not out.stdout:
        raise ValueError(f"ffmpeg could not decode audio: {out.stderr.decode(errors='replace')[:200]}")
    return np.frombuffer(out.stdout, dtype="<f4").copy()


def parse_turns(messages: list[dict], ffmpeg: str) -> tuple[str | None, list[dict]]:
    system, turns = None, []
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
                if part.get("type") == "audio_url":
                    url = part["audio_url"]["url"]
                    if not url.startswith("data:") or ";base64," not in url:
                        raise ValueError("audio_url must be a base64 data URL")
                    raw = base64.b64decode(url.split(";base64,", 1)[1])
                else:
                    raw = base64.b64decode(part["input_audio"]["data"])
                audio = decode_audio(raw, ffmpeg)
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


# --------------------------------------------------------------------------------------- the session
class DuplexSession:
    """One loaded PersonaPlex checkpoint; sessions run one at a time."""

    def __init__(self, args) -> None:
        import sentencepiece
        import torch
        from moshi.models import LMGen, loaders

        self.torch = torch
        self.args = args
        hf = Path(args.hf_dir)
        device = "cuda"
        self.device = device
        self.mimi = loaders.get_mimi(str(hf / loaders.MIMI_NAME), device)
        self.other_mimi = loaders.get_mimi(str(hf / loaders.MIMI_NAME), device)
        self.tok = sentencepiece.SentencePieceProcessor(str(hf / loaders.TEXT_TOKENIZER_NAME))
        if args.plain_moshi:
            loaders._lm_kwargs = {**loaders._lm_kwargs, "context": 3000}  # Moshi's own context (config.json)
            original_load = loaders.load_file

            def load_file(*a, **k):
                # Widening the depformer to 16 steps copies embeddings 0..6 to 8..14; depformer_emb.7 (the
                # input of the step that predicts user codebook 0, always given) has no source: reuse 6.
                sd = original_load(*a, **k)
                sd.setdefault("depformer_emb.7.weight", sd["depformer_emb.6.weight"].clone())
                return sd

            loaders.load_file = load_file
        lm = loaders.get_moshi_lm(str(hf / loaders.MOSHI_NAME), device=device)
        lm.eval()
        self.frame = int(self.mimi.sample_rate / self.mimi.frame_rate)  # 1920 samples = 80 ms
        self.fps = self.mimi.frame_rate
        self.lm_gen = LMGen(
            lm, audio_silence_frame_cnt=int(0.5 * self.mimi.frame_rate), sample_rate=self.mimi.sample_rate,
            device=device, frame_rate=self.mimi.frame_rate, use_sampling=not args.greedy,
            temp=0.8, temp_text=0.7, top_k=250, top_k_text=25,
            prefill_system_prompt=not args.plain_moshi, pin_system_prompt=not args.plain_moshi,
            max_pinned_frames=512,
        )
        self.mimi.streaming_forever(1)
        self.other_mimi.streaming_forever(1)
        self.lm_gen.streaming_forever(1)
        if not args.plain_moshi:
            self.lm_gen.load_voice_prompt_embeddings(str(Path(args.voice_dir) / args.voice))
            self.lm_gen.text_prompt_tokens = self.tok.encode(f"<system> {TEXT_PROMPT} <system>")
        self._warmup()
        import numpy as np

        self._silence = np.zeros(self.frame, dtype=np.float32)
        # Mimi codes of agent silence, used while the model is forced to listen: a steady-state encoding
        # of zeros (the codes of silence stop changing after a few frames of streaming context)
        self.other_mimi.reset_streaming()
        for _ in range(8):
            self._silence_codes = self._encode(self.other_mimi, self._silence).clone()
        self.other_mimi.reset_streaming()
        self.tts = FishTTS(args.tts_cache, ffmpeg=args.ffmpeg)
        self.lock = threading.Lock()
        self.last_failed = None

    def _warmup(self) -> None:
        torch = self.torch
        for _ in range(4):
            chunk = torch.zeros(1, 1, self.frame, dtype=torch.float32, device=self.device)
            codes = self.mimi.encode(chunk)
            self.other_mimi.encode(chunk)
            for c in range(codes.shape[-1]):
                tokens = self.lm_gen.step(codes[:, :, c:c + 1])
                if tokens is not None:
                    self.mimi.decode(tokens[:, 1:9])
                    self.other_mimi.decode(tokens[:, 1:9])
        torch.cuda.synchronize()

    def _speech(self, text: str):
        """Shared-cache TTS of rendered ``text`` (16 kHz WAV), decoded to 24 kHz like the benchmark audio."""
        self.tts.speak(text)  # synthesizes into the shared cache if needed
        return decode_audio(self.tts.path(text).read_bytes(), self.args.ffmpeg)

    def _seed(self) -> None:
        import random

        import numpy as np

        seed = self.args.seed
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        random.seed(seed)
        np.random.seed(seed)

    def _frames(self, audio):
        """Split audio (float32, 24 kHz) into whole 80 ms frames (zero-padded)."""
        import numpy as np

        n = -(-len(audio) // self.frame) if len(audio) else 0
        padded = np.zeros(n * self.frame, dtype=np.float32)
        padded[:len(audio)] = audio
        return padded.reshape(n, self.frame)

    def _encode(self, mimi, frame):
        t = self.torch.from_numpy(frame).to(self.device).view(1, 1, -1)
        return mimi.encode(t)  # [1, 8, 1]

    def _token_text(self, token: int) -> str:
        if token in (PAD, EPAD, 1, 2):
            return ""
        return self.tok.id_to_piece(token).replace("▁", " ")

    def _listen(self, audio) -> int:
        """Play user audio while the model is forced to listen (pad text, silent audio codes). Mimi encodes
        frame by frame (its streaming encoder is CUDA-graphed for one frame). Returns frames played."""
        frames = self._frames(audio)
        pad = self.torch.tensor([PAD], device=self.device)
        for frame in frames:
            self.lm_gen.step(input_tokens=self._encode(self.mimi, frame), moshi_tokens=self._silence_codes,
                             text_token=pad)
        return len(frames)

    def _step_user(self, frame) -> str:
        """One frame of user audio; the model samples its text and audio. Returns the text it emitted. The
        model's audio is never decoded: only its text is used, and the LM does not read decoded audio."""
        codes = self._encode(self.mimi, frame)
        tokens = self.lm_gen.step(codes)
        if tokens is None:
            return ""
        return self._token_text(int(tokens[0, 0, 0].item()))

    def _assistant_turn(self, text: str) -> int:
        """Force an assistant turn: TTS speech into the agent audio channels, its text tokens spread over
        the speech frames (pad between them, end-of-pad before each); the user channel hears silence.
        Returns the number of frames."""
        torch = self.torch
        speech = self._frames(self._speech(render_for_speech(text)))
        n = len(speech)
        if not n:
            return 0
        ids = self.tok.encode(text.strip())
        text_at: dict[int, int] = {}
        for i, tid in enumerate(ids):
            text_at.setdefault(min(n - 1, int(i * n / len(ids))), tid)  # more tokens than frames never happens
        for f in range(n):
            tt = text_at.get(f, EPAD if f + 1 in text_at else PAD)
            self.lm_gen.step(input_tokens=self._encode(self.mimi, self._silence),
                             moshi_tokens=self._encode(self.other_mimi, speech[f]),
                             text_token=torch.tensor([tt], device=self.device))
        return n

    def run(self, turns: list[dict]) -> tuple[str, dict]:
        import numpy as np

        a = self.args
        silence = np.zeros(self.frame, dtype=np.float32)
        gap = np.zeros(int(self.args.text_gap_s * SR), dtype=np.float32)
        stats = {"frames": 0, "user_frames": 0, "assistant_frames": 0, "question_tts_s": 0.0, "triggers": 0,
                 "answer_frames": 0, "ended": False, "frames_before_answer": 0}
        with self.lock, self.torch.inference_mode():
            self._seed()
            self.mimi.reset_streaming()
            self.other_mimi.reset_streaming()
            self.lm_gen.reset_streaming()
            if self.args.plain_moshi:
                for _ in range(int(3 * self.fps)):  # opening line, discarded
                    self._step_user(self._silence)
            else:
                self.lm_gen.step_system_prompts(self.mimi)
                self.mimi.reset_streaming()

            def play(audio) -> None:
                n = self._listen(audio)
                stats["frames"] += n
                stats["user_frames"] += n

            for i, turn in enumerate(turns):
                last = i == len(turns) - 1
                if turn["role"] == "user":
                    if turn["audio"] is not None:
                        play(turn["audio"])
                    if turn["text"]:
                        q = self._speech(render_for_speech(turn["text"]))
                        stats["question_tts_s"] += round(len(q) / SR, 2)
                        play(np.concatenate([gap, q]) if turn["audio"] is not None else q)
                    if not last:
                        play(np.zeros(int(self.args.turn_gap_s * SR), dtype=np.float32))
                else:
                    n = self._assistant_turn(turn["text"])
                    stats["frames"] += n
                    stats["assistant_frames"] += n

            answer: list[str] = []
            quiet = 0
            idle = 0
            max_frames = int(a.max_answer_s * self.fps)
            while stats["answer_frames"] + stats["frames_before_answer"] < max_frames:
                piece = self._step_user(silence)
                stats["frames"] += 1
                if piece:
                    answer.append(piece)
                    quiet = 0
                    idle = 0
                elif answer:
                    quiet += 1
                else:
                    idle += 1
                if answer:
                    stats["answer_frames"] += 1
                    if quiet >= a.end_silence_s * self.fps:
                        stats["ended"] = True
                        break
                else:
                    stats["frames_before_answer"] += 1
                    if idle >= a.auto_wait_s * self.fps and stats["triggers"] < a.max_triggers:
                        stats["triggers"] += 1
                        idle = 0
                        stats["frames"] += self._listen(self._speech(TRIGGER))
            text = "".join(answer).strip()
            if not text:
                self.last_failed = dict(stats)
                raise NoAnswer(f"no answer after {stats['triggers']} prompts")
        return text, stats


class NoAnswer(RuntimeError):
    """The model stayed silent through every prompt. Sampling is seeded per request, so a retry
    would replay the same session: the worker answers 422 (not retried) instead of 5xx."""


# --------------------------------------------------------------------------------------- web apps
def worker_app(session: DuplexSession, ffmpeg: str, log_path: str | None, model_id: str, worker_name: str = ""):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()
    log_lock = threading.Lock()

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
            text, stats = await asyncio.to_thread(session.run, turns)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - a 5xx lets the client retry; NoAnswer is 422
            LOG.exception("session %s failed", request_id)
            failed, session.last_failed = session.last_failed, None
            if log_path and failed:
                with log_lock, open(log_path, "a") as handle:
                    handle.write(json.dumps({**failed, "request_id": request_id, "error": str(exc),
                                             "t_end": round(time.time(), 1), "worker": worker_name}) + "\n")
            status = 422 if isinstance(exc, NoAnswer) else 500
            raise HTTPException(status_code=status, detail=f"{type(exc).__name__}: {exc}")
        stats.update(request_id=request_id, seconds=round(time.time() - started, 3), t_end=round(time.time(), 1),
                     worker=worker_name,
                     system_prompt_ignored=bool(system), answer_chars=len(text), answer=text[:500])
        if log_path:
            with log_lock, open(log_path, "a") as handle:
                handle.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop" if stats["ended"] else "length"}],
            "usage": {"duplex_frames": stats["frames"]},
            "personaplex_duplex": stats,
        }

    return app


def proxy_app(workers: list[str], cache_path: str | None = None):
    """Round-robin over free workers. With cache_path, a request whose body is byte-identical to one
    already answered (200 or the deterministic 422 no-answer) gets the stored reply: sessions are
    seeded, so the replay would be identical. Big Bench Audio sends every item three times.
    Delete the cache file whenever the session protocol or the checkpoint changes."""
    import hashlib

    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI()
    free: asyncio.Queue = asyncio.Queue()
    for url in workers:
        free.put_nowait(url.rstrip("/"))
    client = httpx.AsyncClient(timeout=httpx.Timeout(7200.0, connect=30.0))
    cache: dict[str, dict] = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a line cut short by a kill
                cache[row["key"]] = row
    LOG.info("proxy: %d workers, %d cached replies", len(workers), len(cache))

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": "personaplex-duplex", "object": "model"}], "workers": len(workers),
                "cached": len(cache)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        key = hashlib.sha256(body).hexdigest()
        if key in cache:
            return JSONResponse(status_code=cache[key]["status"], content=cache[key]["content"])
        url = await free.get()
        try:
            response = await client.post(f"{url}/v1/chat/completions", content=body,
                                         headers={"Content-Type": "application/json"})
            content = response.json()
        finally:
            free.put_nowait(url)
        if cache_path and response.status_code in (200, 422):
            cache[key] = {"key": key, "status": response.status_code, "content": content}
            with open(cache_path, "a") as handle:
                handle.write(json.dumps(cache[key], ensure_ascii=False) + "\n")
        return JSONResponse(status_code=response.status_code, content=content)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--hf-dir", required=True, help="downloaded checkpoint dir (model.safetensors, Mimi, tokenizer)")
    w.add_argument("--model-id", default="personaplex-7b-v1")
    w.add_argument("--voice-dir", default=None, help="extracted voices/ directory (voices.tgz)")
    w.add_argument("--plain-moshi", action="store_true", help="plain Moshi checkpoint (Moshika-RL), no prompts")
    w.add_argument("--voice", default="NATF2.pt")
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    w.add_argument("--tts-cache", default=CACHE_DIR, help="shared spoken-text cache (spoken_text.py)")
    w.add_argument("--text-gap-s", type=float, default=0.4, help="silence between a turn's audio and its spoken text")
    w.add_argument("--turn-gap-s", type=float, default=0.48, help="silence after a non-final user turn")
    w.add_argument("--seed", type=int, default=42424242)
    w.add_argument("--greedy", action="store_true")
    w.add_argument("--auto-wait-s", type=float, default=5.0)
    w.add_argument("--max-triggers", type=int, default=2)
    w.add_argument("--end-silence-s", type=float, default=2.0)
    w.add_argument("--max-answer-s", type=float, default=60.0)
    w.add_argument("--log", default=None, help="append per-request session stats (JSONL)")
    p = sub.add_parser("proxy")
    p.add_argument("--workers", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--cache", default=None, help="JSONL of replies to replay for byte-identical requests")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.mode == "worker":
        session = DuplexSession(args)
        uvicorn.run(worker_app(session, args.ffmpeg, args.log, args.model_id, f"{socket.gethostname()}:{args.port}"), host="0.0.0.0", port=args.port,
                    log_level="warning")
    else:
        uvicorn.run(proxy_app(args.workers.split(","), args.cache), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
