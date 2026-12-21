"""Offline WAV replay CLI for the training-free dual-stream Think-While-Speaking runtime.

Replays one user audio file (plus an optional barge-in clip) through a live ``LiveSession``
backed by a public OpenAI-compatible ``/v1/chat/completions`` server (``vLLM-Omni`` / ``SGLang-Omni``),
``realtime/atd_server`` (or built-in energy VAD), and ``s2-pro`` / Fish Audio streaming TTS (or silent
paced playback), saving ``conversation.wav``, ``events.jsonl``, and ``turns.json`` under ``--out``.

    python -m tws.dual.demo --thinker-url http://127.0.0.1:8000/v1 \\
        --thinker-model fishaudio/realtime1-mini-thinker \\
        --wav question.wav --out ./demo_out
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from tws.dual import joint
from tws.dual.atd import ATDTurnTaking, DEFAULT_ATD_URL
from tws.dual.config import ENGINE, load_dual
from tws.dual.fish_tts import build_tts
from tws.dual.live import LiveSession
from tws.dual.media import CHUNK_SECONDS, RATE, Clip, Clock, FileMic
from tws.dual.timing import turn_latency
from tws.dual.turn import DualTurn
from tws.model.audio import load_audio
from tws.model.openai_chat import DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL, OpenAIChatAdapter
from tws.policy.config import FIRST_SEGMENT_MODES
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn


def chunked(audio: np.ndarray, pad: bool = False) -> list[UserChunk]:
    """Slice 16 kHz mono PCM into 320 ms ``UserChunk``s."""
    step = int(CHUNK_SECONDS * RATE)
    if pad and len(audio) % step:
        audio = np.concatenate([audio, np.zeros(step - len(audio) % step, np.float32)])
    return [UserChunk((i + 1) * CHUNK_SECONDS, audio[i * step : (i + 1) * step]) for i in range(len(audio) // step)]


def warm_up(adapter, config, audio: np.ndarray) -> None:
    """Run one tiny untimed turn to warm up the engine connection and caches."""
    chunks = chunked(audio, pad=True)
    if not chunks:
        chunks = [UserChunk(CHUNK_SECONDS, np.zeros(int(CHUNK_SECONDS * RATE), np.float32))]
    turn = DualTurn(adapter, config, [Turn("user", audio=chunks)], think=True)
    try:
        turn.step_think(16)
        turn.begin_call()
        while turn.calling:
            joint.tick(turn, config.joint)
        for _ in range(2):
            turn.step_answer()
    finally:
        turn.release()


def silent_speech(seconds_per_char: float = 0.08):
    """Paced silent PCM generator for running without a TTS API key."""
    def synthesize(text: str) -> np.ndarray:
        n = max(int(0.25 * RATE), int(len(text) * seconds_per_char * RATE))
        return np.zeros(n, dtype=np.float32)

    return synthesize


def run_wav(adapter, config, speech, audio: np.ndarray, out: Path, atd: ATDTurnTaking | None = None,
            barge_audio: np.ndarray | None = None, barge_after: float = 0.5) -> dict:
    """Replay ``audio`` (and optional ``barge_audio`` after playback begins) and save artifacts."""
    clock = Clock()
    if atd is not None:
        atd.reset()
    live = LiveSession(adapter, config, speech, clock, turntaking=atd)
    if atd is not None:
        atd.answering = live.replying
    mic = FileMic([Clip(np.asarray(audio, dtype=np.float32), at=0.32)])
    if barge_audio is not None:
        barge_clip = Clip(
            np.asarray(barge_audio, dtype=np.float32),
            when=lambda: (live.active is not None and live.active != live.draft
                          and live.player.consumed.get(live.active, 0.0) >= barge_after),
        )
        mic.pending.append(barge_clip)
        # Drop an unreachable barge-in clip if a committed (non-draft) turn finishes before barge_after.
        orig_end = live._maybe_finish
        orig_term = live._end

        def _drop_barge() -> None:
            mic.pending[:] = [c for c in mic.pending if c is not barge_clip]

        def _watch_finish() -> None:
            orig_end()
            if any(s == "done" for s in live.status.values()):
                _drop_barge()

        def _watch_end(g: int, status: str) -> None:
            was_draft = g == live.draft
            orig_term(g, status)
            if not was_draft and status in ("done", "failed", "cancelled"):
                _drop_barge()

        live._maybe_finish = _watch_finish
        live._end = _watch_end
    until = live.run(mic, max_seconds=180.0)
    report = live.save(out, until)
    times = {g: turn_latency(live.events, report["spans"], g) for g in report["turns"]}
    if atd is not None:
        with open(out / "atd_ticks.jsonl", "w") as f:
            for tick in atd.ticks:
                f.write(json.dumps(tick, ensure_ascii=False) + "\n")
    return {"turns": report["turns"], "times": times}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--thinker-url", default=os.environ.get("THINKER_URL", DEFAULT_THINKER_URL),
                        help="OpenAI-compatible /v1 base URL (vLLM-Omni / SGLang-Omni)")
    parser.add_argument("--thinker-model", default=os.environ.get("TWS_MODEL", DEFAULT_THINKER_MODEL),
                        help="Model name on the OpenAI-compatible server")
    parser.add_argument("--thinker-key-env", default="THINKER_API_KEY", help="Env var holding optional thinker API key")
    parser.add_argument("--tokenizer", default="", help="Optional HF repo/dir for exact token pacing ('none' = byte fallback)")
    parser.add_argument("--server-parses", action="store_true", help="Server enables --reasoning-parser / --tool-call-parser")
    parser.add_argument("--mock", action="store_true", help="run locally on CPU with MockAdapter and silent audio")
    parser.add_argument("--wav", default="", help="Path to user question audio file (optional with --mock)")
    parser.add_argument("--barge-wav", default="", help="Optional barge-in audio file replayed mid-answer")
    parser.add_argument("--out", required=True, help="Output directory for conversation.wav and logs")
    parser.add_argument("--max-think", type=int, default=8192)
    parser.add_argument("--temperature-f", type=float, default=None)
    parser.add_argument("--temperature-a", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--first-segment", choices=list(FIRST_SEGMENT_MODES), default="think_first")
    parser.add_argument("--opener-max-tokens", type=int, default=20)
    parser.add_argument("--opener-grace-tokens", type=int, default=12)
    parser.add_argument("--turn-taking", choices=["atd", "vad"], default="vad")
    parser.add_argument("--atd-url", default=os.environ.get("ATD_URL", DEFAULT_ATD_URL))
    parser.add_argument("--tts", choices=["server", "fish", "silent"], default="server",
                        help="server: local /v1/audio/speech (s2-pro); fish: hosted Fish Audio /v1/tts; silent: no TTS")
    parser.add_argument("--tts-url", default="")
    parser.add_argument("--tts-model", default="")
    parser.add_argument("--tts-key-env", default="FISH_API_KEY")
    parser.add_argument("--fish-key-file", default="")
    parser.add_argument("--voice", default="")
    parser.add_argument("--voice-text", default="")
    args = parser.parse_args()

    if args.wav:
        audio = load_audio(args.wav).numpy()
    elif args.mock:
        audio = (0.1 * np.sin(np.arange(RATE) * 2 * np.pi * 440 / RATE)).astype(np.float32)
    else:
        raise SystemExit("Pass --wav PATH (or --mock for a synthetic CPU demo).")
    barge = load_audio(args.barge_wav).numpy() if args.barge_wav else None
    closables: list = []
    try:
        if args.mock:
            from tws.model.mock import MockAdapter
            atd, adapter = None, MockAdapter()
            config = load_dual(first_segment=args.first_segment, opener_max_tokens=args.opener_max_tokens,
                               opener_grace_tokens=args.opener_grace_tokens, think_mode="always", joint="serial")
            speech = silent_speech(0.02)
        else:
            atd = ATDTurnTaking(args.atd_url) if args.turn_taking == "atd" else None
            if atd is not None:
                closables.append(atd)
            adapter = OpenAIChatAdapter.connect(
                args.thinker_url, args.thinker_model, api_key=os.environ.get(args.thinker_key_env, ""),
                tokenizer=args.tokenizer, max_new_tokens=max(8192, args.max_think + 1),
                server_parses=args.server_parses,
            )
            closables.append(adapter)
            config = load_dual(**{**ENGINE, "max_think_tokens": args.max_think, "first_segment": args.first_segment,
                                  "opener_max_tokens": args.opener_max_tokens,
                                  "opener_grace_tokens": args.opener_grace_tokens,
                                  "f_temperature": args.temperature_f, "a_temperature": args.temperature_a,
                                  "top_p": args.top_p, "seed": args.seed})
            speech = silent_speech() if args.tts == "silent" else build_tts(
                args.tts, args.tts_url, args.tts_model, args.voice, args.voice_text, args.tts_key_env, args.fish_key_file
            )
            if hasattr(speech, "close"):
                closables.append(speech)
        warm_up(adapter, config, np.zeros(RATE, dtype=np.float32))
        if atd is not None:
            atd.wait_ready()
        summary = run_wav(adapter, config, speech, audio, Path(args.out), atd=atd, barge_audio=barge)
    finally:
        for obj in reversed(closables):
            getattr(obj, "close", lambda: None)()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
