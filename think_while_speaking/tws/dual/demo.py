"""Offline WAV replay CLI for the training-free dual-stream Think-While-Speaking runtime.

Replays one user audio file (plus an optional barge-in clip) through a live ``LiveSession``
backed by an SGLang ``/generate`` server, ``realtime/atd_server`` (or built-in energy VAD),
and Fish Audio streaming TTS (or silent paced playback), saving ``conversation.wav``,
``events.jsonl``, and ``turns.json`` under ``--out``.

    python -m tws.dual.demo --engine http://127.0.0.1:30112 \\
        --checkpoint fishaudio/realtime1-mini-thinker \\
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
from tws.model.remote import RemoteAdapter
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
    clips = [Clip(np.asarray(audio, dtype=np.float32), at=0.32)]
    if barge_audio is not None:
        clips.append(Clip(np.asarray(barge_audio, dtype=np.float32),
                          when=lambda: live.player.consumed.get(1, 0.0) >= barge_after))
    until = live.run(FileMic(clips), max_seconds=180.0)
    report = live.save(out, until)
    times = {g: turn_latency(live.events, report["spans"], g) for g in report["turns"]}
    if atd is not None:
        with open(out / "atd_ticks.jsonl", "w") as f:
            for tick in atd.ticks:
                f.write(json.dumps(tick, ensure_ascii=False) + "\n")
    return {"turns": report["turns"], "times": times}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", required=True, help="SGLang server URL exposing /generate")
    parser.add_argument("--checkpoint", default=os.environ.get("TWS_MODEL", "fishaudio/realtime1-mini-thinker"),
                        help="Hugging Face repo ID or local checkpoint directory")
    parser.add_argument("--wav", required=True, help="Path to user question audio file (any soundfile format)")
    parser.add_argument("--barge-wav", default="", help="Optional barge-in audio file replayed mid-answer")
    parser.add_argument("--out", required=True, help="Output directory for conversation.wav and logs")
    parser.add_argument("--max-think", type=int, default=8192)
    parser.add_argument("--turn-taking", choices=["atd", "vad"], default="vad")
    parser.add_argument("--atd-url", default=os.environ.get("ATD_URL", DEFAULT_ATD_URL))
    parser.add_argument("--tts", choices=["server", "fish", "silent"], default="server",
                        help="server: /v1/audio/speech (s2-pro); fish: Fish Audio /v1/tts; silent: no TTS")
    parser.add_argument("--tts-url", default="")
    parser.add_argument("--tts-model", default="")
    parser.add_argument("--tts-key-env", default="FISH_API_KEY")
    parser.add_argument("--fish-key-file", default="")
    parser.add_argument("--voice", default="")
    parser.add_argument("--voice-text", default="")
    args = parser.parse_args()

    audio = load_audio(args.wav).numpy()
    barge = load_audio(args.barge_wav).numpy() if args.barge_wav else None
    atd = ATDTurnTaking(args.atd_url) if args.turn_taking == "atd" else None
    adapter = RemoteAdapter.connect(args.engine, args.checkpoint, max_new_tokens=max(2048, args.max_think + 1))
    config = load_dual(max_think_tokens=args.max_think, **ENGINE)
    speech = silent_speech() if args.tts == "silent" else build_tts(
        args.tts, args.tts_url, args.tts_model, args.voice, args.voice_text, args.tts_key_env, args.fish_key_file
    )

    warm_up(adapter, config, np.zeros(RATE, dtype=np.float32))
    if atd is not None:
        atd.wait_ready()
    try:
        summary = run_wav(adapter, config, speech, audio, Path(args.out), atd=atd, barge_audio=barge)
    finally:
        if atd is not None:
            atd.close()
        if hasattr(speech, "close"):
            speech.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
