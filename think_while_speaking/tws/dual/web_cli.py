"""CLI wiring and process runner for ``python -m tws.dual.web``."""

from __future__ import annotations

import argparse, asyncio, os, signal
from pathlib import Path

import numpy as np
from aiohttp import web

from tws.dual.media import RATE, Clock
from tws.dual.stt import FishStt
from tws.policy.config import FIRST_SEGMENT_MODES


def real_service(args):
    """Build ``VoiceService`` from CLI args (``--mock`` for CPU preview, or OpenAI ``--thinker-url``)."""
    from tws.dual import atd as atd_mod, config as cfg_mod, demo as demo_mod, fish_tts
    from tws.dual.live import LiveSession
    from tws.dual.web import VoiceService
    from tws.model import mock as mock_mod, openai_chat as chat_mod

    closables: list = []
    try:
        if args.mock:
            atd, adapter = None, mock_mod.MockAdapter()
            config = cfg_mod.load_dual(first_segment=getattr(args, "first_segment", "think_first"),
                                       opener_max_tokens=getattr(args, "opener_max_tokens", 20),
                                       opener_grace_tokens=getattr(args, "opener_grace_tokens", 12),
                                       think_mode="always", joint="serial")
            speech, model_name, speech_name = demo_mod.silent_speech(0.05), "mock", "silent"
        else:
            atd = atd_mod.ATDTurnTaking(args.atd_url) if args.turn_taking == "atd" else None
            if atd is not None:
                closables.append(atd)
            adapter = chat_mod.OpenAIChatAdapter.connect(
                args.thinker_url, args.thinker_model, api_key=os.environ.get(args.thinker_key_env, ""),
                tokenizer=args.tokenizer, max_new_tokens=max(8192, args.max_think + 1),
                server_parses=getattr(args, "server_parses", False))
            closables.append(adapter)
            config = cfg_mod.load_dual(**{
                **cfg_mod.ENGINE, "max_think_tokens": args.max_think,
                "first_segment": getattr(args, "first_segment", "think_first"),
                "opener_max_tokens": getattr(args, "opener_max_tokens", 20),
                "opener_grace_tokens": getattr(args, "opener_grace_tokens", 12),
                "system_prompt": getattr(args, "instructions", ""),
                "f_temperature": getattr(args, "temperature_f", None),
                "a_temperature": getattr(args, "temperature_a", None),
                "top_p": getattr(args, "top_p", None),
                "seed": getattr(args, "seed", None),
            })
            speech = fish_tts.build_tts(args.tts, args.tts_url, args.tts_model, args.voice, args.voice_text,
                                        args.tts_key_env, args.fish_key_file)
            closables.append(speech)
            demo_mod.warm_up(adapter, config, np.zeros(RATE, dtype=np.float32))
            if atd is not None:
                atd.wait_ready()
            model_name, speech_name = Path(args.thinker_model.rstrip("/")).name, speech.name
        info = {"model": model_name, "speech": speech_name,
                "turn_taking": "Realtime1-Mini-ATD" if atd is not None else "Energy VAD",
                "transcript": "Fish 实时转写" if args.stt else "关闭",
                "first_segment": config.policy.first_segment, "think_mode": config.think_mode}
        stt = (lambda on_text: FishStt(args.fish_key_file, on_text, key_env=args.tts_key_env)) if args.stt else None
    except BaseException:
        for obj in reversed(closables):
            getattr(obj, "close", lambda: None)()
        raise

    def new_session(clock: Clock, player_factory) -> LiveSession:
        live = LiveSession(adapter, config, speech, clock, turntaking=atd,
                           record=args.record, player_factory=player_factory)
        if atd is not None:
            atd.answering = live.replying
        return live

    return VoiceService(new_session, atd, args.out_root, info, stt_factory=stt), closables


async def serve_forever(service, host: str, port: int) -> None:
    """Serve until SIGTERM / SIGINT: the current conversation is ended and saved before exit."""
    from tws.dual.web import make_app
    runner = web.AppRunner(make_app(service))
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"voice service on http://{host}:{port}", flush=True)
    loop, stop = asyncio.get_running_loop(), asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
        print("shutting down: the current conversation ends and is saved first", flush=True)
        await service.shutdown()
    finally:
        await runner.cleanup()
        print("voice service stopped", flush=True)


def parser() -> argparse.ArgumentParser:
    from tws.dual.atd import DEFAULT_ATD_URL
    from tws.dual.realtime_session import INSTRUCTIONS
    from tws.dual.web import OUT_ROOT
    from tws.model.openai_chat import DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL
    p = argparse.ArgumentParser(description="Online voice conversation server (browser AudioWorklets over /ws).")
    for flag, kw in [("--thinker-url", {"default": os.environ.get("THINKER_URL", DEFAULT_THINKER_URL)}),
                     ("--thinker-model", {"default": os.environ.get("TWS_MODEL", DEFAULT_THINKER_MODEL)}),
                     ("--thinker-key-env", {"default": "THINKER_API_KEY"}), ("--tokenizer", {"default": ""}),
                     ("--instructions", {"default": INSTRUCTIONS}), ("--mock", {"action": "store_true"}),
                     ("--server-parses", {"action": "store_true"}), ("--stt", {"action": "store_true"}),
                     ("--first-segment", {"choices": list(FIRST_SEGMENT_MODES), "default": "think_first"}),
                     ("--opener-max-tokens", {"type": int, "default": 20}),
                     ("--opener-grace-tokens", {"type": int, "default": 12}),
                     ("--turn-taking", {"choices": ["atd", "vad"], "default": "atd"}),
                     ("--atd-url", {"default": os.environ.get("ATD_URL", DEFAULT_ATD_URL)}),
                     ("--max-think", {"type": int, "default": 8192}),
                     ("--temperature-f", {"type": float, "default": None}),
                     ("--temperature-a", {"type": float, "default": None}),
                     ("--top-p", {"type": float, "default": None}),
                     ("--seed", {"type": int, "default": None}),
                     ("--tts-key-env", {"default": "FISH_API_KEY"}),
                     ("--tts", {"choices": ["server", "fish"], "default": "server"}),
                     ("--no-record", {"dest": "record", "action": "store_false"}), ("--out-root", {"default": OUT_ROOT}),
                     ("--host", {"default": "127.0.0.1"}), ("--port", {"type": int, "default": 8765})]:
        p.add_argument(flag, **kw)
    for flag in ("--tts-url", "--tts-model", "--fish-key-file", "--voice", "--voice-text"):
        p.add_argument(flag, default="")
    return p


def main() -> None:
    args = parser().parse_args()
    service, closables = real_service(args)
    try:
        asyncio.run(serve_forever(service, args.host, args.port))
    finally:
        for obj in reversed(closables):
            getattr(obj, "close", lambda: None)()
