"""The duplex server: ``ws://HOST:PORT/v1/realtime`` (OpenAI Realtime protocol) and ``GET /health``.

    python -m fish_duplex.server --atd-url ws://127.0.0.1:9300/v1/atd/session \\
        --thinker-url http://127.0.0.1:8000/v1 --thinker-model fishaudio/realtime1-mini-thinker \\
        --tts-url http://127.0.0.1:8091/v1
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import aiohttp
from aiohttp import web

from .atd import TurnDetector
from .session import Session
from .thinker import Thinker
from .tts import FishApi, SpeechServer

log = logging.getLogger("fish_duplex")
ARGS, SESSIONS, HTTP, THINKER, TTS = (web.AppKey(name, object) for name in ("args", "sessions", "http", "thinker", "tts"))
VOICE = Path(__file__).resolve().parent.parent / "voices" / "agent.wav"     # made by s2-pro itself, nobody's voice
INSTRUCTIONS = "You are a helpful voice assistant. Keep your replies short and conversational."


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8795)
    p.add_argument("--max-sessions", type=int, default=12, help="calls at once; more are refused")
    p.add_argument("--no-fillers", action="store_true", help='no "one moment, let me check" while the agent works')
    p.add_argument("--instructions", default=INSTRUCTIONS, help="for clients that send none")
    g = p.add_argument_group("turn detection (Realtime1-Mini-ATD)")
    g.add_argument("--atd-url", default="ws://127.0.0.1:9300/v1/atd/session")
    g = p.add_argument_group("agent model (Realtime1-Mini-Thinker), an OpenAI-compatible server")
    g.add_argument("--thinker-url", default="http://127.0.0.1:8000/v1")
    g.add_argument("--thinker-model", default="fishaudio/realtime1-mini-thinker")
    g.add_argument("--thinker-key-env", default="THINKER_API_KEY", help="environment variable with its key, if it needs one")
    g.add_argument("--temperature", type=float, default=0.6)
    g.add_argument("--no-thinking", action="store_true")
    g.add_argument("--server-parses", action="store_true",
                   help="the server runs with a reasoning parser and a tool-call parser: use both. Needed for servers that leave "
                        "the tools out of the prompt when tool_choice is none (SGLang)")
    g = p.add_argument_group("speech (the agent's voice)")
    g.add_argument("--tts", choices=("server", "fish"), default="server",
                   help="server: an OpenAI-style /v1/audio/speech (SGLang-Omni, vLLM-Omni); fish: the Fish Audio API or a "
                        "fish-speech API server")
    g.add_argument("--tts-url", help="default: http://127.0.0.1:8091/v1 or https://api.fish.audio")
    g.add_argument("--tts-model", help="default: fishaudio/s2-pro (server), s2-pro (fish)")
    g.add_argument("--tts-key-env", default="FISH_API_KEY")
    g.add_argument("--tts-concurrency", type=int, default=8)
    g.add_argument("--voice", help="server: a clip of the voice to speak with (default: voices/agent.wav); fish: a voice id")
    g.add_argument("--voice-text", help="server: what the clip says (default: the .txt file beside it)")
    return p


async def realtime(request: web.Request) -> web.WebSocketResponse:
    app, args = request.app, request.app[ARGS]
    ws = web.WebSocketResponse(max_msg_size=2 ** 24, heartbeat=30)
    await ws.prepare(request)
    if len(app[SESSIONS]) >= args.max_sessions:
        return await refuse(ws, f"all {args.max_sessions} sessions are in use")
    app[SESSIONS].add(ws)                                    # the place is taken before anything is awaited
    try:
        try:
            detector = await TurnDetector.open(app[HTTP], args.atd_url)
        except (aiohttp.ClientError, OSError) as exc:
            return await refuse(ws, f"the turn detector is not available: {exc}")
        session = Session(ws, detector, app[THINKER], app[TTS], args.instructions, fillers=not args.no_fillers)
        log.info("%s opened (%d calls)", session.id, len(app[SESSIONS]))
        await session.run()
        log.info("%s closed after %.0f s of audio", session.id, session.now)
    finally:
        app[SESSIONS].discard(ws)
    return ws


async def refuse(ws: web.WebSocketResponse, message: str) -> web.WebSocketResponse:
    await ws.send_json({"type": "error", "error": {"type": "server_error", "message": message}})
    await ws.close()
    return ws


async def health(request: web.Request) -> web.Response:
    args = request.app[ARGS]
    return web.json_response({"ok": True, "sessions": len(request.app[SESSIONS]), "capacity": args.max_sessions})


async def start(app: web.Application) -> None:
    args = app[ARGS]
    # an idle connection is given up before the servers close it (uvicorn after 5 s), or a request could run into that moment
    app[HTTP] = http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
    app[THINKER] = Thinker(http, args.thinker_url, args.thinker_model, os.environ.get(args.thinker_key_env),
                           args.temperature, think=not args.no_thinking, server_parses=args.server_parses)
    if args.tts == "fish":
        key = os.environ.get(args.tts_key_env, "")
        app[TTS] = FishApi(http, args.tts_url or "https://api.fish.audio", key, args.tts_model or "s2-pro", args.voice,
                           args.tts_concurrency)
    else:
        app[TTS] = SpeechServer(http, args.tts_url or "http://127.0.0.1:8091/v1", args.tts_model or "fishaudio/s2-pro",
                                Path(args.voice), args.voice_text, args.tts_concurrency)


async def stop(app: web.Application) -> None:
    await app[HTTP].close()


def create_app(args: argparse.Namespace) -> web.Application:
    app = web.Application()
    app[ARGS], app[SESSIONS] = args, set()
    app.router.add_get("/v1/realtime", realtime)
    app.router.add_get("/health", health)
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    return app


def main() -> None:
    args = parser().parse_args()
    if args.tts == "server":
        args.voice = args.voice or VOICE
        text = Path(args.voice).with_suffix(".txt")
        if not args.voice_text and not text.is_file():
            raise SystemExit(f"What does {args.voice} say? Pass --voice-text, or write it into {text}.")
        args.voice_text = args.voice_text or text.read_text(encoding="utf-8").strip()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(args), host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
