"""OpenAI Realtime protocol server (``ws://HOST:PORT/v1/realtime`` + ``GET /health``) running
Training-Free Dual-Stream Think-While-Speaking on public ``vLLM-Omni`` / ``SGLang-Omni``.

Aligned with ``realtime/fish_duplex/server.py`` so callers and full-duplex evaluations
(``evals/duplex_interaction``) can connect with the exact same Realtime GA WebSocket protocol,
turn detector (``realtime/atd_server``), and streaming TTS (``s2-pro`` or hosted Fish API),
while generating spoken segments concurrently with ``<think>`` via ``DualEngine`` +
``OpenAIChatAdapter`` (Way A in-place continuation).

    python -m tws.dual.realtime_server \\
        --atd-url ws://127.0.0.1:9300/v1/atd/session \\
        --thinker-url http://127.0.0.1:8000/v1 \\
        --tts-url http://127.0.0.1:8091/v1
"""

from __future__ import annotations

import argparse, asyncio, logging, os

import aiohttp
from aiohttp import web

from tws.dual.atd import DEFAULT_ATD_URL
from tws.dual.config import ENGINE, PACES, load_dual
from tws.dual.demo import silent_speech
from tws.dual.fish_tts import build_tts
from tws.dual.realtime_session import INSTRUCTIONS, RealtimeSession
from tws.dual.realtime_wire import AsyncATD
from tws.model.openai_chat import DEFAULT_THINKER_MODEL, DEFAULT_THINKER_URL, OpenAIChatAdapter
from tws.policy.config import FIRST_SEGMENT_MODES

ARGS, SESSIONS, HTTP, ADAPTER, TTS_OBJ, CONFIG = (
    web.AppKey(n, object) for n in ("args", "sessions", "http", "adapter", "tts", "config")
)

__all__ = ["INSTRUCTIONS", "RealtimeSession", "parser", "create_app", "main"]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for flag, kw in [("--host", {"default": "127.0.0.1"}), ("--port", {"type": int, "default": 8795}),
                     ("--max-sessions", {"type": int, "default": 12}), ("--instructions", {"default": INSTRUCTIONS}),
                     ("--atd-url", {"default": os.environ.get("ATD_URL", DEFAULT_ATD_URL)}),
                     ("--thinker-url", {"default": os.environ.get("THINKER_URL", DEFAULT_THINKER_URL)}),
                     ("--thinker-model", {"default": os.environ.get("TWS_MODEL", DEFAULT_THINKER_MODEL)}),
                     ("--thinker-key-env", {"default": "THINKER_API_KEY"}), ("--tokenizer", {"default": ""}),
                     ("--temperature", {"type": float, "default": 0.0}),
                     ("--temperature-f", {"type": float, "default": None}),
                     ("--temperature-a", {"type": float, "default": None}),
                     ("--top-p", {"type": float, "default": None}),
                     ("--seed", {"type": int, "default": None}),
                     ("--no-thinking", {"action": "store_true"}),
                     ("--server-parses", {"action": "store_true"}),
                     ("--max-think", {"type": int, "default": 8192}),
                     ("--max-continuation", {"type": int, "default": None}),
                     ("--language", {"choices": ["zh", "en"], "default": None}),
                     ("--pace", {"choices": list(PACES), "default": "240/320"}),
                     ("--first-segment", {"choices": list(FIRST_SEGMENT_MODES), "default": "think_first"}),
                     ("--opener-max-tokens", {"type": int, "default": 20}),
                     ("--opener-grace-tokens", {"type": int, "default": 12}),
                     ("--tts", {"choices": ["server", "fish", "silent"], "default": "server"}),
                     ("--tts-key-env", {"default": "FISH_API_KEY"}), ("--mock", {"action": "store_true"})]:
        p.add_argument(flag, **kw)
    for flag in ("--tts-url", "--tts-model", "--fish-key-file", "--voice", "--voice-text"):
        p.add_argument(flag, default="")
    return p


async def _realtime(request: web.Request) -> web.WebSocketResponse:
    app, args = request.app, request.app[ARGS]
    ws = web.WebSocketResponse(max_msg_size=2**24, heartbeat=30)
    await ws.prepare(request)
    if len(app[SESSIONS]) >= args.max_sessions:
        await ws.send_json({"type": "error", "error": {"type": "server_error", "message": "all sessions in use"}})
        await ws.close()
        return ws
    app[SESSIONS].add(ws)
    try:
        try:
            detector = await AsyncATD.open(app[HTTP], args.atd_url)
        except (aiohttp.ClientError, OSError) as exc:
            await ws.send_json({"type": "error", "error": {"type": "server_error", "message": f"ATD unavailable: {exc}"}})
            await ws.close()
            return ws
        sess = RealtimeSession(ws, detector, app[ADAPTER], app[CONFIG], app[TTS_OBJ],
                               args.instructions, think=not args.no_thinking,
                               language=getattr(args, "language", None))
        await sess.run()
    finally:
        app[SESSIONS].discard(ws)
    return ws


async def _health(request: web.Request) -> web.Response:
    return web.json_response({"ok": True, "sessions": len(request.app[SESSIONS]),
                              "capacity": request.app[ARGS].max_sessions})


async def _start(app: web.Application) -> None:
    args = app[ARGS]
    need, cap = PACES[args.pace]
    answer_budget = getattr(args, "max_continuation", None)
    budget = {"max_continuation_tokens": answer_budget} if answer_budget is not None else {}
    app[HTTP] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
    closables: list = []
    try:
        if args.mock:
            from tws.model.mock import MockAdapter
            adapter = MockAdapter()
            cfg = load_dual(first_segment=args.first_segment, opener_max_tokens=args.opener_max_tokens,
                            opener_grace_tokens=args.opener_grace_tokens, think_mode="always", joint="serial",
                            temperature=args.temperature, **budget)
            tts = silent_speech(0.05)
        else:
            adapter = OpenAIChatAdapter.connect(
                args.thinker_url, args.thinker_model, api_key=os.environ.get(args.thinker_key_env, ""),
                tokenizer=args.tokenizer, max_new_tokens=max(8192, args.max_think + 1),
                server_parses=args.server_parses)
            closables.append(adapter)
            cfg = load_dual(**{**ENGINE, "max_think_tokens": args.max_think, "first_think_tokens": need,
                               "think_first_tokens": cap, "first_segment": args.first_segment,
                               "opener_max_tokens": args.opener_max_tokens,
                               "opener_grace_tokens": args.opener_grace_tokens, "temperature": args.temperature,
                               "f_temperature": args.temperature_f, "a_temperature": args.temperature_a,
                               "top_p": args.top_p, "seed": args.seed, **budget})
            tts = silent_speech(0.05) if args.tts == "silent" else build_tts(
                args.tts, args.tts_url, args.tts_model, args.voice, args.voice_text, args.tts_key_env, args.fish_key_file)
            if hasattr(tts, "close"):
                closables.append(tts)
        app[ADAPTER], app[CONFIG], app[TTS_OBJ] = adapter, cfg, tts
    except BaseException:
        for obj in reversed(closables):
            getattr(obj, "close", lambda: None)()
        await app[HTTP].close()
        raise


async def _stop(app: web.Application) -> None:
    for key in (TTS_OBJ, ADAPTER):
        obj = app.get(key)
        if obj is not None and hasattr(obj, "close"):
            await asyncio.to_thread(obj.close)
    if app.get(HTTP) is not None:
        await app[HTTP].close()


def create_app(args: argparse.Namespace) -> web.Application:
    app = web.Application()
    app[ARGS], app[SESSIONS] = args, set()
    app.router.add_get("/v1/realtime", _realtime)
    app.router.add_get("/health", _health)
    app.on_startup.append(_start)
    app.on_cleanup.append(_stop)
    return app


def main() -> None:
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    web.run_app(create_app(args), host=args.host, port=args.port, print=None, access_log=None)


if __name__ == "__main__":
    main()
