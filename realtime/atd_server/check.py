"""Send a recording to the server and print the turn events.

    python -m atd_server.check realtime1-mini-atd/examples/sample_multiturn.wav --playing 2.0-5.5
"""
from __future__ import annotations

import argparse
import asyncio
import json
import wave

import aiohttp

RATE, CHUNK, LOOKAHEAD = 16000, 5120, 240


async def run(url: str, pcm: bytes, playing: list[tuple[int, bool]], verbose: bool) -> None:
    n = len(pcm) // 2
    async with aiohttp.ClientSession() as http, http.ws_connect(f"{url}?sr={RATE}") as ws:
        position = 0
        for sample, value in [*playing, (n, False)]:            # the flag counts from its place in the audio
            sample = min(max(sample, position), n)
            for i in range(position, sample, 3200):
                await ws.send_bytes(pcm[2 * i:2 * min(i + 3200, sample)])
            await ws.send_str(json.dumps({"type": "playing", "value": value}))
            position = sample
        for _ in range(max(0, (n - LOOKAHEAD) // CHUNK)):
            tick = json.loads(await ws.receive_str())
            if tick["type"] == "error":
                raise SystemExit(f"{tick['code']}: {tick['message']}")
            if verbose:
                print(f"{tick['end_ms'] / 1000:8.2f} s  {tick['raw']:12s} {tick['token']:12s} {tick['ms']:6.1f} ms")
            for event in tick["events"]:
                print(f"{tick['end_ms'] / 1000:8.2f} s  {json.dumps(event)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wav", help="16 kHz mono PCM16 (ffmpeg -i IN -ar 16000 -ac 1 -c:a pcm_s16le OUT.wav)")
    ap.add_argument("--url", default="ws://127.0.0.1:9300/v1/atd/session")
    ap.add_argument("--playing", action="append", default=[], metavar="FROM-TO", help="seconds in which the assistant talks")
    ap.add_argument("--verbose", action="store_true", help="print every tick: the model's token and the decoded one")
    args = ap.parse_args()
    with wave.open(args.wav) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            ap.error("the recording must be 16 kHz mono PCM16")
        pcm = w.readframes(w.getnframes())
    playing = [(round(float(t) * RATE), on) for span in args.playing for t, on in zip(span.split("-"), (True, False))]
    asyncio.run(run(args.url, pcm, sorted(playing), args.verbose))


if __name__ == "__main__":
    main()
