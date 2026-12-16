"""CPU smoke of what a conversation record keeps of audio the session obtained but never used.

- TTS: a draft's stream is cancelled while its second read runs; both pieces are archived under
  ``tts/``, none reaches the browser.
- Uplink: the browser hangs up while the first chunk's turn-taking call runs, a partial chunk still
  pending; the call's decisions are dropped (no turn), the record is complete and its user channel
  holds every received sample.
- Shutdown: ``serve_forever`` in a child process gets SIGTERM during an answer; the conversation ends
  with reason ``shutdown``, its record is complete (user channel included) and the process exits 0.
- Transcript: a fake STT gets every received sample; the browser gets its start / draft rows and, when it
  asks to end (``{"type": "end"}``, staying connected) while the model worker is slow to close, the last
  piece's final within 4 s and before ``end`` (reason ``user_end``), with times on the microphone clock;
  ``transcript.jsonl`` holds the same rows.

    python -m tests.dual_record
"""

from __future__ import annotations

import asyncio
import json
import signal
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import aiohttp
import numpy as np
import soundfile as sf

from tws.dual.atd import EagerEnd
from tws.dual.browser import STEP, BrowserPlayer, pcm16
from tws.dual.live import LiveSession
from tws.dual.media import Clip, Clock, FileMic
from tests.dual_live import SlowThinker, WhenTurnTaking, noise
from tests.dual_web import CFG, FakeBrowser, local, mock_service

REPO = Path(__file__).resolve().parents[1]
CHILD = ("import asyncio, sys; from tws.dual.web import serve_forever; "
         "from tests.dual_web import mock_service; "
         "asyncio.run(serve_forever(mock_service(sys.argv[1], [], {}), '127.0.0.1', int(sys.argv[2])))")


def signed_noise(n: int, seed: int) -> np.ndarray:  # no sample rounds to zero in PCM16
    rng = np.random.default_rng(seed)
    return (rng.uniform(0.05, 0.2, n) * rng.choice([-1, 1], n)).astype(np.float32)


def check_cancel_archive() -> dict:
    """A draft's stream is cancelled while its second read runs: both pieces are archived, none is sent."""
    reading, release, sent = threading.Event(), threading.Event(), []

    def synthesize(text: str):
        def pieces():
            yield np.ones(1600, np.float32)
            reading.set()
            release.wait(10)  # the read the cancel lands in
            yield np.ones(800, np.float32)
        return pieces()

    clock = Clock()
    live = LiveSession(SlowThinker(), CFG, synthesize, clock, turntaking=WhenTurnTaking([(lambda: True, EagerEnd)]),
                       player_factory=lambda tl: BrowserPlayer(tl, lambda *a: sent.append(a[:3]), lambda g: None))
    run = threading.Thread(target=live.run, args=(FileMic([Clip(noise(20.0), at=0.32)]),))
    run.start()
    assert reading.wait(20), "the draft's speech never started"
    live.stop("test")
    release.set()
    run.join(20)
    with tempfile.TemporaryDirectory() as d:
        live.save(d, clock.now())
        archived = {p.name: len(sf.read(p)[0]) for p in (Path(d) / "tts").glob("*.wav")}
    assert list(archived.values()) == [2400] and not sent, (archived, sent)
    return {"cancel_archive": archived}


async def check_hangup_mid_call(root: str) -> dict:
    release, holder = threading.Event(), {}
    holder["block"] = release
    service = mock_service(root, [], holder)
    runner, base = await local(service)
    x = signed_noise(STEP + 1280, 1)
    try:
        async with aiohttp.ClientSession() as http:
            b = await FakeBrowser(base + "/ws").start(http)
            b.upload = False  # only the packet below
            await asyncio.wait_for(b.ready.wait(), 30)
            await b.ws.send_bytes(pcm16(x))  # one chunk and 1,280 samples of the next
            assert await asyncio.to_thread(lambda: holder["live"].turntaking.entered.wait(10)), "no turn-taking call"
            await b.close()
            release.set()  # the call returns after the hang-up: its decisions are dropped
            await b.until(lambda: service.saved and service.state == "idle", what="the record")
    finally:
        release.set()
        await runner.cleanup()
    meta = json.loads((service.saved[0] / "meta.json").read_text())
    user = sf.read(service.saved[0] / "conversation.wav")[0][:, 0]
    heard = np.flatnonzero(user)
    assert meta["complete"] and meta["reason"] == "disconnected" and meta["mic_samples"] == x.size, meta
    assert not holder["live"].history and not holder["live"].status, (holder["live"].history, holder["live"].status)
    assert heard.size == x.size and np.allclose(user[heard[0]: heard[0] + x.size], x, atol=1e-3), heard.size
    return {"hangup_mid_call": {"received": int(x.size), "user_channel": int(heard.size), "chunks_made": meta["mic_chunks"]}}


async def check_sigterm(root: str) -> dict:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    records, x = Path(root) / "records", signed_noise(15 * 1280, 2)  # 1.2 s, whole packets
    with open(Path(root) / "child.log", "w") as log:
        proc = subprocess.Popen([sys.executable, "-c", CHILD, str(records), str(port)], cwd=REPO, stdout=log,
                                stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        async with aiohttp.ClientSession() as http:
            for _ in range(900):  # the child's imports take a while
                try:
                    async with http.get(base + "/health") as r:
                        if r.status == 200:
                            break
                except aiohttp.ClientError:
                    pass
                await asyncio.sleep(0.1)
            b = await FakeBrowser(base + "/ws").start(http)
            await asyncio.wait_for(b.ready.wait(), 30)
            b.say(x)
            await b.until(lambda: not b.speech.size, what="the upload")
            await b.until(lambda: b.of("turn_start"), what="an answer")  # stopped mid answer
            proc.send_signal(signal.SIGTERM)
            await asyncio.wait_for(b.closed.wait(), 30)
            code = await asyncio.to_thread(proc.wait, 30)
    finally:
        if proc.poll() is None:
            proc.kill()
    ends = [m.get("reason") for m in b.messages if m["type"] == "end"]
    assert code == 0 and ends == ["shutdown"], (code, ends, (Path(root) / "child.log").read_text()[-2000:])
    out = next(records.iterdir())
    for name in ("events.jsonl", "turns.json", "conversation.wav", "client.jsonl", "meta.json", "atd_ticks.jsonl"):
        assert (out / name).exists(), name
    meta = json.loads((out / "meta.json").read_text())
    user = sf.read(out / "conversation.wav")[0][:, 0]
    heard = np.flatnonzero(user)
    assert meta["reason"] == "shutdown" and meta["complete"] and meta["mic_samples"] >= x.size, meta
    assert heard.size == x.size and np.allclose(user[heard[0]: heard[0] + x.size], x, atol=1e-3), heard.size
    return {"sigterm": {"exit": code, "reason": meta["reason"], "user_channel": int(heard.size),
                        "mic_samples": meta["mic_samples"], "status": meta["status"]}}


class FakeStt:
    """Answers like ``dual.stt.FishStt``: a start on the first audio, a draft per 0.32 s, the final (a little
    later) once closed, as the server commits the open piece on ``audio_done``."""

    def __init__(self, on_text) -> None:
        self.on_text, self.fed, self.begin, self.closed = on_text, 0, None, 0

    def start(self) -> None:
        pass

    def feed(self, pcm: bytes) -> None:
        before, self.fed = self.fed, self.fed + len(pcm) // 2
        if self.begin is None:
            self.begin = before * 1000 // 16000
            self.on_text("start", 0, "", self.begin, self.begin)
        if self.fed // STEP > before // STEP:
            self.on_text("draft", 0, "你好…", self.begin, self.fed * 1000 // 16000)

    async def close(self) -> None:
        self.closed += 1
        if self.begin is not None:
            await asyncio.sleep(0.2)
            self.on_text("final", 0, "你好", self.begin, self.fed * 1000 // 16000)
            self.begin = None


async def check_transcript(root: str) -> dict:
    """The browser asks to end and stays connected; the model worker takes 6 s to close: the last piece's
    final still reaches the browser within 4 s, before ``end``."""
    service, stts = mock_service(root, [], {"stuck": 6.0}), []
    service.stt_factory = lambda on_text: stts.append(FakeStt(on_text)) or stts[-1]
    runner, base = await local(service)
    x = signed_noise(15 * 1280, 3)
    try:
        async with aiohttp.ClientSession() as http:
            b = await FakeBrowser(base + "/ws").start(http)
            await asyncio.wait_for(b.ready.wait(), 30)
            b.say(x)
            await b.until(lambda: b.of("turn_done", 1), what="an answer")
            await b.ws.send_json({"type": "end"})
            asked = asyncio.get_running_loop().time()
            await b.until(lambda: any(m.get("kind") == "final" for m in b.messages), timeout=4.0, what="the final")
            final_after = asyncio.get_running_loop().time() - asked
            await asyncio.wait_for(b.closed.wait(), 30)
    finally:
        await runner.cleanup()
    kinds = [m.get("kind") or m["type"] for m in b.messages if m["type"] in ("transcript", "end")]
    rows = [m for m in b.messages if m["type"] == "transcript"]
    final = rows[-1]
    saved = [json.loads(line) for line in (service.saved[0] / "transcript.jsonl").read_text().splitlines()]
    meta = json.loads((service.saved[0] / "meta.json").read_text())
    assert kinds[:2] == ["start", "draft"] and kinds[-2:] == ["final", "end"] and final["text"] == "你好", kinds
    assert 0 <= final["start"] < final["end"] <= meta["session_seconds"] + 0.5, (final, meta["session_seconds"])
    assert meta["reason"] == "user_end" and [m.get("reason") for m in b.messages if m["type"] == "end"] == ["user_end"], meta
    assert stts[0].fed == meta["mic_samples"] >= x.size and stts[0].closed >= 1, (stts[0].fed, meta["mic_samples"])
    assert saved == [{k: v for k, v in r.items() if k != "type"} for r in rows], (len(saved), len(rows))
    return {"transcript": {"rows": len(rows), "last": kinds[-2:], "final_after_end_s": round(final_after, 2),
                           "speech": [final["start"], final["end"]],
                           "samples_fed": stts[0].fed}}


async def check_claim_shutdown(root: str) -> dict:
    """Shutdown waits across a claimed slot before serve() starts, and release_claim() unblocks it."""
    service = mock_service(root, [], {})
    assert service.claim() is None
    shut = asyncio.create_task(service.shutdown())
    await asyncio.sleep(0.05)
    assert not shut.done() and service.claim() == "offline"
    service.release_claim()
    await asyncio.wait_for(shut, 2.0)
    assert service.state == "idle" and not service.saved
    return {"claim_shutdown": "ok"}


def main() -> None:
    results = check_cancel_archive()
    with tempfile.TemporaryDirectory() as root:
        results |= asyncio.run(check_claim_shutdown(root))
    with tempfile.TemporaryDirectory() as root:
        results |= asyncio.run(check_transcript(root))
    with tempfile.TemporaryDirectory() as root:
        results |= asyncio.run(check_hangup_mid_call(root))
    with tempfile.TemporaryDirectory() as root:
        results |= asyncio.run(check_sigterm(root))
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("dual record: ok (mock model and speech; fake browser over the local /ws)")


if __name__ == "__main__":
    main()
