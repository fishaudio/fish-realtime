"""CPU smoke of the voice service: ``VoiceService`` on the local ``/ws`` with a fake browser.

The fake browser uploads microphone packets (80 ms, PCM16) in real time, plays received PCM in real
time and confirms what it has rendered, like the page's worklets. The model is the scripted
``SlowThinker``, speech is ``StreamedSpeech`` (tones), turn taking is the energy VAD, except for the
draft scenario. Scenarios: an answer whose history holds only acked segments (and a second
browser gets ``busy`` meanwhile); paused acks freeze played audio; a barge-in whose late acks and
PCM have no effect; disconnect releases the slot and the next conversation starts empty with a
complete record; a stalled upload ends the conversation without a turn end; a withdrawn draft
whose audio never reached the browser. Also the microphone and ack rules directly, and the page
script through ``node --check``. Evidence from mock components only.

    python -m tests.dual_web
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import aiohttp
import numpy as np
from aiohttp import web

from tws.dual.atd import EagerEnd, Resumed
from tws.dual.browser import BrowserMic, BrowserPlayer, pcm16
from tws.dual.live import LiveSession
from tws.dual.media import RATE, Timeline
from tws.dual.web import HEADER, PAGE, VoiceService, make_app
from tws.runtime.turntaking import TurnTakingAdapter
from tests.dual_live import SlowThinker, StreamedSpeech, WhenTurnTaking, config, noise

PACKET = 1280  # 80 ms
CFG = config(seconds_per_char=0.04)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t


class FakeATD:
    """Only what the service touches: ``reset`` / ``disconnect`` (logged) and ``ticks``."""

    def __init__(self, log: list) -> None:
        self.log, self.ticks = log, []

    def reset(self) -> None:
        self.log.append("reset")
        self.ticks = [{"t": 0.32, "fake": True}]

    def disconnect(self) -> None:
        self.log.append("disconnect")


class FakeBrowser:
    def __init__(self, url: str, tag: str = "", headers: dict | None = None) -> None:
        self.url, self.tag = url, tag  # the tag goes into every ack (to tell browsers apart in a record)
        self.headers = headers or {}
        self.speech = np.zeros(0, np.float32)  # a recording to upload before anything else (``say``)
        self.events: list[dict] = []
        self.messages: list[dict] = []
        self.frames: list[tuple] = []  # ("pcm", g, segment, offset, n) / ("cancel", g), in arrival order
        self.queue: deque[list] = deque()  # [generation, samples left]
        self.rendered: dict[int, int] = defaultdict(int)
        self.received: dict[int, int] = defaultdict(int)
        self.voice = False  # upload noise (speech) instead of silence
        self.upload = self.acking = True
        self.ready, self.closed = asyncio.Event(), asyncio.Event()
        self.rng = np.random.default_rng(0)

    async def start(self, http: aiohttp.ClientSession) -> "FakeBrowser":
        self.ws = await http.ws_connect(self.url, headers=self.headers)
        self.tasks = [asyncio.create_task(f()) for f in (self._read, self._upload, self._play)]
        return self

    async def close(self) -> None:
        await self.ws.close()
        await self.closed.wait()
        for t in self.tasks:
            t.cancel()

    def say(self, samples: np.ndarray) -> None:
        self.speech = np.asarray(samples, np.float32)

    def of(self, name: str, g: int | None = None) -> list[dict]:
        return [e for e in self.events if e["event"] == name and (g is None or e.get("generation") == g)]

    async def until(self, cond, timeout: float = 30.0, what: str = "") -> None:
        end = time.monotonic() + timeout
        while not cond():
            assert time.monotonic() < end, f"timed out waiting for {what}"
            await asyncio.sleep(0.02)

    async def _read(self) -> None:
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                g, s, offset, n = HEADER.unpack(msg.data[:16])
                assert len(msg.data) == 16 + 2 * n
                self.frames.append(("pcm", g, s, offset, n))
                self.queue.append([g, n])
                self.received[g] += n
                continue
            m = json.loads(msg.data)
            self.messages.append(m)
            if m["type"] == "ready":
                self.ready.set()
            elif m["type"] == "events":
                self.events.extend(m["events"])
            elif m["type"] == "cancel":
                self.frames.append(("cancel", m["generation"]))
                self.queue = deque(q for q in self.queue if q[0] != m["generation"])
        self.closed.set()

    async def _upload(self) -> None:
        await self.ready.wait()
        loop, k = asyncio.get_running_loop(), 0
        t0 = loop.time()
        while not self.closed.is_set():
            if self.upload:
                if self.speech.size:
                    x, self.speech = np.pad(self.speech[:PACKET], (0, max(0, PACKET - self.speech.size))), self.speech[PACKET:]
                elif self.voice:
                    x = self.rng.standard_normal(PACKET).astype(np.float32) * 0.1
                else:
                    x = np.zeros(PACKET, np.float32)
                await self.ws.send_bytes(pcm16(x))
            k += 1
            await asyncio.sleep(max(0.0, t0 + k * PACKET / RATE - loop.time()))

    async def _play(self) -> None:
        tick = 0
        while not self.closed.is_set():
            budget = int(0.02 * RATE)
            while budget and self.queue:
                head = self.queue[0]
                n = min(budget, head[1])
                head[1] -= n
                budget -= n
                self.rendered[head[0]] += n
                if not head[1]:
                    self.queue.popleft()
            tick += 1
            if self.acking and tick % 5 == 0:
                for g, n in list(self.rendered.items()):
                    await self.ws.send_json({"type": "played", "generation": g, "samples": n, "who": self.tag})
            await asyncio.sleep(0.02)


def record(service: VoiceService, n: int) -> tuple[Path, dict, dict, list, list]:
    out = service.saved[n]
    for name in ("events.jsonl", "turns.json", "conversation.wav", "client.jsonl", "meta.json", "atd_ticks.jsonl"):
        assert (out / name).exists(), (out, name)
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    client = [json.loads(line) for line in (out / "client.jsonl").read_text().splitlines()]
    return out, json.loads((out / "meta.json").read_text()), json.loads((out / "turns.json").read_text()), events, client


def check_acked_history(events: list, client: list, g: int) -> list[str]:
    """Every played segment was covered by an ack received no later; return the played texts."""
    ends = {e["segment"]: e["end"] for e in events if e["event"] == "segment_queued" and e["generation"] == g}
    texts = {e["segment"]: e["text"] for e in events if e["event"] == "segment_submitted" and e["generation"] == g}
    played = [e for e in events if e["event"] == "segment_played" and e["generation"] == g]
    for e in played:
        acks = [r["samples"] for r in client if r.get("type") == "played" and r.get("generation") == g
                and r["t"] <= e["t"] + 1e-3]
        # the logged end is rounded to ms: up to 8 samples either way
        assert acks and max(acks) >= round(ends[e["segment"]] * RATE) - 9, (e, ends[e["segment"]], acks[-3:])
    return [texts[e["segment"]] for e in played]


async def conversations(base: str, service: VoiceService, order: list, holder: dict) -> dict:
    out = {}
    async with aiohttp.ClientSession() as http:
        # an answer, a second browser meanwhile, then disconnect
        b = await (FakeBrowser(base + "/ws")).start(http)
        await asyncio.wait_for(b.ready.wait(), 30)
        await b.ws.send_json({"type": "pace", "preset": ["bad"]})  # ignored, not fatal
        await b.ws.send_json({"type": "pace", "preset": "80/120"})  # the first-speech threshold switch
        await b.until(lambda: b.of("pace"), what="pace event")
        c = holder["live"].engine.config
        assert (c.first_think_tokens, c.policy.think_first_tokens) == (80, 120) and holder["live"].config is c, c
        b.voice = True
        await asyncio.sleep(0.96)
        b.voice = False
        await b.until(lambda: b.of("segment_started", 1), what="first segment playing")
        second = await http.ws_connect(base + "/ws")
        msg = await second.receive_json(timeout=10)
        assert msg["type"] == "busy", msg
        await second.close()
        await b.until(lambda: b.of("turn_done", 1), what="turn 1 done")
        await b.close()
        await b.until(lambda: service.state == "idle" and len(service.saved) == 1, what="slot released")
        _, meta, turns, events, client = record(service, 0)
        played = check_acked_history(events, client, 1)
        assert meta["reason"] == "disconnected" and meta["complete"], meta
        assert turns["history"][-1] == ["assistant", "".join(played), False] and played, (turns["history"], played)
        assert (service.saved[0] / "tts").is_dir() and list((service.saved[0] / "tts").glob("1-*.wav"))
        out["answer"] = {"segments_played": len(played), "text": "".join(played)[:60]}

        # paused acks: nothing more counts as played until they resume
        b = await (FakeBrowser(base + "/ws")).start(http)
        await asyncio.wait_for(b.ready.wait(), 30)
        live = holder["live"]
        assert live.history == [], live.history  # a new conversation starts with no history
        b.voice = True
        await asyncio.sleep(0.96)
        b.voice = False
        await b.until(lambda: b.rendered[1] > 0.3 * RATE, what="playback")
        b.acking = False
        await asyncio.sleep(0.2)  # acks already sent arrive and apply
        frozen, t_pause = live.player.consumed[1], live.clock.now()
        await asyncio.sleep(1.5)
        assert live.player.consumed[1] == frozen and live.clock.now() - t_pause > 1.4, (frozen, live.player.consumed[1])
        t_resume = live.clock.now()
        b.acking = True
        await b.until(lambda: b.of("turn_done", 1), what="turn done after resumed acks")
        late = [e for e in b.events if e["event"] in ("segment_played", "segment_started") and t_pause < e["t"] < t_resume]
        assert not late, late
        await b.close()
        await b.until(lambda: service.state == "idle" and len(service.saved) == 2, what="slot released")
        out["paused_acks"] = {"consumed_at_pause": round(frozen, 3), "segments_played": len(b.of("segment_played", 1))}

        # barge-in: the cut generation's late acks and PCM have no effect
        b = await (FakeBrowser(base + "/ws")).start(http)
        await asyncio.wait_for(b.ready.wait(), 30)
        live = holder["live"]
        b.voice = True
        await asyncio.sleep(0.96)
        b.voice = False
        await b.until(lambda: b.rendered[1] > 0.4 * RATE and live.player.consumed[1] > 0.2, what="answer playing")
        b.voice = True
        await b.until(lambda: b.of("turn_cancelled", 1) and ("cancel", 1) in b.frames, what="barge-in")
        b.voice = False
        consumed = live.player.consumed[1]
        await b.ws.send_json({"type": "played", "generation": 1, "samples": b.received[1]})
        await b.ws.send_json({"type": "played", "generation": 1, "samples": -5})
        await b.until(lambda: b.of("turn_done", 2), what="turn 2 done")
        cut_at = b.frames.index(("cancel", 1))
        assert not [f for f in b.frames[cut_at:] if f[0] == "pcm" and f[1] == 1], "PCM of the cut generation after cancel"
        assert live.player.consumed[1] == consumed and live.player.rejected >= 2, (consumed, live.player.rejected)
        await b.close()
        await b.until(lambda: service.state == "idle" and len(service.saved) == 3, what="slot released")
        _, meta, turns, events, client = record(service, 2)
        roles = [h[0] for h in turns["history"]]
        assert roles == ["user", "assistant", "user", "assistant"] and turns["history"][1][2], turns["history"]
        assert turns["history"][1][1] == turns["turns"]["1"]["played_text"], turns["history"]
        assert "".join(check_acked_history(events, client, 2)) == turns["history"][3][1]
        out["barge_in"] = {"played_before_cut": turns["history"][1][1], "acks_rejected": meta["acks_rejected"]}

        # a stalled upload ends the conversation (no fabricated silence, so no turn end)
        b = await (FakeBrowser(base + "/ws")).start(http)
        await asyncio.wait_for(b.ready.wait(), 30)
        b.voice = True
        await asyncio.sleep(0.64)
        b.upload = False
        await asyncio.wait_for(b.closed.wait(), 10)
        assert b.messages[-1] == {"type": "end", "reason": "stall"}, b.messages[-1]
        await b.until(lambda: service.state == "idle" and len(service.saved) == 4, what="slot released")
        _, meta, _, events, _ = record(service, 3)
        assert meta["reason"] == "stall" and not [e for e in events if e["event"] == "TurnEnd"], meta
        out["stall"] = meta["session_seconds"]

        # a withdrawn draft: its audio was held and never sent
        holder["script"] = lambda live: WhenTurnTaking(
            [(lambda: True, EagerEnd), (lambda: bool(live.draft and live.held.get(live.draft)), Resumed)])
        b = await (FakeBrowser(base + "/ws")).start(http)
        await asyncio.wait_for(b.ready.wait(), 30)
        b.voice = True
        await b.until(lambda: b.of("draft_withdrawn", 1), what="draft withdrawn")
        assert not [f for f in b.frames if f[1] == 1], b.frames  # held pieces, never sent
        await b.close()
        await b.until(lambda: service.state == "idle" and len(service.saved) == 5, what="slot released")
        _, meta, turns, _, _ = record(service, 4)
        assert turns["turns"]["1"]["status"] == "withdrawn" and turns["history"] == [], turns["history"]
        held = list((service.saved[4] / "tts").glob("1-*.wav"))
        assert held, "draft audio kept in the record"
        out["draft"] = {"held_segments": len(held)}
    assert order == ["reset", "session", "disconnect"] * 5, order  # reset before and disconnect after every session
    return out


def check_mic() -> dict:
    """Anchored chunk times, at most four chunks per call, and the three end reasons."""
    clock = FakeClock()
    mic = BrowserMic(clock)
    clock.t = 4.9
    assert mic.due(clock.t) == [] and mic.ended is None
    clock.t = 5.1
    assert mic.due(clock.t) == [] and mic.ended == "no_audio"
    clock, packet = FakeClock(), pcm16(np.zeros(PACKET, np.float32))
    mic = BrowserMic(clock)
    clock.t = 1.0
    mic.push(packet)  # t0 = 1.0 - 0.08
    clock.t = 2.0
    for _ in range(23):  # late, in one batch: times still come from the sample count
        mic.push(packet)
    chunks = mic.due(clock.t)
    assert len(chunks) == 4 and np.allclose([c.t for c in chunks], [0.92 + 0.32 * k for k in range(1, 5)]), chunks
    assert len(mic.due(clock.t)) == 2
    clock.t = 5.05  # 3 s without a packet: stall, before lagging could
    assert mic.due(clock.t) == [] and mic.ended == "stall"
    clock = FakeClock()
    mic = BrowserMic(clock)
    clock.t = 1.0
    for _ in range(8):
        mic.push(packet)
    clock.t = 3.5  # the oldest chunk ended more than 2 s ago, packets still arriving
    mic.push(packet)
    assert mic.due(clock.t) == [] and mic.ended == "lagging"
    return {"mic": "ok"}


def check_acks() -> dict:
    """Acks count only when integer, monotonic, within what was sent and not after a cancel; a
    sent piece is not played; confirmed audio is placed without overlap."""
    sent, cancels = [], []
    player = BrowserPlayer(Timeline(), lambda *a: sent.append(a[:3] + (len(a[3]),)), cancels.append)
    player.enqueue(1, 0, np.ones(1600, np.float32), now=5.0)
    assert sent == [(1, 0, 0, 1600)] and player.cursor == 0.0 and player.unplayed(1) == 0.1
    for g, n in ((1, 2000), (1, -1), (2, 10), (1, 800.0), (1, True), (True, 10)):
        player.ack(g, n)
    assert player.advance(6.0) == {} and player.rejected == 6 and player.cursor == 0.0
    player.ack(1, 800)
    assert player.advance(6.0) == {1: 0.05} and abs(player.cursor - 6.0) < 1e-9 and player.spans[0]["start"] == 5.95
    player.ack(1, 400)  # not monotonic
    player.enqueue(1, 1, np.ones(1600, np.float32), now=6.0)
    player.ack(1, 1600)
    assert player.advance(6.01) == {1: 0.1} and abs(player.cursor - 6.05) < 1e-9 and player.rejected == 7
    player.cancel(1, set())
    player.ack(1, 3200)
    assert cancels == [1] and player.advance(9.0) == {} and player.consumed[1] == 0.1 and player.rejected == 8
    return {"acks": "ok"}


def check_page() -> dict:
    html = PAGE.read_text()
    script = html.split("<script>")[1].split("</script>")[0]
    worklets = [w.replace("${PACKET}", "1280") for w in re.findall(r"= `(class \w+ extends AudioWorkletProcessor.*?)`;", script, re.S)]
    assert len(worklets) == 2, len(worklets)
    if shutil.which("node") is None:
        return {"page": "skipped: node not installed"}
    with tempfile.TemporaryDirectory() as d:
        for i, code in enumerate([script, *worklets]):
            path = Path(d) / f"part{i}.js"
            path.write_text(code)
            subprocess.run(["node", "--check", str(path)], check=True)
    return {"page": "node --check ok (script and both worklets)"}


def mock_service(root: str, order: list, holder: dict, join_timeout: float = 20.0) -> VoiceService:
    """The scripted model, tone speech and the energy VAD (``holder["script"]`` swaps in scripted turn
    taking for the next session, ``holder["stuck"]`` delays closing its model worker by that many
    seconds); ``holder["live"]`` is the latest session."""

    def new_session(clock, player_factory) -> LiveSession:
        order.append("session")
        live = LiveSession(SlowThinker(), CFG, StreamedSpeech(clock, seed=1, seconds_per_char=0.04, delay=(0.05, 0.2)),
                           clock, player_factory=player_factory)
        script = holder.pop("script", None)
        if script is not None:
            live.turntaking = script(live)
        if holder.get("block") is not None:
            live.turntaking = BlockedTurns(holder["block"])
        if holder.get("stuck"):
            close, delay = live.engine.close, holder["stuck"]
            live.engine.close = lambda: (time.sleep(delay), close())
        holder["live"] = live
        return live

    return VoiceService(new_session, FakeATD(order), root, {"model": "scripted"}, join_timeout=join_timeout)


class BlockedTurns(TurnTakingAdapter):
    """A turn-taking call that does not return until ``release`` is set (``entered`` once one is running)."""

    def __init__(self, release: threading.Event) -> None:
        self.release, self.entered = release, threading.Event()

    def push(self, chunk):
        self.entered.set()
        self.release.wait()
        return []


class FailingATD(FakeATD):
    def reset(self) -> None:
        raise RuntimeError("scripted reset failure")


class SlowResetATD(FakeATD):
    def __init__(self, release: threading.Event) -> None:
        super().__init__([])
        self.release = release

    def reset(self) -> None:
        self.release.wait(5.0)


async def local(service: VoiceService) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(make_app(service))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}"


async def broken_paths(root: str) -> dict:
    """Fast ATD reset failure keeps service idle; reset timeout, stuck join, and blocked turn-taking
    leave the service broken, refusing the next browser, with a record written."""
    out = {}
    # Fast failure on ATD reset: client gets end(reset_failed), service stays idle for retry
    fast_svc = VoiceService(lambda *a: None, FailingATD([]), f"{root}/fast_reset")
    runner, base = await local(fast_svc)
    try:
        async with aiohttp.ClientSession() as http:
            b = await FakeBrowser(base + "/ws").start(http)
            await asyncio.wait_for(b.closed.wait(), 10)
            assert b.messages[-1]["type"] == "end" and b.messages[-1]["reason"] == "reset_failed", b.messages
            await b.until(lambda: fast_svc.state == "idle", what="fast reset slot released")
        out["fast_reset"] = "idle (recoverable)"
    finally:
        await runner.cleanup()

    for name in ("reset", "stuck", "blocked"):
        release = threading.Event()
        holder: dict = {"stuck": 5.0} if name == "stuck" else {"block": release}
        service = VoiceService(lambda *a: None, SlowResetATD(release), f"{root}/{name}", reset_timeout=0.05) \
            if name == "reset" else mock_service(f"{root}/{name}", [], holder, join_timeout=1.0)
        runner, base = await local(service)
        try:
            async with aiohttp.ClientSession() as http:
                b = await FakeBrowser(base + "/ws").start(http)
                if name == "stuck":
                    await asyncio.wait_for(b.ready.wait(), 30)
                    await asyncio.sleep(0.5)
                    b.upload = False  # stall: the session stops itself, the browser stays
                elif name == "blocked":
                    await asyncio.wait_for(b.ready.wait(), 30)
                    b.voice = True  # the first chunk's turn-taking call never returns
                await asyncio.wait_for(b.closed.wait(), 20)
                assert b.messages[-1]["type"] == "broken" and service.state == "broken", b.messages[-2:]
                assert (await (await http.ws_connect(base + "/ws")).receive_json(timeout=5))["type"] == "broken"
            meta = json.loads((service.saved[0] / "meta.json").read_text())
            want = {"reset": "reset_failed", "stuck": "stall", "blocked": "lagging"}[name]
            assert meta["reason"] == want and not meta["complete"], meta
            out[name] = f"{want}: {service.broken_reason}"
        finally:
            release.set()
            await runner.cleanup()
    return {"broken": out}


async def main_async() -> dict:
    order: list[str] = []
    holder: dict = {}
    with tempfile.TemporaryDirectory() as root:
        service = mock_service(root, order, holder)
        runner, base = await local(service)
        try:
            out = await conversations(base, service, order, holder)
        finally:
            await runner.cleanup()
        return out | await broken_paths(root)


def main() -> None:
    results = {**check_mic(), **check_acks(), **check_page()}
    results |= asyncio.run(main_async())
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print("dual web: ok (mock model and speech, energy VAD; fake browser over the local /ws)")


if __name__ == "__main__":
    main()
