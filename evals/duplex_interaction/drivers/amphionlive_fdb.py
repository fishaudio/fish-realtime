#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for AmphionLive-1.0-9B (native full duplex, 80 ms Thinker frames, dots.tts Talker).

Offline, frame-synchronous replay of the official single-session server (github.com/AmphionTeam/AmphionLive,
model_serving/, ``python -m amphionlive1.server --talker inline``), imported read-only. The server's own argument
parser and ``Server`` class build the model exactly as a launch would (checkpoint run settings, decode preset, prompt
profile, CUDA-graph Thinker, warm-ups); per sample one fresh ``LiveDuplexSession`` (Server.new_session) gets the whole
input, trailing silence included, as 80 ms PCM16 packets through ``push_audio``, the call the server's websocket loop
makes. Nothing is forced: the model decides every frame (greedy) when to start a reply and its yield head when to stop.

Timeline (official client convention, zero jitter buffer): every event of the frames a packet completes becomes
available when that packet has fully arrived, (j+1) x 80 ms for packet j; Talker audio (48 kHz, 160 ms patches,
paced on the Thinker clock) is played through a sequential queue: start = max(available, end of queued audio), as
the server's SessionRecorder and the official harness playout do. A ``yield`` event drops the audio still queued after
it and mutes the speaker until the next ``reply.started`` (harness flexislm.ts suppressSpeaker). Compute time is not
added: if a packet takes > 80 ms the offline timeline is optimistic (logged per sample and as [rtf]). The Talker runs
inline (official --talker inline), so its time is included; the default server runs it in a separate process.

Settings (release defaults unless listed): decode preset auto -> v4.1 (yield readout null, threshold 0.005,
window 3, min user speech 3 frames, grace 3, start pad bias -1.5 in frames 10-38 after user speech), reply overlap
queue + 200 ms gap, talker initial silence 1 patch, speech delay 0, eos threshold 0.8, replay barge-in on, voice
voices/ts004-reference.wav (server default), mode qa (empty tool block), no connection greeting.
Changed for offline FDB: --force-reply-after 0 (the release default 1.6 s forces a reply start after user speech +
1.6 s silence; off so the model alone decides when to speak; --force-reply-after 1.6 restores it), --no-idle-pause
(the server would stop stepping 3 s after a reply; here every frame of the input is fed), max slots 4096 (FDB inputs
<= 94 s = 1175 frames), recording off.
System prompt (README "Training prompts and benchmark reproduction"): FDB v1.0 -> "You are AmphionLive, a full-duplex
voice agent ..." (their FDB v1.0 timing condition); FDB v1.5 -> the contract's qa_system_prompt "You are a helpful
voice assistant. ..." (their archived FDB v1.5 condition = the server's default QA prompt). --prompt default uses the
server default QA prompt everywhere.

Inputs are read as float, downmixed, resampled to 16 kHz with torchaudio (zero-phase, 0-sample lag) and quantized to
PCM16 as a client would send them. output.wav: 24 kHz (48 kHz Talker audio resampled with torchaudio), exactly the
input duration. <prefix>output_tokens.json: replies/yields with frame and placement times, text, per-packet compute
stats (not output.json, which the FDB ASR step writes).

  python drivers/amphionlive_fdb.py --ckpt-dir DIR --talker-dir DIR --encoder FILE.nemo --serving-dir DIR \
      --run-dir RESULTS/<setting>/fdb [--subsets ...] [--shard i/n]
"""
import argparse
import math
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt-dir", required=True, help="AmphionLive/AmphionLive-1.0-9B")
ap.add_argument("--talker-dir", required=True, help="AmphionLive/AmphionLive-1.0-Talker")
ap.add_argument("--encoder", required=True,
                help="nemotron-3.5-asr-streaming-0.6b.nemo from nvidia/nemotron-3.5-asr-streaming-0.6b")
ap.add_argument("--serving-dir", required=True, help="model_serving/ of the AmphionLive repository (imported read-only)")
ap.add_argument("--prompt", choices=["fdb", "default"], default="fdb",
                help="fdb: README FDB v1.0 prompt for v1_0, default QA prompt for v1_5; default: QA prompt everywhere")
ap.add_argument("--force-reply-after", type=float, default=0.0, help="server flag; release default 1.6, 0 = off")
ap.add_argument("--max-slots", type=int, default=4096)
add_job_args(ap)
ap.add_argument("--server-args", nargs=argparse.REMAINDER, default=[], help="extra amphionlive1.server flags (last)")
a = ap.parse_args()

sys.dont_write_bytecode = True  # never write __pycache__ into the read-only official tree
sys.path.insert(0, a.serving_dir)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402

import amphionlive1.server as S  # noqa: E402
from amphionlive1.layout import DOTS_SR  # noqa: E402

IN_SR, OUT_SR, PKT = 16000, 24000, 1280  # client: 80 ms PCM16 packets at 16 kHz
O48 = DOTS_SR * PKT // IN_SR             # 3840 Talker samples per packet
V10_PROMPT = ("You are AmphionLive, a full-duplex voice agent developed by Amphion Team. You talk with the user by "
              "voice and answer their questions directly.")

# Base model paths + the model.yaml architecture of the release.
CONFIG = f"""mimo_path: {a.ckpt_dir}
encoder_path: {a.encoder}
dots_path: {a.talker_dir}
encoder_prime_frames: 76
att_context_size: [56, 1]
fusion_dim: 1024
fusion_window_frames: 38
thinker_hidden_size: 4096
header_frames: null
talker_number_words: false
talker_bridge: false
"""
cfg_file = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
cfg_file.write(CONFIG)
cfg_file.close()


class _Args(Exception):
    pass


def server_args(argv):
    """The official server's parsed + preset-filled args (its main() up to `Server(args)`)."""
    real = S.Server

    def capture(args):
        raise _Args(args)

    S.Server, saved = capture, sys.argv
    sys.argv = ["amphionlive1.server"] + argv
    try:
        S.main()
    except _Args as got:
        return got.args[0]
    finally:
        S.Server, sys.argv = real, saved
    raise RuntimeError("server main() did not reach Server(args)")


argv = ["--checkpoint", a.ckpt_dir, "--config", cfg_file.name, "--talker", "inline", "--record-dir", "",
        "--no-idle-pause", "--no-greeting", "--force-reply-after", str(a.force_reply_after),
        "--max-slots", str(a.max_slots), "--cpu-threads", "4"] + a.server_args
args = server_args(argv)
print(f"[load] server args: {vars(args)}", flush=True)
t_load = time.time()
with torch.no_grad():
    srv = S.Server(args)
os.unlink(cfg_file.name)
layout = srv.layout
DEFAULT_PROMPT = layout.system_text("qa", [], language="en")
print(f"[load] done in {time.time() - t_load:.0f}s; default QA prompt {DEFAULT_PROMPT!r}; "
      f"decode {srv.decode_settings()}; run {srv.run}; mem alloc {torch.cuda.memory_allocated() / 2**30:.1f} GiB "
      f"reserved {torch.cuda.memory_reserved() / 2**30:.1f} GiB", flush=True)


def prompt_for(sub):
    return V10_PROMPT if a.prompt == "fdb" and sub.startswith("v1_0") else DEFAULT_PROMPT


def load16(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(wav.mean(axis=1))
    if sr != IN_SR:
        x = torchaudio.functional.resample(x, sr, IN_SR)
    pcm16 = np.clip(np.round(x.numpy().astype(np.float64) * 32768), -32768, 32767).astype(np.int16)
    return pcm16.astype(np.float32) / 32768.0, sr


jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}", flush=True)

all_pk, audio_s_all, comp_s_all, t0 = [], 0.0, 0.0, time.time()
torch.cuda.reset_peak_memory_stats()
for k, (sub, d, pf) in enumerate(jobs):
    inp, out_wav, out_tok = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
    if os.path.exists(out_wav) and not a.overwrite:
        continue
    prompt = prompt_for(sub)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    x, sr_in = load16(inp)
    n_in = sf.info(inp).frames
    n_out = int(round(n_in * OUT_SR / sr_in))
    n_pk = max(1, math.ceil(len(x) / PKT))
    x = torch.from_numpy(np.pad(x, (0, n_pk * PKT - len(x))))
    assert n_pk + 200 < a.max_slots, f"{inp}: {n_pk} frames do not fit --max-slots {a.max_slots}"
    with torch.no_grad():
        session = srv.new_session("qa", [], system_text=prompt)
    # Talker time inside the frame loop (inline talker: the 'frame' message runs the due patch).
    tk = {"s": 0.0}
    send = session.talker.send

    def timed_send(message, send=send):
        if message[0] != "frame":
            return send(message)
        torch.cuda.synchronize()
        t = time.perf_counter()
        send(message)
        torch.cuda.synchronize()
        tk["s"] += time.perf_counter() - t

    session.talker.send = timed_send
    buf = np.zeros(n_pk * O48 + 30 * DOTS_SR, np.float32)
    qend, muted, cut_s, dropped = 0, False, 0, 0
    replies, yields, cur = [], [], None
    pk_dt = []
    events_j = []

    def on_frame(events):
        events_j.extend(events)

    for j in range(n_pk):
        events_j.clear()
        torch.cuda.synchronize()
        tp = time.perf_counter()
        session.push_audio(x[j * PKT:(j + 1) * PKT], on_frame=on_frame)
        torch.cuda.synchronize()
        pk_dt.append(time.perf_counter() - tp)
        avail = (j + 1) * O48  # everything this packet produced exists once the packet has arrived
        for ev in events_j:
            typ = ev["type"]
            if typ == "audio":
                pcm = ev["pcm48k"].float().cpu().numpy().reshape(-1)
                if muted:
                    dropped += len(pcm)
                    continue
                start = max(avail, qend)
                if start + len(pcm) > len(buf):
                    buf = np.concatenate([buf, np.zeros(start + len(pcm) - len(buf), np.float32)])
                buf[start:start + len(pcm)] = pcm
                if cur is not None and cur.get("audio_start_s") is None and np.abs(pcm).max() > 1e-4:
                    cur["audio_start_s"] = round(start / DOTS_SR, 3)
                qend = start + len(pcm)
            elif typ == "reply.started":
                muted = False
                cur = {"start_frame": ev["frame"], "start_avail_s": round(avail / DOTS_SR, 3), "audio_start_s": None,
                       "text": "", "forced": bool(ev.get("forced"))}
                replies.append(cur)
            elif typ == "reply.text" and cur is not None:
                cur["text"] += ev["delta"]
            elif typ == "reply.done":
                if cur is not None:
                    cur.update(done_frame=ev["frame"], reason=ev["reason"], text=ev.get("text", cur["text"]))
                    cur = None
            elif typ == "yield":
                yields.append({"frame": ev["frame"], "at_s": round(avail / DOTS_SR, 3), "prob": round(ev["prob"], 4),
                               "queued_cut_s": round(max(0, qend - avail) / DOTS_SR, 3)})
                if qend > avail:
                    buf[avail:qend] = 0
                    cut_s += qend - avail
                    qend = avail
                muted = True
            elif typ in ("tool_call", "tool_call.rejected", "error"):
                print(f"[warn] {inp}: {ev}", flush=True)
    session.close()
    session.talker.send = send
    comp = float(np.sum(pk_dt))
    y = torch.from_numpy(buf[: n_pk * O48])
    y24 = torchaudio.functional.resample(y, DOTS_SR, OUT_SR).numpy()
    y24 = y24[:n_out] if len(y24) >= n_out else np.pad(y24, (0, n_out - len(y24)))
    dt = np.array(pk_dt)
    all_pk.extend(pk_dt)
    audio_s_all += n_pk * 0.08
    comp_s_all += comp
    rec = {"model": "amphionlive-1.0-9b", "input": os.path.basename(inp), "input_s": round(n_in / sr_in, 3),
           "packets": n_pk, "frames_run": session.f, "system_prompt": prompt, "replies": replies, "yields": yields,
           "text": " ".join(r["text"].strip() for r in replies if r["text"].strip()),
           "yield_cut_s": round(cut_s / DOTS_SR, 3), "muted_dropped_s": round(dropped / DOTS_SR, 3),
           "compute": {"rtf": round(comp / (n_pk * 0.08), 3), "talker_s": round(tk["s"], 2),
                       "packet_ms_mean": round(1000 * dt.mean(), 1), "packet_ms_p90": round(1000 * np.percentile(dt, 90), 1),
                       "packet_ms_max": round(1000 * dt.max(), 1), "packets_over_80ms": int((dt > 0.08).sum())},
           "seed": a.seed}
    write_json(out_tok, rec, ensure_ascii=False, indent=1)
    sf.write(tmp_path(out_wav), np.clip(y24, -1, 1), OUT_SR, subtype="PCM_16")
    os.replace(tmp_path(out_wav), out_wav)
    first = next((r["audio_start_s"] for r in replies if r["audio_start_s"] is not None), None)
    print(f"[{k+1}/{len(jobs)}] {inp} dur={rec['input_s']}s rtf={rec['compute']['rtf']:.2f} "
          f"talker_share={tk['s'] / max(comp, 1e-9):.2f} replies={len(replies)} yields={len(yields)} "
          f"first_audio={first}s over80={rec['compute']['packets_over_80ms']} text={rec['text'][:120]!r} "
          f"elapsed={time.time() - t0:.0f}s", flush=True)
if all_pk:
    v = np.array(all_pk)
    print(f"[rtf] packets={len(v)} rtf={comp_s_all / audio_s_all:.3f} packet_ms mean={1000 * v.mean():.1f} "
          f"p50={1000 * np.median(v):.1f} p90={1000 * np.percentile(v, 90):.1f} p99={1000 * np.percentile(v, 99):.1f} "
          f"max={1000 * v.max():.1f} frac_over_80ms={(v > 0.08).mean():.3f} "
          f"max_mem_alloc={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
          f"max_mem_reserved={torch.cuda.max_memory_reserved() / 2**30:.1f}GiB", flush=True)
print("[batch] done", flush=True)
