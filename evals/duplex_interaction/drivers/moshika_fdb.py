#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for plain Moshi checkpoints (Moshika-RL = kyutai/moshika-rl-seamless), with the
official Kyutai ``moshi`` package (0.2.13).

The model is loaded once; every sample replays the frame loop of ``moshi.run_inference.InferenceState.run`` (batch
size 1): Mimi-encode each 80 ms user frame, lm_gen.step, Mimi-decode the agent frame. As in run_inference.py the first
frame is stepped twice, so output frame i is time-aligned with input frame i (placed at i x 80 ms) and N input frames
give N output frames.

Protocol (Kyutai model card / arXiv 2606.11167): --lead-s (3.0) s of silence are prepended to the user audio so the
model can say its conversation-opening phrase first; the first --lead-s s of the output are then dropped, so
<prefix>output.wav is aligned to <prefix>input.wav and has exactly its duration (24 kHz).
Sampling = the checkpoint's lm_gen_config (config.json): temperature 0.8 / top-k 250 audio, 0.7 / top-k 25 text;
seed 42424242 reset per sample. Inputs at another rate (v1.5: 16 kHz) are resampled to 24 kHz with torchaudio
(zero-phase; sphn's resampler would delay them by 32 ms).

Writes <prefix>output.wav and <prefix>output_tokens.json (one text-channel token per 80 ms output frame, from the
frame that contains the first output sample; not output.json, which the FDB ASR step writes).

  python drivers/moshika_fdb.py --ckpt-dir DIR --run-dir RESULTS/<setting>/fdb [--subsets ...] [--shard i/n]
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import sphn
import torch
import torchaudio
from moshi.models import LMGen, loaders

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt-dir", required=True, help="checkpoint dir of kyutai/moshika-rl-seamless")
ap.add_argument("--lead-s", type=float, default=3.0, help="silence prepended to the input, dropped from the output")
add_job_args(ap)
a = ap.parse_args()


def seed_all(seed):  # = moshi.run_inference.seed_all
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


dev = "cuda"
ck = a.ckpt_dir
cfg = json.load(open(os.path.join(ck, "config.json")))
# Local files only (paths without hf_repo resolve locally; the repo name is only a label here).
info = loaders.CheckpointInfo.from_hf_repo(
    "kyutai/moshika-rl-seamless", moshi_weights=os.path.join(ck, cfg["moshi_name"]),
    mimi_weights=os.path.join(ck, cfg["mimi_name"]), tokenizer=os.path.join(ck, cfg["tokenizer_name"]),
    config_path=os.path.join(ck, "config.json"))
mimi = info.get_mimi(device=dev)
tok = info.get_text_tokenizer()
lm = info.get_moshi(device=dev, dtype=torch.bfloat16)
assert lm.dep_q > 0 and info.model_type == "moshi", (lm.dep_q, info.model_type)
lm_gen = LMGen(lm, **info.lm_gen_config)  # use_sampling=True, cfg_coef=1 (LMGen defaults)
print(f"[batch] moshi {__import__('moshi').__version__} lm_gen_config={info.lm_gen_config} "
      f"use_sampling={lm_gen.use_sampling} delays={lm.delays} dep_q={lm.dep_q}", flush=True)
SR = mimi.sample_rate
FS = int(SR / mimi.frame_rate)  # 1920 samples = 80 ms
LEAD = int(round(a.lead_s * SR))
mimi.streaming_forever(1)
lm_gen.streaming_forever(1)
with torch.no_grad():  # warmup (as moshi.server.ServerState.warmup): builds the CUDA graphs
    for _ in range(4):
        tokens = lm_gen.step(mimi.encode(torch.zeros(1, 1, FS, device=dev)))
        if tokens is not None:
            mimi.decode(tokens[:, 1:])
    torch.cuda.synchronize()

jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}", flush=True)


def piece(t):
    return tok.id_to_piece(t).replace("▁", " ") if t not in (0, 3) else ["EPAD", "BOS", "EOS", "PAD"][t]


t0 = time.time()
audio_s = 0.0
compute_s = 0.0
for k, (sub, d, pf) in enumerate(jobs):
    inp, out, outt = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
    if os.path.exists(out) and not a.overwrite:
        continue
    user, sr = sphn.read(inp)
    user = torch.from_numpy(user[:1].astype(np.float32))  # first channel (FDB inputs are mono)
    if sr != SR:  # torchaudio's windowed-sinc resampler is zero-phase, len = ceil(n_in * 24000 / sr)
        user = torchaudio.functional.resample(user, sr, SR)
    user = user[0].numpy()
    n = user.shape[-1]  # output length: same duration as the input, at 24 kHz
    x = np.concatenate([np.zeros(LEAD, np.float32), user])
    x = np.concatenate([x, np.zeros((-len(x)) % FS, np.float32)])  # zero-pad the last partial frame
    xs = torch.from_numpy(x).to(dev)[None, None]
    seed_all(a.seed)
    mimi.reset_streaming()
    lm_gen.reset_streaming()
    frames, texts = [], []
    ts = time.time()
    with torch.no_grad():
        for i in range(xs.shape[-1] // FS):
            codes = mimi.encode(xs[:, :, i * FS:(i + 1) * FS])
            if i == 0:  # run_inference.py: step the first frame twice so the transformer really sees it
                assert lm_gen.step(codes) is None
            tokens = lm_gen.step(codes)
            frames.append(mimi.decode(tokens[:, 1:])[0, 0])
            texts.append(tokens[0, 0, 0].item())
    pcm = torch.cat(frames).float().cpu().numpy()
    torch.cuda.synchronize()
    el = time.time() - ts
    assert pcm.shape[-1] == x.shape[-1], (pcm.shape, x.shape)
    pcm = pcm[LEAD:LEAD + n]  # drop the lead-in, keep exactly the input length
    f0 = LEAD // FS  # first frame that overlaps the aligned output
    write_json(outt, [piece(t) for t in texts[f0:f0 + -(-(n + LEAD - f0 * FS) // FS)]], ensure_ascii=False)
    sphn.write_wav(tmp_path(out), pcm, SR)
    os.replace(tmp_path(out), out)
    lead_txt = "".join(piece(t) for t in texts[:f0] if t not in (0, 3))
    audio_s += len(x) / SR
    compute_s += el
    print(f"[{k+1}/{len(jobs)}] {inp} dur={n/SR:.1f}s rtf={el/(len(x)/SR):.2f} lead_text={lead_txt!r} "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
print(f"[batch] done; rtf={compute_s / max(audio_s, 1e-9):.2f} (compute s per processed s, lead-in included) "
      f"max_mem_allocated={torch.cuda.max_memory_allocated()/2**30:.1f} GiB "
      f"max_mem_reserved={torch.cuda.max_memory_reserved()/2**30:.1f} GiB", flush=True)
