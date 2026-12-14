#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for PersonaPlex checkpoints (PersonaPlex 7B, PersonaPlex-RL).

Frame-synchronous offline inference as in NVIDIA's official ``python -m moshi.offline`` (github.com/NVIDIA/personaplex,
moshi/ package): the model is loaded once, then every sample replays steps 6-12 of moshi.offline.run_inference:
voice prompt + system text prompt, then every 80 ms input frame is Mimi-encoded, stepped through LMGen and the agent
frame decoded. Output frame t is placed at t x 80 ms (as the official script does).

Sampling (= moshi.offline CLI defaults): temperature 0.8 / top-k 250 audio, 0.7 / top-k 25 text, seed 42424242 reset
per sample; voice NATF2 (--voice); system prompt "You enjoy having a good conversation." everywhere except FDB v1.0
synthetic_user_interruption, which gets the teacher prompt (FDB README model_inference/personaplex; Kyutai RL paper,
arXiv 2606.11167).

Input resampling (--resampler): moshi.offline reads inputs with moshi.models.lm.load_audio, whose sphn resampler
delays a 16 kHz input by 32 ms and a 48 kHz input by 10.7 ms (impulse-measured; 24 kHz is untouched), so the model
answers a late copy of the user. The default "zerophase" resamples with torchaudio instead (no delay, like the other
local models); all published PersonaPlex numbers use it. "sphn" keeps the official path and is only meant for
calibration against officially reported numbers.

Writes <prefix>output.wav (24 kHz, same length as <prefix>input.wav) and <prefix>output_tokens.json (text-channel
token per output frame; not output.json, which the FDB ASR step writes).

  python drivers/personaplex_fdb.py --ckpt-dir DIR --run-dir RESULTS/<setting>/fdb [--subsets ...] [--shard i/n]
"""
import argparse
import os
import sys
import time

import numpy as np
import sentencepiece
import sphn
import torch
import torchaudio
from moshi.models import LMGen, loaders
from moshi.models.lm import _iterate_audio as lm_iterate_audio
from moshi.models.lm import encode_from_sphn
from moshi.models.lm import load_audio as lm_load_audio
from moshi.offline import decode_tokens_to_pcm, seed_all, warmup, wrap_with_system_tags

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

ASSISTANT = "You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way."
CHAT = "You enjoy having a good conversation."
PROMPT = {"synthetic_user_interruption": ASSISTANT, "icc_backchannel": CHAT, "synthetic_pause_handling": CHAT,
          "candor_pause_handling": CHAT, "candor_turn_taking": CHAT,
          "user_interruption": CHAT, "user_backchannel": CHAT, "talking_to_other": CHAT, "background_speech": CHAT}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt-dir", required=True,
                help="checkpoint dir: nvidia/personaplex-7b-v1 or kyutai/personaplex-rl-seamless")
ap.add_argument("--voice-dir", default=None, help="voice prompts (default: <ckpt-dir>/voices, from its voices.tgz)")
ap.add_argument("--voice", default="NATF2.pt")
ap.add_argument("--resampler", choices=["zerophase", "sphn"], default="zerophase",
                help="input resampling: torchaudio zero-phase (default, published) or the official sphn path "
                     "(32 ms delay at 16 kHz; calibration only)")
add_job_args(ap)
a = ap.parse_args()

dev = "cuda"
ck = a.ckpt_dir
mimi = loaders.get_mimi(os.path.join(ck, loaders.MIMI_NAME), dev)
other_mimi = loaders.get_mimi(os.path.join(ck, loaders.MIMI_NAME), dev)
tok = sentencepiece.SentencePieceProcessor(os.path.join(ck, loaders.TEXT_TOKENIZER_NAME))
lm = loaders.get_moshi_lm(os.path.join(ck, loaders.MOSHI_NAME), device=dev)
lm.eval()
frame_size = int(mimi.sample_rate / mimi.frame_rate)
lm_gen = LMGen(lm, audio_silence_frame_cnt=int(0.5 * mimi.frame_rate), sample_rate=mimi.sample_rate, device=dev,
               frame_rate=mimi.frame_rate, save_voice_prompt_embeddings=False, use_sampling=True,
               temp=0.8, temp_text=0.7, top_k=250, top_k_text=25,
               prefill_system_prompt=True, pin_system_prompt=True, max_pinned_frames=512)  # = moshi.offline CLI defaults
mimi.streaming_forever(1)
other_mimi.streaming_forever(1)
lm_gen.streaming_forever(1)
warmup(mimi, other_mimi, lm_gen, dev, frame_size)
voice_path = os.path.join(a.voice_dir or os.path.join(ck, "voices"), a.voice)


def load_input(path):
    """(C, T) float array at mimi.sample_rate."""
    if a.resampler == "sphn":
        return lm_load_audio(path, mimi.sample_rate)
    pcm, sr = sphn.read(path)
    if sr != mimi.sample_rate:  # windowed sinc, zero-phase; length ceil(T * 24000 / sr)
        pcm = torchaudio.functional.resample(torch.from_numpy(pcm.astype(np.float32)), sr, mimi.sample_rate).numpy()
    return pcm


jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}, resampler {a.resampler}", flush=True)

t0 = time.time()
for k, (sub, d, pf) in enumerate(jobs):
    inp, out, outt = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
    if os.path.exists(out) and not a.overwrite:
        continue
    prompt = PROMPT[sub.split("/")[-1]]
    seed_all(a.seed)
    lm_gen.load_voice_prompt_embeddings(voice_path)
    lm_gen.text_prompt_tokens = tok.encode(wrap_with_system_tags(prompt))
    mimi.reset_streaming()
    other_mimi.reset_streaming()
    lm_gen.reset_streaming()
    lm_gen.step_system_prompts(mimi)
    mimi.reset_streaming()
    user = load_input(inp)
    frames, texts = [], []
    with torch.no_grad():
        for enc in encode_from_sphn(mimi, lm_iterate_audio(user, sample_interval_size=lm_gen._frame_size, pad=True),
                                    max_batch=1):
            for c in range(enc.shape[-1]):
                tokens = lm_gen.step(enc[:, :, c:c + 1])
                if tokens is None:
                    continue
                frames.append(decode_tokens_to_pcm(mimi, other_mimi, lm_gen, tokens))
                t = tokens[0, 0, 0].item()
                texts.append(tok.id_to_piece(t).replace("▁", " ") if t not in (0, 3) else ["EPAD", "BOS", "EOS", "PAD"][t])
    if not frames:
        print(f"[ERROR] no frames for {inp}", flush=True)
        continue
    pcm = np.concatenate(frames, axis=-1)
    n = user.shape[-1]
    pcm = pcm[:n] if pcm.shape[-1] >= n else np.concatenate([pcm, np.zeros(n - pcm.shape[-1], pcm.dtype)])
    write_json(outt, texts, ensure_ascii=False)
    sphn.write_wav(tmp_path(out), pcm, mimi.sample_rate)
    os.replace(tmp_path(out), out)
    print(f"[{k+1}/{len(jobs)}] {inp} dur={n/mimi.sample_rate:.1f}s elapsed={time.time() - t0:.0f}s", flush=True)
print("[batch] done", flush=True)
