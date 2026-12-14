#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for the MiniCPM-o duplex family: MiniCPM-o 4.5, Realtime-Venus-Audio, Sage-Interaction.

Free full duplex, offline simulation of the official streaming loop. Loads the model once; per sample it opens one
fresh duplex session (prepare), feeds the whole 16 kHz input (trailing silence included, zero-padded to whole
seconds) in 1 s units -- one streaming_prefill + one streaming_generate per unit, TTS on -- and lets the model decide
every unit. Nothing is forced (force_listen_count = 0).

Timeline: the audio returned for unit k (input [k, k+1) s) becomes available at k+1 s and is played through a
sequential playback queue: start = max(k+1, end of previously queued audio). This is minicpmo-utils'
generate_ai_audio_file convention (chunk_idx + 1) plus the official web client's queueing (AudioPlayer: nextTime =
max(now, nextTime)); for the usual 1 s chunks the two are identical. Venus' own offline cookbook places chunk k at
k s, i.e. 1 s before the model has heard [k, k+1); we do NOT follow that. Compute latency and the web client's
200 ms jitter buffer are not added: if a unit takes > 1 s to compute the offline timeline is optimistic (per-unit
compute time is logged and summarised as RTF).

Per-model settings (each from that model's official demo; see SETTINGS below):
  minicpmo45  OpenBMB minicpm-o-4_5-pytorch-simple-demo @47709a9, audio_duplex preset "English Call": its system
              prompt + ref_en_dlc_1.wav (in the LLM system prompt and as TTS voice); DuplexConfig sampling
              T=0.7 top_k=20 top_p=0.8, 20 tokens/unit. Native code: cannot stop mid-turn (listen -> tts_bos).
  venus       inclusionAI/Realtime-Venus demos @e53ae8d: "Streaming Omni Conversation." + HT_ref_audio.wav (LLM
              prompt + TTS voice); sampling T=0.7 top_k=20 top_p=0.8, 20 tokens/unit (Audio cookbook).
              <delegate>/</delegate> masked (logit -inf).
  sage        InternLM Sage-Interaction demo (sage_demo runtime imported read-only): prompts/frontend.txt,
              align_voice_prefill, generate_control_action(native_action_policy, allow_interruption), greedy,
              tts_final_max_tokens=128. <|delegate|> masked. No voice ships with the checkpoint ->
              MiniCPM-o 4.5 assets/HT_ref_audio.wav as TTS voice (Sage demo does not put it in the LLM prompt).
              Sage may yield an open turn (choose listen mid-speech); then queued playback is cut at k+1.

Not used (demo/client-side layers): MiniCPM-o demo length_penalty 1.1 and force_listen_count 3; Venus web demo
50 tokens/unit; Sage demo mic noise filter, spoken-JSON query router and RMS>0.01 playback tail-interrupt.
Inputs are resampled to 16 kHz with torchaudio (verified 0-sample lag); seeds are reset per sample. The system-prompt
KV of the first session is restored for later sessions (identical state, ~5-15 s saved per sample).
The "text" field in output_tokens.json is a plain concatenation of per-unit texts (spacing can be off; FDB uses ASR).

Writes <prefix>output.wav (24 kHz, same duration as <prefix>input.wav) and <prefix>output_tokens.json
(per-unit actions/text/compute times; not output.json, which the FDB ASR step writes).

  python drivers/minicpmo_duplex_fdb.py --model minicpmo45|venus|sage --ckpt-dir DIR --voice WAV \
      [--sage-demo DIR] --run-dir RESULTS/<setting>/fdb [--subsets ...] [--shard i/n]
"""
import argparse, copy, math, os, random, sys, time

import numpy as np
import soundfile as sf
import torch
import torchaudio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

IN_SR, OUT_SR, UNIT = 16000, 24000, 16000
EN_CALL = ("Replicate the tone and style from the input audio. Your task is to be a helpful assistant using this voice "
           "pattern. Please answer the user's questions seriously and in a high quality. Please chat with the user in a "
           "high naturalness style. You are in duplex mode, where you can listen and speak at the same time.")
SAMPLING = dict(decode_mode="sampling", temperature=0.7, top_k=20, top_p=0.8)
SETTINGS = {
    # voice: assets/ref_audio/ref_en_dlc_1.wav of the OpenBMB demo (preset "English Call")
    "minicpmo45": dict(system=EN_CALL, voice_in_prompt=True, decode=SAMPLING, mask=[], sage=False),
    # voice: <Realtime-Venus-Audio>/assets/HT_ref_audio.wav
    "venus": dict(system="Streaming Omni Conversation.", voice_in_prompt=True, decode=SAMPLING,
                  mask=["<delegate>", "</delegate>"], sage=False),
    # voice: <MiniCPM-o-4_5>/assets/HT_ref_audio.wav
    "sage": dict(system=None, voice_in_prompt=False,
                 decode=dict(decode_mode="greedy", temperature=0.0, top_k=100, top_p=1.0), mask=["<|delegate|>"], sage=True),
}
SPEAK_TOKENS = 20  # max_new_speak_tokens_per_chunk in every official demo/cookbook used here

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=sorted(SETTINGS))
ap.add_argument("--ckpt-dir", required=True,
                help="openbmb/MiniCPM-o-4_5, inclusionAI/Realtime-Venus (its Realtime-Venus-Audio dir) or the Sage-Interaction checkpoint")
ap.add_argument("--voice", required=True, help="TTS reference wav (see SETTINGS)")
ap.add_argument("--sage-demo", default=None, help="sage: demo/ dir of github.com/InternLM/Sage-Interaction (imported read-only)")
add_job_args(ap)
a = ap.parse_args()
S = dict(SETTINGS[a.model])
S["ckpt"] = a.ckpt_dir
S["voice"] = a.voice
if S["sage"] and not a.sage_demo:
    ap.error("--model sage needs --sage-demo")


def load16(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if sr != IN_SR:
        wav = torchaudio.functional.resample(wav, sr, IN_SR)
    return wav.numpy().astype(np.float32), sr


# ---------------------------------------------------------------- model
from transformers import AutoModel

if S["sage"]:
    sys.dont_write_bytecode = True  # never write into the (read-only) demo tree
    sys.path.insert(0, a.sage_demo)
    from sage_demo import streaming_actions as SA
    from sage_demo.model import _patch_whisper_attention
    _patch_whisper_attention()  # transformers 4.51.0 Whisper signature (sage env)
    S["system"] = open(os.path.join(a.sage_demo, "sage_demo/prompts/frontend.txt")).read()

base = AutoModel.from_pretrained(S["ckpt"], trust_remote_code=True, local_files_only=True, attn_implementation="sdpa",
                                 torch_dtype=torch.bfloat16, init_vision=False, init_audio=True, init_tts=True).eval().to("cuda")
duplex = base.as_duplex(generate_audio=True)  # loads Token2wav from <ckpt>/assets/token2wav
tok = duplex.tokenizer
voice16 = load16(S["voice"])[0] if S["voice_in_prompt"] else None
mask_ids = []
for t in S["mask"]:
    i = tok.convert_tokens_to_ids(t)
    assert i is not None and i != tok.unk_token_id, f"{t} not in tokenizer"
    mask_ids.append(int(i))
stat = {"delegate_top": 0}
if mask_ids:  # delegation disabled: these tokens can never be decoded (raw argmax hits are counted)
    native_decode = duplex.decoder.decode

    def masked_decode(*args, **kw):
        logits = kw["logits"] if "logits" in kw else args[0]
        stat["delegate_top"] += int(int(torch.argmax(logits.reshape(-1, logits.shape[-1])[-1]).item()) in mask_ids)
        logits = logits.clone()
        logits[..., mask_ids] = float("-inf")
        if "logits" in kw:
            kw["logits"] = logits
        else:
            args = (logits, *args[1:])
        return native_decode(*args, **kw)

    duplex.decoder.decode = masked_decode
if S["sage"]:
    SA.configure_speech_completion(duplex, 128)  # demo tts_final_max_tokens
native_prefill, native_feed = duplex.streaming_prefill, duplex.decoder.feed
gen_kw = dict(prompt_wav_path=S["voice"], max_new_speak_tokens_per_chunk=SPEAK_TOKENS, **S["decode"])
print(f"[load] {a.model} ckpt={S['ckpt']} voice={S['voice']} in_prompt={S['voice_in_prompt']} decode={S['decode']} "
      f"mask={S['mask']} mem={torch.cuda.memory_allocated() / 2**30:.1f}GiB", flush=True)


def reset_t2w():
    t2w = base.tts.audio_tokenizer
    t2w.cache, t2w.stream_cache, t2w.hift_cache_dict = None, None, {}


snap = {}


def begin():
    """MiniCPMODuplex.prepare. The first session runs it natively (system prompt fed one token per forward pass);
    later sessions replay the same steps but restore a copy of the resulting system-prompt KV cache, the only
    decoder state prepare leaves behind (sliding window off), so every session starts identically."""
    duplex.streaming_prefill, duplex.decoder.feed = native_prefill, native_feed
    base.audio_past_key_values = None
    reset_t2w()
    duplex.force_listen_count = 0
    if not snap:
        duplex.prepare(prefix_system_prompt=S["system"], ref_audio=voice16, prompt_wav_path=S["voice"])
        assert duplex.decoder._window_config.sliding_window_mode == "off"
        snap["cache"] = copy.deepcopy(duplex.decoder.cache)
    else:
        duplex.clear_break_event(); duplex.clear_session_stop()
        duplex._reset_streaming_state(); duplex.decoder.reset()
        duplex.model.init_streaming_processor()
        duplex._init_token2wav_cache(S["voice"]); duplex._reset_token2wav_for_new_turn()
        duplex.decoder.cache = copy.deepcopy(snap["cache"])
        duplex.decoder.register_system_prompt()
    base.audio_past_key_values = None
    if S["sage"]:
        SA.align_voice_prefill(duplex, tok, False)  # <unit><|audio_start|>[audio]<|audio_end|>, as Sage was trained


def end():
    duplex.set_session_stop()
    duplex._reset_streaming_state()
    base.audio_past_key_values = None
    duplex.streaming_prefill, duplex.decoder.feed = native_prefill, native_feed


def step(chunk):
    r = duplex.streaming_prefill(audio_waveform=chunk)
    if not r.get("success"):
        raise RuntimeError(f"prefill failed: {r}")
    if S["sage"]:
        out = SA.generate_control_action(duplex, duplex.streaming_generate, dict(gen_kw), 256,
                                         allow_interruption=True, native_action_policy=True)
        action = out.get("action", "listen" if out.get("is_listen") else "speak")
        yielded = bool(out.get("speech_interrupted"))
    else:
        out = duplex.streaming_generate(**gen_kw)
        action, yielded = ("listen" if out["is_listen"] else "speak"), False
    if action == "delegate":
        raise RuntimeError("delegate decoded although masked")
    wav = out.get("audio_waveform") if action == "speak" else None  # listen units return 1 s of zeros: not speech
    if wav is not None:
        wav = (wav.detach().float().cpu().numpy() if torch.is_tensor(wav) else np.asarray(wav, dtype=np.float32)).reshape(-1)
    cost = {"prefill": r.get("cost_all", 0.0), **{c: out.get("cost_" + c) or 0.0 for c in ("llm", "tts", "token2wav")}}
    return action, out.get("text") or "", bool(out.get("end_of_turn")), yielded, wav, cost


# ---------------------------------------------------------------- jobs
jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}", flush=True)

all_dt, t0 = [], time.time()
with torch.inference_mode():
    for k, (sub, d, pf) in enumerate(jobs):
        inp, out_wav, out_tok = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
        if os.path.exists(out_wav) and not a.overwrite:
            continue
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        x, sr_in = load16(inp)
        n_in = sf.info(inp).frames
        n_out = int(round(n_in * OUT_SR / sr_in))
        n_units = max(1, math.ceil(len(x) / UNIT))
        x = np.pad(x, (0, n_units * UNIT - len(x)))
        torch.cuda.synchronize(); tp = time.perf_counter()
        begin()
        torch.cuda.synchronize(); prep_s = time.perf_counter() - tp
        stat["delegate_top"] = 0
        buf = np.zeros(n_out + 30 * OUT_SR, dtype=np.float32)
        qend, shift, cut, units, acts, dts = 0, 0, 0, [], [], []
        cost_sum = {"prefill": 0.0, "llm": 0.0, "tts": 0.0, "token2wav": 0.0}
        try:
            for u in range(n_units):
                torch.cuda.synchronize(); tu = time.perf_counter()
                action, text, eot, yielded, wav, cost = step(x[u * UNIT:(u + 1) * UNIT])
                torch.cuda.synchronize(); dt = time.perf_counter() - tu
                dts.append(dt)
                for c in cost_sum:
                    cost_sum[c] += cost[c]
                avail = (u + 1) * OUT_SR  # earliest causal start for this unit's audio
                if yielded and qend > avail:  # model gave up its turn: client drops audio still queued
                    buf[avail:qend] = 0; cut += qend - avail; qend = avail
                start = None
                if wav is not None and len(wav):
                    start = max(avail, qend); shift += start - avail
                    if start + len(wav) > len(buf):
                        buf = np.concatenate([buf, np.zeros(start + len(wav) - len(buf), np.float32)])
                    buf[start:start + len(wav)] = wav
                    qend = start + len(wav)
                acts.append({"listen": "L", "speak": "S"}[action] if not yielded else "Y")
                if action != "listen":
                    units.append({"unit": u, "audio_start_s": None if start is None else round(start / OUT_SR, 3),
                                  "audio_s": 0.0 if wav is None else round(len(wav) / OUT_SR, 3), "text": text,
                                  "end_of_turn": eot, "compute_s": round(dt, 3)})
        finally:
            end()
        pcm = np.clip(buf[:n_out], -1, 1)
        dts_a = np.array(dts)
        all_dt.extend(dts)
        rec = {"model": a.model, "input": os.path.basename(inp), "input_s": round(n_in / sr_in, 3), "units": n_units,
               "actions": "".join(acts), "speak_units": units,
               "text": "".join(x_["text"] for x_ in units).strip(),
               "prepare_s": round(prep_s, 3), "unit_compute_s": {"mean": round(float(dts_a.mean()), 3),
               "p90": round(float(np.percentile(dts_a, 90)), 3), "max": round(float(dts_a.max()), 3),
               "over_1s": int((dts_a > 1.0).sum()),
               "speak_mean": round(float(dts_a[[c == "S" for c in acts]].mean()), 3) if "S" in acts else None,
               "listen_mean": round(float(dts_a[[c != "S" for c in acts]].mean()), 3) if acts.count("S") < len(acts) else None,
               "sum_by_stage": {c: round(v_, 2) for c, v_ in cost_sum.items()}},
               "queue_shift_s": round(shift / OUT_SR, 3), "yield_cut_s": round(cut / OUT_SR, 3),
               "delegate_top_units": stat["delegate_top"], "seed": a.seed}
        write_json(out_tok, rec, ensure_ascii=False, indent=1)
        sf.write(tmp_path(out_wav), pcm, OUT_SR, subtype="PCM_16")
        os.replace(tmp_path(out_wav), out_wav)
        first = rec["actions"].find("S")
        print(f"[{k+1}/{len(jobs)}] {inp} dur={rec['input_s']}s units={n_units} speak={rec['actions'].count('S')} "
              f"first_speak={first if first >= 0 else '-'}s prep={prep_s:.1f}s unit_mean={rec['unit_compute_s']['mean']:.3f}s "
              f"p90={rec['unit_compute_s']['p90']:.3f}s max={rec['unit_compute_s']['max']:.3f}s "
              f"deleg_top={stat['delegate_top']} elapsed={time.time() - t0:.0f}s", flush=True)
if all_dt:
    v = np.array(all_dt)
    print(f"[rtf] units={len(v)} mean={v.mean():.3f} p50={np.median(v):.3f} p90={np.percentile(v, 90):.3f} "
          f"p99={np.percentile(v, 99):.3f} max={v.max():.3f} frac_over_1s={(v > 1).mean():.3f} "
          f"max_mem_alloc={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
          f"max_mem_reserved={torch.cuda.max_memory_reserved() / 2**30:.1f}GiB", flush=True)
print("[batch] done", flush=True)
