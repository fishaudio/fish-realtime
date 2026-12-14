# Offline FDB drivers for open models

These scripts produce the Full-Duplex-Bench (FDB) outputs of the offline rows (PersonaPlex 7B, PersonaPlex-RL,
Moshika-RL, AmphionLive-1.0-9B, VoiceChat 11B, DuplexCascade, MiniCPM-o 4.5, Realtime-Venus-Audio and
Sage-Interaction). They follow the official FDB protocol for open models. Each input file goes through the model
step by step, without a wall clock. The model's speech is written on the input's timeline, so `output.wav` is
exactly as long as `input.wav`; v1.5 samples also get `clean_output.wav` from `clean_input.wav`. Latency therefore
counts model decisions only, with no serving or compute time. Compare these rows only with each other.

The drivers are the code behind the published numbers. For this release only paths (now flags), comments, the
job-list helper and atomic output writes were changed; the published runs used none of the removed diagnostic
options. Every driver runs in its model's own environment, with the upstream code installed by you. This repository
does not ship upstream code or weights.

## How they are run

`fish-rt-interact run --config configs/<model>.yaml --bench fdb_v1_0 --bench fdb_v1_5 --out results` builds
`results/<model>/fdb/<version>/<subset>/<id>/`, which holds symlinks to the input files. It then starts the
driver named in the config's `fdb:` section with that section's `python`, `args` and `env`. Paths come from the
environment variables below. A rerun resumes: samples that already have an output are skipped. You can also start
a driver by hand on the same tree, for example to split the work over GPUs with `--shard i/n`:

```bash
$PERSONAPLEX_PYTHON drivers/personaplex_fdb.py --ckpt-dir $PERSONAPLEX_7B_DIR --run-dir results/personaplex_7b/fdb --shard 0/2
```

Flags shared by all drivers (`fdb_driver_common.py`): `--run-dir`, `--subsets v1_0/icc_backchannel ...` (default:
every subset in the tree), `--limit N`, `--shard i/n`, `--overwrite` and `--seed` (default 42424242, reset for every
sample). Each driver also writes `<prefix>output_tokens.json`, a log of the model's text, turns and compute time.
Scoring does not read it.

Every run needs a CUDA GPU. Memory per process was about 18 GB (Moshika-RL), 22 GB (DuplexCascade), 20–25 GB
(MiniCPM-o family) and 29 GB (AmphionLive, VoiceChat). VoiceChat also needs about 44 GB of host RAM while it loads.

## Models

The package versions are the ones the published runs used.

### PersonaPlex 7B, PersonaPlex-RL: `personaplex_fdb.py`

- **Code:** github.com/NVIDIA/personaplex @5eaf657. Install its `moshi/` package (`moshi-personaplex` 0.1.0) with
  `pip install ./moshi`. We used Python 3.10, torch 2.4.0 + torchaudio 2.4.0 (CUDA 12.1) and sphn 0.1.12.
- **Weights:** `nvidia/personaplex-7b-v1` and `kyutai/personaplex-rl-seamless`. Unpack `voices.tgz` in the
  checkpoint directory; both repositories ship the same archive. The voice is NATF2.
- **Config variables:** `PERSONAPLEX_PYTHON`, `PERSONAPLEX_7B_DIR`, `PERSONAPLEX_RL_DIR`.
- **Protocol:** the loop of NVIDIA's `python -m moshi.offline`, with its sampling defaults. Output frame t is placed
  at t × 80 ms. The system prompt is "You enjoy having a good conversation." everywhere, except FDB v1.0
  synthetic_user_interruption, which gets the teacher prompt. This follows the FDB README and the Kyutai RL paper.
- **Resampling:** `--resampler zerophase` (default) resamples 16 kHz and 48 kHz inputs with torchaudio. All
  published PersonaPlex numbers use it. `--resampler sphn` keeps the official reader, which delays a 16 kHz input
  by 32 ms. It exists only to calibrate against officially reported numbers.

### Moshika-RL: `moshika_fdb.py`

- **Code:** Kyutai's `moshi` package, 0.2.13 from PyPI. We used Python 3.10, torch 2.6.0 + torchaudio 2.6.0
  (CUDA 12.4) and sphn 0.2.1.
- **Weights:** `kyutai/moshika-rl-seamless`.
- **Config variables:** `MOSHI_PYTHON`, `MOSHIKA_RL_DIR`.
- **Protocol:** the frame loop of `moshi.run_inference` with the checkpoint's sampling settings. Following the model
  card, 3 s of silence are prepended (`--lead-s`) and the same 3 s are cut from the output. Output frame t is placed
  at t × 80 ms.

### AmphionLive-1.0-9B: `amphionlive_fdb.py`

- **Code:** github.com/AmphionTeam/AmphionLive @b3f4185, `model_serving/` and its requirements. It is imported
  read-only (`--serving-dir`). We used Python 3.12, torch 2.10.0 + torchaudio 2.10.0 (CUDA 12.8) and transformers
  5.14.1.
- **Weights:** `AmphionLive/AmphionLive-1.0-9B`, `AmphionLive/AmphionLive-1.0-Talker` and
  `nemotron-3.5-asr-streaming-0.6b.nemo` from `nvidia/nemotron-3.5-asr-streaming-0.6b`.
- **Config variables:** `AMPHIONLIVE_PYTHON`, `AMPHIONLIVE_DIR`, `AMPHIONLIVE_TALKER_DIR`, `AMPHIONLIVE_ENCODER`,
  `AMPHIONLIVE_SERVING_DIR`.
- **Protocol:** the official single-session server (`--talker inline`) is replayed packet by packet, with greedy
  decoding and the release defaults. Two settings differ: there is no forced reply after 1.6 s of silence, and there
  is no idle pause. Audio produced by packet j becomes available at (j+1) × 80 ms and plays through a queue. The
  prompts are the ones the README lists for FDB v1.0 and v1.5.

### VoiceChat 11B: `voicechat_fdb.py`

- **Code:** github.com/NVIDIA-NeMo/Speech, branch `nemotron-labs-voicechat` @097dfe9. It is imported read-only
  (`--nemo-dir`). We used Python 3.12, torch 2.10.0 + torchaudio 2.10.0 and transformers 4.56.0.
- **Weights:** `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`, speaker Aria.
- **Config variables:** `VOICECHAT_PYTHON`, `VOICECHAT_DIR`, `VOICECHAT_NEMO_DIR`.
- **Protocol:** the model card's offline path, stepped every 80 ms with greedy text decoding and the TTS head on. The
  system prompt is the offline example's default. The audio of input frame t is placed at (t+1) × 80 ms.

### DuplexCascade: `duplexcascade_fdb.py`

- **Code:** Kyutai's `moshi` 0.2.13, plus `rust/moshi-server/tts.py` from github.com/kyutai-labs/moshi @e6a55d2,
  imported read-only (`--moshi-server-tts`). The driver re-implements the demo loop of
  github.com/sbintuitions/DuplexCascade @4289302 (`server.py` + `web/client.js`). We used Python 3.10, torch 2.6.0 +
  torchaudio 2.6.0 (CUDA 12.4), transformers 4.49.0, sentencepiece 0.2.3, safetensors 0.7.0, msgpack and pydantic.
- **Weights:** `sbintuitions/DuplexCascade`, `config.json` and `generation_config.json` of
  `Qwen/Qwen2-7B-Instruct` (no weights), `kyutai/stt-1b-en_fr-candle`, `kyutai/tts-1.6b-en_fr` and
  `kyutai/tts-voices`.
- **Config variables:** `DUPLEXCASCADE_PYTHON`, `DUPLEXCASCADE_DIR`, `DUPLEXCASCADE_QWEN_CONFIG`, `KYUTAI_STT_DIR`,
  `KYUTAI_TTS_DIR`, `KYUTAI_TTS_VOICES_DIR`, `MOSHI_SERVER_TTS`.
- **Protocol:** streaming ASR on 80 ms frames feeds an LLM micro-turn every 0.6 s, which feeds streaming TTS. The
  reply audio is queued like the demo's browser client. Known differences from the demo: the LLM runs in bf16 with
  LoRA merged (the demo uses fp32), and the ASR runs on PyTorch instead of the Rust server.

### MiniCPM-o 4.5, Realtime-Venus-Audio, Sage-Interaction: `minicpmo_duplex_fdb.py`

- **Code:**
  - MiniCPM-o 4.5 and Venus run the checkpoints' own `trust_remote_code` duplex API. We used Python 3.10, torch
    2.4.0 + torchaudio 2.4.0 (CUDA 12.1), transformers 4.51.3, minicpmo-utils 1.0.6 and librosa 0.9.0.
  - Sage also needs `demo/` of github.com/InternLM/Sage-Interaction @faa3832, imported read-only (`--sage-demo`).
    It runs in that demo's environment; we used Python 3.12, torch 2.8.0 and transformers 4.51.0.
- **Weights:**
  - `openbmb/MiniCPM-o-4_5`, with the voice `assets/ref_audio/ref_en_dlc_1.wav` from
    github.com/OpenBMB/minicpm-o-4_5-pytorch-simple-demo @47709a9 (the "English Call" preset);
  - the `Realtime-Venus-Audio` directory of `inclusionAI/Realtime-Venus`, with its `assets/HT_ref_audio.wav` voice;
  - `internlm/Sage-Interaction`, with the voice `assets/HT_ref_audio.wav` of the MiniCPM-o 4.5 checkpoint, because
    Sage ships no voice.
- **Config variables:** `MINICPMO_PYTHON`, `MINICPMO45_DIR`, `MINICPMO45_VOICE`, `VENUS_AUDIO_DIR`, `SAGE_PYTHON`,
  `SAGE_DIR`, `SAGE_DEMO_DIR`.
- **Protocol:** each 1-second unit is prefilled and then generated, and the model decides to listen or speak once
  per unit. The audio of unit k is queued from (k+1) s. The delegation tokens of Venus and Sage are masked.
  Sampling, prompts and voices follow each model's official demo (see the module docstring).
