<div align="center">
<h1>Fish Realtime</h1>

<p><b>Open-Weight Real-Time Voice Agent Models from Fish Audio</b></p>

<a target="_blank" href="https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini">
  <img alt="Hugging Face Realtime1-Mini" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Realtime1--Mini-orange?style=flat-square"/>
</a>
<a target="_blank" href="https://huggingface.co/fishaudio/realtime1-mini-atd">
  <img alt="Hugging Face ATD" src="https://img.shields.io/badge/🤗%20Hugging%20Face-ATD-yellow?style=flat-square"/>
</a>
<a target="_blank" href="docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf">
  <img alt="Realtime1-Mini Technical Report" src="https://img.shields.io/badge/Paper-Realtime1--Mini-b31b1b?style=flat-square"/>
</a>
<a target="_blank" href="docs/Fish_Audio_ATD_Technical_Report.pdf">
  <img alt="ATD Technical Report" src="https://img.shields.io/badge/Paper-ATD-b31b1b?style=flat-square"/>
</a>
<a target="_blank" href="https://fish.audio/realtime1-mini/">
  <img alt="Realtime1-Mini on fish.audio" src="https://img.shields.io/badge/Website-Realtime1--Mini-0a7cff?style=flat-square"/>
</a>
<a target="_blank" href="https://fish.ai">
  <img alt="Live Demo" src="https://img.shields.io/badge/Demo-fish.ai-1f7a8c?style=flat-square"/>
</a>
</div>

<br/>

> [!IMPORTANT]
> **License Notice**
> This repository and its associated model weights are released under the **[Fish Audio Community License, Version 1.1](LICENSE)**. Please refer to [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms and third-party attributions.

> [!WARNING]
> **Legal Disclaimer**
> We do not hold any responsibility for any illegal or unauthorized usage of the codebase or model weights. Please comply with applicable local laws, including telemarketing, robocall, and voice-consent regulations.

## Overview

**Fish Realtime** is Fish Audio's open-weight repository for real-time, full-duplex voice-agent models, covering native audio reasoning, streaming turn detection, and associated technical reports. For self-hosted open-source deployments, models in this repository pair cleanly with [Fish Speech](https://github.com/fishaudio/fish-speech) for low-latency streaming text-to-speech.

> [!NOTE]
> **Hosted API Architecture (`fish.ai` / `fish.audio`)**
> Our hosted real-time API does **not** use a standard TTS model for speech output—it runs our full-duplex **[Fish Audio Live 3](https://fish.audio/blog/introducing-live-3/)** as the voice interaction layer alongside Realtime1-Mini, making the hosted system a true full-duplex speech-to-speech model. Try it live at **[fish.ai](https://fish.ai)** / **[fish.audio](https://fish.audio)**.

## Models

| Model | Role | Size | Weights | Technical Report |
| --- | --- | --- | --- | --- |
| **Realtime1-Mini** | Speech-in, text-out reasoning & tool calling | 35B-A3B (3B active) + causal encoder | [Hugging Face Collection](https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini) | [PDF](docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf) |
| **Realtime1-Mini-ATD** | Multilingual streaming turn detection (320 ms) | 4B backbone + 0.6B causal encoder | [Hugging Face](https://huggingface.co/fishaudio/realtime1-mini-atd) | [PDF](docs/Fish_Audio_ATD_Technical_Report.pdf) |

---

## Fish Audio Realtime1-Mini

Our first open-weight real-time voice-agent series, built around a causal streaming audio encoder and hybrid Gated DeltaNet + full-attention backbones:

- **Direct audio reasoning (`Realtime1-Mini-Thinker`)**: Reads raw caller audio causally without an intermediate ASR transcript, reasons in an explicit `<think>` block, and outputs speakable replies or tool calls.
- **Full-duplex turn control (`Fish Audio ATD`)**: Detects `eager end of turn`, `resumed`, `end of turn`, `backchannel`, `turn taken`, and `third party` background sounds every 320 ms without a VAD.
- **Low-latency serving**: Persistent GPU session caching across both models (SGLang with 3-token MTP speculative decoding for Thinker; dynamic FP8 KV caching + CUDA graphs for ATD).

Read the [Realtime1-Mini Technical Report](docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf) and the [ATD Technical Report](docs/Fish_Audio_ATD_Technical_Report.pdf) for full architecture, training, and evaluation details.

### Inference & Serving

Realtime1-Mini comes with **Day-0 support** in both open-source omni-modality serving frameworks:

- **[vLLM-Omni](https://github.com/vllm-project/vllm-omni)** — Efficient inference and serving framework for omni-modality models.
- **[SGLang-Omni](https://github.com/sgl-project/sglang-omni)** — High-performance serving runtime for interactive omni-modality models.

### Run it as a full-duplex agent, and measure it

- **[`realtime/`](realtime)** — a small server that runs the open turn detector, the Thinker and [S2-Pro](https://huggingface.co/fishaudio/s2-pro) together as a full-duplex voice agent behind the OpenAI Realtime protocol.
- **[`think_while_speaking/`](think_while_speaking)** — parallel experimental **training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini-Thinker`, starting spoken segments while `<think>` is still running. Supports live-switchable **Think-First** (default; **1.92s** speech-interactive p90 vs. Native **4.91s** for **2.6×** lower p90, **4.5×** on AudioMC `2.17s` vs. `9.75s`, `63.94%` AudioMC APR, `97.7%` Big-Bench Audio, `73.0%` isolated MMAR, **0.00%** empty replies vs. Native `1.65%`) and **Speak-First** (MPS v2+A2 dynamic opener; **0.36s** p50 / **0.50s** p90 for **9.8×** lower p90, no hardcoded filler phrases) modes across **3,306 public benchmark items** (`Big-Bench Audio`, `AudioMC`, `VoiceBench`, and isolated `MMAR`). Uses the same public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` serving stack (in-place `continue_final_message` with unchanged `chat_template.jinja`), `realtime/atd_server`, and `s2-pro` / Fish Audio streaming TTS, with an OpenAI Realtime WebSocket server (`/v1/realtime`, multi-step tool calling), a browser AudioWorklet UI, an offline WAV replay CLI, and a reproducible public benchmark suite (`bench/`). Passes 20/20 CPU loopback tests, the 3,306-item public benchmark suite on `vLLM-Omni`, and live GPU voice serving checks (`evals/duplex_interaction`, `evals/tau_voice`, local `sgl-omni` TTS, and `SGLang-Omni` Thinker not yet verified). See [`think_while_speaking/README.md`](think_while_speaking/README.md) for figures, trade-offs, system prompt, and setup.
- **[`evals/tau_voice/`](evals/tau_voice)** — τ-Voice 2.0 and 1.0: whole phone calls with tools, with simulated callers that speak with open weights.
- **[`evals/audio_understanding/`](evals/audio_understanding)** and **[`evals/duplex_interaction/`](evals/duplex_interaction)** — audio understanding, and turn taking in full duplex.

All of these are reference implementations for the community; the hosted API runs on a different serving stack.

<details>
<summary><b>Realtime1-Mini benchmark summary (click to expand)</b></summary>

- **Artificial Analysis Speech-to-Speech v2.1** (official production endpoint; Dec 11, 2026 leaderboard): **84.9 S2S Index** (#5 of 23 systems), **99.7 Big Bench Audio** (#1 among compared major-lab flagships), **80.7 τ-Voice 2.0** (#1 among compared major-lab flagships; **95.3** telecom), **76.8 Arena** (Elo 1008), **82.6 Task Success**.
- **Standalone Thinker (offline text-output)**: **MMAU test-mini 76.9**, **MMSU 84.3**, **MMAR 72.0**, **Audio MultiChallenge 63.6% APR** (self-evaluated on open-source release, GPT-5 Mini judge).
- **Serving**: Realtime1-Mini **77–85 ms TTFT** and **367 tok/s** on 1× B200 (earlier checkpoint); ATD **7.5 ms** single-session median and **640 concurrent sessions at 53.3 ms p99** on 1× H200.

</details>

## Citation

If you find Fish Realtime useful in your research or applications, please cite the relevant technical report(s):

```bibtex
@misc{fishaudio2026realtime1mini,
  title        = {Fish Audio Realtime1-Mini Technical Report},
  author       = {{Fish Audio Team}},
  year         = {2026},
  howpublished = {Technical report, Fish Audio},
  url          = {https://github.com/fishaudio/fish-realtime}
}

@misc{fishaudio2026atd,
  title        = {Fish Audio Automatic Turn Detection Technical Report},
  author       = {{Fish Audio Team}},
  year         = {2026},
  howpublished = {Technical report, Fish Audio},
  url          = {https://github.com/fishaudio/fish-realtime}
}
```
