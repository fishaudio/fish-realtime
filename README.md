<h1 align="center">Fish Audio Realtime1-Mini</h1>

<p align="center">
  <b>Open-Weight Full-Duplex Real-Time Voice Agent Stack</b>
</p>

<div align="center">
  <a target="_blank" href="https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini">
    <img alt="Hugging Face Collection" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Realtime1--Mini%20Collection-orange?style=flat-square"/>
  </a>
  <a target="_blank" href="https://huggingface.co/fishaudio/realtime1-mini-atd">
    <img alt="Hugging Face ATD" src="https://img.shields.io/badge/🤗%20Hugging%20Face-Realtime1--Mini--ATD-yellow?style=flat-square"/>
  </a>
  <a target="_blank" href="docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf">
    <img alt="Realtime1-Mini Technical Report" src="https://img.shields.io/badge/Paper-Realtime1--Mini%20Report-b31b1b?style=flat-square"/>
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

**Fish Audio Realtime1-Mini** is the open-weight core behind Fish Audio's full-duplex real-time voice agent. It decouples a live voice call into three clean components served over an OpenAI Realtime-compatible WebSocket API:

1. **Listening & Reasoning (`Realtime1-Mini-Thinker`)**: A 35B-A3B hybrid linear-attention MoE language model (3B active parameters per token; 30 Gated DeltaNet + 10 gated full-attention layers) paired with a 32-layer causal streaming audio encoder (13 tokens/s, past-only sliding window). It reads caller audio directly without an intermediate ASR transcript, reasons in an explicit `<think>` block, and outputs speakable text or tool calls.
2. **Streaming Turn Detection (`Fish Audio ATD`)**: A 4B-backbone multilingual streaming turn detector (0.6B causal audio encoder + Qwen3.5-4B hybrid backbone) that runs on 320 ms chunks from the user's audio channel plus a 1-bit assistant playback state—supporting revocable `eager end of turn`, `resumed`, `end of turn`, `backchannel` vs. `turn taken` barge-ins, and `third party` background filtering without a VAD.
3. **Streaming Speech Synthesis (`Fish Audio TTS`)**: Streams spoken replies back to the caller (e.g., [Fish Audio Drama 3 / S2-Pro](https://github.com/fishaudio/fish-speech)).

## Models & Technical Reports

| Component | Architecture | Weights | Technical Report |
| --- | --- | --- | --- |
| **Fish Audio Realtime1-Mini** | Causal audio encoder + 35B-A3B Thinker (3B active) | [Hugging Face Collection](https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini) | [Fish Audio Realtime1-Mini Technical Report (PDF)](docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf) |
| **Fish Audio ATD** | Causal audio encoder + 4B hybrid backbone | [fishaudio/realtime1-mini-atd](https://huggingface.co/fishaudio/realtime1-mini-atd) | *Technical Report PDF coming shortly* |

## Key Results

### Live Voice-Agent Benchmarks (Artificial Analysis Speech-to-Speech v2.1)

Official Artificial Analysis results on our production full-duplex endpoint (other systems from the December 11, 2026 leaderboard):

| Model | S2S Index ↑ | Big Bench Audio ↑ | τ-Voice 2.0 ↑ | Air / Ret / Tel | Arena ↑ | Task Succ. ↑ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gemini 4 Live (High) | **86.6** | 97.9 | 79.3 | 80.7 / **72.7** / 84.7 | 78.3 | 90.7 |
| Grok Voice 3.0 | 85.5 | 98.5 | 66.9 | 71.3 / 54.0 / 75.3 | **81.9** | **94.8** |
| **Fish Audio Realtime1-Mini** | 84.9 | **99.7** | **80.7** | 78.7 / 68.0 / **95.3** | 76.8 | 82.6 |
| GPT-Live-1 (Astra, medium) | 83.6 | 90.1 | 80.4 | **84.0** / 71.3 / 86.0 | 74.2 | 89.6 |
| Eleven Realtime v1 Max | 80.2 | 98.8 | 57.8 | 63.3 / 39.3 / 70.7 | 75.3 | 89.1 |
| Qwen Audio 3.0 Realtime Plus | 75.5 | 99.2 | 59.8 | 64.7 / 55.3 / 59.3 | 56.3 | 86.6 |
| GPT-Realtime-2.1 High | 73.4 | 95.8 | 35.8 | 60.0 / 31.3 / 16.0 | 70.8 | 91.3 |

### Standalone Thinker Benchmarks (Offline Speech-In, Text-Out)

- **Audio Understanding** (3-run means): **MMAU test-mini 76.9**, **MMSU 84.3**, **MMAR 72.0** (leading open models of similar or smaller size on MMSU and MMAR).
- **Audio MultiChallenge** (self-evaluated on the open-source release, 6 runs, GPT-5 Mini judge): **63.6% APR** (79.8% ARS), behind only Gemini 4 Neon (72.57%) on the official text-output leaderboard.

### Serving & Turn Detection Highlights

- **Realtime1-Mini SGLang Engine** (1× NVIDIA B200, earlier checkpoint of the same architecture): Persistent sessions lower TTFT from 250–300 ms to **77–85 ms**, and 3-token MTP speculative decoding lifts decode speed from 243 to **367 tokens/s**.
- **Fish Audio ATD Serving Engine** (1× NVIDIA H200): **7.5 ms** single-session median per-chunk latency and **640 concurrent real-time sessions** at **53.3 ms p99** under sustained 10-minute churn load.

## Try It Live

Experience Fish Audio's real-time voice agents at **[fish.ai](https://fish.ai)** / **[fish.audio](https://fish.audio)**.

## Citation

If you find Fish Audio Realtime1-Mini or Fish Audio ATD useful in your research or applications, please cite:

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
