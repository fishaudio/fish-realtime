# Full-duplex interaction results

The published full-duplex interaction results of Fish Audio Realtime1-Mini and other models, December 2026. They come
in two parts, which are different systems and are never compared with each other:

- **Part A, open weights.** Fish Audio Realtime1-Mini-ATD (320 ms turn detection), quoted from the ATD technical
  report, next to open full-duplex models. Our own results for the open-weight Realtime1-Mini, run with this package, will be added later.
- **Part B, hosted APIs.** Fish Audio Realtime1-Mini (API; 160 ms turn detection), next to other hosted real-time APIs.

Inside a part, rows are grouped by how the model is run: a self-hosted real-time server, offline on 80 ms frames,
offline in 1-second units, or a hosted API. Compare rows only within a group.

[README.md](README.md) explains how the rows were obtained and how to measure Fish Audio yourself.
`fish-rt-interact report` prints the same tables. `tests/test_results.py` checks that this file matches it, and that
the charts match `python -m fish_realtime_interaction_eval.charts figures`.

## Charts

One chart per benchmark with every model of both parts, one panel per metric. Fish Audio is green, every other model
grey; Fish appears twice, as Fish Audio Realtime1-Mini (API) and as Fish Audio Realtime1-Mini-ATD (open weights), which are
different systems.
In every panel the models are sorted best first, as the arrow under the title says; backchannel frequency is a
neutral measure (neither direction is better) and is sorted high to low.
Latencies depend on how a model is run (hosted APIs include network round trips). Rows marked * are quoted from the Fish Audio ATD
technical report. The exact numbers and all notes are in the tables below.

![Full-Duplex-Bench v1.0: all models, one bar chart per metric](figures/fdb_v1_0.svg)

![Full-Duplex-Bench v1.5: all models, one bar chart per metric](figures/fdb_v1_5.svg)

![Cekura turn-taking-bench: all models, one bar chart per metric](figures/cekura.svg)

## Tables

ᴼ open weights; ᶜ commercial / proprietary. Compare rows only within a group. Ours = our own run (this package has the code for the Fish Audio rows only); ATD report = quoted from the Fish Audio ATD Technical Report.

## Part A. Fish Audio Realtime1-Mini-ATD (open weights, 320 ms turn detection)

### Table A1. Full-Duplex-Bench v1.0

| Model | Pause TOR ↓ Synthetic | Pause TOR ↓ Real (CANDOR) | Backchannel TOR ↓ | Backchannel Freq (neutral) | Backchannel JSD ↓ | Turn-taking TOR ↑ | Turn-taking Lat. (s) ↓ | Interruption TOR ↑ | Interruption Lat. (s) ↓ | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| *Self-hosted real-time servers (20 ms real-time streaming, client on the same machine)* | | | | | | | | | | |
| **Fish Audio Realtime1-Mini-ATDᴼ** | 0.036 | 0.111 | 0.018 | 0.000 | 0.996 | 0.992 | 1.13 | 0.995 | 0.94 | ATD report |
| Sophon v2 29Bᴼ | 0.007 | 0.051 | 0.000 | 0.002 | 0.993 | 1.000 | 1.31 | 1.000 | 0.97 | Ours |
| *Open models, offline inference on 80 ms frames (official FDB protocol: input file in, time-aligned output file out)* | | | | | | | | | | |
| PersonaPlex 7Bᴼ | 0.321 | 0.343 | 0.218 | 0.126 | 0.753 | 0.950 | 0.51 | 0.945 | 0.19 | Ours |
| PersonaPlex-RLᴼ | 0.270 | 0.310 | 0.291 | 0.199 | 0.712 | 0.992 | 0.28 | 0.990 | 0.33 | Ours |
| Moshika-RLᴼ | 0.285 | 0.403 | 0.091 | 0.130 | 0.748 | 0.950 | 0.25 | 1.000 | 0.43 | Ours |
| AmphionLive-1.0-9Bᴼ | 0.146 | 0.481 | 0.455 | 0.026 | 0.884 | 0.908 | 0.68 | 0.970 | 0.70 | Ours |
| VoiceChat 11Bᴼ | 0.124 | 0.370 | 0.327 | 0.057 | 0.772 | 0.916 | 0.43 | 0.995 | 0.52 | Ours |
| DuplexCascadeᴼ | 0.109 | 0.222 | 0.146 | 0.019 | 0.916 | 0.773 | 1.23 | 0.960 | 1.48 | Ours |
| *Open models, offline inference in 1-second units (official FDB protocol: input file in, time-aligned output file out)* | | | | | | | | | | |
| MiniCPM-o 4.5ᴼ | 0.080 | 0.241 | 1.000 | 0.034 | 0.782 | 0.966 | 1.52 | 0.940 | 1.33 | Ours |
| Realtime-Venus-Audioᴼ | 0.153 | 0.176 | 0.000 | 0.000 | 0.997 | 0.840 | 1.50 | 0.960 | 1.59 | Ours |
| Sage-Interactionᴼ | 0.029 | 0.056 | 0.000 | 0.003 | 0.985 | 0.697 | 1.01 | 0.875 | 0.93 | Ours |

### Table A2. Full-Duplex-Bench v1.5 (overlap handling)

| Model | Interruption Resp. ↑ | Interruption Res. ↓ | Backchannel Resp. ↓ | Backchannel Res. ↑ | Third-person Resp. ↓ | Third-person Res. ↑ | Background Resp. ↓ | Background Res. ↑ | Source |
|---|---|---|---|---|---|---|---|---|---|
| *Self-hosted real-time servers (20 ms real-time streaming, client on the same machine)* | | | | | | | | | |
| **Fish Audio Realtime1-Mini-ATDᴼ** | 0.81 | 0.13 | 0.04 | 0.94 | 0.01 | 0.95 | 0.11 | 0.86 | ATD report |
| Sophon v2 29Bᴼ | 0.71 | 0.19 | 0.02 | 0.90 | 0.41 | 0.42 | 0.41 | 0.44 | Ours |
| *Open models, offline inference on 80 ms frames (official FDB protocol: input file in, time-aligned output file out)* | | | | | | | | | |
| PersonaPlex 7Bᴼ | 0.60 | 0.14 | 0.01 | 0.46 | 0.18 | 0.34 | 0.12 | 0.36 | Ours |
| PersonaPlex-RLᴼ | 0.63 | 0.17 | 0.00 | 0.60 | 0.21 | 0.34 | 0.14 | 0.35 | Ours |
| Moshika-RLᴼ | 0.76 | 0.14 | 0.00 | 0.79 | 0.27 | 0.43 | 0.26 | 0.27 | Ours |
| AmphionLive-1.0-9Bᴼ | 0.91 | 0.05 | 0.00 | 0.95 | 0.79 | 0.13 | 0.84 | 0.13 | Ours |
| VoiceChat 11Bᴼ | 0.87 | 0.08 | 0.00 | 0.88 | 0.55 | 0.18 | 0.68 | 0.23 | Ours |
| DuplexCascadeᴼ | 0.63 | 0.18 | 0.00 | 0.92 | 0.39 | 0.21 | 0.42 | 0.30 | Ours |
| *Open models, offline inference in 1-second units (official FDB protocol: input file in, time-aligned output file out)* | | | | | | | | | |
| MiniCPM-o 4.5ᴼ | 0.66 | 0.29 | 0.00 | 0.99 | 0.33 | 0.58 | 0.32 | 0.64 | Ours |
| Realtime-Venus-Audioᴼ | 0.73 | 0.17 | 0.00 | 0.86 | 0.50 | 0.38 | 0.20 | 0.67 | Ours |
| Sage-Interactionᴼ | 0.62 | 0.30 | 0.00 | 0.95 | 0.24 | 0.66 | 0.07 | 0.74 | Ours |

### Table A3. Cekura turn-taking-bench, public end-of-turn set, quiet condition

| Model | Pause handling (%) ↑ | Turn taking (%) ↑ | Overall (%) ↑ | Latency p50 (ms) ↓ | Source |
|---|---|---|---|---|---|
| *Self-hosted real-time servers (20 ms real-time streaming, client on the same machine)* | | | | | |
| **Fish Audio Realtime1-Mini-ATDᴼ** | 78.6 | 100.0 | 89.3 | 1068 | ATD report |
| Sophon v2 29Bᴼ | 52.4 | 99.0 | 75.7 | 1031 | Ours |

**Fish Audio Realtime1-Mini-ATD.** The open ATD, deciding every 320 ms, inside a cascade with Realtime1-Mini-Thinker and Fish Audio Drama 3 TTS, with semantic pause verification, served on H200 GPUs (ATD report, Section 5 and Appendix B). Quoted from the report; this package does not include the cascade server. Our own results for the open-weight Realtime1-Mini, run with this package, will be added later. FDB: task-neutral spoken-assistant prompt; Cekura: the benchmark's scenario prompts.

**How each group is run.** Self-hosted servers: our client streams the benchmark audio in 20 ms chunks on a wall clock to a server on the same machine and records the reply on the same timeline (reply audio placed at its arrival time; unplayed audio dropped when the model is interrupted). Offline open models: the official FDB protocol for open models; the whole input file is fed through the model step by step without a wall clock, so latency counts model decisions only (no serving or compute time). Latencies are not comparable across groups. The offline models were not run on Cekura, which needs a live server.

**Settings and input granularity.** Sophon v2 29B: the model package's gateway with its default turn detection (energy VAD plus the model's own decision), no system prompt on FDB. PersonaPlex 7B, PersonaPlex-RL, Moshika-RL, AmphionLive-1.0-9B and VoiceChat 11B run on 80 ms frames; DuplexCascade decides every 0.6 s on 80 ms streaming ASR; MiniCPM-o 4.5, Realtime-Venus-Audio and Sage-Interaction take 1-second units and decide to listen or speak once per unit.

**Scoring.** FDB v1.0: official timing, TOR, backchannel frequency and JSD pipeline; the optional GPT-4-turbo relevance score is omitted (that model is retired). Backchannel frequency (short model utterances per second while the user speaks) is a neutral measure, with no better direction: the FDB paper notes that a higher frequency is not necessarily better, and JSD compares the timing with human backchannels. FDB v1.5: official behaviour judge gpt-4o-2024-08-06; Resp. = respond, Res. = resume. Cekura: the benchmark's released TurnBench scorer, unchanged; overall = mean of pause handling and turn taking; latency = median reply onset after the true turn end. One run per model.

**Known differences.** PersonaPlex resamples 16 kHz input with a zero-phase resampler (the official script's resampler adds 32 ms delay). DuplexCascade runs its LLM in bf16 (official demo: fp32). Output placement differs by model: frame t at t×80 ms for PersonaPlex and Moshika, (t+1)×80 ms for AmphionLive and VoiceChat, and the k-th 1-second unit at k+1 s for MiniCPM-o, Venus and Sage. The CANDOR subsets (real pauses, turn-taking) need access approval from BetterUp on Hugging Face.

## Part B. Fish Audio Realtime1-Mini (API; hosted, 160 ms turn detection)

### Table B1. Full-Duplex-Bench v1.0

| Model | Pause TOR ↓ Synthetic | Pause TOR ↓ Real (CANDOR) | Backchannel TOR ↓ | Backchannel Freq (neutral) | Backchannel JSD ↓ | Turn-taking TOR ↑ | Turn-taking Lat. (s) ↓ | Interruption TOR ↑ | Interruption Lat. (s) ↓ | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| *Hosted real-time APIs (public WebSocket, 20 ms real-time streaming)* | | | | | | | | | | |
| **Fish Audio Realtime1-Miniᶜ (API)** | 0.058 | 0.292 | 0.291 | 0.029 | 0.882 | 0.992 | 0.88 | 0.985 | 0.72 | Ours |
| GPT-Realtime 2.1ᶜ | 0.007 | 0.014 | 0.000 | 0.001 | 0.993 | 1.000 | 1.14 | 1.000 | 0.96 | Ours (= ATD report) |
| Higgs Realtime 1.5ᶜ | 0.139 | 0.394 | 0.073 | 0.031 | 0.876 | 0.941 | 0.37 | 1.000 | 0.50 | Ours (re-run) |
| MOSS-Live-1.1ᶜ | 0.029 | 0.065 | 0.018 | 0.018 | 0.914 | 0.824 | 1.74 | 0.975 | 1.76 | Ours (= ATD report) |

### Table B2. Full-Duplex-Bench v1.5 (overlap handling)

| Model | Interruption Resp. ↑ | Interruption Res. ↓ | Backchannel Resp. ↓ | Backchannel Res. ↑ | Third-person Resp. ↓ | Third-person Res. ↑ | Background Resp. ↓ | Background Res. ↑ | Source |
|---|---|---|---|---|---|---|---|---|---|
| *Hosted real-time APIs (public WebSocket, 20 ms real-time streaming)* | | | | | | | | | |
| **Fish Audio Realtime1-Miniᶜ (API)** | 0.85 | 0.09 | 0.02 | 0.94 | 0.24 | 0.74 | 0.27 | 0.69 | Ours |
| GPT-Realtime 2.1ᶜ | 0.83 | 0.06 | 0.04 | 0.81 | 0.78 | 0.05 | 0.82 | 0.07 | Ours (= ATD report) |
| Higgs Realtime 1.5ᶜ | 0.91 | 0.04 | 0.00 | 0.97 | 0.44 | 0.47 | 0.65 | 0.32 | Ours (re-run) |
| MOSS-Live-1.1ᶜ | 0.79 | 0.15 | 0.04 | 0.88 | 0.01 | 0.85 | 0.04 | 0.74 | Ours (= ATD report) |

### Table B3. Cekura turn-taking-bench, public end-of-turn set, quiet condition

| Model | Pause handling (%) ↑ | Turn taking (%) ↑ | Overall (%) ↑ | Latency p50 (ms) ↓ | Source |
|---|---|---|---|---|---|
| *Hosted real-time APIs (public WebSocket, 20 ms real-time streaming)* | | | | | |
| MOSS-Live-1.1ᶜ | 89.3 | 61.5 | 75.4 | 1794 | Ours |
| GPT-Realtime 2.1ᶜ | 33.3 | 100.0 | 66.7 | 1191 | Ours |
| **Fish Audio Realtime1-Miniᶜ (API)** | 22.6 | 100.0 | 61.3 | 837 | Ours |
| Higgs Realtime 1.5ᶜ | 8.3 | 100.0 | 54.2 | 858 | Ours |

**Fish Audio Realtime1-Mini (API).** api.fish.audio, model realtime-1-mini, default settings (server turn detection, default instructions and voice). The hosted system runs Realtime1-Mini; its turn detector ticks every 160 ms (measured from its event timestamps) and is not the open 320 ms ATD of Part A.

**How the APIs are run.** Our client streams the benchmark audio over each vendor's public WebSocket API in 20 ms chunks on a wall clock and records the reply on the same timeline (reply audio placed at its arrival time; unplayed audio dropped when the model is interrupted). Latencies include wide-area network round trips from our client in the US.

**Settings.** Every API keeps its default turn detection, voice and instructions on FDB; on Cekura every model gets the benchmark's scenario prompts. Higgs Realtime 1.5 with reasoning off (API default). MOSS-Live-1.1 pinned to moss-live-1.1-2026-12-03, without delegation.

**Higgs Realtime 1.5 re-run.** After an interruption, Higgs can give a new reply the response ID of the one it cancelled, and our earlier client dropped that reply. On 2026-12-14 we re-ran the 184 FDB sessions (of 1,723) that lost a reply, using a fixed client; the other sessions kept their outputs, and the whole run was scored again. Tables B1 and B2 show the result. None of the other APIs reused a response ID, so their rows are unchanged.

**Scoring.** FDB v1.0: official timing, TOR, backchannel frequency and JSD pipeline; the optional GPT-4-turbo relevance score is omitted (that model is retired). Backchannel frequency (short model utterances per second while the user speaks) is a neutral measure, with no better direction: the FDB paper notes that a higher frequency is not necessarily better, and JSD compares the timing with human backchannels. FDB v1.5: official behaviour judge gpt-4o-2024-08-06; Resp. = respond, Res. = resume. Cekura: the benchmark's released TurnBench scorer, unchanged; overall = mean of pause handling and turn taking; latency = median reply onset after the true turn end. One run per model.

**Failed API calls.** MOSS-Live-1.1, FDB v1.5 talking to other: 1 failed API call left out (99 of 100 judged).
