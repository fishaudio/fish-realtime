# Audio-understanding results

The published results of Fish Audio Realtime1-Mini and other models, December 2026:

- **Table 1** is offline: the whole clip goes in and text comes out.
- **Table 2** is full duplex: audio is streamed at real-time speed.

[README.md](README.md) explains how the rows were obtained and how to measure Fish's settings yourself.
`fish-rt-eval report` prints the same tables, and `python -m fish_realtime_eval.charts figures` redraws the
charts; `tests/test_core.py` checks that this file and the charts match the numbers in `report.py`.

## Table 1. Offline audio understanding (whole clip in, text out; no turn detection)

![Table 1 as bar charts](figures/table1_offline.svg)

| Model | MMAU test-mini ↑ | MMSU ↑ | MMAR ↑ | BBA ↑ | Source |
|---|---|---|---|---|---|
| **Fish Audio Realtime1-Miniᴼ** | 76.9 [74.5, 79.2] | 84.3 [83.3, 85.2] | 72.0 [69.5, 74.5] | 99.7ˢ | Ours (technical report) / AA |
| *Open models of similar or smaller size* |  |  |  |  |  |
| Qwen3-Omni-30B-A3B-Instructᴼ | 77.5 | 69.0 | – | 58.7ˢ | Xu et al. (2025) / AA |
| Qwen3-Omni-30B-A3B-Thinkingᴼ | 75.4 | 70.2 | 66.4* | – | Xu et al. (2025) / MMAR board |
| Step-Audio-R1ᴼ | 77.7 | 75.9 | – | 98.7 | Tian et al. (2025) |
| MiMo-Audio-7B-Instructᴼ | 74.9 | 61.7 | 63.6 | 72.9 | Xiaomi LLM-Core Team et al. (2025) |
| Kimi-Audioᴼ | 69.6* | 59.8* | 48.0* | 59.4* | Wu et al. (2025a); Xiaomi LLM-Core Team et al. (2025) |
| Ming-3.0-audio-tinyᴼ | 77.4 | 70.8 | 64.1 | 97.8 | Ours (evaluated) |
| MiniCPM-o 4.5ᴼ | 76.9 | 67.0 | 64.8 | 83.4 | Ours (evaluated) |
| Sophon v2ᴼ | 62.0 | 77.8 | 54.0 | 97.7 | Ours (evaluated) |
| Realtime-Venus-Audioᴼ | 74.7 | 66.7 | 62.5 | 84.6 | Ours (evaluated) |
| Sage-Interactionᴼ | 69.3 | 69.1 | 56.9 | 76.3 | Ours (evaluated) |
| *Larger or proprietary models* |  |  |  |  |  |
| Qwen3.5-Omni-Plusᶜ | 82.2 | 82.8 | 80.0 | 98.7ˢ | Qwen Team (2026b) / AA |
| StepAudio 3 Realtimeᶜ | 79.0 | 90.6‡ | 86.5 | 98.1 / 99.7ˢ | Lin et al. (2026b) / AA |
| Gemini 3.1 Proᶜ | 81.1* | 81.3* | 83.7* | – | Qwen Team (2026b) |
| GPT-4o Audioᶜ | 62.5* | 56.4* | 63.5* | 70.2* | Xu et al. (2025); Xiaomi LLM-Core Team et al. (2025) |
| Ming-3.0-audio-flashᴼ | 79.5 | 76.3 | 73.1 | 99.2 | Ours (evaluated) |
| Higgs Realtime 1.5ᶜ | 70.2 | 59.3 | 58.6 | 82.7 | Ours (evaluated) |

* Third-party evaluation. ˢ Speech output, measured by Artificial Analysis; other BBA scores are text output. ‡ Far above every other model. –: not reported.

Fish: standalone Realtime1-Mini Thinker, three-run means with 95% bootstrap intervals (technical report, Table 4); its BBA is Artificial Analysis's speech-output score of the production voice agent.

Ours (evaluated): our own runs, one per model, with the same data, prompts and scorers; MMAU and MMAR use the released choice lists and MMSU the option letters, scored as accuracy after extracting the final choice from the reply (every item counted); BBA is judged by an LLM on the text reply. Each model shows its best setting (thinking on or off, greedy or sampled), chosen by the mean over six benchmarks (these four plus Audio MultiChallenge and MMAU-Pro). This package ships only Fish's settings; the other rows are given as results.

## Table 2. Full-duplex voice agents (audio streamed at real-time speed)

![Table 2 as bar charts](figures/table2_duplex.svg)

| Model | BBA ↑ | AudioMC ↑ | MMAU test-mini ↑ | MMAR ↑ | MMSU ↑ | MMAU-Pro ↑ |
|---|---|---|---|---|---|---|
| **Fish Audio Realtime1-Miniᴼ** | 99.4 | 49.1 | 64.9 | 56.1 | 74.9 | 51.1 |
| Sophon v2ᴼ | 96.8 | 14.4 | 60.4 | 53.2 | 76.3 | 48.6 |
| Higgs Realtime 1.5ᶜ | 84.1 | 22.3 | 63.1 | 54.3 | 58.1 | 52.8 |
| MiniCPM-o 4.5ᴼ | 62.9 | 12.6 | 73.5 | 61.9 | 59.0 | 56.5 |
| Sage-Interactionᴼ (delegation) | 56.7 | 13.5 | 73.6 | 57.5 | 58.6 | 53.5 |
| MOSS-Live-1.1ᶜ (delegation) | 82.9 | 28.8 | 57.1 | 43.5 | 48.9 | 44.0 |
| Realtime-Venus-Audioᴼ (delegation) | 19.0 | 15.5 | 71.3 | 58.0 | 54.4 | 51.9 |
| AmphionLive-1.0-9Bᴼ (delegation) | 58.4 | 5.5 | 52.0 | 46.1 | 50.1 | 44.2 |
| VoiceChat 11Bᴼ | 43.0 | 11.5 | 35.9 | 27.2 | 42.8 | 34.5 |
| PersonaPlex-RLᴼ | 38.9 | 6.0 | 13.9 | 9.7 | 12.0 | 31.6 |
| PersonaPlex 7Bᴼ | 37.9 | 7.5 | 12.8 | 8.8 | 13.2 | 30.8 |
| Moshika-RLᴼ | 36.2 | 8.0 | 11.0 | 10.6 | 13.2 | 29.9 |

Our own runs, one per model, with the same data, prompts and scorers. Audio is streamed into a live session at 1x speed and the model decides when to answer; text questions follow the audio (spoken by TTS for audio-only models). Each model shows its best setting, chosen by the mean over the six benchmarks. This package ships only Fish's settings; the other rows are given as results.

Input granularity: MiniCPM-o 4.5, Sage-Interaction and Realtime-Venus-Audio take audio in 1-second units and decide to listen or speak once per unit; the hosted Fish Audio API's turn detector ticked every 160 ms during our runs; PersonaPlex 7B, PersonaPlex-RL, Moshika-RL and VoiceChat 11B run on 80 ms frames.

(delegation): the model's official delegation mode; the voice model hands hard questions to a backend LLM (DeepSeek V4.1 Flash) and speaks the answer.

BBA: LLM judge on the reply transcript. AudioMC: Audio MultiChallenge APR, DeepSeek V4.1 Flash judge with the official rubric prompts. MMAU, MMAR, MMSU: accuracy after extracting the final choice. MMAU-Pro: released official scorer.

Fish Audio Realtime1-Mini: the hosted real-time API (api.fish.audio, model realtime-1-mini) with default settings (server turn detection, default instructions), run on December 11-12, 2026. At that time the hosted system ran Realtime1-Mini without the full-duplex Fish Audio Live 3 voice layer, which was added later; its turn detector ticked every 160 ms (from the sessions' event timestamps), not the open-weight ATD's 320 ms.

PersonaPlex 7B, PersonaPlex-RL, Moshika-RL: an extra rule reads spoken option answers for MMAU, MMAR and MMSU. VoiceChat 11B: MMAU-Pro open questions add "Answer the question in one short sentence."
