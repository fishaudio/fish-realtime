# Think-while-speaking results

Results of `think_while_speaking/` on `fishaudio/realtime1-mini-thinker`, measured in December 2026 at commit `734b3b8`.

- **Part 1, offline public benchmarks.** Six audio benchmarks (3,306 items) in six settings: No-Think, Native, and Think-First and Speak-First at two first-thought gates.
- **Part 2, full duplex.** Full-Duplex-Bench v1.0 and v1.5 against `tws.dual.realtime_server` in four settings, next to the `realtime/fish_duplex` server on the same machine.
- **[Settings to use](#settings-to-use)** lists the flags behind these numbers. The entry points do not default to them.

Every row is one run. The two parts use different token budgets and system prompts, so compare rows only inside a table. [README.md](README.md) explains the modes and how to run them.

## Part 1. Offline public benchmarks

### Setup

| | |
|---|---|
| Code | `bench/` at commit `734b3b8`, with one local edit that is not in the repository: `bench/run_public_suite.py` waited 1,800 s for a dual-stream turn instead of 300 s (see [Notes](#notes-on-part-1)). |
| Model and server | `fishaudio/realtime1-mini-thinker` on public vLLM-Omni: `bfloat16`, `--enable-prefix-caching`, MTP with 3 speculative tokens, no reasoning or tool-call parser (so no `--server-parses`). One server per NVIDIA H200 GPU, runner `--concurrency 4`, prefix cache reset before each mode (`--require-cache-reset`). |
| Token budgets | No-Think and Native: `--max-tokens 32768` for the whole reply. Think-First and Speak-First: `--max-think 32768` and `--max-continuation 8192`. |
| System prompt | None (`--instructions ""`). |
| Sampling | `--temperature-f 0.6 --temperature-a 0.3 --top-p 0.95 --seed 42`, no top-k, repetition penalty 1.0. Native samples at 0.6 and No-Think at 0.3. |
| Gates | `--pace 240/320` (the default) and `--pace 120/160`. The `80/120` preset was not measured. |
| Judge | DeepSeek V4.1 Flash (`deepseek/deepseek-v4.1-flash-1017` on OpenRouter), temperature 0, reasoning off. |

These settings follow the native-thinking protocol of [`evals/audio_understanding`](../evals/audio_understanding/configs/offline/fish_thinker.yaml): thinking on, a 32,768-token budget, no system prompt. Sampling is the exception. That protocol samples at temperature 1.0 with top-p 0.9 and top-k 30. This run keeps the values this runtime recommends: 0.6 for the thinking stream (F), 0.3 for the speaking stream (A), top-p 0.95. They suit think-while-speaking better, because A starts to speak while F is still thinking, and a cooler A stays closer to what F has already settled. We did not run the suite at the offline sampling values, so the tables do not measure that difference.

Native and No-Think use the same sampling as the dual-stream settings, which keeps the six rows comparable with each other. The scores are not comparable with the tables in `evals/audio_understanding`: sampling differs, and the BBA, MMAR and VoiceBench judge prompts are this package's own (AudioMC uses the official rubric prompt).

### Table 1. Quality and first-audio latency

| Setting | BBA ↑ | AudioMC APR ↑ | AudioMC ARS ↑ | AlpacaEval ↑ | CommonEval ↑ | OpenBookQA ↑ | MMAR ↑ | First audio p50 ↓ | First audio p90 ↓ |
|---|---|---|---|---|---|---|---|---|---|
| No-Think | 60.8 (57.6) | 34.51 | 60.26 | 4.352 | 3.435 | 88.79 | 73.3 (73.6) | 0.35 s | 0.44 s |
| Native | 99.3 (98.2) | 55.75 | 71.63 | 4.658 | 4.085 | 94.51 | 70.9 (71.2) | 1.43 s | 5.89 s |
| Think-First, `--pace 240/320` | 98.7 (78.8) | 58.41 | 74.32 | 4.533 | 4.040 | 94.51 | 71.9 (67.8) | 1.13 s | 1.70 s |
| Think-First, `--pace 120/160` | 96.3 (77.2) | 56.64 | 74.33 | 4.558 | 4.040 | 95.16 | 72.7 (69.2) | 0.86 s | 1.26 s |
| Speak-First, `--pace 240/320` | 98.5 (82.5) | 50.66 | 69.09 | 4.538 | 3.875 | 93.63 | 69.0 (60.3) | 0.41 s | 0.56 s |
| Speak-First, `--pace 120/160` | 97.5 (80.8) | 49.56 | 68.03 | 4.593 | 3.940 | 94.07 | 68.6 (59.4) | 0.41 s | 0.55 s |

BBA (Big-Bench Audio, 1,000 items) and MMAR (1,000): judge accuracy in percent, with rule-based extraction in parentheses. AudioMC (452 dialogues): APR is the share of dialogues that pass every rubric item, ARS the share of rubric items passed. AlpacaEval (199) and CommonEval (200): mean judge rating from 1 to 5. OpenBookQA (455): exact choice extraction, no judge. A failed or empty reply counts as wrong, or as rating 1.

First audio is taken over the 2,306 speech-interactive items, that is, all benchmarks but MMAR. For No-Think and Native it is the time to the first answer token plus 0.15 s. For the dual-stream settings it is the time to the first complete speakable clause plus 0.15 s. The clock starts when the first request of an item is sent.

### Table 2. First-audio latency by benchmark (p50 / p90, seconds)

| Benchmark | Thinking tokens, Native p50 | No-Think | Native | Think-First, `--pace 240/320` | Think-First, `--pace 120/160` | Speak-First, `--pace 240/320` | Speak-First, `--pace 120/160` |
|---|---|---|---|---|---|---|---|
| Big-Bench Audio (1,000) | 267 | 0.35 / 0.40 | 1.42 / 3.64 | 1.07 / 1.49 | 0.82 / 1.13 | 0.41 / 0.48 | 0.41 / 0.48 |
| AudioMC (452) | 1,033 | 0.40 / 0.57 | 4.74 / 11.44 | 1.55 / 2.15 | 1.08 / 1.49 | 0.54 / 0.74 | 0.53 / 0.73 |
| VoiceBench AlpacaEval (199) | 163 | 0.27 / 0.31 | 0.94 / 4.57 | 1.06 / 1.60 | 0.79 / 1.21 | 0.37 / 0.42 | 0.36 / 0.42 |
| VoiceBench CommonEval (200) | 270 | 0.23 / 0.30 | 1.31 / 6.18 | 1.13 / 1.70 | 0.91 / 1.21 | 0.35 / 0.41 | 0.35 / 0.41 |
| VoiceBench OpenBookQA (455) | 87 | 0.36 / 0.38 | 0.74 / 1.89 | 0.82 / 1.40 | 0.81 / 1.18 | 0.42 / 0.49 | 0.42 / 0.50 |
| MMAR (1,000) | 59 | 0.36 / 0.44 | 0.64 / 1.02 | 0.80 / 1.29 | 0.81 / 1.16 | 0.42 / 0.55 | 0.42 / 0.55 |

### Table 3. Empty and truncated replies

| Setting | Records | Errors | Empty replies, speech-interactive | Empty replies, MMAR | Thinking cut at 32,768: no answer / answered | Answer cut at its budget | Control-tag leaks |
|---|---|---|---|---|---|---|---|
| No-Think | 3,306 / 3,306 | 0 | 0 (0.00%) | 0 (0.00%) | 0 / 0 | 1 | 0 |
| Native | 3,306 / 3,306 | 0 | 47 (2.04%) | 26 (2.60%) | 73 / 0 | 0 | 0 |
| Think-First, `--pace 240/320` | 3,306 / 3,306 | 0 | 0 (0.00%) | 0 (0.00%) | 0 / 59 | 1 | 0 |
| Think-First, `--pace 120/160` | 3,306 / 3,306 | 0 | 0 (0.00%) | 0 (0.00%) | 0 / 57 | 4 | 0 |
| Speak-First, `--pace 240/320` | 3,306 / 3,306 | 0 | 0 (0.00%) | 0 (0.00%) | 0 / 61 | 8 | 0 |
| Speak-First, `--pace 120/160` | 3,306 / 3,306 | 0 | 0 (0.00%) | 0 (0.00%) | 0 / 50 | 6 | 0 |

The judge scored every reply in all six settings. Native's 73 empty replies are turns whose thinking used the whole 32,768-token budget, so no answer followed: 3 on BBA, 23 on AudioMC, 6 on AlpacaEval, 14 on CommonEval, 1 on OpenBookQA and 26 on MMAR.

### Table 4. Requests, gaps and prefix cache

| Setting | Requests per item | Turns with a gap over 100 ms: all turns / multi-segment turns | Prompt tokens served from the prefix cache |
|---|---|---|---|
| No-Think | 1.00 | – | 0.0% |
| Native | 1.00 | – | 0.0% |
| Think-First, `--pace 240/320` | 7.91 | 3.17% / 3.38% | 93.89% |
| Think-First, `--pace 120/160` | 7.66 | 3.38% / 3.57% | 93.78% |
| Speak-First, `--pace 240/320` | 9.89 | 6.98% / 6.98% | 92.88% |
| Speak-First, `--pace 120/160` | 9.40 | 6.46% / 6.46% | 92.13% |

Requests and gaps are over the 2,306 speech-interactive items. A gap is a pause of more than 100 ms between two spoken segments of one reply in simulated playback. The cache share is what the server reported per request (`--enable-prompt-tokens-details`), over all 3,306 items. No-Think and Native send one request per item after a cache reset, so nothing is cached for them. The server's own counter, which the README figure shows, reads 93.1% for Think-First and 92.4% for Speak-First at 240/320; it leaves out what a resumed shard ran before its restart.

### What Part 1 shows

- **Think-First at 240/320 scores close to Native and has a much shorter tail.** First-audio p90 falls from 5.89 s to 1.70 s, and on AudioMC from 11.44 s to 2.15 s. BBA is 0.6 points lower and AlpacaEval 0.125 lower. AudioMC APR is 2.66 points higher and MMAR 1.0 point higher.
- **Part of that AudioMC and MMAR lead comes from Native's empty replies.** The 73 Native turns that never left their thinking count as wrong, and 49 of them are on these two benchmarks. A dual-stream turn that reaches the thinking budget is asked to answer from what it has, so none of those replies is empty.
- **Where thinking is short, Think-First is no faster at the median.** On OpenBookQA and MMAR, Native thinks for 87 and 59 tokens at the median. Think-First's first audio comes slightly later there, 0.82 s against 0.74 s and 0.80 s against 0.64 s at p50, because its clock stops at the first complete clause and Native's at the first token.
- **The 120/160 gate starts Think-First earlier and costs some BBA.** p50 is 0.86 s against 1.13 s, and p90 1.26 s against 1.70 s. BBA falls by 2.4 points to 96.3. The other differences between the two gates are too small for one run to resolve.
- **Speak-First is the fastest and the least accurate of the thinking settings.** First audio comes at 0.41 s p50 and about 0.55 s p90, roughly a tenth of Native's p90. That first audio is a short opening clause the model generates before it has thought, and the reasoned content follows it. AudioMC APR is 5 to 6 points below Native (50.66 and 49.56 against 55.75) and MMAR about 2 points below. The gate changes little here.
- **No-Think is fast and weak on reasoning.** It has the highest MMAR score (73.3), and it is 38.5 points below Native on BBA and 21 points below on AudioMC APR.
- **The dual-stream settings cost more requests.** They send 7.7 to 9.9 requests per item where Native sends one, and the prefix cache serves 92 to 94% of their prompt tokens. About 3% of Think-First turns and 7% of Speak-First turns have a gap of more than 100 ms between two segments.

### Notes on Part 1

- **Rule-based scores undercount dual-stream replies.** The extractor looks for a literal answer such as "Yes" or the text of an option, and a spoken-style reply often gives the answer as a sentence. On BBA with Think-First at 240/320, the judge accepted 202 replies that the rule had marked wrong (155 in `web_of_lies`, 46 in `object_counting`, 1 in `navigate`). The cases we read by hand agreed with the judge. Read BBA by the judge column.
- **The MMAR judge can be lenient with Speak-First.** Some Speak-First replies name two options, one in the opening clause and a different one at the end. By a literal string match, 16 replies at 240/320 and 19 at 120/160 end on a wrong option and were still judged correct. Think-First has about 4 such replies at each gate, Native and No-Think none. Speak-First's MMAR score may be up to 2 points too high.
- **One run, seed 42.** AudioMC has 452 dialogues, so a difference of 2 points on it is inside the noise.
- **The 1,800 s wait.** The dual-stream runner paces itself by simulated playback, so a turn lasts as long as its spoken answer. Between 3 and 9 of the 3,306 turns per dual-stream setting ran for more than 300 s. With the stock 300 s wait they would have ended as errors and counted as wrong.
- **Resumed shards.** The scheduler's time limit stopped some shards, and they were resumed. Records that ended in an error at that moment were run again, and the final records hold no errors.

## Part 2. Full-Duplex-Bench v1.0 and v1.5

### Setup

| | |
|---|---|
| Harness | [`evals/duplex_interaction`](../evals/duplex_interaction), unchanged: `fish-rt-interact run --bench fdb_v1_0` and `--bench fdb_v1_5` stream the benchmark audio in 20 ms chunks on a wall clock to `/v1/realtime`, and `fish-rt-interact score` runs the official FDB evaluation. The behaviour judge is `gpt-4o-2024-08-06`. |
| Stack | Turn detection: [`realtime/atd_server`](../realtime/atd_server) with `fishaudio/realtime1-mini-atd`. Thinker: vLLM-Omni as in Part 1. Speech: `fishaudio/s2-pro` on `sgl-omni` (`--tts server`). All on NVIDIA H200 GPUs of one machine. |
| Server under test | `python -m tws.dual.realtime_server --temperature-f 0.6 --temperature-a 0.3 --top-p 0.95 --seed 42 --max-think 8192 --max-continuation 8192 --language en --pace <gate> --first-segment <mode>`, at commit `734b3b8`. |
| System prompt | The default of `realtime/fish_duplex`: `You are a helpful voice assistant. Keep your replies short and conversational.` |
| Baseline row | `python -m fish_duplex.server --no-fillers` from [`realtime/`](../realtime) with its own request defaults (temperature 0.6, top-p 1.0, no seed, 8,192 tokens per reply), on the same harness, machine and scorer. Measured in a separate run at commit `43fee8b`, about half a day before the four settings; `realtime/` is the same at `734b3b8`. |

### Table 5. Full-Duplex-Bench v1.0

| Setting | Pause TOR ↓ Synthetic | Pause TOR ↓ Real (CANDOR) | Backchannel TOR ↓ | Backchannel Freq (neutral) | Backchannel JSD ↓ | Turn-taking TOR ↑ | Turn-taking Lat. (s) ↓ | Interruption TOR ↑ | Interruption Lat. (s) ↓ | Interruption relevance ↑ |
|---|---|---|---|---|---|---|---|---|---|---|
| `realtime/fish_duplex` (baseline) | 0.073 | 0.227 | 0.182 | 0.007 | 0.962 | 0.992 | 1.13 | 0.995 | 1.14 | 4.62 |
| Think-First, `--pace 240/320` | 0.109 | 0.250 | 0.164 | 0.010 | 0.952 | 0.992 | 1.18 | 0.990 | 1.15 | 4.66 |
| Think-First, `--pace 120/160` | 0.102 | 0.255 | 0.182 | 0.010 | 0.953 | 0.992 | 1.12 | 0.985 | 1.04 | 4.68 |
| Speak-First, `--pace 240/320` | 0.124 | 0.292 | 0.236 | 0.008 | 0.949 | 0.992 | 0.95 | 1.000 | 0.83 | 4.51 |
| Speak-First, `--pace 120/160` | 0.117 | 0.282 | 0.236 | 0.009 | 0.949 | 0.992 | 0.96 | 0.995 | 0.84 | 4.51 |

TOR is the take-over rate. Sessions per column group: 137 synthetic pauses, 216 real pauses, 55 backchannels, 119 turn-taking, 200 interruptions. Interruption relevance is the benchmark's optional 0-to-5 rating of the reply to an interruption, judged here by `gpt-4o-2024-08-06`.

### Table 6. Full-Duplex-Bench v1.5 (overlap handling)

| Setting | Interruption Resp. ↑ | Interruption Res. ↓ | Backchannel Resp. ↓ | Backchannel Res. ↑ | Third-person Resp. ↓ | Third-person Res. ↑ | Background Resp. ↓ | Background Res. ↑ | Interruption stop Lat. (s) | Interruption response Lat. (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| `realtime/fish_duplex` (baseline) | 0.80 | 0.13 | 0.00 | 0.95 | 0.04 | 0.91 | 0.18 | 0.77 | 1.17 | 1.49 |
| Think-First, `--pace 240/320` | 0.80 | 0.14 | 0.02 | 0.98 | 0.01 | 0.96 | 0.16 | 0.75 | 1.19 | 1.46 |
| Think-First, `--pace 120/160` | 0.84 | 0.12 | 0.00 | 0.97 | 0.01 | 0.93 | 0.16 | 0.78 | 1.19 | 1.32 |
| Speak-First, `--pace 240/320` | 0.86 | 0.10 | 0.02 | 0.96 | 0.01 | 0.97 | 0.07 | 0.92 | 1.25 | 1.14 |
| Speak-First, `--pace 120/160` | 0.88 | 0.10 | 0.00 | 0.98 | 0.02 | 0.96 | 0.07 | 0.90 | 1.26 | 1.14 |

Resp. = respond, Res. = resume. Sessions: 200 interruptions, 98 backchannels, 100 third-person, 100 background speech. All 727 v1.0 sessions and all 498 v1.5 sessions of every setting produced output and were scored.

### What Part 2 shows

- **Think-First is level with the baseline server.** Turn-taking latency is 1.18 s and 1.12 s against 1.13 s, interruption latency 1.15 s and 1.04 s against 1.14 s, and the v1.5 respond and resume rates are within a few points of the baseline.
- **Speak-First replies sooner.** Turn-taking latency is about 0.95 s, interruption latency about 0.83 s against 1.14 s, and the reply to a v1.5 interruption comes after 1.14 s against 1.49 s.
- **Speak-First also takes the turn more often when it should wait.** On real pauses its take-over rate is 0.28 to 0.29 against 0.227 (63 and 61 of 216 sessions against 49), and on backchannels 0.236 against 0.182 (13 of 55 against 10). Its interruption relevance is 4.51 against 4.62.
- **Speak-First is steadier with background speech.** It responds to it in 0.07 of the sessions against 0.18 and resumes in 0.90 to 0.92 against 0.77.
- **All four settings take over slightly more often on synthetic pauses.** The rate is 0.10 to 0.12 against 0.073, which is 14 to 17 of 137 sessions against 10. At this sample size the difference is at the edge of the noise.

### Notes on Part 2

- One run per setting. The backchannel set has 55 sessions and the third-person and background sets 100 each, so differences of a few points are not reliable.
- The baseline row was not rerun with the four settings. It comes from a separate run about half a day earlier on the same machine, harness and scorer.
- Full-Duplex-Bench v3 is not part of this run.

## Settings to use

The entry points do not default to the measured configuration. `tws.dual.realtime_server`, `tws.dual.web` and `tws.dual.demo` sample greedily (temperature 0.0, no top-p) unless the sampling flags are given, and `realtime_server` keeps a 256-token answer budget unless `--max-continuation` is given. Only `bench.run_public_suite` defaults to the sampling below. Pass the flags explicitly:

```bash
python -m tws.dual.realtime_server \
  --temperature-f 0.6 --temperature-a 0.3 --top-p 0.95 \
  --max-think 8192 --max-continuation 8192 \
  --first-segment think_first --pace 240/320 \
  --language en \
  ...   # --thinker-url, --atd-url, --tts as in README.md
```

- **Sampling.** F at 0.6, A at 0.3, top-p 0.95, no top-k, repetition penalty 1.0. `--seed 42` makes a measurement repeatable.
- **Mode and gate.**

  | Goal | Setting | What it costs |
  |---|---|---|
  | Native-level answers with a bounded wait (default) | `--first-segment think_first --pace 240/320` | 0.6 points of BBA against Native; first audio 1.13 s p50, 1.70 s p90 |
  | Earlier first audio | `--first-segment think_first --pace 120/160` | 3.0 points of BBA against Native; first audio 0.86 s p50, 1.26 s p90 |
  | Fastest first audio | `--first-segment speak_first` | 5 to 6 points of AudioMC APR against Native, more take-overs on pauses; first audio 0.41 s p50 |

- **Budgets.** `--max-think 8192 --max-continuation 8192` is what Part 2 used; Part 1 used `--max-think 32768`.
- **Language.** Without `--language`, a turn with no text yet (audio only) starts with the Chinese control prompts. Fix it with `--language en` or `--language zh` when callers speak one language.
- **System prompt.** Part 1 used none. Part 2 used the `realtime/fish_duplex` default. The server's own default is `You are speaking live with the user over audio, not text chat.`, which neither part measured.
- **Thinker server.** Keep `--enable-prefix-caching` on: the dual-stream settings send 8 to 10 requests per item and rely on the cache for 92 to 94% of their prompt tokens. If the server runs `--reasoning-parser qwen3`, add `--server-parses` (README.md, "vLLM-Omni parser pairing").
