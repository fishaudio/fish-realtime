# fish-rt-interact: full-duplex interaction evaluation of Fish Audio

> [!IMPORTANT]
> **Reference implementation.** This is a reference implementation of our interaction evaluation, released for the
> community to use. It is not our production environment. The hosted service runs its own serving stack, a different
> turn-detection version (160 ms, not the open 320 ms ATD) and its own speech synthesis, so numbers from the open
> release and from the hosted API are not directly comparable.

This package evaluates Fish Audio Realtime1-Mini in its two forms. They are different systems and are never compared
with each other:

- **Part A, open weights.** The three models of the
  [Realtime1-Mini collection](https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini) in a cascade:
  Realtime1-Mini-ATD (320 ms turn detection), Realtime1-Mini-Thinker and the S2-Pro TTS, on a server you run.
  Part A's Fish row is quoted from the ATD technical report for now; our own results for the open-weight
  Realtime1-Mini, run with this package, will be added later.
- **Part B, Fish Audio Realtime1-Mini (API).** Our hosted Realtime API (Realtime1-Mini; its turn detector runs at 160 ms and is
  not the open ATD).

**Results:** the published tables, with charts, are in [RESULTS.md](RESULTS.md).

`fish-rt-interact report` prints our published interaction tables. Their other rows (open full-duplex models in Part
A, other hosted real-time APIs in Part B) are published results, stored in
[published_tables.json](fish_realtime_interaction_eval/published_tables.json). This package does not contain their
code. When you run Fish Audio with this package, the report adds your result to the tables, right after the
published Fish Audio row it corresponds to.

Benchmarks:

- [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) (FDB) v1.0: pauses, backchannels, turn taking,
  interruptions.
- FDB v1.5: overlapping speech during the model's reply (interruption, backchannel, talking to someone else, background
  speech).
- [Cekura turn-taking-bench](https://github.com/cekura-ai/cekura-bench), Track 1 (end of turn), public set, quiet
  condition.

One command-line tool, `fish-rt-interact`, has three subcommands:

| Command | What it does |
|---|---|
| `run` | Runs one Fish Audio config on the benchmarks. It can be resumed, and it prepares the data first. |
| `score` | Transcribes the replies, runs the official FDB evaluation and judges, and collects the Cekura scorecard. |
| `report` | Prints the published tables of Part A and Part B, plus a row for every scored run under `--out`. |

## Setup

```bash
cd evals/duplex_interaction    # every command below runs from here
pip install -e .               # Python >= 3.10
```

- **Scoring FDB** needs the official FDB evaluation environment: NeMo with the parakeet-tdt-0.6b-v2 ASR model on a GPU,
  plus the requirements of the FDB repository. Point `FDB_PYTHON` at that interpreter (default: the current one).
  `score` downloads the FDB evaluation code at the pinned commit into `FDB_OFFICIAL_CACHE` and applies
  [fdb/patches](fish_realtime_interaction_eval/fdb/patches).
- **Cekura** needs `git` and [uv](https://docs.astral.sh/uv/). `run` clones cekura-bench at the pinned commit (into
  `CEKURA_BENCH_DIR`, default next to the data) and applies [our patch](fish_realtime_interaction_eval/cekura), which
  adds two adapters: `fish-online` (the hosted API) and `fish-local` (your server).

## Data

```bash
fish-rt-interact run --config configs/fish_realtime_api.yaml --bench all --out results --prepare-only
```

`run` downloads each benchmark's pinned public release into `./data` (`--data-dir`) and checks every file against the
checksums of the data we measured on. Nothing from the datasets is stored in this repository.

- The two CANDOR subsets of FDB v1.0 (real pauses, real turn taking) are gated: request access to
  [betterup/candor-full-duplex-bench](https://huggingface.co/datasets/betterup/candor-full-duplex-bench), accept the
  CANDOR Corpus License, then set `HF_TOKEN`. `FDB_SKIP_CANDOR=1` prepares the other subsets meanwhile.
- Sources, licenses and known differences: [fish_realtime_interaction_eval/data/README.md](fish_realtime_interaction_eval/data/README.md).
  Directory layouts and the files each step reads and writes: [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Part B: Fish Audio Realtime1-Mini (API)

```bash
export FISH_API_KEY=...
fish-rt-interact run    --config configs/fish_realtime_api.yaml --bench all --out results
fish-rt-interact score  --out results
fish-rt-interact report --out results --markdown tables.md --json tables.json
```

- [configs/fish_realtime_api.yaml](configs/fish_realtime_api.yaml) has the settings of the published row:
  api.fish.audio, model `realtime-1-mini`, the API's defaults (server turn detection, default instructions and
  voice).
- `session_cap: 10` in that file keeps all sessions of the hosted API at 10 or fewer at once, over every FDB and
  Cekura process on the machine, with lock files in `FISH_SESSION_SLOT_DIR`.
- Your result is printed as "Fish Audio Realtime1-Miniᶜ (API, this package)", after the published Fish Audio Realtime1-Mini (API)
  row of Tables B1 to B3. The hosted service changes over time and your latency includes your own network path to
  it, so expect some difference from the published row.

## Part A: open weights

### 1. Serve the model

This package contains no server. You run one that combines the three models of the
[Realtime1-Mini collection](https://huggingface.co/collections/fishaudio/fish-audio-realtime1-mini):

- [Realtime1-Mini-ATD](https://huggingface.co/fishaudio/realtime1-mini-atd): streaming turn detection, one decision
  every 320 ms (its model card has a streaming Python engine);
- [Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker): reads the caller's audio and
  writes the reply (served with vLLM-Omni or SGLang-Omni);
- [S2-Pro](https://huggingface.co/fishaudio/s2-pro): the streaming TTS that speaks the reply (SGLang-based streaming
  engine in [Fish Speech](https://github.com/fishaudio/fish-speech)).

The server exposes one WebSocket endpoint that speaks the same real-time protocol as the hosted API (OpenAI Realtime
GA events) and takes all turn decisions itself: the client never commits a turn, never asks for a reply and never
cancels one. The FDB client sends:

| When | Event |
|---|---|
| Connect | WebSocket `{FISH_OPEN_URL}?model={FISH_OPEN_MODEL}`, without an `Authorization` header |
| After `session.created` | `session.update` with `{"type": "realtime", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}, "output": {"format": {"type": "audio/pcm", "rate": 24000}}}}`, plus `session_extra` if the config has one |
| Every 20 ms, on a wall clock | `input_audio_buffer.append`, `audio` = 20 ms of base64 PCM16 mono at 24 kHz |

It reads:

| Event | What the client does |
|---|---|
| `session.created` | Required within 20 s of connecting; the client then sends `session.update`. |
| `session.updated` | Required within 20 s; must echo `session.audio.input.format.rate` and `session.audio.output.format.rate` as 24000, or the run stops. Streaming starts. |
| `response.created` (`response.id`) | A reply starts. |
| `response.output_audio.delta` (`response_id`, `item_id`, `delta` = base64 PCM16 mono at 24 kHz; `response.audio.delta` is also read) | The audio plays from its arrival time on the input's timeline. |
| `input_audio_buffer.speech_started` | Barge-in: audio of the replies in flight that has not played yet is erased, and any more of their audio is dropped. |
| `input_audio_buffer.speech_stopped` | Logged. |
| `response.done` (`response.id`, `status`) | The reply ends. `status: "failed"` fails the session. |
| `error`, `session.idle_timeout`, `session.max_duration_reached` | The session fails and is retried. |

On Cekura, the `fish-local` adapter is the harness's own OpenAI Realtime adapter with the URL taken from
`FISH_OPEN_URL`. Its `session.update` also carries `instructions` (the benchmark's scenario prompt),
`output_modalities` and a `turn_detection` entry, and it sends `Authorization: Bearer local`. Your server needs to
honour the instructions; it may ignore the rest.

### 2. Point the package at it

```bash
export FISH_OPEN_URL=ws://127.0.0.1:8080/v1/realtime   # your server; required
export FISH_OPEN_MODEL=realtime1-mini                   # optional (this is the default); sent as ?model=
```

If your server needs extra session fields, add `session_extra` to the `fdb` section of
[configs/fish_realtime1_mini_open.yaml](configs/fish_realtime1_mini_open.yaml), for example
`session_extra: {fish: {language: en, clock: wall}}`. It is merged into the session of `session.update`. By default
nothing extra is sent. It applies to FDB only; on Cekura the harness's adapter builds the session.

### 3. Run, score, report

```bash
fish-rt-interact run    --config configs/fish_realtime1_mini_open.yaml --bench all --out results
fish-rt-interact score  --out results
fish-rt-interact report --out results --markdown tables.md --json tables.json
```

- Your result is printed as "Fish Audio Realtime1-Mini-ATDᴼ (this package)", after the published Fish Audio Realtime1-Mini-ATD row of
  Tables A1 to A3. Your server has no session cap; set `concurrency` in the config to what it can serve.
- **The published ATD row** is quoted from the [ATD technical report](../../docs/Fish_Audio_ATD_Technical_Report.pdf),
  Tables 4, 5 and 6. Those numbers come from our internal serving stack (its TTS, pause verification and GPUs; see
  the table note). A server you build yourself differs in all of these, so your numbers will differ from that row.

## Environment variables

| Kind | Variables |
|---|---|
| Part B | `FISH_API_KEY` |
| Part A | `FISH_OPEN_URL` (required), `FISH_OPEN_MODEL` (default `realtime1-mini`) |
| Session cap | `FISH_SESSION_SLOT_DIR`: the lock files behind `session_cap` (default `<temp dir>/fdb_fish_session_slots_<uid>`, shared by one user's processes) |
| Data | `HF_TOKEN` (CANDOR), `FDB_SKIP_CANDOR` |
| FDB judges | `OPENAI_API_KEY` and `OPENAI_BASE_URL` of an OpenAI-compatible endpoint; `FDB_BEHAVIOR_JUDGE_MODEL`, `FDB_UI_JUDGE_MODEL` (default `gpt-4o-2024-08-06`; on OpenRouter, `openai/gpt-4o-2024-08-06`) |
| Tools | `FDB_PYTHON`, `FDB_OFFICIAL_CACHE`, `CEKURA_BENCH_DIR`, `UV` |

## The tables

The published tables, their notes and one chart per table are in [RESULTS.md](RESULTS.md); `tests/test_results.py`
checks that it matches `fish-rt-interact report` and that `figures/` matches
`python -m fish_realtime_interaction_eval.charts figures`.

- **Published rows.** A row is one model in one setting. Source "Ours": run by us with this evaluation code; the code
  for models other than Fish Audio is not part of this release. Source "Ours (= ATD report)": the same runs as in the
  ATD technical report. Source "ATD report": quoted from it. The notes under each part give every row's settings.
- **Your rows.** Every setting directory under `--out` (`<out>/<setting>/config.yaml`, written by `run`) that has
  scores adds a row "(this package)" with the source "This run" to each table it was scored on, right after the Fish
  Audio row of its config's `part`. In `--json`, these rows also carry `"this_run": true` and `"setting"`.
- **Runs.** A rerun with the same arguments only runs what is missing. It stops if the config, or what its
  environment variables expand to (URL, model, settings; never keys), changed since the first run.
- **Re-scoring.** `score --cache-only` reuses the transcripts and judge verdicts already on disk and fails instead of
  calling a judge.

## Metrics

| Benchmark | Columns | How |
|---|---|---|
| FDB v1.0 | Take-over rate (TOR) on synthetic and real (CANDOR) pauses, backchannel TOR, frequency and JSD, turn-taking TOR and latency, interruption TOR and latency | The official evaluation on parakeet word timestamps. The optional GPT-4-turbo relevance score is left out (that model is retired). |
| FDB v1.5 | Respond and resume rates for each overlap type | The official behaviour judge, `gpt-4o-2024-08-06`. |
| Cekura | Pause handling (1 − false-alarm rate), turn taking (turn-end recall), overall (their mean), median reply latency | The benchmark's released TurnBench scorer, unchanged. |

## How a run works

Our client streams the benchmark audio over the WebSocket in 20 ms chunks on a wall clock, and places the reply on
the same timeline when it arrives. When the model is interrupted, audio it has not played yet is dropped. Latency
includes the network round trip from the client: to api.fish.audio for Part B, to your server for Part A. Rows are
compared only within a group, and latencies never across groups.

## What will not reproduce bit for bit

- **The hosted API.** Its model and serving change over time, and its latency depends on where the client is.
- **Your server.** Your serving stack, TTS and hardware set its behaviour and latency.
- **Judges.** Providers can change a judge's behaviour. The official FDB scripts call the judge again on every
  non-cached run, so their verdicts can change between runs.
- **GPU inference.** The parakeet ASR can differ slightly across GPUs and library versions.
- **Last digits.** The official v1.0 scripts sum in directory-listing order, so raw latencies can differ in the last
  floating-point digit between file systems, and Python 3.12 changed how `sum()` adds floats, so v1.5 latency means
  and speech features can also differ in the last digit from Python 3.10. The printed tables are not affected.

## Layout

| Path | What it holds |
|---|---|
| `fish_realtime_interaction_eval/clients/` | The real-time client of Fish Audio's protocol (hosted API and your server) |
| `fish_realtime_interaction_eval/fdb/` | FDB inference (`realtime.py`), scoring and collection, the patch to the official code |
| `fish_realtime_interaction_eval/cekura/` | Cekura harness setup, Track 1 runs and scores, the patch with our two adapters |
| `fish_realtime_interaction_eval/data/` | Data download, build and verification |
| `fish_realtime_interaction_eval/report.py`, `published_tables.json` | The tables: the published results, plus your runs |
| `fish_realtime_interaction_eval/charts.py` | The charts in `figures/`, drawn from `published_tables.json` |
| `RESULTS.md`, `figures/` | The published tables and their charts |
| `configs/` | `fish_realtime_api.yaml` (Part B) and `fish_realtime1_mini_open.yaml` (Part A) |
| `tests/` | `pytest tests`; `tests/parity/` holds the mock server the client tests run against |

Third-party code, prompts and data are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
