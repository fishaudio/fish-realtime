# fish-rt-interact: full-duplex interaction evaluation

> [!IMPORTANT]
> **Reference implementation.** This is a reference implementation of our interaction evaluation, released for the
> community to use. It is not our production environment. The hosted service runs its own serving stack, a different
> turn-detection version (160 ms, not the open 320 ms ATD) and its own speech layer (Fish Audio Live 3), so numbers
> from the open release and from the hosted API are not directly comparable.

This is the code behind our full-duplex interaction tables. They come in two parts, which are different systems and are
never compared with each other:

- **Part A, Fish Audio ATD.** The open-weight ATD (320 ms turn detection), next to open full-duplex models.
- **Part B, Fish Audio Realtime API.** Our hosted Realtime API (Realtime1-Mini with the full-duplex Fish Audio Live 3
  voice layer; its turn detector runs at 160 ms and is not the open ATD), next to other hosted real-time APIs.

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
| `run` | Runs one model on the benchmarks. It can be resumed, and it prepares the data first. |
| `score` | Transcribes the replies, runs the official FDB evaluation and judges, and collects the Cekura scorecard. |
| `report` | Writes the tables of Part A and Part B. |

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
  adds three adapters.
- **Offline open models** run in their own environments; see [drivers/README.md](drivers/README.md).

## Data

```bash
fish-rt-interact run --config configs/gpt_realtime_21.yaml --bench all --out results --prepare-only
```

`run` downloads each benchmark's pinned public release into `./data` (`--data-dir`) and checks every file against the
checksums of the data we measured on. Nothing from the datasets is stored in this repository.

- The two CANDOR subsets of FDB v1.0 (real pauses, real turn taking) are gated: request access to
  [betterup/candor-full-duplex-bench](https://huggingface.co/datasets/betterup/candor-full-duplex-bench), accept the
  CANDOR Corpus License, then set `HF_TOKEN`. `FDB_SKIP_CANDOR=1` prepares the other subsets meanwhile.
- Sources, licenses and known differences: [fish_realtime_interaction_eval/data/README.md](fish_realtime_interaction_eval/data/README.md).
  Directory layouts and the files each step reads and writes: [DATA_CONTRACT.md](DATA_CONTRACT.md).

## Models

There is one YAML file per table row in [configs](configs). Each file names its API, server or offline driver. Keys
and paths come from environment variables:

| Kind | Variables |
|---|---|
| Hosted APIs | `FISH_API_KEY`, `OPENAI_API_KEY` (GPT-Realtime), `HIGGS_API_KEY`, `MOSS_API_KEY` (comma-separated for several accounts) |
| Self-hosted server | `SOPHON_URL` (default `ws://127.0.0.1:18100/v1/realtime`) |
| Offline open models | `*_PYTHON` and weight directories, listed in [drivers/README.md](drivers/README.md); `FDB_DRIVERS_DIR` if the package is not installed from this tree |
| FDB judges | `OPENAI_API_KEY` and `OPENAI_BASE_URL` of an OpenAI-compatible endpoint; `FDB_BEHAVIOR_JUDGE_MODEL`, `FDB_UI_JUDGE_MODEL` (default `gpt-4o-2024-08-06`; on OpenRouter, `openai/gpt-4o-2024-08-06`) |
| Tools | `FDB_PYTHON`, `FDB_OFFICIAL_CACHE`, `CEKURA_BENCH_DIR`, `UV` |
| Fish Audio session cap | `FISH_SESSION_SLOT_DIR`: the lock files that keep all Fish Audio sessions on the machine at 10 or fewer (default `<temp dir>/fdb_fish_session_slots_<uid>`, shared by one user's processes) |

Sophon v2 29B runs the model package's own `serve.sh` with its defaults (`--no-vision`), on one GPU of its own, with the
client on the same machine. Fish Audio sessions never exceed 10 at once, over all FDB and Cekura processes together.

## Reproducing the tables

```bash
for c in configs/*.yaml; do
  fish-rt-interact run --config "$c" --bench all --out results
done
fish-rt-interact score  --out results
fish-rt-interact report --out results --markdown tables.md --json tables.json
```

- **Rows.** A row is one model in one setting: each API with its defaults (Higgs Realtime 1.5 with reasoning off,
  MOSS-Live-1.1 at snapshot `moss-live-1.1-2026-12-03` without delegation). Offline models have no Cekura row, because
  Cekura needs a live server.
- **The ATD row.** The Fish Audio ATD (320 ms) cascade row is quoted from the
  [ATD technical report](../../docs/Fish_Audio_ATD_Technical_Report.pdf), Tables 4, 5 and 6. The cascade server is not part
  of this package.
- **Runs.** One run per model. A rerun with the same arguments only runs what is missing. It stops if the config, or
  what its environment variables expand to (URL, model, paths, settings; never keys), changed since the first run.
- **Re-scoring.** `score --cache-only` reuses the transcripts and judge verdicts already on disk and fails instead of
  calling a judge.

## Metrics

| Benchmark | Columns | How |
|---|---|---|
| FDB v1.0 | Take-over rate (TOR) on synthetic and real (CANDOR) pauses, backchannel TOR, frequency and JSD, turn-taking TOR and latency, interruption TOR and latency | The official evaluation on parakeet word timestamps. The optional GPT-4-turbo relevance score is left out (that model is retired). |
| FDB v1.5 | Respond and resume rates for each overlap type | The official behaviour judge, `gpt-4o-2024-08-06`. |
| Cekura | Pause handling (1 − false-alarm rate), turn taking (turn-end recall), overall (their mean), median reply latency | The benchmark's released TurnBench scorer, unchanged. |

## How each group is run

- **Hosted APIs:** our client streams the audio over the vendor's public WebSocket API in 20 ms chunks on a wall clock,
  and places the reply on the same timeline when it arrives. When the model is interrupted, audio it has not played
  yet is dropped. Latency includes the network round trip from the client.
- **Self-hosted server:** the same client, with the server on the same machine.
- **Offline open models:** the official FDB protocol for open models. Each input file goes through the model step by
  step without a wall clock, so latency counts model decisions only.

Latencies are not comparable across groups.

## What will not reproduce bit for bit

- **Hosted APIs.** Their models and serving change over time, and their latency depends on where the client is.
- **Judges.** Providers can change a judge's behaviour. The official FDB scripts call the judge again on every
  non-cached run, so their verdicts can change between runs.
- **GPU inference.** Offline models and the parakeet ASR can differ slightly across GPUs and library versions.
- **Last digits.** The official v1.0 scripts sum in directory-listing order, so raw latencies can differ in the last
  floating-point digit between file systems, and Python 3.12 changed how `sum()` adds floats, so v1.5 latency means
  and speech features can also differ in the last digit from Python 3.10. The printed tables are not affected.
- **Known differences from the official protocols:**
  - PersonaPlex resamples its 16 kHz input with a zero-phase resampler (the official script's resampler adds 32 ms).
  - DuplexCascade runs its LLM in bf16 (official demo: fp32).
  - Output placement differs by model: frame t at t×80 ms for PersonaPlex and Moshika, (t+1)×80 ms for AmphionLive
    and VoiceChat, and the k-th 1-second unit at k+1 s for MiniCPM-o, Venus and Sage.

## Layout

| Path | What it holds |
|---|---|
| `fish_realtime_interaction_eval/clients/` | Real-time clients: OpenAI Realtime protocol (GPT-Realtime, Fish Audio, Higgs, Sophon) and MOSS-Live |
| `fish_realtime_interaction_eval/fdb/` | FDB inference (`realtime.py`, `offline.py`), scoring and collection, the patch to the official code |
| `fish_realtime_interaction_eval/cekura/` | Cekura harness setup, Track 1 runs and scores, the patch with our three adapters |
| `fish_realtime_interaction_eval/data/` | Data download, build and verification |
| `fish_realtime_interaction_eval/report.py` | The tables |
| `configs/` | One file per table row |
| `drivers/` | Offline inference for the open models |
| `tests/` | `pytest tests`; `tests/parity/` holds the mock server we compared clients with |

Third-party code, prompts and data are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
