# fish-rt-eval: audio-understanding evaluation

> [!IMPORTANT]
> This is a reference implementation released for the community. It does not represent our production
> environment: the hosted service, its turn-detection version and its speech synthesis all differ, so scores are
> not directly comparable.

This package evaluates Fish Audio's models on audio understanding: the open
[Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) offline, and the hosted
Realtime1-Mini API in full duplex. Our two tables are in [RESULTS.md](RESULTS.md):

- **Table 1, offline.** The whole clip goes in and text comes out. Benchmarks: Big Bench Audio (BBA), Audio MultiChallenge (AudioMC), MMAU test-mini, MMAR, MMSU and MMAU-Pro.
- **Table 2, full duplex.** Audio is streamed at real-time speed and the model decides when to answer. Benchmarks: the same six, in the same order.

One command-line tool, `fish-rt-eval`, has three subcommands:

| Command | What it does |
|---|---|
| `run` | Asks a model every item, N times. It can be resumed, and it prepares the data first. |
| `score` | Computes the official metrics, the headline metrics, the LLM judges and the MMAU-Pro scorer. |
| `report` | Writes the run means with 95% bootstrap intervals, and both tables. |

The other models' rows in the tables are given as results: numbers quoted from the technical report, and our own runs
of each model. This package only contains the code for Fish's two settings.

## Setup

```bash
cd evals/audio_understanding   # every command below runs from here
pip install -e .               # Python >= 3.10
```

FFmpeg must be on PATH: it builds MMAU and MMSU and joins MMAU-Pro clips.

## Data

```bash
fish-rt-eval run --config configs/offline/fish_thinker.yaml --bench all --out results --prepare-only
```

`run` downloads each benchmark's pinned public release into `./data` (`--data-dir`) and builds the manifests in
[DATA_CONTRACT.md](DATA_CONTRACT.md). It then checks every file against the checksums of the data we measured on.
MMAU-Pro needs about 47.5 GB. Sources, licenses and every fix are listed in
[fish_realtime_eval/data/README.md](fish_realtime_eval/data/README.md).

Three fixes change what a model sees:

- **MMSU:** empty options are dropped, so the later letters move up. This affects 368 items; in 280 of them the answer has a different letter than in the released A–D layout.
- **MMAU:** the `(A) ` prefixes are stripped from choices and answers.
- **MMAR:** empty choices are dropped.

## Settings

| Config | What it evaluates | Variables |
|---|---|---|
| [configs/offline/fish_thinker.yaml](configs/offline/fish_thinker.yaml) | The open Realtime1-Mini-Thinker on your own server, offline | `FISH_THINKER_URL`, optional `FISH_THINKER_MODEL` |
| [configs/duplex/fish_realtime.yaml](configs/duplex/fish_realtime.yaml) | The hosted Realtime1-Mini API (api.fish.audio), audio streamed at real-time speed | `FISH_API_KEY` |

The judges need `JUDGE_API_KEY` (OpenRouter); `JUDGE_BASE_URL` and `JUDGE_MODEL` are optional.

## The tables

The published tables, with their notes, are in [RESULTS.md](RESULTS.md).
`fish-rt-eval report --out results --markdown tables.md --json tables.json` prints both tables. With no runs under
`results` it prints the published numbers; each Fish setting you run adds its own measured row.

- **Other models.** Table 1 quotes the technical report (Table 4) for other reports' numbers and adds our own runs of seven more models. Table 2 holds our own runs of every model. Each of our runs is one run per model, in December 2026, with the data, prompts and scorers in this package. A model shows the setting with the best mean over the six benchmarks: thinking on or off, greedy or sampled, and for duplex models with or without their official delegation mode.
- **Fish rows.** Table 1's Fish row is quoted from the [technical report](../../docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf): Table 4, and Table 8 for AudioMC under the DeepSeek V4.1 Flash judge that every row here uses. Its MMAU-Pro is our own run (one run, 8,192-token output cap); the technical report has no MMAU-Pro. Table 2's Fish row, Fish Audio Realtime1-Mini (API), is the hosted API with default settings, run on December 11-12, 2026. Its turn detector ticked every 160 ms, not the open-weight ATD's 320 ms. Results for the open-weight Realtime1-Mini will be added later.
- **Runs.** `--runs N` repeats every item; `report` averages the runs and bootstraps items.
- **Resuming.** A rerun with the same arguments asks only the unanswered items. Model silence after every reminder ("no answer after N requests") is final and counts as a wrong answer; other errors are asked again. A row that still fails at scoring time counts as wrong. `score` skips a run with fewer than all items, or with more than half of them failed.

## Metrics

| Benchmark | Headline | Also reported |
|---|---|---|
| MMAU test-mini, MMAR, MMSU | Accuracy after reading the final choice from the reply: `scoring/postprocess.py`, every item counted | The released official accuracy; for MMAU and MMAR, the LLM judge with `--choice-judge` |
| BBA | LLM judge with the Artificial Analysis judge prompt, over 3,000 generations | |
| AudioMC | APR: a dialogue passes only if every rubric item passes; the judge sees each item separately | ARS |
| MMAU-Pro | The released scorer's overall weighted score | |

When the reply names no option, the choice reader keeps the official verdict.

Our runs use one judge for every model: DeepSeek V4.1 Flash on OpenRouter, reasoning off, temperature 0. Providers are pinned,
with fallbacks disabled. Verdicts are cached next to each run, and `score --cache-only` makes no judge calls.

The MMAU-Pro scorer (github.com/sonalkum/MMAUPro @960e93a4) needs its own environment and GPUs:
NV-Embed-v2 and Qwen2.5-7B-Instruct, transformers 4.42.4. Set `MMAU_PRO_SCORE_PYTHON`, `MMAU_PRO_OFFICIAL`,
`MMAU_PRO_HF_HOME`, `MMAU_PRO_NLTK_DATA` and `MMAU_PRO_SCORE_GPUS` (see `fish_realtime_eval/scoring/mmau_pro.py`).
Without them, `score` writes `predictions.parquet` and prints the scoring commands.

## Evaluating the open Thinker

[Realtime1-Mini-Thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) is the open speech-in, text-out
model behind Realtime1-Mini. [configs/offline/fish_thinker.yaml](configs/offline/fish_thinker.yaml) evaluates it
offline under the technical report's protocol (Table 6):

- thinking on, 32,768 tokens shared by thinking and reply, temperature 1.0, top-p 0.9, top-k 30;
- MMAU and MMAR graded by the LLM judge, MMSU by the final option;
- `--runs 3` (6 for AudioMC), reported as means with 95% bootstrap intervals.

1. **Serve the weights.** Use an OpenAI-compatible server that supports the `fish_omni` architecture and audio
   input; the repository README lists vLLM-Omni and SGLang-Omni. The client sends each clip as an `audio_url`
   data URL with the prompt in one user turn, and turns thinking on with
   `chat_template_kwargs: {"enable_thinking": true}`. The chat template renders the opening `<think>`, so a reply cut
   off at the token limit before `</think>` has no answer and counts as wrong.
2. **Point the config at the server.**

   ```bash
   export FISH_THINKER_URL=http://127.0.0.1:8000                    # the server's base URL
   export FISH_THINKER_MODEL=fishaudio/realtime1-mini-thinker       # only if the served name differs
   export JUDGE_API_KEY=...                                         # OpenRouter, for the LLM judges
   ```

3. **Run, score and report.**

   ```bash
   C=configs/offline/fish_thinker.yaml
   fish-rt-eval run --config $C --bench mmau --bench mmsu --bench mmar --bench big_bench_audio --runs 3 --out results
   fish-rt-eval run --config $C --bench audiomc --runs 6 --out results        # optional
   fish-rt-eval run --config $C --bench mmau_pro --runs 1 --out results       # optional, 5,305 items
   fish-rt-eval score  --out results --setting fish_thinker
   fish-rt-eval report --out results --markdown tables.md --json tables.json
   ```

   Table 1 then gets a **Fish Audio Realtime1-Mini-Thinker (this package)** row with the measured means and intervals, next to
   the technical report's row, and `tables.json` holds every number under `tables.fish_thinker`. Use `--limit 20` on `run`
   for a quick check of the server first; never publish numbers from `--limit` runs.

The technical report used our internal SGLang-based engine and re-judged AudioMC with GPT-5 Mini
(`JUDGE_MODEL=openai/gpt-5-mini`). Here every model's AudioMC is judged by DeepSeek V4.1 Flash, so expect small
differences.

## Evaluating the hosted real-time API

```bash
export FISH_API_KEY=...        # a Fish Audio API key
C=configs/duplex/fish_realtime.yaml
fish-rt-eval run --config $C --bench all --runs 1 --out results
fish-rt-eval score  --out results --setting fish_realtime
fish-rt-eval report --out results --markdown tables.md --json tables.json
```

Each item is played into a live session at 1x speed and the server's turn detection decides when to answer; text
questions follow the audio. Table 2 then gets a **Fish Audio Realtime1-Mini (API, this package)** row.

## What will not reproduce bit for bit

- **Sampling.** Settings at temperature 1.0 (sampled and thinking modes) vary from run to run. Greedy settings can still differ slightly across GPUs, batch sizes and server versions.
- **Hosted API.** The Fish Audio API serves a live system that changes over time.
- **Duplex timing.** A duplex answer depends on when the model decides to speak, which depends on wall-clock timing. The Fish client re-asks a row whose audio fell more than 1.5 s + 10% behind real time. Don't oversubscribe the client machine.
- **Judges.** OpenRouter's providers can change the judge model's behaviour over time. Our judge caches would make our own predictions re-score exactly, but they are not included.
- **MMAU-Pro scorer.** It runs neural judges on GPUs. We ran it with the reference attention kernels: `mmau_pro_score.py` explains why.

## Layout

| Path | What it holds |
|---|---|
| `fish_realtime_eval/benches.py` | Item loaders and prompts |
| `fish_realtime_eval/clients/` | `openai_chat` (the Thinker on an OpenAI-compatible server) and `fish_realtime` (the hosted API) |
| `fish_realtime_eval/scoring/` | Official rules, the choice reader, the judges and the MMAU-Pro driver |
| `fish_realtime_eval/data/` | Data download, build and verification |
| `fish_realtime_eval/report.py` | The tables: published numbers and measured Fish rows |
| `configs/` | Fish's two settings |
| `RESULTS.md`, `figures/` | The published tables and their charts (`fish_realtime_eval/charts.py`) |
| `tests/` | `pytest tests` |

Third-party code, prompts and data are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
