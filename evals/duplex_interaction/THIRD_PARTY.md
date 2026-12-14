# Third-party code, prompts and data

This file covers material in `evals/duplex_interaction/` that comes from other projects. Everything else in
`evals/duplex_interaction/` was written by Fish Audio.

## Benchmark code used at run time (not vendored)

| Item | How it is used | Source | License |
|---|---|---|---|
| Full-Duplex-Bench evaluation (ASR, timing, TOR, JSD, behaviour and relevance judge prompts) | `score` downloads it at commit `35c6a95` into `FDB_OFFICIAL_CACHE`, applies `fish_realtime_interaction_eval/fdb/patches/0001-judge-model-from-env-and-retry-cap.patch` and checks the sha256 of every file it runs | github.com/DanielLin94144/Full-Duplex-Bench | CC BY-NC 4.0 (repository `LICENSE`) |
| Cekura turn-taking-bench harness and TurnBench scorer | `run` clones it at commit `c29b7d3` into `CEKURA_BENCH_DIR` and applies `fish_realtime_interaction_eval/cekura/cekura-bench-c29b7d3.patch`; uv installs its locked dependencies | github.com/cekura-ai/cekura-bench | MIT, Copyright (c) 2026 Cekura |

The two patch files are diffs. Besides our changes, they contain a few context lines from the upstream files.

- **The FDB patch** reads the two judge model names from environment variables, keeping the official names as
  defaults. It also stops the behaviour judge after 10 failed attempts instead of retrying forever.
- **The Cekura patch** adds two provider adapters, `fish-online` (Fish Audio Realtime1-Mini through the hosted API) and
  `fish-local` (a server on the open weights), and registers them. `fish-online` subclasses the harness's OpenAI
  Realtime adapter and `fish-local` subclasses `fish-online`; they change only the URL and the default model.

Cekura's MIT license requires its copyright and permission notice to accompany substantial portions of its code. We
reproduce the notice here for the context lines and the subclassed interfaces in the patch:

> MIT License
>
> Copyright (c) 2026 Cekura
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Model-side code

The real-time client (`fish_realtime_interaction_eval/clients/`) is our code. It speaks Fish Audio's real-time
WebSocket protocol, which follows the OpenAI Realtime GA event names. This package ships no model code, server or
weights. The open weights are published separately on Hugging Face under the Fish Audio Community License v1.1.

## Published results

`fish_realtime_interaction_eval/published_tables.json` holds our published tables: numbers we measured or quoted, the
names of the models and APIs we measured, and our notes. It contains no code of those models.

## Data

This repository contains no benchmark data, only relative paths, sizes and hashes (`fish_realtime_interaction_eval/data/checksums/`).
Sources and licenses are listed in `fish_realtime_interaction_eval/data/README.md`:

- **Full-Duplex-Bench data:** MIT according to its dataset README, while the repository `LICENSE` is CC BY-NC 4.0.
- **CANDOR subsets:** CANDOR Corpus License v2.2, which forbids redistribution. Access is gated.
- **Cekura turn-taking-bench:** CC BY 4.0.

## Python dependencies

Python dependencies are installed from PyPI, as listed in `pyproject.toml`: huggingface_hub, numpy, PyYAML, soundfile,
soxr, tqdm and websockets.
