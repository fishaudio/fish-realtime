# Third-party code, prompts and data

This file covers material in `evals/audio_understanding/` that comes from other projects. Everything else in it was written by
Fish Audio.

## Rules and prompts reimplemented or quoted

| Item | Where | Source | License |
|---|---|---|---|
| MMAU / MMAR `string_match` rule | `fish_realtime_eval/scoring/official.py` | MMAU's released `evaluation.py` (github.com/Sakshi113/MMAU); MMAR publishes the same rule | Apache-2.0 (MMAU code) |
| MMSU answer parser | `fish_realtime_eval/scoring/official.py` | MMSU's released `mmsu_evaluation.py` | MIT (MMSU release) |
| Big Bench Audio judge prompt | `fish_realtime_eval/scoring/judges.py` (`BBA_PROMPT`, verbatim) | Artificial Analysis, Big Bench Audio release | MIT (dataset release) |
| Audio MultiChallenge rubric judge prompt | `fish_realtime_eval/scoring/judges.py` (`AUDIOMC_PROMPT`) | Audio MultiChallenge's per-rubric grading protocol (Scale AI) | **To confirm**: check the release's license for the prompt text |
| MMAU-Pro scoring | `fish_realtime_eval/scoring/mmau_pro_scripts/` | Drives the released `evaluate_mmau_pro_comprehensive.py` (github.com/sonalkum/MMAUPro @960e93a4, sha256-checked). The released file is **not** vendored: the user downloads it | Released script's license |

## Data

This repository contains no benchmark data, only item ids, sizes and hashes (`fish_realtime_eval/data/checksums/`).
Sources and licenses are listed in `fish_realtime_eval/data/README.md`. Several datasets are CC BY-NC 4.0.

## Python dependencies

Python dependencies are installed from PyPI, as listed in `pyproject.toml`: httpx, huggingface_hub, websockets,
numpy, pyarrow, PyYAML, soundfile and tqdm.
