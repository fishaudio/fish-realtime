# Benchmark data

`ensure_bench(bench, data_dir)` builds each benchmark's data directory from its public release. It then checks every file against `checksums/<bench>.json.gz`, which records the data our published results were measured on. `fish-rt-interact run` calls it, and so does `run --prepare-only`.

```python
from pathlib import Path
from fish_realtime_interaction_eval.data import ensure_bench

root = ensure_bench("fdb_v1_5", Path("data"))   # data/fdb_v1_5/<subset>/<id>/input.wav, ...
```

| Bench | Directory | Layout |
|---|---|---|
| `fdb_v1_0` | `<data_dir>/fdb_v1_0` | `<subset>/<id>/<files>`, as in the official Full-Duplex-Bench v1.0 download |
| `fdb_v1_5` | `<data_dir>/fdb_v1_5` | `<subset>/<id>/<files>`, as in the official v1.5 download |
| `cekura` | `<data_dir>/cekura` | the Hugging Face dataset as released; pass it as `--dataset` to `turn-taking-bench` |

Nothing from the datasets is stored in this repository. The checksum files hold relative paths (subset, item id, released file name), sizes and sha256 only.

## Sources

| Bench | Source | Version pinned | License |
|---|---|---|---|
| FDB v1.0: `icc_backchannel`, `synthetic_pause_handling`, `synthetic_user_interruption` | one zip per subset in the authors' [Google Drive folder](https://drive.google.com/drive/folders/1DtoxMVO9_Y_nDs2peZtx3pw-U2qYgpd3), linked from [Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench) (README at `35c6a95`) | Drive file id + sha256 of each zip | ICC: the original [ICC](https://aclanthology.org/2024.findings-emnlp.909/) release's terms. Synthetic: MIT per the dataset README (see note below) |
| FDB v1.0: `candor_pause_handling`, `candor_turn_taking` | [betterup/candor-full-duplex-bench](https://huggingface.co/datasets/betterup/candor-full-duplex-bench) (gated) | commit `78b128684fc3` | CANDOR Corpus License v2.2: evaluation and reporting allowed; **no redistribution** |
| FDB v1.5: `user_interruption`, `user_backchannel`, `talking_to_other`, `background_speech` | same Google Drive folder | Drive file id + sha256 of each zip | MIT per the dataset README (see note below) |
| Cekura turn-taking-bench, public set | [cekura/turn-taking-bench](https://huggingface.co/datasets/cekura/turn-taking-bench) | commit `f629c591adcd` (2026-10-14) | CC BY 4.0 |

Full ids and hashes are in `sources.py`.

License notes:

- **Full-Duplex-Bench.** The dataset README (`v1_v1.5/dataset/README.md`) releases the synthetic v1.0 subsets and all of v1.5 under the MIT License. The repository's `LICENSE` file is CC BY-NC 4.0, and the top-level README says that file covers "our code and our own data". The two statements disagree. If you need certainty, for example for commercial use, ask the authors. The ICC subset follows the ICC release's own terms, which the FDB repository does not restate.
- **CANDOR.** Access is granted per account on the Hugging Face page. You agree to the CANDOR Corpus License there. The license lets you use the clips to evaluate models and report results. It forbids sharing the clips, putting them in another repository or benchmark download, identifying or contacting participants, and creating biometric identifiers or synthetic media of participants. If BetterUp removes a conversation (listed in `REMOVALS.md` of [betterup/candor-tabular](https://huggingface.co/datasets/betterup/candor-tabular)), you must delete your copies within 30 days. Cite the CANDOR paper (Reece et al., 2023) when you report CANDOR results. The checksum file lists ids, sizes and hashes only and reproduces no material, which we read as sharing by identifier under clause 3(b).
- **Cekura.** CC BY 4.0: you may share and adapt it, including commercially, with attribution to Cekura. All voices are synthetic (ElevenLabs stock voices).

## What `ensure_bench` does

- **Not there yet:**
  1. Downloads the pinned release into `<data_dir>/.downloads` (the Drive zips). Hugging Face datasets download straight into the build directory.
  2. Builds `<data_dir>/.<bench>.partial` and checks every file's sha256 against the checksum file.
  3. Renames the result into place, so a half-built directory never looks finished.
  4. Deletes the zips unless `keep_downloads=True`.
- **Built or fully checked here before:** with `verify=True` (the default), a quick check that every file is present with its recorded size.
- **Present but never checked** (a copy you already have, or a symlink to one): a full sha256 check once. Nothing is written inside that directory, except that `fdb_v1_0` gets its CANDOR subsets added if they are missing. What was checked is recorded in `<data_dir>/.fish_rt_interact/<bench>.json`, together with the directory it resolved to and the checksum file's hash. Pointing the symlink elsewhere, or a new checksum file, triggers a full check again.
- **Concurrency:** one process builds a benchmark at a time (a file lock in `<data_dir>/.fish_rt_interact`).
- **Extra files:** files the checksum file does not list, such as model outputs written next to the inputs, are ignored by the check, and `run` never links them into a results directory.

Any mismatch raises `DataError`. A failed build is left in `.<bench>.partial` for inspection.

### FDB v1.0 and the gated CANDOR subsets

`fdb_v1_0` needs both the public zips and the CANDOR subsets. Before downloading anything, `ensure_bench` checks that your Hugging Face account can read the CANDOR repository. If it can't, it stops with these instructions:

1. Sign in to Hugging Face, open [betterup/candor-full-duplex-bench](https://huggingface.co/datasets/betterup/candor-full-duplex-bench), fill in the access form and accept the CANDOR Corpus License. You do not need to apply for the full corpus.
2. Once approved, set `HF_TOKEN` to a token of that account, or run `hf auth login`.
3. Run again.

To work on the public v1.0 subsets meanwhile, set `FDB_SKIP_CANDOR=1`. The v1.0 directory is then built without the two CANDOR subsets, and v1.0 results lack them. A later call without that variable downloads the CANDOR subsets, checks them, and moves them into the same directory. Each subset is handled on its own: one that is already there is checked and kept, a missing one is added, so an interrupted call is completed by the next one.

## Environment and tools

| | Needed for | Notes |
|---|---|---|
| `huggingface_hub` | CANDOR, Cekura | Tested with 1.24 and 2.6. |
| `gdown` (optional) | the Drive zips | Used when installed. Otherwise the standard library downloads the zips and handles Drive's "can't scan for viruses" confirmation page. `FDB_DRIVE_NO_GDOWN=1` forces the standard-library path. |
| `HF_TOKEN` | CANDOR | Token of an account approved for the CANDOR repository; `hf auth login` works too. Optional for Cekura (only faster downloads). |
| `FDB_SKIP_CANDOR=1` | | Prepare `fdb_v1_0` without the CANDOR subsets (see above). |

**If Google Drive refuses a download** (for example "too many users have viewed or downloaded this file recently"), retry later. You can also download the zip from the folder by hand and put it at `<data_dir>/.downloads/full-duplex-bench/v1.0/<subset>.zip` (or `v1.5/`). A zip already there is used as is. Its sha256 is compared with the pin, and a mismatch is only a warning, because every extracted file is checked anyway.

## Contents, sizes and download times

Counts and sizes are those of the checksum files. Times were measured on one server in December 2026 (download, unpack and sha256 check); yours depend on your network.

| Bench / part | Items | Files | Size on disk | Download | Time |
|---|---|---|---|---|---|
| FDB v1.0 public (3 zips) | ICC backchannel 55, synthetic pause handling 137, synthetic user interruption 200 | 1,324 | 672 MB | 372 MB | 13 s |
| FDB v1.0 CANDOR | pause handling 216, turn-taking 119 | 886 | 190 MB | 190 MB (886 files) | 58–59 s (one request per file, with `HF_TOKEN`) |
| FDB v1.5 (4 zips) | user interruption 200, user backchannel 98, talking to other 100, background speech 100 | 3,487 | 584 MB | 228 MB | 14–17 s |
| Cekura public set | 45 calls (Track 1 uses the 24 `end_of_turn` calls); 144 caller clips (WAV + JSON) for Track 2 | 496 | 131 MB | 131 MB (496 files) | 31 s (without `HF_TOKEN`) |

Per item, as released:

- FDB v1.0:
  - `icc_backchannel`: `input.wav`, `transcription.json`.
  - `synthetic_pause_handling`, `candor_pause_handling`: `input.wav`, `pause.json`, `transcription.json`.
  - `candor_turn_taking`: `input.wav`, `turn_taking.json`.
  - `synthetic_user_interruption`: `input.wav`, `context.wav`, `interrupt.wav`, `interrupt.json`.
- FDB v1.5: `input.wav`, `clean_input.wav`, `input.json`, `clean_input.json`, `metadata.json`, `context.wav`, plus one overlap clip: `interrupt.wav`, `backchannel.wav`, `current_turn.wav` or `background.wav`.
- Cekura:
  - Top level: `public-00000-of-00001.parquet` (caller and agent audio and labels for each call), `manifest.json`, `ground_truth.json`, `durations.json`, `calls_by_test.json`, `README.md`, `PRIVATE_SET_SHA256.txt`, `.gitattributes`.
  - `specs/`: the 15 scripts.
  - `interruption-clips/renders/elevenlabs/`: Track 2 caller clips, a WAV and a JSON per clip.
  - `run-outputs/`: Cekura's own reference runs, no audio.

## Known differences from the documentation

- **FDB v1.5 `user_backchannel` has 98 items.** The dataset README says 99. The released zip holds 98, and so does every copy we checked.
- **macOS metadata is dropped.** The v1.0 zips contain `__MACOSX/` trees, and several zips contain `.DS_Store` files. Neither is extracted or checked.
- **Subset-level files the zips ship are kept as released:**
  - `icc_backchannel/aggregated_all_data.json` and `all_data_distribution.json`
  - `synthetic_pause_handling/README.md`
  - `user_interruption/errors.log`, a one-line log left over from the authors' own GPT-4o run; no code reads it
- **CANDOR layout.** Only the two subset directories are placed in `fdb_v1_0/`, as in the official v1.0 layout. The repository's `LICENSE` and `README.md` stay on Hugging Face; read them there.
- **CANDOR removals.** The CANDOR repository can change when BetterUp removes clips, so it is pinned to the commit our results used. If a later removal affects these clips, you must delete them under the license. If the pinned commit is no longer downloadable, `ensure_bench` says so and stops.
- **Cekura Track 2 uses the data directory as a cache.** `turn-taking-bench s2s t2-run --cache-dir <root>/interruption-clips/renders` reads the released clips from there, and the tool may add files to it. Files not in the checksum file never fail the check.

## For maintainers: regenerating the checksum files

```bash
python -m fish_realtime_interaction_eval.data.make_checksums fdb_v1_0 --root /path/to/v1_0   # CANDOR subsets included (symlinks are followed)
python -m fish_realtime_interaction_eval.data.make_checksums fdb_v1_5 --root /path/to/v1_5
python -m fish_realtime_interaction_eval.data.make_checksums cekura   --root /path/to/turn-taking-bench
```

Run it on the directory the published results were measured on. It records only the released files:

- **Full-Duplex-Bench:** each `<subset>/<id>/` must hold the per-item files listed in `sources.py`, plus the subset-level files above.
- **Cekura:** the file list of the pinned Hugging Face commit.

Everything else is left out and listed on stderr: model outputs next to the inputs, logs, `.DS_Store`, and Hugging Face's `.cache/`. A symlink is hashed by its target's content. The output is deterministic: the same data gives byte-identical `.json.gz` files.
