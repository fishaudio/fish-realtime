# Benchmark data

`ensure_bench(bench, data_dir)` builds each benchmark's data directory from its public release. It then checks every file against `checksums/<bench>.json.gz`, which records the data our published results were measured on. `fish-rt-eval run` calls it, and so does `run --prepare-only`.

Nothing from the datasets is stored in this repository. The checksum files hold item ids, sizes and hashes only.

## Sources

Every download is pinned to a dataset commit. Large files are also pinned to their sha256, and a file that doesn't match is rejected.

| Bench | Source | Revision | License |
|---|---|---|---|
| MMAU test-mini | [gamma-lab-umd/MMAU-test-mini](https://huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini) `test_mini.parquet` | `ccd9696c0111` | CC BY-NC 4.0 (dataset card); [MMAU](https://github.com/Sakshi113/MMAU) code Apache-2.0 |
| MMAR | [BoJack/MMAR](https://huggingface.co/datasets/BoJack/MMAR) `MMAR-meta.json`, `mmar-audio.tar.gz` | `3bd051123480` | CC BY-NC 4.0 |
| MMSU | [ddwang2000/MMSU](https://huggingface.co/datasets/ddwang2000/MMSU) `data/train-*.parquet` | `548e2283105` | MIT |
| Audio MultiChallenge | [ScaleAI/audiomc](https://huggingface.co/datasets/ScaleAI/audiomc) `data/test-00000-of-00001.parquet` | `90ea11040fd0` | MIT |
| Big Bench Audio | [ArtificialAnalysis/big_bench_audio](https://huggingface.co/datasets/ArtificialAnalysis/big_bench_audio) `metadata.jsonl`, `data/*.mp3` | `af7bb9c25b01` | MIT |
| | question text: [BIG-Bench Hard](https://github.com/suzgunmirac/BIG-Bench-Hard) `bbh/{formal_fallacies,navigate,object_counting,web_of_lies}.json` | `9ee07bd481fe` | MIT |
| MMAU-Pro | [gamma-lab-umd/MMAU-Pro](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro) `test.parquet`, `data.zip` | `b8516c217464` | CC BY-NC 4.0 |

Full commit ids and sha256 pins are in `sources.py`. Several datasets are licensed for non-commercial use only, so check each license before you use the data.

## Changes from the releases

The released data is turned into the manifests listed in `DATA_CONTRACT.md` (suite root). The steps below change some values:

- **MMAU test-mini:**
  - The `(A) ` prefix is removed from each choice and answer, and so are leading spaces (4 items). The result matches the authors' JSON release text.
  - Single-element list fields (`category` etc., 17 items) become plain values.
  - 46 clips are raw MP3 bytes; they are decoded to 16-bit PCM WAV.
- **MMAR:** empty choice strings are dropped (4 items).
- **MMSU:**
  - Missing options (null `choice_a`..`choice_d`) are left out of `choices`, so the remaining options move up.
    - 453 items have a missing option. In 368 of them a gap comes before a later option, so letters shift; in 280 the correct answer gets a different letter than in the release's A–D layout.
    - Scoring uses the same shortened list, so results stay consistent with what the model was shown.
  - 413 clips are compressed bytes, not PCM: 298 MP3 and 115 FLAC. They are decoded to 16-bit PCM WAV at their own sample rate and channel count, as the technical report describes.
- **Audio MultiChallenge:**
  - `turns[0]` is the final user turn, and `metadata.conversation` lists every turn: user turns with their audio, assistant turns as text.
  - The rubric becomes `pass_criteria`. A single item is used as is; several items become a numbered "must satisfy ALL" list.
- **Big Bench Audio:**
  - The release has no question text, but the LLM judge needs it. Each spoken question is a BIG-Bench Hard question read verbatim, so the text comes from that release, in the same order. Each item's answer is checked against the BIG-Bench Hard target.
  - The runner asks every item three times.
- **MMAU-Pro:** the released `test.parquet` is used unchanged, with the audio unpacked from `data.zip`. Multi-clip items are joined at run time.

## Re-encoding (MMAU, MMSU)

Decoding needs `ffmpeg` on `PATH`. With FFmpeg 9.0.1 the rebuilt files are byte-identical to the reference. Another FFmpeg version may write a different encoder tag; the check accepts that, because it compares the decoded samples of these clips. If the samples differ too, a warning names the count.

## Size and time

Build times were measured on one machine and include the check. MMAU-Pro's is an estimate.

| Bench | Download | Built directory | Build (after download) |
|---|---|---|---|
| MMAU test-mini | 1.2 GB | 1.9 GB | ~30 s |
| MMAR | 3.0 GB | 3.5 GB | ~30 s |
| MMSU | 1.5 GB | 1.9 GB | ~70 s |
| Audio MultiChallenge | 5.3 GB | 5.4 GB | ~15 s |
| Big Bench Audio | 0.3 GB (1,000 files) | 0.3 GB | seconds; downloading 1,000 small files takes a few minutes without an `HF_TOKEN` |
| MMAU-Pro | 47.5 GB | 56.7 GB | ~15–30 min (unzip) |

Downloads go to `<data_dir>/.downloads` and are deleted after a successful build, unless `keep_downloads=True`. Building MMAU-Pro needs about 105 GB free while both the archive and the unpacked audio exist.

## Using an existing copy

If `<data_dir>/<Bench>` already exists, for example an MMAU-Pro snapshot you downloaded yourself, `ensure_bench` doesn't download anything. It checks the copy's content once, which for MMAU-Pro means reading all 56.7 GB. After that, a quick check of the manifest hash and file sizes is enough.
