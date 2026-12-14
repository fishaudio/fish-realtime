# Data contract

Each benchmark reads one local directory, built by `ensure_bench` (`fish_realtime_interaction_eval/data/`) from the
public releases and checked against `fish_realtime_interaction_eval/data/checksums/<bench>.json.gz`. Paths below are
relative to that directory.

## Inputs

| Bench | Directory (default) | Subset | Items | Files per item |
|---|---|---|---|---|
| FDB v1.0 | `./data/fdb_v1_0` | `synthetic_pause_handling` | 137 | `input.wav`, `pause.json`, `transcription.json` |
| | | `candor_pause_handling` (gated) | 216 | `input.wav`, `pause.json`, `transcription.json` |
| | | `icc_backchannel` | 55 | `input.wav`, `transcription.json` |
| | | `candor_turn_taking` (gated) | 119 | `input.wav`, `turn_taking.json` |
| | | `synthetic_user_interruption` | 200 | `input.wav`, `context.wav`, `interrupt.wav`, `interrupt.json` |
| FDB v1.5 | `./data/fdb_v1_5` | `user_interruption` | 200 | `input.wav`, `clean_input.wav`, `input.json`, `clean_input.json`, `context.wav`, `metadata.json`, `interrupt.wav` |
| | | `user_backchannel` | 98 | the same, with `backchannel.wav` |
| | | `talking_to_other` | 100 | the same, with `current_turn.wav` |
| | | `background_speech` | 100 | the same, with `background.wav` |
| Cekura | `./data/cekura` | the Hugging Face dataset as released | Track 1 uses the 24 end-of-turn calls | `public-00000-of-00001.parquet` (call audio), `ground_truth.json`, `manifest.json`, `specs/`, … |

Items live in `<subset>/<id>/`. A few subset-level files from the releases are kept as they are (for example
`icc_backchannel/aggregated_all_data.json`). The official v1.5 README lists 99 backchannel items; the release has 98.

## What each step writes

Results go to `<out>/<setting>/`, where `<setting>` is the config's file name. `run` copies the config to
`<out>/<setting>/config.yaml` and writes `<out>/<setting>/config.resolved.json`: the config's `fdb` and `cekura`
sections as the run used them, with environment variables expanded, and without any entry whose name contains `key`,
`token` or `secret`. A later run stops if either file
differs from what it would write, and names the setting that changed. A section the first run did not use (for
example `cekura` after an FDB-only run) is added when a later run first uses it.

**FDB.** `<out>/<setting>/fdb/<version>/<subset>/<id>/` holds symlinks to the item's files listed in the checksum file
(the table above; nothing else from the data directory, so outputs written next to the inputs never reach a run),
plus:

| File | Written by | Content |
|---|---|---|
| `output.wav` | `run` | The model's speech on the input's timeline, mono. v1.5 items also get `clean_output.wav` from `clean_input.wav`. |
| `infer_meta.json` | `run` | Session settings echoed by the server, events, interruptions, errors. v1.5 items also get `clean_infer_meta.json` for the `clean_input.wav` session. A v1.5 item where either session's reply failed on the server side (for example quota) is left out of the v1.5 numbers. |
| `output.json` | `score` | Parakeet word timestamps (`clean_output.json` for v1.5) |
| `rating.json` | `score` | v1.0 interruption: the judge's verdict, kept as the cache for `--cache-only` |
| `content_tag.json`, `latency_intervals.json`, `general_split.json` | `score` | v1.5: the behaviour judge's label, the overlap timing, speech features |

`score` writes the collected numbers to `<out>/<setting>/fdb/scores.json` (`{"run", "v1_0", "v1_5"}`).
`score --bench fdb_v1_0` (or `fdb_v1_5`) scores that version only: it runs no step of the other, and the other's entry
in an existing `scores.json` is kept as it is (empty if there is none). Without `--bench`, every benchmark of the config
is scored.

**Cekura.** `<out>/<setting>/cekura/t1/` is the harness's own run directory (`run.json`, `events.jsonl`,
`predictions-tb_public.json`, `report.json`, `artifacts/`). `score` reads the scorecard in `report.json` and writes
`<out>/<setting>/cekura/scores.json` (`{"t1": {...}}`).

**Report.** `report --out <out>` reads `<out>/<setting>/config.yaml`, `fdb/scores.json` and `cekura/scores.json` of
every setting. A setting whose `config.yaml` is not a config of this package is skipped with a warning.
