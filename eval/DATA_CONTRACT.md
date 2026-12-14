# Data contract

Each benchmark reads one local directory. Every path inside a manifest is relative to that directory. Nothing is downloaded at run time: `data_prep/` builds these directories from the public releases.

| Bench | Recipe `data_root` (default) | Manifest | Items |
|---|---|---|---|
| MMAU test-mini | `./data/MMAU` | `mmau-test-mini.jsonl` | 1,000 |
| MMSU | `./data/MMSU` | `mmsu-train.jsonl` | 5,000 |
| MMAR | `./data/MMAR` | `mmar-test.jsonl` | 1,000 |
| Audio MultiChallenge | `./data/audiomc` | `audiomc_v3.jsonl` | 452 |
| Big Bench Audio | `./data/big_bench_audio` | `big_bench_audio_v3.jsonl` | 1,000 |
| MMAU-Pro | `./data/MMAU-Pro` (or `$MMAU_PRO_DATA`) | `test.parquet` | 5,305 |

Fields the code reads (other fields are kept but ignored):

- **MMAU** (`fish_realtime_eval/benches.py`): `id`, `audio_path` (`audios/<id>.wav`), `question`, `choices` (list of str), `answer` (the correct choice text). Optional: `task`, `category`, `sub_category`, `difficulty`.
- **MMSU** (`mmsu.py`): `id`, `audio_path`, `question`, `choices` (4 slots; an empty slot stays `""`), `answer_gt`. Optional: `task_name`, `category`, `sub_category`, `sub_sub_category`, `linguistics_sub_discipline`.
  - Audio must be standard PCM WAV. Some clips in the release are MP3 or FLAC data inside a `.wav` file; re-encode those to PCM WAV under the same name.
- **MMAR** (`mmar.py`): `id`, `audio_path`, `question`, `choices` (empty strings are dropped), `answer`. Optional: `modality`, `category`, `sub_category` (or `sub-category`), `language`, `source`.
- **Audio MultiChallenge** (`audiomc.py`, swift v3 format): `id`, `source_dataset: "audiomc"`, `data_type: "voice"`.
  - `turns[0]` = the final user turn: `{role: "user", content: <transcript>, audio_path: "audio/<id>_user_<n>.wav"}`.
  - `metadata`:
    - `axis`
    - `pass_criteria` (the rubric text)
    - `conversation`: list of `{role, content, audio_path?}` for every earlier turn; user turns carry `audio_path`, assistant turns are text.
- **Big Bench Audio** (`big_bench_audio.py`, swift v3): `id` (e.g. `formal_fallacies_0`), `source_dataset: "big_bench_audio"`, `data_type: "voice"`.
  - `turns[0] = {role: "user", content: "", audio_path: "audio/question_<n>.mp3"}`.
  - `metadata`: `id`, `reference`, `category`, `official_answer`, `transcript`.
  - The runner asks every item three times (`<id>__official_run_<k>`).
- **MMAU-Pro** (`mmau_pro.py`): the released `test.parquet` of `gamma-lab-umd/MMAU-Pro` at revision `b8516c21`, unchanged (sha256 `6a0d3d5ded7ea0ced0aa73365a75804a9eeec19db00216890b2349975d097c97`).
  - Its `audio_path` entries (`data/<file>`) resolve under the same directory.
  - Multi-clip items are joined at run time into `concat/` (2 s of silence between clips).
