"""Builders: public release -> the directory layout of DATA_CONTRACT.md (suite root).

Each builder writes the manifest and audio of one benchmark into ``out`` (an empty directory) from the
pinned sources in ``sources.py``, and returns a few counts for the log. The field mapping reproduces the
data the published results were measured on; checksums/<bench>.json.gz verifies the result.
"""

from __future__ import annotations

import json
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict

from . import sources as S
from ._common import DataError, fetch_hf, fetch_hf_pattern, fetch_url, write_jsonl, write_wav


def _parquet():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency of the package
        raise DataError("pyarrow is required to read the benchmark releases") from exc
    return pq


def _scalar(value):
    """A one-element list (a few MMAU metadata fields) becomes its element."""
    return value[0] if isinstance(value, list) and len(value) == 1 else value


_LETTER = re.compile(r"^\([A-Z]\) ")


def build_mmau(out: Path, downloads: Path) -> Dict[str, int]:
    """MMAU test-mini (1,000 items) from the authors' Hugging Face parquet.

    The parquet stores choices and answers as "(A) text"; the letter prefix is removed and leading spaces
    are dropped (4 items), which gives the authors' JSON release (github.com/Sakshi113/MMAU) text exactly.
    954 clips are WAV files kept as released; 46 are raw MP3 bytes, decoded to PCM WAV.
    """
    pq = _parquet()
    path = fetch_hf(S.MMAU_PARQUET, downloads)
    audio_dir = out / "audios"
    audio_dir.mkdir(parents=True)
    records, kinds = [], Counter()
    pf = pq.ParquetFile(path)
    for group in range(pf.num_row_groups):
        for row in pf.read_row_group(group).to_pylist():
            attrs = json.loads(row["other_attributes"])
            item_id = attrs["id"]
            kinds[write_wav(row["context"]["bytes"], audio_dir / f"{item_id}.wav")] += 1
            records.append({
                "id": item_id,
                "audio_path": f"audios/{item_id}.wav",
                "question": row["instruction"],
                "choices": [_LETTER.sub("", c, count=1).lstrip() for c in row["choices"]],
                "answer": _LETTER.sub("", row["answer"], count=1).lstrip(),
                "task": _scalar(attrs["task"]),
                "category": _scalar(attrs["category"]),
                "sub_category": _scalar(attrs["sub-category"]),
                "difficulty": _scalar(attrs["difficulty"]),
            })
    write_jsonl(out / "mmau-test-mini.jsonl", records)
    return {"items": len(records), **{f"audio_{k}": v for k, v in kinds.items()}}


def build_mmar(out: Path, downloads: Path) -> Dict[str, int]:
    """MMAR (1,000 items): MMAR-meta.json plus mmar-audio.tar.gz. Empty choice strings are dropped."""
    meta = json.loads(fetch_hf(S.MMAR_META, downloads).read_text(encoding="utf-8"))
    tar_path = fetch_hf(S.MMAR_AUDIO, downloads)
    audio_dir = out / "audios"
    audio_dir.mkdir(parents=True)
    records = []
    for row in meta:
        source = row["audio_path"]
        if not source.startswith("./audio/"):
            raise DataError(f"MMAR {row['id']}: unexpected audio_path {source!r}")
        records.append({
            "id": row["id"],
            "question": row["question"],
            "choices": [c for c in row["choices"] if isinstance(c, str) and c.strip()],
            "answer": row["answer"],
            "audio_path": "audios/" + source[len("./audio/"):],
            "modality": row["modality"],
            "category": row["category"],
            "sub_category": row["sub-category"],
            "language": row["language"],
            "source": row["source"],
        })
    wanted = {r["audio_path"][len("audios/"):] for r in records}
    extracted = 0
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if not member.isfile() or not member.name.startswith("audio/") or name not in wanted:
                continue
            with tar.extractfile(member) as src:
                (audio_dir / name).write_bytes(src.read())
            extracted += 1
    if extracted != len(wanted):
        raise DataError(f"MMAR: {len(wanted) - extracted} audio file(s) missing from {S.MMAR_AUDIO.path}")
    write_jsonl(out / "mmar-test.jsonl", records)
    return {"items": len(records), "audio": extracted}


def build_mmsu(out: Path, downloads: Path) -> Dict[str, int]:
    """MMSU (5,000 items) from the three parquet shards, in shard order.

    Choices are choice_a..choice_d with missing (null) options left out. 4,587 clips are WAV files kept as
    released; 413 are bare MP3 or FLAC bytes, decoded to PCM WAV (298 MP3, 115 FLAC).
    """
    pq = _parquet()
    audio_dir = out / "audios"
    audio_dir.mkdir(parents=True)
    records, kinds = [], Counter()
    for spec in S.MMSU_PARQUETS:
        pf = pq.ParquetFile(fetch_hf(spec, downloads))
        for group in range(pf.num_row_groups):
            for row in pf.read_row_group(group).to_pylist():
                item_id = row["id"]
                kinds[write_wav(row["audio"]["bytes"], audio_dir / f"{item_id}.wav")] += 1
                records.append({
                    "id": item_id,
                    "question": row["question"],
                    "choices": [c for c in (row["choice_a"], row["choice_b"], row["choice_c"], row["choice_d"])
                                if c is not None],
                    "answer_gt": row["answer_gt"],
                    "audio_path": f"audios/{item_id}.wav",
                    "task_name": row["task_name"],
                    "category": row["category"],
                    "sub_category": row["sub-category"],
                    "sub_sub_category": row["sub-sub-category"],
                    "linguistics_sub_discipline": row["linguistics_sub_discipline"],
                })
    write_jsonl(out / "mmsu-train.jsonl", records)
    return {"items": len(records), **{f"audio_{k}": v for k, v in kinds.items()}}


def _pass_criteria(rubric_json: str) -> str:
    items = [item.strip() for item in json.loads(rubric_json)]
    if len(items) == 1:
        return items[0]
    lines = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
    return f"The response must satisfy ALL of the following criteria:\n{lines}"


def build_audiomc(out: Path, downloads: Path) -> Dict[str, int]:
    """Audio MultiChallenge (452 dialogues): user turns as audio files, assistant turns as text.

    turns[0] is the final user turn; metadata.conversation lists every turn in order (user turns with their
    audio); the rubric items become pass_criteria (one item as is, several as a numbered ALL-of list).
    """
    pq = _parquet()
    pf = pq.ParquetFile(fetch_hf(S.AUDIOMC_PARQUET, downloads))
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True)
    records, clips = [], 0
    for group in range(pf.num_row_groups):
        for row in pf.read_row_group(group).to_pylist():
            item_id, conversation, last_user = row["id"], [], None
            for k in range(1, 9):
                text, audio = row.get(f"user_turn_{k}_transcript"), row.get(f"user_turn_{k}_audio")
                if text is None and audio is None:
                    break
                if text is None or audio is None:
                    raise DataError(f"AudioMC {item_id}: user turn {k} has audio or transcript only")
                rel = f"audio/{item_id}_user_{k}.wav"
                (out / rel).write_bytes(audio["bytes"])
                clips += 1
                conversation.append({"role": "user", "content": text, "audio_path": rel})
                last_user = {"turn_index": 0, "role": "user", "content": text, "audio_path": rel}
                reply = row.get(f"assistant_turn_{k}_transcript")
                if reply is not None:
                    conversation.append({"role": "assistant", "content": reply})
            if last_user is None:
                raise DataError(f"AudioMC {item_id}: no user turn")
            records.append({
                "id": item_id, "source_dataset": "audiomc", "data_type": "voice", "turns": [last_user],
                "metadata": {"axis": row["axis"], "pass_criteria": _pass_criteria(row["rubric"]),
                             "conversation": conversation},
            })
    write_jsonl(out / "audiomc_v3.jsonl", records)
    return {"items": len(records), "audio": clips}


def build_big_bench_audio(out: Path, downloads: Path) -> Dict[str, int]:
    """Big Bench Audio (1,000 items, MP3 as released) plus each question's BIG-Bench Hard text.

    Item i of a category is example i of that BIG-Bench Hard task (the release keeps the task order); its
    official answer must equal the BIG-Bench Hard target, which is checked.
    """
    root = fetch_hf_pattern(*S.BBA_REPO, ["metadata.jsonl", "data/question_*.mp3"], downloads)
    meta_path = root / "metadata.jsonl"
    from ._common import sha256_file
    if sha256_file(meta_path) != S.BBA_META.sha256:
        raise DataError("Big Bench Audio metadata.jsonl does not match the pinned sha256")
    bbh = {}
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True)
    records, seen = [], Counter()
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        task = row["category"]
        if task not in bbh:
            src = fetch_url(S.BBH_URL.format(commit=S.BBH_COMMIT, task=task), S.BBH_SHA256[task],
                            downloads / "BIG-Bench-Hard" / f"{task}.json")
            bbh[task] = json.loads(src.read_text(encoding="utf-8"))["examples"]
        example = bbh[task][seen[task]]
        seen[task] += 1
        if example["target"] != row["official_answer"]:
            raise DataError(f"Big Bench Audio {row['id']}: answer differs from BIG-Bench Hard {task}")
        file_name = row["file_name"]
        if not file_name.startswith("data/"):
            raise DataError(f"Big Bench Audio {row['id']}: unexpected file_name {file_name!r}")
        name = file_name[len("data/"):]
        (audio_dir / name).write_bytes((root / file_name).read_bytes())
        item_id = f"{task}_{row['id']}"
        records.append({
            "id": item_id, "source_dataset": "big_bench_audio", "data_type": "voice",
            "turns": [{"turn_index": 0, "role": "user", "content": "", "audio_path": f"audio/{name}"}],
            "metadata": {"id": item_id, "reference": row["official_answer"], "category": task,
                         "official_answer": row["official_answer"], "transcript": example["input"]},
        })
    write_jsonl(out / "big_bench_audio_v3.jsonl", records)
    return {"items": len(records), "audio": len(records)}


def build_mmau_pro(out: Path, downloads: Path) -> Dict[str, int]:
    """MMAU-Pro: the released test.parquet unchanged plus data/ unpacked from data.zip (47.5 GB download,
    56.7 GB unpacked; multi-clip items are joined at run time, not here)."""
    parquet = fetch_hf(S.MMAU_PRO_PARQUET, downloads)
    archive = fetch_hf(S.MMAU_PRO_ZIP, downloads)
    (out / "test.parquet").write_bytes(parquet.read_bytes())
    count = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = Path(info.filename)
            if name.parts[0] != "data" or ".." in name.parts or name.is_absolute():
                raise DataError(f"MMAU-Pro: unexpected member {info.filename!r} in data.zip")
            dest = out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, dest.open("wb") as dst:  # zipfile checks each member's CRC-32
                while block := src.read(1 << 20):
                    dst.write(block)
            count += 1
    return {"items": 5305, "audio": count}


BUILDERS = {
    "mmau": build_mmau,
    "mmar": build_mmar,
    "mmsu": build_mmsu,
    "audiomc": build_audiomc,
    "big_bench_audio": build_big_bench_audio,
    "mmau_pro": build_mmau_pro,
}
