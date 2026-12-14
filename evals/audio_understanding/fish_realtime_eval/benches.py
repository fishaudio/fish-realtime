"""The six benchmarks: items, prompts and the fields scoring reads.

Each benchmark reads one directory under the data root (see DATA_CONTRACT.md). Prompts follow each benchmark's
released protocol and are identical for every model:

* MMAU test-mini, MMAR: the question, the choices one per line, and an instruction to answer with one listed
  choice (MMAU's released scorer matches the full choice text; a bare letter is never correct).
* MMSU: the released prompt (instruction, "Question:", "A. ..." lines); the answer is the option letter.
* Audio MultiChallenge: the conversation replayed turn by turn, user turns as audio (transcripts withheld),
  assistant turns as text; the model writes the next assistant turn.
* Big Bench Audio: the spoken question only, no text; every item is asked three times.
* MMAU-Pro: closed items in MMAU's choice prompt, open and instruction-following items as the bare question.
  Items with several clips are joined with 2 s of silence and the prompt says so (the paper's fallback for
  single-stream models), or sent as one audio part per clip (``multi_audio: parts``).
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

from fish_realtime_eval.items import Item, read_jsonl

BENCHES = ("big_bench_audio", "audiomc", "mmau", "mmar", "mmsu", "mmau_pro")
DIRS = {"mmau": "MMAU", "mmsu": "MMSU", "mmar": "MMAR", "audiomc": "audiomc", "big_bench_audio": "big_bench_audio",
        "mmau_pro": "MMAU-Pro"}
LABELS = {"big_bench_audio": "BBA", "audiomc": "AudioMC", "mmau": "MMAU test-mini", "mmar": "MMAR", "mmsu": "MMSU",
          "mmau_pro": "MMAU-Pro"}
BBA_RUNS = 3  # Artificial Analysis averages three full runs

# gamma-lab-umd/MMAU-Pro b8516c21 test.parquet
MMAU_PRO_SHA256 = "6a0d3d5ded7ea0ced0aa73365a75804a9eeec19db00216890b2349975d097c97"
MMAU_PRO_OPEN, MMAU_PRO_AIF = "open", "instruction following"
# The paper says a concatenation is mentioned in the prompt but not how; this wording is ours.
CONCAT_NOTE = ("The audio consists of {count} separate audio clips played one after another, "
               "in order, with {gap:g} seconds of silence between consecutive clips.")
CONCAT_GAP_S = 2.0

MMSU_INSTRUCTION = ("Choose the most suitable answer from options A, B, C, and D. "
                    "You must respond with only A, B, C, or D.")


def format_choice_prompt(question: str, choices: List[str]) -> str:
    """MMAU/MMAR: the full choice text must be the answer (the released MMAU-adapter prompt)."""
    choice_block = "".join(f"{choice}\n" for choice in choices)
    return (f"{question}\n\nChoice: \n{choice_block}\n"
            f"Choose a choices from the given {len(choices)} choices. "
            "Do not provide any additional explanations or content. "
            "Output must match exactly one of the listed choices.")


def format_mmsu_prompt(question: str, choices: List[str]) -> str:
    padded = (choices + [""] * 4)[:4]
    lines = "\n".join(f"{'ABCD'[i]}. {choice}" for i, choice in enumerate(padded))
    return f"{MMSU_INSTRUCTION}\n\nQuestion: {question}\n\n{lines}"


def _check_audio(bench: str, items: List[Item]) -> None:
    missing = [item.input_audio for item in items if not item.input_audio or not os.path.isfile(item.input_audio)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {bench} audio file(s) missing; first: {missing[0]}")


def _mmau(root: Path) -> List[Item]:
    items = []
    for s in read_jsonl(root / "mmau-test-mini.jsonl"):
        items.append(Item(key=s["id"], input_audio=os.path.join(str(root), s["audio_path"]),
                          prompt_text=format_choice_prompt(s["question"], s["choices"]), target_text=s["answer"],
                          metadata={"question": s["question"], "choices": s["choices"], "task": s.get("task", ""),
                                    "difficulty": s.get("difficulty", ""), "sub_category": s.get("sub_category", ""),
                                    "category": s.get("category", "")}))
    return items


def _mmar(root: Path) -> List[Item]:
    items = []
    for s in read_jsonl(root / "mmar-test.jsonl"):
        choices = [c for c in s["choices"] if isinstance(c, str) and c.strip()]
        items.append(Item(key=s["id"], lang=s.get("language") or "unknown",
                          input_audio=os.path.join(str(root), s["audio_path"]),
                          prompt_text=format_choice_prompt(s["question"], choices), target_text=s["answer"],
                          metadata={"question": s.get("question", ""), "choices": choices,
                                    "modality": s.get("modality", ""), "category": s.get("category", ""),
                                    "sub_category": s.get("sub_category") or s.get("sub-category", ""),
                                    "language": s.get("language") or "unknown", "source": s.get("source", "")}))
    return items


def _mmsu(root: Path) -> List[Item]:
    items = []
    for s in read_jsonl(root / "mmsu-train.jsonl"):
        # keep all four slots: an empty middle slot must not shift the answer letters
        choices = [c if isinstance(c, str) else "" for c in s["choices"][:4]]
        choices = (choices + [""] * 4)[:4]
        items.append(Item(key=s["id"], input_audio=os.path.join(str(root), s["audio_path"]),
                          prompt_text=format_mmsu_prompt(s["question"], choices), target_text=s["answer_gt"],
                          metadata={"id": s["id"], "question": s["question"], "choices": choices,
                                    "task": s.get("task_name", ""), "category": s.get("category", ""),
                                    "sub_category": s.get("sub_category", ""),
                                    "sub_sub_category": s.get("sub_sub_category", "")}))
    return items


def _swift(root: Path, filename: str, expected: int) -> List[Dict[str, Any]]:
    records = list(read_jsonl(root / filename))
    if len(records) != expected:
        raise ValueError(f"{root / filename}: expected {expected} items, found {len(records)}")
    return records


def _resolve(root: Path, path: str) -> str:
    return path if Path(path).is_absolute() else os.path.join(str(root), path)


def _audiomc(root: Path) -> List[Item]:
    items = []
    for record in _swift(root, "audiomc_v3.jsonl", 452):
        turn = record["turns"][0]
        meta = dict(record.get("metadata") or {})
        conversation = meta.get("conversation") if isinstance(meta.get("conversation"), list) else []
        turns = []
        for t in conversation:
            if not isinstance(t, dict) or not t.get("role"):
                continue
            if isinstance(t.get("audio_path"), str) and t["audio_path"]:
                turns.append({"role": str(t["role"]), "audio_path": _resolve(root, t["audio_path"])})
            elif t.get("content", ""):
                turns.append({"role": str(t["role"]), "text": str(t["content"])})
        meta["few_shot_turns"] = turns
        items.append(Item(key=str(record["id"]), input_audio=_resolve(root, turn["audio_path"]),
                          prompt_text=turn.get("content", ""), metadata=meta))
    missing = [t["audio_path"] for item in items for t in item.metadata["few_shot_turns"]
               if t.get("audio_path") and not Path(t["audio_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Audio MultiChallenge audio file(s) missing; first: {missing[0]}")
    return items


def _bba(root: Path) -> List[Item]:
    sources = []
    for record in _swift(root, "big_bench_audio_v3.jsonl", 1000):
        turn = record["turns"][0]
        sources.append((str(record["id"]), _resolve(root, turn["audio_path"]), turn.get("content", ""),
                        dict(record.get("metadata") or {})))
    items = []
    for run in range(1, BBA_RUNS + 1):  # three independent requests per item, run by run
        for key, audio, content, meta in sources:
            items.append(Item(key=f"{key}__official_run_{run}", input_audio=audio, prompt_text=content,
                              metadata={**meta, "official_item_key": key, "evaluation_run": run}))
    return items


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def mmau_pro_kind(category: str, choices: Optional[list]) -> str:
    if category == MMAU_PRO_OPEN:
        return "open"
    if category == MMAU_PRO_AIF:
        return "aif"
    # the released scorer keeps a closed row only if it has more than one choice
    return "closed" if choices is not None and len(choices) > 1 else "unscored"


def _mmau_pro(root: Path, multi_audio: str = "concat", open_answer_suffix: Optional[str] = None,
              concat_dir: Optional[Path] = None) -> List[Item]:
    import pyarrow.parquet as pq

    parquet = root / "test.parquet"
    if _sha256(parquet) != MMAU_PRO_SHA256:
        raise ValueError(f"{parquet} is not the released MMAU-Pro test.parquet (sha256 differs)")
    rows = pq.read_table(parquet).to_pylist()
    items = []
    for row in rows:
        audio = [str((root / path).resolve()) for path in row["audio_path"]]
        choices = None if row["choices"] is None else list(row["choices"])
        kind = mmau_pro_kind(row["category"], choices)
        question = row["question"]
        metadata = {"category": row["category"], "kind": kind, "question": question, "choices": choices,
                    "length_type": row.get("length_type"), "audio_paths": audio,
                    "mmau_pro_parquet": str(parquet.resolve())}
        prompt = format_choice_prompt(question, choices) if kind == "closed" else question
        if open_answer_suffix and row["category"] == MMAU_PRO_OPEN:
            prompt = f"{prompt.rstrip()} {open_answer_suffix}"
            metadata["open_answer_suffix"] = open_answer_suffix
        if len(audio) > 1:
            metadata["multi_audio"] = multi_audio
            if multi_audio == "parts":
                metadata["input_audios"] = list(audio)
        items.append(Item(key=row["id"], input_audio=audio[0], prompt_text=prompt,
                          target_text=None if row["answer"] is None else str(row["answer"]), metadata=metadata))
    missing = [p for item in items for p in item.metadata["audio_paths"] if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} MMAU-Pro audio file(s) missing; first: {missing[0]}")
    if multi_audio == "concat":
        from fish_realtime_eval.audio_concat import concat_clips

        multi = [item for item in items if len(item.metadata["audio_paths"]) > 1]
        out_dir = concat_dir or root / "concat"
        with ThreadPoolExecutor(8) as pool:
            joined = list(pool.map(lambda it: concat_clips(it.metadata["audio_paths"], out_dir, it.key,
                                                           CONCAT_GAP_S), multi))
        for item, path in zip(multi, joined):
            item.input_audio = path
            item.metadata["concat_gap_s"] = CONCAT_GAP_S
            note = CONCAT_NOTE.format(count=len(item.metadata["audio_paths"]), gap=CONCAT_GAP_S)
            item.prompt_text = f"{note}\n\n{item.prompt_text}"
            item.metadata["concat_note"] = note
    return items


def load_items(bench: str, data_dir: Path, options: Optional[Dict[str, Any]] = None) -> List[Item]:
    """The items of ``bench`` from ``data_dir/<bench dir>``. ``options`` (MMAU-Pro only): ``multi_audio``,
    ``open_answer_suffix``."""
    root = Path(data_dir) / DIRS[bench]
    options = options or {}
    if bench == "mmau":
        items = _mmau(root)
    elif bench == "mmar":
        items = _mmar(root)
    elif bench == "mmsu":
        items = _mmsu(root)
    elif bench == "audiomc":
        items = _audiomc(root)
    elif bench == "big_bench_audio":
        items = _bba(root)
    elif bench == "mmau_pro":
        return _mmau_pro(root, options.get("multi_audio", "concat"), options.get("open_answer_suffix"),
                         Path(options["concat_dir"]) if options.get("concat_dir") else None)
    else:
        raise ValueError(f"unknown benchmark {bench!r}; one of {BENCHES}")
    _check_audio(bench, items)
    return items
