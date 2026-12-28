"""Public HuggingFace dataset preparation and unified loader for TWS Suite v2 benchmarks.

Downloads and caches all 6 public audio benchmarks directly from their pinned HuggingFace
repositories (plus official BIG-Bench-Hard transcripts for Big-Bench Audio judge reference),
or loads an already-prepared local manifest JSON.
"""

from __future__ import annotations

import json
import os
import re
import tarfile
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tws.model.audio import load_audio

# Pinned public HuggingFace / GitHub dataset revisions (zero private paths or credentials).
BBA_REPO = ("ArtificialAnalysis/big_bench_audio", "af7bb9c25b015792583ca4da3ee27ec62cb79fe6")
BBH_URL = (
    "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/"
    "9ee07bd481feebf959a6b59d61ea57bdcf30964d/bbh/{task}.json"
)
AUDIOMC_REPO = ("ScaleAI/audiomc", "90ea11040fd05f41cf433b90f97ada45d847c500", "data/test-00000-of-00001.parquet")
MMAR_REPO = ("BoJack/MMAR", "3bd051123480e80d273ae9e8e9f1653f49010ac7")
VOICEBENCH_REPO = ("hlt-lab/voicebench", "b02edcef1330480be3a11bd6f7434ac32f05ad08")

SUITE_GROUPS: dict[str, str] = {
    "big_bench_audio": "heavy_reasoning",
    "mmar": "heavy_reasoning",
    "audiomc": "constraint_dialogue",
    "voicebench_alpacaeval": "fast_direct_qa",
    "voicebench_commoneval": "fast_direct_qa",
    "voicebench_openbookqa": "fast_direct_qa",
}


@dataclass
class BenchItem:
    item_id: str
    suite: str
    group: str
    lang: str
    audio_path: str | None
    prompt_text: str
    history_turns: list[dict[str, Any]] = field(default_factory=list)
    gold: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")[:180] or "item"


def load_audio_16k(path: str | Path) -> np.ndarray:
    """Decode any audio file (wav/flac/mp3/ogg) to 16 kHz mono float32 ndarray."""
    return load_audio(path).numpy().astype(np.float32, copy=False)


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")  # shards preparing at once never share a temp file
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _hf_download(repo: str, revision: str, filename: str, cache_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, revision=revision, filename=filename,
                                repo_type="dataset", cache_dir=str(cache_dir)))


def _parquet_rows(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    out: list[dict[str, Any]] = []
    for g in range(pf.num_row_groups):
        out.extend(pf.read_row_group(g).to_pylist())
    return out


def _pass_criteria(rubric_json: str) -> tuple[str, list[str]]:
    items = [str(x).strip() for x in json.loads(rubric_json) if str(x).strip()]
    if len(items) <= 1:
        return (items[0] if items else ""), items
    lines = "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1))
    return f"The response must satisfy ALL of the following criteria:\n{lines}", items


def _prepare_bba(out: Path, dl: Path) -> Path:
    jpath = out / "big_bench_audio.jsonl"
    if jpath.is_file():
        return jpath
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(repo_id=BBA_REPO[0], revision=BBA_REPO[1], repo_type="dataset",
                                  allow_patterns=["metadata.jsonl", "data/question_*.mp3"], cache_dir=str(dl)))
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    bbh: dict[str, list[dict[str, Any]]] = {}
    records: list[dict[str, Any]] = []
    seen: Counter[str] = Counter()
    for line in (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = row["category"]
        if task not in bbh:
            dst = dl / "bbh" / f"{task}.json"
            if not dst.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(BBH_URL.format(task=task), str(dst))
            bbh[task] = json.loads(dst.read_text(encoding="utf-8"))["examples"]
        ex = bbh[task][seen[task]]
        seen[task] += 1
        fname = Path(row["file_name"]).name
        (audio_dir / fname).write_bytes((root / row["file_name"]).read_bytes())
        item_id = f"{task}_{row['id']}"
        records.append({
            "id": item_id,
            "turns": [{"turn_index": 0, "role": "user", "content": "", "audio_path": f"audio/{fname}"}],
            "metadata": {"id": item_id, "reference": row["official_answer"], "category": task,
                         "official_answer": row["official_answer"], "transcript": ex["input"]},
        })
    _write_jsonl(jpath, records)
    return jpath


def _prepare_audiomc(out: Path, dl: Path) -> Path:
    jpath = out / "audiomc.jsonl"
    if jpath.is_file():
        return jpath
    pq_path = _hf_download(*AUDIOMC_REPO, dl)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for row in _parquet_rows(pq_path):
        item_id, conv, last_user = str(row["id"]), [], None
        for k in range(1, 9):
            text, aud = row.get(f"user_turn_{k}_transcript"), row.get(f"user_turn_{k}_audio")
            if text is None and aud is None:
                break
            rel = f"audio/{item_id}_user_{k}.wav"
            (out / rel).write_bytes(aud["bytes"])
            conv.append({"role": "user", "content": text or "", "audio_path": rel})
            last_user = {"turn_index": 0, "role": "user", "content": text or "", "audio_path": rel}
            reply = row.get(f"assistant_turn_{k}_transcript")
            if reply is not None:
                conv.append({"role": "assistant", "content": reply})
        if last_user is None:
            continue
        pc, rubrics = _pass_criteria(row["rubric"])
        records.append({
            "id": item_id, "turns": [last_user],
            "metadata": {"axis": row.get("axis", ""), "pass_criteria": pc, "rubrics": rubrics, "conversation": conv},
        })
    _write_jsonl(jpath, records)
    return jpath


def _prepare_mmar(out: Path, dl: Path) -> Path:
    jpath = out / "mmar-test.jsonl"
    if jpath.is_file():
        return jpath
    meta = json.loads(_hf_download(MMAR_REPO[0], MMAR_REPO[1], "MMAR-meta.json", dl).read_text(encoding="utf-8"))
    tar_path = _hf_download(MMAR_REPO[0], MMAR_REPO[1], "mmar-audio.tar.gz", dl)
    audio_dir = out / "audios"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records = [{
        "id": row["id"], "question": row["question"],
        "choices": [c for c in row["choices"] if isinstance(c, str) and c.strip()],
        "answer": row["answer"], "audio_path": "audios/" + Path(row["audio_path"]).name,
        "category": row.get("category", ""), "modality": row.get("modality", ""),
    } for row in meta]
    wanted = {Path(r["audio_path"]).name for r in records}
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if member.isfile() and member.name.startswith("audio/") and name in wanted:
                with tar.extractfile(member) as src:
                    (audio_dir / name).write_bytes(src.read())
    _write_jsonl(jpath, records)
    return jpath


def _prepare_voicebench(subset: str, out: Path, dl: Path) -> Path:
    jpath = out / f"{subset}.jsonl"
    if jpath.is_file():
        return jpath
    pq_path = _hf_download(VOICEBENCH_REPO[0], VOICEBENCH_REPO[1], f"{subset}/test-00000-of-00001.parquet", dl)
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(_parquet_rows(pq_path)):
        aud = row["audio"]
        raw_bytes = aud["bytes"] if isinstance(aud, dict) else aud
        rel = f"audio/{subset}_{idx:04d}.wav"
        (out / rel).write_bytes(raw_bytes)
        records.append({
            "id": f"vb_{subset}_{idx:04d}",
            "subset": f"voicebench_{subset}",
            "audio_path": rel,
            "prompt": str(row.get("prompt") or ""),
            "reference": str(row.get("reference") or ""),
        })
    _write_jsonl(jpath, records)
    return jpath


def prepare_public_suite(cache_dir: str | Path, suites: Sequence[str]) -> Path:
    """Download/extract requested public HuggingFace benchmarks into ``cache_dir`` and write a manifest JSON."""
    root = Path(cache_dir)
    dl = root / "hf_downloads"
    dl.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[dict[str, Any]]] = {}
    for suite in suites:
        sdir = root / suite
        if suite == "big_bench_audio":
            jp = _prepare_bba(sdir, dl)
        elif suite == "audiomc":
            jp = _prepare_audiomc(sdir, dl)
        elif suite == "mmar":
            jp = _prepare_mmar(sdir, dl)
        elif suite.startswith("voicebench_"):
            jp = _prepare_voicebench(suite.removeprefix("voicebench_"), sdir, dl)
        else:
            raise ValueError(f"unsupported public suite {suite!r}")
        groups.setdefault(SUITE_GROUPS.get(suite, "other"), []).append({
            "name": suite, "jsonl": str(jp), "audio_base": str(sdir),
        })
    manifest_path = root / "public_suite_manifest.json"
    tmp = manifest_path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"version": "tws_public_suite_v2", "groups": groups}, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)
    return manifest_path


def _resolve(base: Path, rel: str | None) -> str | None:
    if not rel:
        return None
    p = Path(rel)
    return str(p if p.is_absolute() else (base / p))


def load_public_suite(manifest_path: str | Path, suites: Sequence[str] | None = None) -> list[BenchItem]:
    """Load normalized ``BenchItem`` records from a manifest JSON (prepared via ``prepare_public_suite``)."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    wanted = set(suites) if suites else None
    out: list[BenchItem] = []
    for group_name, entries in manifest.get("groups", {}).items():
        for ds in entries:
            name = ds["name"]
            if wanted is not None and name not in wanted:
                continue
            jpath, abase = Path(ds["jsonl"]), Path(ds["audio_base"])
            for line in jpath.open(encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                if name == "audiomc":
                    conv = [{
                        "role": t.get("role", "user"),
                        "content": t.get("content", ""),
                        "audio_path": _resolve(abase, t.get("audio_path")),
                    } for t in obj.get("metadata", {}).get("conversation", [])]
                    last_t = (obj.get("turns") or [{}])[0]
                    meta = obj.get("metadata", {})
                    out.append(BenchItem(
                        item_id=str(obj["id"]), suite=name, group=group_name, lang="en",
                        audio_path=_resolve(abase, last_t.get("audio_path")), prompt_text="",
                        history_turns=conv, gold=meta.get("rubrics") or meta.get("pass_criteria"), metadata=meta,
                    ))
                elif name == "mmar":
                    choices = [str(c) for c in (obj.get("choices") or []) if isinstance(c, str) and c.strip()]
                    q = str(obj.get("question") or "").strip()
                    prompt = (
                        f"{q}\n\nChoice: \n" + "".join(f"{c}\n" for c in choices) + "\n"
                        f"Choose a choices from the given {len(choices)} choices. "
                        "Do not provide any additional explanations or content. "
                        "Output must match exactly one of the listed choices."
                    ) if choices else q
                    out.append(BenchItem(
                        item_id=str(obj["id"]), suite=name, group=group_name, lang="en",
                        audio_path=_resolve(abase, obj.get("audio_path")), prompt_text=prompt,
                        gold=obj.get("answer"), metadata={k: v for k, v in obj.items() if k not in ("id", "audio_path")},
                    ))
                elif name.startswith("voicebench_"):
                    out.append(BenchItem(
                        item_id=str(obj["id"]), suite=name, group=group_name, lang="en",
                        audio_path=_resolve(abase, obj.get("audio_path")), prompt_text="",
                        gold=obj.get("reference") or obj.get("prompt"), metadata=obj,
                    ))
                else:
                    t0 = (obj.get("turns") or [{}])[0]
                    meta = obj.get("metadata", {})
                    gold = meta.get("reference") or meta.get("answer") or meta.get("official_answer")
                    out.append(BenchItem(
                        item_id=str(obj["id"]), suite=name, group=group_name, lang="en",
                        audio_path=_resolve(abase, t0.get("audio_path")), prompt_text=str(t0.get("content") or ""),
                        gold=gold, metadata=meta,
                    ))
    return out


def load_items_by_suite(manifest_path: str | Path, suites: Sequence[str], limit_per_suite: int = 0) -> dict[str, list[BenchItem]]:
    """The items of each of ``suites``, the first ``limit_per_suite`` of them when it is positive.
    The runner and the scorer both select items here. A suite the manifest lacks stops the command."""
    by_suite: dict[str, list[BenchItem]] = {}
    for it in load_public_suite(manifest_path, suites=suites):
        by_suite.setdefault(it.suite, []).append(it)
    absent = [s for s in suites if not by_suite.get(s)]
    if absent:  # an empty entry would read as a suite with nothing missing
        raise SystemExit(f"{manifest_path}: the manifest holds no items for {', '.join(absent)}; "
                         "give --suites only suites it holds.")
    if limit_per_suite > 0:
        by_suite = {s: v[:limit_per_suite] for s, v in by_suite.items()}
    return by_suite
