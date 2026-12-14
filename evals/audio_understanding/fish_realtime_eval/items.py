"""One benchmark request and its result, plus JSONL helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class ErrorInfo:
    type: str
    message: str
    retryable: bool = False
    http_status: Optional[int] = None
    detail: Optional[str] = None


@dataclass
class Item:
    """``prompt_text`` is the text that follows the audio; ``metadata`` carries what scoring needs and, after
    inference, what the client recorded (status, raw output, timings)."""

    key: str
    input_audio: Optional[str] = None
    prompt_text: Optional[str] = None
    target_text: Optional[str] = None
    hyp_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    lang: str = "en"
    task: str = "audio_qa"
    # kept for the clients' shared code paths; unused by these benchmarks
    input_text: Optional[str] = None
    target_audio: Optional[str] = None
    hyp_audio: Optional[str] = None

    def to_record(self) -> Dict[str, Any]:
        record = asdict(self)
        for unused in ("input_text", "target_audio", "hyp_audio"):
            if record[unused] is None:
                record.pop(unused)
        # a request that ended in an error is asked again on resume; anything else is the model's answer
        record["status"] = "error" if "error" in self.metadata else "ok"
        return record

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> "Item":
        names = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in record.items() if k in names})


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    """The JSON objects of a JSONL file; a line that is not one (e.g. cut off by a crash) is skipped."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict):
                yield record


def last_by_key(path: Path) -> Dict[str, Dict[str, Any]]:
    """The last record of every key (a resumed run appends; the last record is the answer)."""
    out: Dict[str, Dict[str, Any]] = {}
    if Path(path).exists():
        for record in read_jsonl(path):
            if record.get("key"):
                out[record["key"]] = record
    return out


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


