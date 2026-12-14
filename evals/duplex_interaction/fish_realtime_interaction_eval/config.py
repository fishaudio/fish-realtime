"""Model configs: one YAML file per form of Fish Audio under ``configs/``.

    name: Fish Audio Realtime1-Mini (API)   # a label; the table row is named after the Fish row of its part
    part: A | B                      # A: the open weights (printed after the published Realtime1-Mini-ATD row);
                                     # B: the hosted Realtime API (printed after the published API row)
    benches: [fdb_v1_0, fdb_v1_5, cekura]
    session_cap: 10                  # optional: at most this many sessions at once, over every FDB and Cekura
                                     # process on the machine (the hosted API's limit; a local server has none)
    fdb: {provider: fish, ...}       # how Full-Duplex-Bench audio reaches the model (fdb/realtime.py)
    cekura: {...}                    # Cekura turn-taking-bench provider settings (absent: not run on Cekura)

Strings may reference the environment as ``${VAR}`` or ``${VAR:-default}``. An unset variable without a default is an
error only when the value is used (``score --cache-only`` and ``report`` never need keys).

``run`` keeps two records in ``<out>/<setting>/``: ``config.yaml``, the file as given, and ``config.resolved.json``,
the ``fdb`` / ``cekura`` sections it ran with, environment expanded and every entry whose name contains "key", "token"
or "secret" left out. A later run (a resume) stops if either differs, e.g. when ``FISH_OPEN_URL`` now points
elsewhere.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

BENCHES = ("fdb_v1_0", "fdb_v1_5", "cekura")
_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
RESOLVED = "config.resolved.json"
_SECRET = re.compile("key|token|secret", re.IGNORECASE)
_KEYS = {"name", "part", "benches", "session_cap", "fdb", "cekura"}


class MissingEnv(KeyError):
    pass


def expand(value: Any) -> Any:
    """Replace ``${VAR}`` / ``${VAR:-default}`` in strings, recursively."""
    if isinstance(value, str):
        def sub(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            if default is not None:
                return default
            raise MissingEnv(f"environment variable {name} is not set")
        return _ENV.sub(sub, value)
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    return value


def load_model_config(path) -> Dict[str, Any]:
    """Read a config without expanding the environment (callers expand the section they use)."""
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError(f"{path}: not a model config")
    for key in ("name", "part", "benches"):
        if key not in config:
            raise ValueError(f"{path}: missing '{key}'")
    unknown_keys = sorted(set(config) - _KEYS, key=str)
    if unknown_keys:
        raise ValueError(f"{path}: unknown key(s) {unknown_keys}")
    if config["part"] not in ("A", "B"):
        raise ValueError(f"{path}: part must be A or B")
    unknown = set(config["benches"]) - set(BENCHES)
    if unknown:
        raise ValueError(f"{path}: unknown benches {sorted(unknown)}")
    cap = config.get("session_cap")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ValueError(f"{path}: session_cap must be a positive integer")
    return config


def _public(value: Any) -> Any:
    """value without the entries whose name contains key, token or secret (at any depth)."""
    if isinstance(value, dict):
        return {k: _public(v) for k, v in value.items() if not _SECRET.search(str(k))}
    if isinstance(value, list):
        return [_public(v) for v in value]
    return value


def resolved_sections(config: Dict[str, Any], sections: Iterable[str]) -> Dict[str, Any]:
    """The given sections of a config as a run uses them: secrets left out first, then the environment expanded."""
    return {s: expand(_public(config[s])) for s in sections if config.get(s)}


def _changes(old: Any, new: Any, where: str) -> List[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        return [c for k in sorted(set(old) | set(new), key=str)
                for c in _changes(old.get(k), new.get(k), f"{where}.{k}")]
    return [] if old == new else [f"{where}: {old!r} -> {new!r}"]


def check_resolved(setting_dir: Path, current: Dict[str, Any]) -> None:
    """Compare ``current`` (from resolved_sections) with ``<setting_dir>/config.resolved.json``: exit naming every
    setting that changed; otherwise save it, adding the sections a first run did not use."""
    path = Path(setting_dir) / RESOLVED
    current = json.loads(json.dumps(current, default=str))  # as it is saved (e.g. a YAML date becomes a string)
    saved = json.loads(path.read_text()) if path.exists() else {}
    changed = [c for s in current if s in saved for c in _changes(saved[s], current[s], s)]
    if changed:
        raise SystemExit(f"{path}: this run would use other settings than the results in {path.parent} were made "
                         f"with ({'; '.join(changed)}): restore them or use another --out")
    merged = {**saved, **current}
    if merged != saved or not path.exists():
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, indent=1, ensure_ascii=False) + "\n")
        tmp.replace(path)
