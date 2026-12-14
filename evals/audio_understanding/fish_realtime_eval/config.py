"""Model configs: one YAML file per model setting under ``configs/``.

    name: MiniCPM-o 4.5            # the model's row in the tables
    setting: minicpmo45_offline_greedy  # informational; the setting id is the file name
    table: offline | duplex         # which table the setting belongs to
    weights: open | commercial      # the O / C mark
    delegation: false               # duplex only: the model's official delegation mode
    spoken_choice_rule: false       # read options named inside spoken sentences (Moshi-family models only)
    mmau_pro: {multi_audio: concat, open_answer_suffix: null}
    size_group: similar | larger    # offline only: Table 1's group
    highlight: false                # duplex only: listed first, in bold
    in_tables: true                 # false: scored and reported, but not a table row
    choice_headline: post           # judge: MMAU and MMAR graded by the LLM judge (the technical report's protocol)
    final_errors: <regex>           # errors kept as final answers on resume (default in runner.py)
    client: {type: openai_chat | fish_realtime | moss_live | higgs_realtime, ...}

Strings may reference the environment as ``${VAR}`` or ``${VAR:-default}``; an unset variable without a default
is an error when the client starts, not when the file is read (``report`` never needs keys).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class MissingEnv(KeyError):
    pass


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def sub(match: re.Match) -> str:
            name, default = match.group(1), match.group(2)
            value = os.environ.get(name)
            if value is not None and (value or default is None):  # ${VAR:-d}: an empty VAR takes the default
                return value
            if default is not None:
                return default
            raise MissingEnv(f"environment variable {name} is not set")
        return _ENV.sub(sub, value)  # strings stay strings; clients coerce by each option's type
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_model_config(path: Path) -> Dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text())
    for field in ("name", "setting", "table", "client"):
        if field not in config:
            raise ValueError(f"{path}: missing '{field}'")
    if config["table"] not in ("offline", "duplex"):
        raise ValueError(f"{path}: table must be offline or duplex")
    config.setdefault("weights", "open")
    config.setdefault("delegation", False)
    config.setdefault("spoken_choice_rule", False)
    config.setdefault("mmau_pro", {})
    config["path"] = str(path)
    return config


def client_section(config: Dict[str, Any]) -> Dict[str, Any]:
    """The client settings with the environment filled in."""
    return _expand(dict(config["client"]))
