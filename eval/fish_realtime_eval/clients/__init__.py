"""Model clients. ``make_client(section)`` turns a model config's ``client`` section into
``infer(items, on_item_complete)``.

* ``openai_chat``: an OpenAI-compatible chat server (vLLM, vLLM-Omni, SGLang) or one of our gateways.
* ``fish_realtime``: Fish Audio's realtime API (``wss://api.fish.audio/v1/realtime``).
* ``moss_live``: MOSS-Live's realtime API, optionally with client delegation.
* ``higgs_realtime``: Higgs Realtime's API, in offline (whole clip, then a reply) or real-time mode.
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Callable, Dict, List, Optional

from fish_realtime_eval.items import Item

Infer = Callable[[List[Item], Optional[Callable[[Item], None]]], None]


def _options(config_class: type, section: Dict[str, Any]) -> Dict[str, Any]:
    names = {f.name for f in fields(config_class)}
    unknown = sorted(set(section) - names - {"type"})
    if unknown:
        raise ValueError(f"unknown {config_class.__name__} option(s): {unknown}")
    types = {f.name: str(f.type) for f in fields(config_class)}
    return {k: _coerce(v, types[k]) for k, v in section.items() if k in names}


def _coerce(value: Any, annotation: str) -> Any:
    """An option filled in from the environment arrives as a string: convert it to the option's type."""
    if not isinstance(value, str):
        return value
    annotation = annotation.replace("typing.", "").replace("<class '", "").replace("'>", "")
    if annotation in ("bool", "Optional[bool]"):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
    elif annotation in ("int", "Optional[int]"):
        try:
            return int(value)
        except ValueError:
            pass
    elif annotation in ("float", "Optional[float]"):
        try:
            return float(value)
        except ValueError:
            pass
    return value


def make_client(section: Dict[str, Any]) -> Infer:
    kind = section.get("type")
    if kind == "openai_chat":
        from fish_realtime_eval.clients.openai_chat import VllmAudioConfig, infer_with_vllm

        config = VllmAudioConfig(**_options(VllmAudioConfig, section))
        return lambda items, done=None: infer_with_vllm(items, config, on_item_complete=done)
    if kind == "fish_realtime":
        from fish_realtime_eval.clients.fish_realtime import FishRealtimeConfig, infer_with_fish_realtime

        config = FishRealtimeConfig(**_options(FishRealtimeConfig, section))
        return lambda items, done=None: infer_with_fish_realtime(items, config, on_item_complete=done)
    if kind == "moss_live":
        from fish_realtime_eval.clients.moss_live import MossLiveConfig, infer_with_moss_live

        config = MossLiveConfig(**_options(MossLiveConfig, section))
        return lambda items, done=None: infer_with_moss_live(items, config, on_item_complete=done)
    if kind == "higgs_realtime":
        from fish_realtime_eval.clients.higgs_realtime import HiggsRealtimeConfig, infer_with_higgs_realtime

        config = HiggsRealtimeConfig(**_options(HiggsRealtimeConfig, section))
        return lambda items, done=None: infer_with_higgs_realtime(items, config, on_item_complete=done)
    raise ValueError(f"unknown client type {kind!r}")
