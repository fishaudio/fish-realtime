"""Dual-stream settings: the shared policy (first segment, limits, final-continuation hook)
plus the knobs only this route has. Numbers are tunable defaults, not targets.

A YAML file (``default.yaml`` next to this module) holds both: keys of the shared
``PolicyConfig`` go to the policy, the rest to ``DualConfig``; unknown keys are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from tws.policy.config import PolicyConfig, load_policy

DEFAULT_YAML = Path(__file__).with_name("default.yaml")
THINK_MODES = ("always", "never", "auto")
JOINT_MODES = ("serial", "interleave", "batch")
# Engine-backed defaults (``model.openai_chat``): tuned for vLLM-Omni / SGLang-Omni (~300+ tok/s).
# The first substantive A call waits for a sentence boundary after 240 F tokens (capped at 320),
# allowing short questions to finish thinking before speaking while long reasoning turns start
# speaking early. Later calls while F thinks use 80 / 128 token pacing. With ATD drafts enabled,
# the first segment is prepared during an eager turn end and held until commit.
ENGINE = {"joint": "serial", "listen_ahead": False, "first_segment": "think_first", "draft_one_segment": True,
          "first_think_tokens": 240, "think_first_tokens": 320, "pace_tokens": 80, "pace_max_tokens": 128,
          "first_min_segment_tokens": 8, "min_segment_tokens": 16, "emit_min_chars": 8,
          "opener_max_tokens": 20, "opener_grace_tokens": 12, "content_gate": False}
# First-thought gates by name: (``first_think_tokens``, ``think_first_tokens``).
PACES = {"240/320": (240, 320), "120/160": (120, 160), "80/120": (80, 120)}

DEFAULT_SIMPLE_TURNS: tuple[str, ...] = (
    # Chinese
    "你好", "您好", "谢谢", "多谢", "再见", "拜拜", "好的", "好", "好啊", "好吧", "好的呀",
    "可以", "行", "行吧", "没问题", "没事", "没事儿", "算了", "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "噢",
    "对", "是的", "明白", "知道了", "收到", "哈哈", "喂", "喂喂", "在吗", "能听到吗", "听得到吗",
    "怎么了", "怎么回事", "怎么回事啊", "啥情况", "稍等", "等一下", "等等",
    # English
    "hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye", "ok", "okay", "yes", "yeah", "yep",
    "no", "nope", "sure", "got it", "gotcha", "sounds good", "alright", "all right", "no problem",
    "never mind", "wait", "hold on", "what happened", "can you hear me",
    # Japanese
    "こんにちは", "おはよう", "おはようございます", "こんばんは", "ありがとう", "ありがとうございます",
    "さようなら", "バイバイ", "はい", "うん", "了解", "わかりました", "オッケー", "大丈夫", "いいよ",
    "もしもし", "ちょっと待って", "どうしたの", "なるほど",
)


@dataclass(frozen=True)
class DualConfig:
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    tau_seconds: float = 1.2  # speak again once less than this much audio is left to play
    tau_auto: bool = True  # raise tau to the measured segment lead time (A decode + synthesis) + margin
    tau_margin: float = 0.3
    listen_ahead: bool = True  # encode and prefill the user's audio while they are speaking
    min_segment_tokens: int = 12  # a segment is cut at the first punctuation after this many tokens
    first_min_segment_tokens: int = 4  # the same, while the model has not said anything yet
    think_step_tokens: int = 4  # Formulation tokens per worker step
    # mind pacing (``dual.pace``): new F tokens before an A call, ending a sentence / at most
    first_think_tokens: int = 24  # the first substantive call (at most ``think_first_tokens``)
    pace_tokens: int = 16  # every later call while F thinks
    pace_max_tokens: int = 32
    draft_one_segment: bool = False  # while F thinks, a draft speaks one substantive segment, then waits for the commit
    content_gate: bool = False  # a call made while F thinks is held, then spoken only if a check finds it supported
    correct_said: bool = False  # take back what A said while F thought when F's finished thinking contradicts it
    gate_checks: int = 2  # how many of pace.CHECKS the gate asks, in order: 1 = only "does it tell the answer"
    max_pending_segments: int = 2  # segments sent to TTS whose audio has not all arrived yet
    emit_min_chars: int = 4  # a TTS chunk leaves once this many committed characters end at a clause mark
    joint: str = "batch"  # how F runs during an A call (``dual.joint``): serial | interleave | batch
    seconds_per_char: float = 0.2  # scheduling estimate for audio not synthesized yet
    think_mode: str = "auto"  # always | never | auto (rules below, no model call)
    simple_turns: tuple[str, ...] = DEFAULT_SIMPLE_TURNS
    opener_max_tokens: int = 20  # soft token target for dynamic speak_first opener (~MPS 20 text tokens)
    opener_grace_tokens: int = 12  # extra grace window after soft target to finish a safe sentence/clause boundary
    system_prompt: str = ""  # none: F sees no speaking rules; A gets them in its fork (``dual.pace``)
    temperature: float = 0.0
    f_temperature: float | None = None  # optional Formulation sampling temperature override (None -> temperature)
    a_temperature: float | None = None  # optional Articulation sampling temperature override (None -> temperature)
    top_p: float | None = None  # optional nucleus sampling top_p (None -> 1.0)
    seed: int | None = None  # optional reproducible seed forwarded to OpenAI-compatible serving
    hold_chars: int = 48  # spoken-text processor: longest text held for a closing delimiter

    def f_temp(self) -> float:
        return self.temperature if self.f_temperature is None else self.f_temperature

    def a_temp(self) -> float:
        return self.temperature if self.a_temperature is None else self.a_temperature

    def validate(self) -> "DualConfig":
        if self.think_mode not in THINK_MODES:
            raise ValueError(f"think_mode must be one of {THINK_MODES}, got {self.think_mode!r}")
        if self.joint not in JOINT_MODES:
            raise ValueError(f"joint must be one of {JOINT_MODES}, got {self.joint!r}")
        for name in ("temperature", "f_temperature", "a_temperature"):
            val = getattr(self, name)
            if val is not None and (isinstance(val, bool) or val < 0):
                raise ValueError(f"{name} must not be negative")
        if self.top_p is not None and (isinstance(self.top_p, bool) or not (0.0 < self.top_p <= 1.0)):
            raise ValueError("top_p must be in (0, 1]")
        if self.tau_seconds < 0 or self.tau_margin < 0:
            raise ValueError("tau_seconds and tau_margin must not be negative")
        if self.opener_grace_tokens < 0:
            raise ValueError("opener_grace_tokens must not be negative")
        if self.pace_tokens > self.pace_max_tokens or self.first_think_tokens > self.policy.think_first_tokens:
            raise ValueError("pace_tokens / first_think_tokens must not exceed pace_max_tokens / think_first_tokens")
        for name in ("min_segment_tokens", "first_min_segment_tokens", "think_step_tokens", "first_think_tokens",
                     "pace_tokens", "max_pending_segments", "emit_min_chars", "hold_chars", "opener_max_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        return self


def load_dual(source: str | Path | Mapping[str, Any] | None = DEFAULT_YAML, **overrides: Any) -> DualConfig:
    """Config from a YAML file or mapping (None: built-in defaults), then keyword overrides."""
    if source is None:
        data: dict[str, Any] = {}
    elif isinstance(source, Mapping):
        data = dict(source)
    else:
        data = yaml.safe_load(Path(source).read_text()) or {}
    data.update(overrides)
    policy_keys = {f.name for f in fields(PolicyConfig)}
    dual_keys = {f.name for f in fields(DualConfig)} - {"policy"}
    unknown = set(data) - policy_keys - dual_keys
    if unknown:
        raise ValueError(f"unknown dual-stream fields: {sorted(unknown)}")
    policy = load_policy({k: v for k, v in data.items() if k in policy_keys})
    dual = {k: tuple(v) if k == "simple_turns" else v for k, v in data.items() if k in dual_keys}
    return replace(DualConfig(policy=policy), **dual).validate()
