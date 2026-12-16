"""Policy config smoke: valid configs load, empty or non-positive limits are rejected.

Run from the repo root: python -m tests.policy_config
"""

from __future__ import annotations

from pathlib import Path

from tws.policy import (
    FinalContinuationRequest,
    load_policy,
    register_final_continuation,
)


def rejected(data: dict) -> bool:
    try:
        load_policy(data)
    except (ValueError, TypeError):
        return True
    return False


def main() -> None:
    default = load_policy(Path(__file__).parents[1] / "tws" / "policy" / "default.yaml")
    assert default == load_policy() and default.first_segment == "speak_first"

    register_final_continuation("echo", lambda req: req.kept_answer[-4:])
    custom = load_policy({"first_segment": "think_first", "max_segment_tokens": 16, "final_continuation": "echo"})
    assert (custom.first_segment, custom.max_segment_tokens) == ("think_first", 16)
    from tws.policy.config import FINAL_CONTINUATIONS

    hook = FINAL_CONTINUATIONS[custom.final_continuation]
    assert hook(FinalContinuationRequest(1, "思考", "已经说过的话", 32)) == "说过的话"

    for bad in (
        {"max_think_tokens": 0},
        {"max_continuation_tokens": -5},
        {"max_segment_tokens": None},
        {"think_first_tokens": 1.5},
        {"max_think_tokens": True},
        {"first_segment": "both"},
        {"final_continuation": "missing"},
        {"max_tokens": 10},
    ):
        assert rejected(bad), bad
    print("policy config smoke: ok", default)


if __name__ == "__main__":
    main()
