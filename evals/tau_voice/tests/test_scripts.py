"""What the scripts do on their own, without tau2-bench:  cd evals/tau_voice && python -m pytest tests"""

import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import patches  # noqa: E402
import score  # noqa: E402
import tau_voice  # noqa: E402


@pytest.mark.parametrize("review_url, review_key, expected", [
    ("", "", ("https://main/v1", "main-key")),                       # the reviewer goes the way of the others
    ("https://other/v1", "other-key", ("https://other/v1", "other-key")),
    ("https://other/v1", "", ("https://other/v1", "none")),          # never the main key to another address
])
def test_a_key_goes_to_its_own_api_only(monkeypatch, review_url, review_key, expected):
    for name, value in (("LLM_BASE_URL", "https://main/v1"), ("LLM_API_KEY", "main-key"), ("REVIEW_BASE_URL", review_url),
                        ("REVIEW_API_KEY", review_key)):
        monkeypatch.setenv(name, value)
    assert patches._routes() == {"main": ("https://main/v1", "main-key"), "review": expected}


def test_example_has_no_key_in_it():
    lines = (Path(__file__).parents[1] / "config.env.example").read_text().splitlines()
    keys = [line for line in lines if not line.startswith("#") and "KEY=" in line]
    assert len(keys) == 4 and all(line.endswith("=") for line in keys)


def test_score_counts_the_call_that_was_made_again(tmp_path, capsys):
    calls = tmp_path / "tau/en-airline/simulations"
    calls.mkdir(parents=True)

    def save(name, task, reward, reason="user_stop"):
        path = calls / f"{name}.json"
        path.write_text(json.dumps({"task_id": task, "trial": 0, "termination_reason": reason,
                                    "reward_info": None if reward is None else {"reward": reward}}))
        os.utime(path, (time.time() + len(os.listdir(calls)),) * 2)
    for task in range(50):
        save(f"a{task}", task, 1.0 if task < 30 else 0.5)            # a part of the reward is not a pass
    save("b7", 7, None, "infrastructure_error")                      # fails after a good call: the good one counts
    score.main("2.0", str(tmp_path))
    assert "airline  30/50 = 60.0%" in capsys.readouterr().out


def test_answer_times_show_an_agent_that_cannot_keep_up():
    def call(answer):                                                # the caller speaks for 2 s, says "mm-hm" at 12 s and goes on at 7 s
        said = {"user_chunk": [(0, 10), (35, 45), (60, 62)], "agent_chunk": [(answer, answer + 5), (50, 70)]}
        return {"ticks": [{"tick_duration_seconds": 0.2, **{side: {"contains_speech": any(a <= i < b for a, b in spans)}
                                                            for side, spans in said.items()}} for i in range(80)]}
    assert score.answer_times(call(16)) == pytest.approx([1.2, 1.0])
    assert score.answer_times(call(35)) == pytest.approx([5.0, 1.0])   # at the moment the caller loses patience
    assert score.answer_times(call(38)) == pytest.approx([5.0, 1.0])   # later still, into what the caller says next
    assert score.answer_times(call(44)) == pytest.approx([5.0])        # ... and at its very end: not an answer to that
    assert score.answer_times({"ticks": None}) == []


def test_an_error_inside_the_benchmark_does_not_stop_the_run(capsys):
    tries = []

    def run():
        tries.append(1)
        if len(tries) < 3:
            raise ValueError("All chunks must be either audio or non-audio")
    tau_voice.insist(run, "retail")
    assert len(tries) == 3 and "attempt 2 of 3" in capsys.readouterr().err
    tau_voice.insist(lambda: 1 / 0, "retail")                        # it never gets better: on to the next domain
