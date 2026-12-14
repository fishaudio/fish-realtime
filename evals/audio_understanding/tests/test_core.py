"""Minimal checks of the parts that decide the numbers: parsing, the resume rule, the judge cache key, the report."""

import json
import wave
from pathlib import Path

import pytest

from fish_realtime_eval import runner
from fish_realtime_eval.config import client_section
from fish_realtime_eval.items import Item
from fish_realtime_eval.report import best_settings, bootstrap_ci, one_decimal
from fish_realtime_eval.scoring.judges import BBA_PROTOCOL, JudgeCache, judge_config
from fish_realtime_eval.scoring.official import extract_mmsu_choice, string_match
from fish_realtime_eval.scoring.postprocess import postprocess

CHOICES = ["Dog barking", "Car horn", "Rain", "Silence"]


def row(answer, target="Car horn", choices=CHOICES):
    return {"hyp_text": answer, "target_text": target, "choices": choices, "metadata": {}}


def test_official_parsers():
    assert string_match("Car horn", "The answer is Car horn.", CHOICES)
    assert not string_match("Car horn", "Dog barking", CHOICES)
    assert extract_mmsu_choice("B") == "B"
    assert extract_mmsu_choice("<think>A or B</think>C.") == "C"
    assert extract_mmsu_choice("I am not sure") is None


def test_postprocess_reads_the_final_choice():
    out = postprocess("mmau", [row("<think>maybe rain</think>(B) Car horn"), row("It is a dog barking."), row("")])
    assert out["n"] == 3 and out["post_correct"] == 1
    assert out["post_acc"] == pytest.approx(33.33)


def test_resume_rule():
    assert runner.finished({"status": "ok"})
    assert runner.finished({"status": "error", "metadata": {"error": "no answer after 3 requests (reminders)"}})
    assert runner.finished({"status": "error", "metadata": {"error": "Client error '422 Unprocessable Entity'"}})
    assert not runner.finished({"status": "error", "metadata": {"error": "Server error '503 Service Unavailable'"}})


def test_run_resumes_only_unfinished(tmp_path, monkeypatch):
    items = [Item(key=f"k{i}", input_audio=None, prompt_text="q", target_text="a", metadata={}) for i in range(3)]
    asked = []

    def fake_infer(todo, done):
        for item in todo:
            asked.append(item.key)
            if item.key == "k1" and asked.count("k1") == 1:
                item.metadata["error"] = "Server error '503 Service Unavailable'"
            else:
                item.hyp_text = "a"
            done(item)

    monkeypatch.setattr(runner, "ensure_data", lambda *a, **k: None)
    monkeypatch.setattr(runner, "load_items", lambda *a, **k: items)
    monkeypatch.setattr(runner, "make_client", lambda section: fake_infer)
    config = {"setting_id": "s", "client": {"type": "openai_chat"}}
    runner.run(config, ["mmau"], 1, tmp_path, tmp_path)
    runner.run(config, ["mmau"], 1, tmp_path, tmp_path)
    assert asked == ["k0", "k1", "k2", "k1"]
    lines = (tmp_path / "s" / "mmau" / "run1" / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["status"] for line in lines] == ["ok", "error", "ok", "ok"]


def test_env_expansion_and_coercion(monkeypatch):
    from fish_realtime_eval.clients import _options
    from fish_realtime_eval.clients.openai_chat import VllmAudioConfig

    monkeypatch.setenv("X_URL", "http://h:1")
    monkeypatch.setenv("X_EMPTY", "")
    monkeypatch.setenv("X_KEY", "12345")
    monkeypatch.delenv("X_N", raising=False)
    section = client_section({"client": {"api_url": "${X_URL}", "max_concurrent": "${X_N:-4}",
                                         "max_retries": "${X_EMPTY:-3}", "api_key": "${X_KEY}"}})
    assert section == {"api_url": "http://h:1", "max_concurrent": "4", "max_retries": "3", "api_key": "12345"}
    assert _options(VllmAudioConfig, section) == {"api_url": "http://h:1", "max_concurrent": 4, "max_retries": 3,
                                                  "api_key": "12345"}


def test_judge_cache_key_is_stable(monkeypatch):
    # Published judge caches are reused through this key: a change to the judge settings or the key layout breaks reuse.
    for name in ("JUDGE_BASE_URL", "JUDGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    cache = JudgeCache(None, BBA_PROTOCOL)
    key = cache.key(judge_config(), {"request": {"messages": [{"role": "user", "content": "x"}]}, "item": {"uid": "u"}})
    assert key == "977e9b47bc6a23fd7cf70cac6a890deedafc2128566b3e87235fa70a4fa06072"


def test_report_rounding_and_ci():
    assert one_decimal(67.35) == "67.4"
    per_run = [{f"i{i}": float(i % 2) for i in range(200)}, {f"i{i}": float(i % 2) for i in range(200)}]
    low, high = bootstrap_ci(per_run, resamples=2000)
    assert low < 50.0 < high and high - low < 20


def test_best_setting_uses_the_six_bench_mean():
    def entry(name, setting, scores):
        return {"config": {"name": name, "table": "duplex", "setting": setting},
                "benches": {b: {"mean": v} for b, v in scores.items()}}
    settings = {"a": entry("M", "a", {"mmau": 80, "mmsu": 10}), "b": entry("M", "b", {"mmau": 50, "mmsu": 50})}
    assert best_settings(settings, "duplex")[0]["setting"] == "b"


def test_openai_chat_payload(tmp_path):
    from fish_realtime_eval.clients.openai_chat import VllmAudioConfig, _build_payload

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 1600)
    item = Item(key="k", input_audio=str(wav), prompt_text="Which sound?", metadata={})
    config = VllmAudioConfig(model="m", enable_thinking=False, max_tokens=8192, temperature=0.0)
    payload = _build_payload(item, config, prompt_text=item.prompt_text)
    content = payload["messages"][0]["content"]
    assert [part["type"] for part in content] == ["audio_url", "text"]
    assert content[0]["audio_url"]["url"].startswith("data:audio/wav;base64,")
    assert payload["chat_template_kwargs"] == {"enable_thinking": False} and payload["max_tokens"] == 8192
