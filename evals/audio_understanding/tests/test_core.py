"""Minimal checks of the parts that decide the numbers: parsing, the resume rule, the judge cache key, the report."""

import json
import re
import wave
from pathlib import Path

import pytest

from fish_realtime_eval import charts, runner
from fish_realtime_eval.config import client_section
from fish_realtime_eval.items import Item
from fish_realtime_eval.report import bootstrap_ci, one_decimal, tables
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


def test_published_tables_without_runs():
    out = tables({})
    lines = out["markdown"].splitlines()
    assert "| **Fish Audio Realtime1-Mini" in next(l for l in lines if "84.3 [83.3, 85.2]" in l)
    assert any(l.startswith("| **Fish Audio Realtime1-Miniᶜ (API)** | 99.4 | 49.1 | 64.9 | 56.1 | 74.9 | 51.1 |") for l in lines)
    assert any(l.startswith("| AmphionLive-1.0-9Bᴼ (delegation) | 58.4 | 5.5 | 52.0 | 46.1 | 50.1 | 44.2 |") for l in lines)
    assert "this package" not in out["markdown"].split("## Table 2")[1].split("\n\n")[1]
    assert out["json"] == {"fish_thinker": None, "fish_realtime": None}


def test_results_doc_matches_report():
    root = Path(__file__).resolve().parents[1]
    doc = re.sub(r"!\[[^\]]*\]\(([^)]*)\)\n\n", "", (root / "RESULTS.md").read_text())
    assert tables({})["markdown"] in doc
    rendered = charts.render()
    assert sorted(p.name for p in (root / "figures").glob("*.svg")) == sorted(rendered), \
        "rerun: python -m fish_realtime_eval.charts figures, then link the new names in RESULTS.md"
    for name, svg in rendered.items():
        assert f"](figures/{name})" in (root / "RESULTS.md").read_text()
        assert (root / "figures" / name).read_text() == svg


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


def test_thinker_config_payload_and_parse(tmp_path, monkeypatch):
    from fish_realtime_eval.clients.openai_chat import VllmAudioConfig, _build_payload, _parse_completion
    from fish_realtime_eval.config import load_model_config

    monkeypatch.delenv("FISH_THINKER_URL", raising=False)
    monkeypatch.delenv("FISH_THINKER_MODEL", raising=False)
    config = load_model_config(Path(__file__).parent.parent / "configs/offline/fish_thinker.yaml")
    client = client_section(config)
    assert client["api_url"] == "http://127.0.0.1:8000" and client["model"] == "fishaudio/realtime1-mini-thinker"
    assert config["measured_fish_row"] and config["choice_headline"] == "judge"

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 1600)
    item = Item(key="k", input_audio=str(wav), prompt_text="Which sound?", metadata={})
    fields = {k: v for k, v in client.items() if k != "type"}
    payload = _build_payload(item, VllmAudioConfig(**fields), prompt_text=item.prompt_text)
    assert payload["model"] == "fishaudio/realtime1-mini-thinker"
    assert (payload["temperature"], payload["top_p"], payload["top_k"], payload["max_tokens"]) == (1.0, 0.9, 30, 32768)
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}

    # The template renders the opening <think>: the completion holds the reasoning, </think>, then the answer.
    answer, thinking, state = _parse_completion("The horn is loud.\n</think>\n\nCar horn", enable_thinking=True,
                                                thinking_prefilled=None, finish_reason="stop")
    assert (answer, state) == ("Car horn", "closed") and "horn is loud" in thinking
    answer, _, state = _parse_completion("Still thinking about the", enable_thinking=True,
                                         thinking_prefilled=None, finish_reason="length")
    assert answer == "" and state == "unclosed_prefill"  # cut off before </think>: no answer, scored wrong


def test_report_shows_the_measured_thinker_row():
    from fish_realtime_eval.report import tables

    def bench(mean, runs=3, ci=(70.0, 80.0)):
        return {"mean": mean, "runs": runs, "ci95": list(ci)}
    settings = {"fish_thinker": {"config": {"name": "Fish Audio Realtime1-Mini-Thinker", "table": "offline",
                                            "setting": "fish_thinker", "measured_fish_row": True},
                                 "benches": {"mmau": bench(76.94), "mmsu": bench(83.0), "mmar": bench(72.0)}}}
    out = tables(settings)
    line = next(l for l in out["markdown"].splitlines() if "Realtime1-Mini-Thinker" in l and "this package" in l)
    assert "76.9 [70.0, 80.0]" in line and "Ours (this package, 3 runs)" in line and line.count("–") == 3
    assert out["json"]["fish_thinker"]["setting"] == "fish_thinker"
    assert tables({})["json"]["fish_thinker"] is None
