"""Pytest entry points covering all CPU self-tests (matches ``realtime/tests`` convention).

    cd think_while_speaking && python -m pytest -q tests
"""

from __future__ import annotations

import importlib


def _run(mod: str) -> None:
    importlib.import_module(f"tests.{mod}").main()


def test_mock_adapter() -> None: _run("mock_adapter")
def test_policy_config() -> None: _run("policy_config")
def test_runtime_events() -> None: _run("runtime_events")
def test_stop_tokens() -> None: importlib.import_module("tests.stop_tokens").main([])
def test_dual_stream() -> None: _run("dual_stream")
def test_dual_commit() -> None: _run("dual_commit")
def test_dual_pace() -> None: _run("dual_pace")
def test_dual_math() -> None: _run("dual_math")
def test_dual_gate() -> None: _run("dual_gate")
def test_dual_joint() -> None: _run("dual_joint")
def test_dual_engine() -> None: _run("dual_engine")
def test_dual_live() -> None: _run("dual_live")
def test_atd_ws_and_tts() -> None: _run("atd_ws")
def test_dual_lifecycle() -> None: _run("dual_lifecycle")
def test_dual_web() -> None: _run("dual_web")
def test_dual_record() -> None: _run("dual_record")
def test_dual_realtime() -> None: _run("dual_realtime")
def test_dual_tools() -> None: _run("dual_tools")
def test_dual_speak_first() -> None: _run("dual_speak_first")
def test_dual_bench() -> None: _run("dual_bench")
def test_dual_spoken_text() -> None: _run("dual_spoken_text")
def test_bench_runner() -> None: _run("bench_runner")
def test_bench_scorer() -> None: _run("bench_scorer")
def test_chat_tokens() -> None: _run("chat_tokens")
