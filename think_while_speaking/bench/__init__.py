"""Reproducible public benchmark evaluation suite for Training-Free Think-While-Speaking.

Covers 6 public audio benchmarks (3,306 items total):
  - Pure-speech interactive suites (2,306 items):
      * ``big_bench_audio``        (1,000) — ArtificialAnalysis/big_bench_audio
      * ``audiomc``                  (452) — ScaleAI/audiomc (multi-turn spoken dialogues)
      * ``voicebench_alpacaeval``    (199) — hlt-lab/voicebench (alpacaeval)
      * ``voicebench_commoneval``    (200) — hlt-lab/voicebench (commoneval)
      * ``voicebench_openbookqa``    (455) — hlt-lab/voicebench (openbookqa)
  - Isolated acoustic reasoning preservation (1,000 items, never merged into speech-interactive average):
      * ``mmar``                   (1,000) — BoJack/MMAR
"""

from __future__ import annotations

SPEECH_INTERACTIVE_SUITES: tuple[str, ...] = (
    "big_bench_audio",
    "audiomc",
    "voicebench_alpacaeval",
    "voicebench_commoneval",
    "voicebench_openbookqa",
)
ISOLATED_SUITES: tuple[str, ...] = ("mmar",)
PUBLIC_SUITES: tuple[str, ...] = (
    "big_bench_audio",
    "mmar",
    "audiomc",
    "voicebench_alpacaeval",
    "voicebench_commoneval",
    "voicebench_openbookqa",
)

__all__ = ["ISOLATED_SUITES", "PUBLIC_SUITES", "SPEECH_INTERACTIVE_SUITES"]
