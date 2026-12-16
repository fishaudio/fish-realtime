"""Training-free dual-stream Think-While-Speaking runtime.

Formulation (F, private ``<think>`` reasoning) and Articulation (A, spoken segments) run as two
sessions of one unmodified audio-reasoning model on a single worker thread; speech segments are
scheduled from real PCM playback progress.

- ``turn`` / ``speak`` / ``pace`` / ``correct``: dual-stream turn state, mind pacing, articulation
  forking, and contradiction recovery
- ``answer`` / ``spoken`` / ``mathspeech`` / ``mathenglish``: streaming commit pipeline (byte-safe
  tokenization, spoken-style markdown/table stripping, spoken math normalization, control filter)
- ``config``: shared policy + dual-stream settings (``default.yaml``)
- ``engine`` / ``joint`` / ``listen``: worker thread interleaving F and A, plus listen-ahead prefill
- ``media`` / ``vad`` / ``atd`` / ``live``: clock, playback ledger, energy VAD, WebSocket client
  for ``realtime/atd_server``, and coordinating live session with eager drafts
- ``fish_tts`` / ``stt`` / ``browser`` / ``web`` / ``demo``: Fish Audio streaming TTS, live STT
  display, browser WebSocket voice server, and offline WAV replay CLI
"""
