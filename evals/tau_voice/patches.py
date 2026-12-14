"""What this evaluation changes in tau2-bench, at run time only: where its requests go. Tasks, prompts, the simulated
caller's behaviour, the audio effects and the grading are the release's own.

- the agent: tau2's OpenAI Realtime client, pointed at ``REALTIME_URL``;
- the language models (caller, its listening decisions, judges, reviewer): an OpenAI-compatible API of your choice;
- the callers' voices: fishaudio/s2-pro instead of ElevenLabs, each persona cloned from the sample recording that
  tau2-bench publishes of it.
"""

from __future__ import annotations

import base64
import os
import re
import threading
from pathlib import Path

PERSONAS = ("matt_delaney", "lisa_brenner", "mildred_kaplan", "arjun_roy", "wei_lin", "mamadou_diallo", "priya_patil")
CLIPS = Path(__file__).parent / "tau2/v2.0.0/web/leaderboard/public/talks/assets/audio"
CLIP_TEXT = ("Hi, I'm calling about my order. I tried logging in earlier, but it keeps saying my password is wrong. "
             "Could you help me figure this out?")               # every persona's recording says this
VOICE = "s2-pro/"                                                # our voice ids: "s2-pro/<persona>"


def prepare_environment() -> None:
    """Before tau2 is imported (it reads the voices then): every persona on our voice, no request to another vendor."""
    for persona in PERSONAS:
        os.environ[f"TAU2_VOICE_ID_{persona.upper()}"] = VOICE + persona             # tau-Voice 1.0
        os.environ[f"TAU2_VOICE_ID_EN_{persona.upper()}"] = VOICE + persona          # tau-Voice 2.0
    os.environ["ELEVENLABS_API_KEY"] = os.environ["OPENAI_API_KEY"] = os.environ["ANTHROPIC_API_KEY"] = "not-used"
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")


def install(version: str) -> None:
    _agent()
    _language_models(version)
    _caller_voices()
    _discard_files()


def _agent() -> None:
    from tau2.voice.audio_native.openai.provider import OpenAIRealtimeProvider

    original = OpenAIRealtimeProvider.__init__

    def __init__(self, api_key=None, *args, **kwargs):
        original(self, os.environ.get("REALTIME_API_KEY") or "none", *args, **kwargs)
        self.BASE_URL = self.base_url = os.environ["REALTIME_URL"]
    OpenAIRealtimeProvider.__init__ = __init__


def _routes() -> dict[str, tuple[str, str]]:
    """(URL, key) of the language-model API, and of the reviewer's if it has one of its own. A key goes to its own URL only."""
    url, key = os.environ["LLM_BASE_URL"], os.environ.get("LLM_API_KEY") or "none"
    review = os.environ.get("REVIEW_BASE_URL") or url
    return {"main": (url, key), "review": (review, key if review == url else os.environ.get("REVIEW_API_KEY") or "none")}


def models(version: str) -> dict[str, str]:
    """role -> the model's name as tau2 gets it. tau2 sends OpenAI's gpt-5 models to the Responses API, which OpenAI wants
    for tools with reasoning; a name under "custom/" keeps every other API on chat completions."""
    n, routes = version[0], _routes()
    names = {"caller": f"CALLER_MODEL_{n}", "decision": f"DECISION_MODEL_{n}", "assertion": f"ASSERTION_MODEL_{n}",
             "review": "REVIEW_MODEL", **({"judge": "JUDGE_MODEL_2"} if n == "2" else {})}
    return {role: ("" if "api.openai.com" in routes["review" if role == "review" else "main"][0] else "custom/") + os.environ[name]
            for role, name in names.items()}


def _language_models(version: str) -> None:
    import tau2.utils.llm_utils as llm
    from tau2.config import DEFAULT_LLM_EVAL_USER_SIMULATOR as reviewer       # 1.0 asks for it by name in one place
    from tau2.evaluator import evaluator_nl_assertions as assertions
    from tau2.user import user_simulator_streaming as listener

    names, routes = models(version), _routes()
    # two roles have no argument of their own in "tau2 run"; only their names change, the settings stay the release's
    listener.VOICE_USER_SIMULATOR_DECISION_MODEL = names["decision"]
    assertions.DEFAULT_LLM_NL_ASSERTIONS = names["assertion"]
    completion = llm.completion

    def routed(*args, **kwargs):
        asked = kwargs.pop("model", None) or args[0]
        name = names["review"] if asked == reviewer else asked.removeprefix("openai/responses/")
        if name not in names.values():
            raise RuntimeError(f"a request for {asked!r}, which is none of the models in config.env")
        url, key = routes["review" if name == names["review"] else "main"]
        if asked.startswith("openai/responses/"):
            model = asked
        else:
            model = "openai/" + name.removeprefix("custom/")
            effort = kwargs.pop("reasoning_effort", None)       # litellm would drop it for a model it does not know
            if effort:
                kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), **(
                    {"reasoning": {"effort": effort}} if "openrouter.ai" in url else {"reasoning_effort": effort})}
        return completion(*args[1:], model=model, api_base=url, api_key=key, **kwargs)
    llm.completion = routed


class S2Pro:
    """``tts_elevenlabs(text, config)`` of tau2, on s2-pro: 16 kHz PCM16 in the voice of the config's persona."""

    def __init__(self) -> None:
        import httpx

        key = os.environ.get("CALLER_TTS_API_KEY")
        self.client = httpx.Client(base_url=os.environ["CALLER_TTS_URL"].rstrip("/"), timeout=120,
                                   headers={"Authorization": f"Bearer {key}"} if key else {})
        self.slots = threading.BoundedSemaphore(int(os.environ.get("CALLER_TTS_CONCURRENCY") or 8))
        self.clips = {p: "data:audio/mpeg;base64," + base64.b64encode((CLIPS / f"persona_{p}.mp3").read_bytes()).decode()
                      for p in PERSONAS}

    def __call__(self, text: str, config):
        import numpy as np
        from scipy.signal import resample_poly
        from tau2.data_model.audio import AudioData, AudioEncoding, AudioFormat

        if not config.voice_id.startswith(VOICE):
            raise RuntimeError(f"a caller line for another voice than ours: {config.voice_id}")
        if re.search(r"\w", text):
            with self.slots:                                    # a failed request is retried by tau2
                reply = self.client.post("/audio/speech", json={
                    "model": os.environ["CALLER_TTS_MODEL"], "input": text, "voice": "default", "response_format": "pcm",
                    "ref_audio": self.clips[config.voice_id[len(VOICE):]], "ref_text": CLIP_TEXT})
            reply.raise_for_status()
            pcm = np.frombuffer(reply.content[:len(reply.content) // 2 * 2], dtype="<i2").astype(np.float32)
            if len(pcm) < 441:
                raise RuntimeError(f"no speech for {text[:40]!r}")
            pcm = np.clip(np.round(resample_poly(pcm, 160, 441)), -32768, 32767).astype("<i2")       # 44.1 -> 16 kHz
        else:
            pcm = np.zeros(4800, dtype="<i2")                   # nothing to say
        return AudioData(data=pcm.tobytes(),
                         format=AudioFormat(encoding=AudioEncoding.PCM_S16LE, sample_rate=16000, channels=1))


def _caller_voices() -> None:
    from tau2.voice.synthesis import synthesize

    synthesize.tts_elevenlabs = S2Pro()


def _discard_files() -> None:
    """tau-Voice 1.0 keeps all the calls it discards (a caller that broke its instructions; the call is made again) in one
    JSON, rewritten without a lock: two discards at once break the run. Here each goes to a file of its own."""
    import builtins
    import io
    import itertools

    from tau2.runner import batch

    numbers = itertools.count()

    def open_(file, mode="r", *args, **kwargs):
        path = Path(file) if isinstance(file, (str, os.PathLike)) else None
        if path is None or path.name != "results_user_hallucination.json":
            return builtins.open(file, mode, *args, **kwargs)
        if "r" in mode:
            return io.StringIO('{"tasks": [], "simulations": []}')
        while (own := path.with_name(f"{path.stem}.{next(numbers):04d}.json")).exists():
            pass
        return builtins.open(own, mode, *args, **kwargs)
    batch.open = open_
