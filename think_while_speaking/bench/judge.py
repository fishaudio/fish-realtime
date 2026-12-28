"""Optional OpenAI-compatible LLM judge of the public benchmark scorer (bring your own
endpoint and key).

- ``audiomc``               : atomic-rubric ``APR`` (all-pass) and ``ARS`` (rubric mean)
- ``voicebench_alpacaeval`` : VoiceBench 1-5 rating
- ``voicebench_commoneval`` : VoiceBench 1-5 rating
- ``big_bench_audio`` / ``mmar`` semantic cross-check

Rules that keep judged numbers honest:

- an item whose run failed, or whose reply is empty, is not sent to the judge: it gets the
  lowest result (no rubric item met, rating 1, incorrect);
- a judge reply is cached only when it parses for its kind and was not cut at the judge's token
  limit; a cached reply that no longer parses is asked again;
- an item the judge could not score is counted in ``n_judge_failed``, never dropped silently.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable

import aiohttp

from bench.datasets import BenchItem

_JSON_OBJ_RE = re.compile(r"\{.*?\}", re.S)
_RATING_RE = re.compile(r"\[\[\s*(\d)\s*\]\]")
_BARE_RATING_RE = re.compile(r"\s*(?:(?:rating|score)\s*[:=]?\s*)?\**(\d)\**(?:\s*/\s*5)?\s*\.?\s*", re.I)

AUDIOMC_PROMPT = (
    "Your job is to look at a conversation and a rubric item, and score the last turn "
    "(i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.\n\n"
    "# Conversation History\n{conversation_history}\n\n# Rubric item\n{rubric_item}\n\n"
    "# Instructions\nReturn a json object with the following fields: \"explanation\" and \"criteria_met\".\n"
    "- The \"explanation\" field should be a string explaining why the response does or does not meet the criteria.\n"
    "- The \"criteria_met\" field should be a boolean indicating whether the response meets the criteria.\n\n"
    "Return just the json object in markdown format. Do not include any other text in the response."
)
VOICEBENCH_PROMPT = (
    "[Instruction]: {prompt}\n[Response]: {response}\n\n"
    "Rate the response on a scale of 1-5, where 1 is very poor and 5 is excellent. "
    "Output your rating in the format [[N]] where N is the integer rating."
)
VOICEBENCH_SYSTEM = "You are an expert evaluator. Rate the quality of the response on a scale of 1 to 5."
BBA_JUDGE_PROMPT = (
    "Assess whether the following assistant response gives the correct answer to the question.\n"
    "Question transcript: {question}\nOfficial gold answer: {gold}\nAssistant response: {response}\n\n"
    "Reply ONLY with a JSON object: {{\"correct\": true}} or {{\"correct\": false}}."
)
MMAR_JUDGE_PROMPT = (
    "Assess whether the following assistant response selects or states the correct option among the choices.\n"
    "Question: {question}\nChoices: {choices}\nCorrect answer: {gold}\nAssistant response: {response}\n\n"
    "Reply ONLY with a JSON object: {{\"correct\": true}} or {{\"correct\": false}}."
)


def parse_bool(txt: str | None, field: str) -> bool | None:
    if not txt:
        return None
    m = _JSON_OBJ_RE.search(txt)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj.get(field), bool):
                return obj[field]
        except Exception:
            pass
    low = txt.lower()
    if f'"{field}": true' in low or f'"{field}":true' in low:
        return True
    if f'"{field}": false' in low or f'"{field}":false' in low:
        return False
    return None


def parse_rating(txt: str | None) -> float | None:
    """The rating of a judge reply: ``[[N]]``, or a reply that is nothing but the number. A
    number picked out of running text (``on a scale of 1 to 5 ...``) is not a rating; 0 is
    read as the lowest rating, 1."""
    if not txt:
        return None
    m = _RATING_RE.search(txt) or _BARE_RATING_RE.fullmatch(txt)
    if not m or int(m.group(1)) > 5:
        return None
    return float(max(1, int(m.group(1))))


class CachedJudge:
    def __init__(self, cache_path: Path, *, base_url: str, model: str, api_key: str, concurrency: int = 16,
                 retry_s: float = 0.5) -> None:
        self.retry_s = retry_s  # first back-off between attempts; it doubles each time
        self.cache_path = cache_path
        self.cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key.strip()
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.dirty = 0

    def save(self) -> None:
        if self.dirty <= 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(f".{os.getpid()}.tmp")  # scorers may share one cache file
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)
        self.dirty = 0

    async def ask(self, http: aiohttp.ClientSession, prompt: str, *, system: str = "",
                  valid: Callable[[str], bool] | None = None) -> str | None:
        """The judge's reply to ``prompt``, or None when no usable reply could be had. ``valid``
        says whether a reply can be parsed; only such replies are cached and returned."""
        key = hashlib.sha256(f"{self.model}|0.0|{system}|{prompt}".encode("utf-8")).hexdigest()[:32]
        if key in self.cache and (valid is None or valid(self.cache[key])):
            return self.cache[key]
        if not self.api_key:
            return None
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": msgs, "temperature": 0.0, "max_tokens": 1024}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with self.sem:
            for attempt in range(4):
                if attempt:
                    await asyncio.sleep(self.retry_s * (2 ** (attempt - 1)))
                try:
                    async with http.post(f"{self.base_url}/chat/completions", json=body, headers=headers) as r:
                        if r.status == 200:
                            choice = (await r.json())["choices"][0]
                            txt = str(choice["message"]["content"] or "").strip()
                            if choice.get("finish_reason") != "length" and (valid is None or valid(txt)):
                                self.cache[key] = txt
                                self.dirty += 1
                                if self.dirty >= 50:
                                    self.save()
                                return txt
                except Exception:
                    pass
        return None


def _reply(rec: dict[str, Any] | None) -> str:
    """The reply to judge; empty for a failed run."""
    return str((rec or {}).get("spoken") or "").strip()


async def apply_judge(http: aiohttp.ClientSession, judge: CachedJudge, suite: str,
                      tasks: list[tuple[BenchItem, dict[str, Any] | None]], out: dict[str, Any]) -> None:
    """Judge every attempted item of ``suite`` (``rec`` is None for a failed run) and write the
    judged metrics, ``judged_n``, ``n_judge_skipped_empty`` and ``n_judge_failed`` into ``out``."""
    skipped = sum(1 for _, rec in tasks if not _reply(rec))
    if suite == "audiomc":
        async def _one(it: BenchItem, rec: dict[str, Any] | None):
            raw = it.metadata.get("rubrics")
            rubs = [str(x).strip() for x in raw if str(x).strip()] if isinstance(raw, list) and raw else [str(it.metadata.get("pass_criteria") or "").strip()]
            rubs = [r for r in rubs if r]
            if not rubs:
                return None
            if not _reply(rec):
                return False, 0.0
            hist = "\n\n".join(
                [f"{str(t.get('role', 'user')).capitalize()}: {str(t.get('content') or '').strip()}"
                 for t in it.metadata.get("conversation", [])] + [f"Assistant: {_reply(rec)}"]
            )
            ok = lambda t: parse_bool(t, "criteria_met") is not None
            vs = [parse_bool(await judge.ask(http, AUDIOMC_PROMPT.format(conversation_history=hist, rubric_item=r), valid=ok),
                             "criteria_met") for r in rubs]
            if any(v is None for v in vs):
                return None
            return all(vs), sum(1.0 for v in vs if v) / len(vs)

        got = await asyncio.gather(*(_one(i, r) for i, r in tasks))
        valid = [g for g in got if g is not None]
        if valid:
            out.update({"audiomc_apr_pct": round(100.0 * sum(1 for a, _ in valid if a) / len(valid), 2),
                        "audiomc_ars_pct": round(100.0 * sum(r for _, r in valid) / len(valid), 2)})
    elif suite in ("voicebench_alpacaeval", "voicebench_commoneval"):
        async def _vb(it: BenchItem, rec: dict[str, Any] | None):
            if not _reply(rec):
                return 1.0
            return parse_rating(await judge.ask(
                http, VOICEBENCH_PROMPT.format(prompt=it.metadata.get("prompt") or "", response=_reply(rec)),
                system=VOICEBENCH_SYSTEM, valid=lambda t: parse_rating(t) is not None,
            ))

        got = await asyncio.gather(*(_vb(i, r) for i, r in tasks))
        valid = [g for g in got if g is not None]
        if valid:
            mean5 = sum(valid) / len(valid)
            out.update({"rating_mean_5": round(mean5, 3), "rating_pct": round(100.0 * mean5 / 5.0, 2)})
    elif suite in ("big_bench_audio", "mmar"):
        async def _bm(it: BenchItem, rec: dict[str, Any] | None):
            if not _reply(rec):
                return False
            if suite == "big_bench_audio":
                p = BBA_JUDGE_PROMPT.format(question=it.metadata.get("transcript") or "",
                                            gold=it.metadata.get("reference") or it.metadata.get("official_answer") or "",
                                            response=_reply(rec))
            else:
                p = MMAR_JUDGE_PROMPT.format(question=it.metadata.get("question") or "",
                                             choices=", ".join(str(c) for c in (it.metadata.get("choices") or [])),
                                             gold=str(it.gold or ""), response=_reply(rec))
            return parse_bool(await judge.ask(http, p, valid=lambda t: parse_bool(t, "correct") is not None), "correct")

        got = await asyncio.gather(*(_bm(i, r) for i, r in tasks))
        valid = [g for g in got if g is not None]
        if valid:
            out.update({"judge_acc_pct": round(100.0 * sum(1 for v in valid if v) / len(valid), 2)})
    else:
        return
    out.update({"judged_n": len(valid), "n_judge_skipped_empty": skipped, "n_judge_failed": len(got) - len(valid)})
