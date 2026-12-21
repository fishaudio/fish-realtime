"""Official-protocol scorer and system-metrics aggregator for TWS Suite v2 public benchmarks.

Deterministic scoring (runs fully offline with ``--no-judge``):
  - ``big_bench_audio``       : official regex answer extractor (``det_acc_pct``)
  - ``mmar``                  : official MMAU/MMAR ``string_match`` (``det_acc_pct``)
  - ``voicebench_openbookqa`` : official MCQ extractor with spoken option fallback (``det_acc_pct``)
  - System metrics            : ``first_play_s`` p50/p90, ``first_substantive_play_s`` p50/p90,
    inter-segment rebuffering (>100 ms), empty/truncation rate, control-tag leaks, KV cache hit rate.

Optional OpenAI-compatible LLM Judge (bring your own endpoint/key via ``--judge-base-url``,
``--judge-model``, and ``--judge-api-key-env``):
  - ``audiomc``               : atomic-rubric ``APR`` (all-pass) & ``ARS`` (rubric mean)
  - ``voicebench_alpacaeval`` : VoiceBench 1–5 rating
  - ``voicebench_commoneval`` : VoiceBench 1–5 rating
  - ``big_bench_audio`` / ``mmar`` semantic cross-check (with ``--judge-bba-mmar``)

Policy: ``mmar`` is strictly isolated in ``mmar_acoustic_preservation`` and NEVER merged into
pure-speech interactive aggregates (``speech_interactive_system``).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import aiohttp

from bench import PUBLIC_SUITES
from bench.datasets import BenchItem, load_public_suite, safe_name
from bench.metrics import ClientKvAccumulator, aggregate_server_kv

_CTRL_RE = re.compile(r"</?think>|<\|im_(?:start|end)\|>|<\|role_end\|>|<tool_call>|</tool_call>", re.I)
_YESNO_RE = re.compile(r"\b(yes|no)\b", re.I)
_NOT_VALID_RE = re.compile(r"\b(?:not|isn'?t|is\s+not)\s+valid\b", re.I)
_VALID_RE = re.compile(r"\b(invalid|valid)\b", re.I)
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_ANSWER_IS_RE = re.compile(r"answer\s+is\s*[:\s]*\**\s*([-+]?\d[\d,]*)", re.I)
_ANSWER_LINE_RE = re.compile(r"\banswer\s*:\s*\**\s*([^\n*]+)", re.I)
_NUMBER_RE = re.compile(r"[-+]?\d[\d,]*")
_WORD_NUMS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_WORD_NUM_RE = re.compile(r"\b(" + "|".join(_WORD_NUMS) + r")\b", re.I)
_MCQ_PATS = (
    re.compile(r"\b(?:the\s+(?:correct\s+)?answer\s+is|answer\s*[:=]|option|choice)\s*\**\s*\(?([ABCD])\)?\b", re.I),
    re.compile(r"^\s*\**\s*\(?([ABCD])\)?[\.\):]?\s*$", re.M),
    re.compile(r"\b([ABCD])\b"),
)
_JSON_OBJ_RE = re.compile(r"\{.*?\}", re.S)
_RATING_RE = re.compile(r"\[\[(\d)\]\]")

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


def extract_bba_answer(category: str, response: str) -> str | None:
    resp = (response or "").strip()
    if not resp:
        return None
    hits_line = _ANSWER_LINE_RE.findall(resp)
    scope = hits_line[-1].strip() if hits_line else resp
    if category in ("navigate", "web_of_lies"):
        hits = _YESNO_RE.findall(scope) or (_YESNO_RE.findall(resp) if scope is not resp else [])
        return hits[-1].lower() if hits else None
    if category == "formal_fallacies":
        for txt in ([scope, resp] if scope is not resp else [resp]):
            neg, hits = _NOT_VALID_RE.search(txt), _VALID_RE.findall(txt)
            if neg and (not hits or hits[-1].lower() == "valid"):
                return "invalid"
            if hits:
                return hits[-1].lower()
        return None
    if category == "object_counting":
        for pat in (_BOXED_RE, _ANSWER_IS_RE):
            m = pat.findall(resp)
            if m:
                nums = _NUMBER_RE.findall(m[-1])
                if nums:
                    return nums[-1].replace(",", "")
        nums = _NUMBER_RE.findall(scope) or (_NUMBER_RE.findall(resp) if scope is not resp else [])
        if nums:
            return nums[-1].replace(",", "")
        wn = _WORD_NUM_RE.findall(scope)
        return _WORD_NUMS[wn[-1].lower()] if wn else None
    return None


def mmar_string_match(answer: str, prediction: str, choices: list[str]) -> bool:
    tok = lambda s: set(re.findall(r"\b\w+\b", (s or "").lower()))
    pred_t, ans_t = tok(prediction), tok(answer)
    if not pred_t or not ans_t:
        return False
    wrong: set[str] = set()
    for ch in choices:
        ct = tok(ch)
        if ct != ans_t:
            wrong.update(ct - ans_t)
    return ans_t.issubset(pred_t) and pred_t.isdisjoint(wrong)


def extract_openbookqa_choice(response: str, prompt: str = "") -> str | None:
    txt = (response or "").strip()
    if not txt:
        return None
    for pat in _MCQ_PATS[:2]:
        m = list(pat.finditer(txt))
        if m:
            return m[-1].group(1).upper()
    if prompt:
        opts = {}
        for line in prompt.splitlines():
            mm = re.match(r"^\s*([ABCD])[\.\)]\s*(.+)$", line.strip())
            if mm:
                opts[mm.group(1).upper()] = mm.group(2).strip().lower()
        low = txt.lower()
        matched = [k for k, v in opts.items() if v and re.search(r"\b" + re.escape(v) + r"\b", low)]
        if len(matched) == 1:
            return matched[0]
    m3 = list(_MCQ_PATS[2].finditer(txt))
    return m3[-1].group(1).upper() if m3 else None


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (q / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(pos)), min(len(s) - 1, int(math.floor(pos)) + 1)
    return round(s[lo] * (1.0 - (pos - lo)) + s[hi] * (pos - lo), 4)


def _parse_bool(txt: str | None, field: str) -> bool | None:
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


def _parse_rating(txt: str | None) -> float | None:
    if not txt:
        return None
    m = _RATING_RE.search(txt) or re.search(r"\b([1-5])\b", txt)
    return float(int(m.group(1))) if (m and 1 <= int(m.group(1)) <= 5) else None


class CachedJudge:
    def __init__(self, cache_path: Path, *, base_url: str, model: str, api_key: str, concurrency: int = 16) -> None:
        self.cache_path = cache_path
        self.cache: dict[str, Any] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key.strip()
        self.sem = asyncio.Semaphore(max(1, concurrency))
        self.dirty = 0

    def save(self) -> None:
        if self.dirty <= 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cache_path)
        self.dirty = 0

    async def ask(self, http: aiohttp.ClientSession, prompt: str, *, system: str = "") -> str | None:
        key = hashlib.sha256(f"{self.model}|0.0|{system}|{prompt}".encode("utf-8")).hexdigest()[:32]
        if key in self.cache:
            return self.cache[key]
        if not self.api_key:
            return None
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": msgs, "temperature": 0.0, "max_tokens": 1024}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        async with self.sem:
            for attempt in range(4):
                try:
                    async with http.post(f"{self.base_url}/chat/completions", json=body, headers=headers) as r:
                        if r.status == 200:
                            txt = str((await r.json())["choices"][0]["message"]["content"] or "").strip()
                            self.cache[key] = txt
                            self.dirty += 1
                            if self.dirty >= 50:
                                self.save()
                            return txt
                except Exception:
                    pass
                await asyncio.sleep(0.5 * (2 ** attempt))
        return None


async def score_suite(
    manifest_path: str | Path,
    runs_dir: str | Path,
    suites: list[str],
    modes: list[str],
    *,
    judge: CachedJudge | None = None,
    judge_bba_mmar: bool = False,
) -> dict[str, Any]:
    rdir = Path(runs_dir)
    by_suite: dict[str, list[BenchItem]] = {}
    for it in load_public_suite(manifest_path, suites=suites):
        by_suite.setdefault(it.suite, []).append(it)

    summary: dict[str, Any] = {
        "repeats": 1,
        "mmar_isolation_policy": (
            "MMAR is strictly reported as Native AudioLLM Acoustic Reasoning Preservation; "
            "never merged into pure-speech interactive aggregates."
        ),
        "latency_measurement_note": (
            "no_think/native first_play_s measures first post-think text token + 0.15s TTS buffer (TTFT+0.15s); "
            "TWS modes measure first complete speakable clause emitted to TTS + 0.15s (First-Clause+0.15s), "
            "strictly conservative against TWS."
        ),
        "modes": {},
    }
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60.0)) as http:
        for mode in modes:
            mode_out: dict[str, Any] = {"suites": {}, "server_kv": aggregate_server_kv(rdir, mode)}
            sp_fp: list[float] = []; sp_fsub: list[float] = []; sp_gaps: list[float] = []; sp_op_gaps: list[float] = []
            mm_fp: list[float] = []
            sp_done = sp_empty = sp_trunc = sp_multi = sp_stall = sp_reqs = 0
            mm_empty = mm_trunc = tot_leaks = tot_errs = tot_reqs = tot_done = 0
            kv_acc = ClientKvAccumulator()
            sample_meta: dict[str, Any] | None = None

            for suite in suites:
                sdir = rdir / suite / mode
                if not sdir.is_dir():
                    continue
                done = errs = leaks = empty_n = trunc_n = s_reqs = det_ok = det_tot = 0
                fp_l: list[float] = []; fsub_l: list[float] = []; th_l: list[float] = []; ov_l: list[float] = []
                jtasks: list[tuple[BenchItem, dict[str, Any]]] = []
                for it in by_suite.get(suite, []):
                    fp = sdir / f"{safe_name(it.item_id)}.json"
                    if not fp.is_file():
                        continue
                    rec = json.loads(fp.read_text(encoding="utf-8"))
                    if sample_meta is None and isinstance(rec.get("config_meta"), dict):
                        sample_meta = dict(rec["config_meta"])
                    if rec.get("status") != "done":
                        errs += 1; tot_errs += 1
                        continue
                    done += 1; tot_done += 1
                    creqs = max(1, int(rec.get("client_requests") or 1))
                    s_reqs += creqs; tot_reqs += creqs
                    kv_acc.add(rec.get("kv_usage"))
                    spoken = str(rec.get("spoken") or "").strip()
                    is_empty = not spoken
                    is_trunc = is_empty and str(rec.get("ended_by") or "") == "length"
                    empty_n += int(is_empty); trunc_n += int(is_trunc)
                    if _CTRL_RE.search(spoken):
                        leaks += 1; tot_leaks += 1
                    is_mmar = suite == "mmar"
                    if is_mmar:
                        mm_empty += int(is_empty); mm_trunc += int(is_trunc)
                    else:
                        sp_done += 1; sp_reqs += creqs; sp_empty += int(is_empty); sp_trunc += int(is_trunc)
                    if rec.get("first_play_s") is not None:
                        v = float(rec["first_play_s"]); fp_l.append(v); (mm_fp if is_mmar else sp_fp).append(v)
                    if rec.get("first_substantive_play_s") is not None:
                        v = float(rec["first_substantive_play_s"]); fsub_l.append(v)
                        if not is_mmar:
                            sp_fsub.append(v)
                    th_l.append(float(rec.get("think_tokens") or 0))
                    ov_l.append(float(rec.get("overlap_s") or 0.0))
                    segs = rec.get("segments") or []
                    if not is_mmar and len(segs) >= 2:
                        sp_multi += 1
                        stalled = False
                        for i in range(1, len(segs)):
                            g = max(0.0, float(segs[i]["start"]) - float(segs[i - 1]["end"]))
                            sp_gaps.append(g)
                            stalled = stalled or (g > 0.10)
                            if segs[i - 1].get("is_opening") and not segs[i].get("is_opening"):
                                sp_op_gaps.append(g)
                        sp_stall += int(stalled)
                    if suite == "big_bench_audio":
                        gold = str(it.metadata.get("reference") or it.metadata.get("official_answer") or "").strip().lower()
                        det_tot += 1
                        det_ok += int(extract_bba_answer(str(it.metadata.get("category") or ""), spoken) == gold)
                        if judge is not None and judge_bba_mmar:
                            jtasks.append((it, rec))
                    elif suite == "mmar":
                        det_tot += 1
                        det_ok += int(mmar_string_match(str(it.gold or ""), spoken, [str(c) for c in (it.metadata.get("choices") or [])]))
                        if judge is not None and judge_bba_mmar:
                            jtasks.append((it, rec))
                    elif suite == "voicebench_openbookqa":
                        gold = str(it.metadata.get("reference") or "").strip().upper()
                        det_tot += 1
                        det_ok += int(extract_openbookqa_choice(spoken, str(it.metadata.get("prompt") or "")) == gold)
                    elif judge is not None and suite in ("audiomc", "voicebench_alpacaeval", "voicebench_commoneval"):
                        jtasks.append((it, rec))

                sr: dict[str, Any] = {
                    "n_done": done, "n_err": errs, "n_empty_spoken": empty_n,
                    "empty_spoken_rate_pct": round(100.0 * empty_n / done, 2) if done else 0.0,
                    "n_length_trunc_empty": trunc_n,
                    "client_requests_per_item": round(s_reqs / done, 2) if done else None,
                    "ctrl_leaks": leaks, "first_play_p50_s": _pct(fp_l, 50), "first_play_p90_s": _pct(fp_l, 90),
                    "first_sub_p50_s": _pct(fsub_l, 50), "first_sub_p90_s": _pct(fsub_l, 90),
                    "think_tok_p50": _pct(th_l, 50), "overlap_mean_s": round(sum(ov_l) / len(ov_l), 3) if ov_l else 0.0,
                }
                if det_tot:
                    sr.update({"det_acc_pct": round(100.0 * det_ok / det_tot, 2), "det_ok": det_ok, "det_tot": det_tot})
                if judge is not None and jtasks:
                    await _apply_judge(http, judge, suite, jtasks, sr)
                mode_out["suites"][suite] = sr

            mode_out["protocol_meta"] = {"latency_scope": "raw_audio_llm_only", **(sample_meta or {"repeats": 1})}
            client_kv = kv_acc.summary()
            if client_kv is not None:
                mode_out["client_kv_usage"] = client_kv
            mode_out["speech_interactive_system"] = {
                "scope_note": "Excludes MMAR (pure speech interactive benchmarks only: BBA, AudioMC, VoiceBench)",
                "latency_scope": "raw_audio_llm_only", "n_done": sp_done,
                "n_empty_spoken": sp_empty, "empty_spoken_rate_pct": round(100.0 * sp_empty / sp_done, 2) if sp_done else 0.0,
                "n_length_trunc_empty": sp_trunc, "speech_client_requests_per_item": round(sp_reqs / sp_done, 2) if sp_done else None,
                "all_suites_client_requests_per_item": round(tot_reqs / tot_done, 2) if tot_done else None,
                "first_play_p50_s": _pct(sp_fp, 50), "first_play_p90_s": _pct(sp_fp, 90),
                "first_sub_p50_s": _pct(sp_fsub, 50), "first_sub_p90_s": _pct(sp_fsub, 90),
                "multi_seg_turns": sp_multi, "rebuffer_stalled_turns_100ms": sp_stall,
                "rebuffer_turn_rate_all_100ms_pct": round(100.0 * sp_stall / sp_done, 2) if sp_done else 0.0,
                "rebuffer_turn_rate_multi_seg_100ms_pct": round(100.0 * sp_stall / sp_multi, 2) if sp_multi else 0.0,
                "gap_all_mean_ms": round(1000.0 * sum(sp_gaps) / len(sp_gaps), 1) if sp_gaps else 0.0,
                "opener_to_sub_gap_p50_ms": round(1000.0 * (_pct(sp_op_gaps, 50) or 0.0), 1) if sp_op_gaps else None,
                "opener_to_sub_gap_p90_ms": round(1000.0 * (_pct(sp_op_gaps, 90) or 0.0), 1) if sp_op_gaps else None,
                "ctrl_leaks_total": tot_leaks, "errors_total": tot_errs,
            }
            if "mmar" in mode_out["suites"]:
                ms = mode_out["suites"]["mmar"]
                mode_out["mmar_acoustic_preservation"] = {
                    "scope_note": "Native AudioLLM acoustic-reasoning preservation only; isolated from pure-speech interactive average.",
                    "latency_scope": "raw_audio_llm_only", "first_play_p50_s": _pct(mm_fp, 50), "first_play_p90_s": _pct(mm_fp, 90),
                    "n_empty_spoken": mm_empty, "n_length_trunc_empty": mm_trunc,
                    **{k: ms[k] for k in ("n_done", "det_acc_pct", "judge_acc_pct", "think_tok_p50") if k in ms},
                }
            summary["modes"][mode] = mode_out
    if judge is not None:
        judge.save()
    return summary


async def _apply_judge(http: aiohttp.ClientSession, judge: CachedJudge, suite: str,
                       tasks: list[tuple[BenchItem, dict[str, Any]]], out: dict[str, Any]) -> None:
    if suite == "audiomc":
        async def _one(it: BenchItem, rec: dict[str, Any]):
            raw = it.metadata.get("rubrics")
            rubs = [str(x).strip() for x in raw if str(x).strip()] if isinstance(raw, list) and raw else [str(it.metadata.get("pass_criteria") or "").strip()]
            rubs = [r for r in rubs if r]
            if not rubs:
                return None, None
            hist = "\n\n".join(
                [f"{str(t.get('role', 'user')).capitalize()}: {str(t.get('content') or '').strip()}"
                 for t in it.metadata.get("conversation", [])] + [f"Assistant: {str(rec.get('spoken') or '').strip()}"]
            )
            vs = [_parse_bool(await judge.ask(http, AUDIOMC_PROMPT.format(conversation_history=hist, rubric_item=r)), "criteria_met") for r in rubs]
            if any(v is None for v in vs):
                return None, None
            return all(vs), sum(1.0 for v in vs if v) / len(vs)

        valid = [(a, r) for a, r in await asyncio.gather(*(_one(i, r) for i, r in tasks)) if a is not None and r is not None]
        if valid:
            out.update({"audiomc_apr_pct": round(100.0 * sum(1 for a, _ in valid if a) / len(valid), 2),
                        "audiomc_ars_pct": round(100.0 * sum(r for _, r in valid) / len(valid), 2), "judged_n": len(valid)})
    elif suite in ("voicebench_alpacaeval", "voicebench_commoneval"):
        async def _vb(it: BenchItem, rec: dict[str, Any]):
            return _parse_rating(await judge.ask(
                http, VOICEBENCH_PROMPT.format(prompt=it.metadata.get("prompt") or "", response=rec.get("spoken") or ""),
                system="You are an expert evaluator. Rate the quality of the response on a scale of 1 to 5.",
            ))
        vals = [v for v in await asyncio.gather(*(_vb(i, r) for i, r in tasks)) if v is not None]
        if vals:
            mean5 = sum(vals) / len(vals)
            out.update({"rating_mean_5": round(mean5, 3), "rating_pct": round(100.0 * mean5 / 5.0, 2), "judged_n": len(vals)})
    elif suite in ("big_bench_audio", "mmar"):
        async def _bm(it: BenchItem, rec: dict[str, Any]):
            if suite == "big_bench_audio":
                p = BBA_JUDGE_PROMPT.format(question=it.metadata.get("transcript") or "",
                                            gold=it.metadata.get("reference") or it.metadata.get("official_answer") or "",
                                            response=rec.get("spoken") or "")
            else:
                p = MMAR_JUDGE_PROMPT.format(question=it.metadata.get("question") or "",
                                             choices=", ".join(str(c) for c in (it.metadata.get("choices") or [])),
                                             gold=str(it.gold or ""), response=rec.get("spoken") or "")
            return _parse_bool(await judge.ask(http, p), "correct")
        vs = [v for v in await asyncio.gather(*(_bm(i, r) for i, r in tasks)) if v is not None]
        if vs:
            out.update({"judge_acc_pct": round(100.0 * sum(1 for v in vs if v) / len(vs), 2), "judged_n": len(vs)})


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Score TWS Suite v2 public benchmark runs.")
    p.add_argument("--manifest", required=True)
    p.add_argument("--runs-dir", required=True)
    p.add_argument("--suites", default=",".join(PUBLIC_SUITES))
    p.add_argument("--modes", default="no_think,native,think_first,speak_first")
    p.add_argument("--out", required=True)
    p.add_argument("--no-judge", action="store_true", help="Deterministic + system metrics only (fully offline)")
    p.add_argument("--judge-base-url", default=os.environ.get("JUDGE_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-4o-mini"))
    p.add_argument("--judge-api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--judge-cache", default="./judge_cache.json")
    p.add_argument("--judge-concurrency", type=int, default=16)
    p.add_argument("--judge-bba-mmar", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    judge = None if args.no_judge else CachedJudge(
        Path(args.judge_cache), base_url=args.judge_base_url, model=args.judge_model,
        api_key=os.environ.get(args.judge_api_key_env, ""), concurrency=args.judge_concurrency,
    )
    summary = asyncio.run(score_suite(
        args.manifest, args.runs_dir, [s.strip() for s in args.suites.split(",") if s.strip()],
        [m.strip() for m in args.modes.split(",") if m.strip()],
        judge=judge, judge_bba_mmar=args.judge_bba_mmar,
    ))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote public benchmark summary to {out_p}")


if __name__ == "__main__":
    main()
