"""MMAU-Pro, scored by the released scorer (sonalkum/MMAUPro @960e93a4, ``evaluate_mmau_pro_comprehensive.py``).

The released scorer needs its own environment (transformers 4.42.4, NumPy 1.x, NV-Embed-v2 and Qwen2.5-7B-Instruct
at pinned revisions, NLTK data) and GPUs, so it never runs inside this package:

1. ``write_predictions`` writes ``mmau_pro_official/predictions.parquet``: the released test.parquet rows in their
   order plus ``model_output`` (the visible answer; "" for an empty reply or a failed request), and
   ``predictions.jsonl`` with each request's status.
2. With ``MMAU_PRO_SCORE_PYTHON`` set, ``score`` runs ``mmau_pro_scripts/mmau_pro_score.py`` (imports the released
   file unchanged, one shard per GPU, then a merge that rebuilds the released summary) and
   ``mmau_pro_diagnostics.py``; the headline is the released ``overall_weighted_performance`` x 100. Without it,
   ``shell_commands`` gives the script that scores the file later.

Settings (constructor argument, else environment variable):
  score_python     MMAU_PRO_SCORE_PYTHON   python of the scorer environment
  official_script  MMAU_PRO_OFFICIAL       evaluate_mmau_pro_comprehensive.py (sha256 checked)
  hf_home          MMAU_PRO_HF_HOME        HF cache whose refs/main are the pinned scoring models
  nltk_data        MMAU_PRO_NLTK_DATA      NLTK data (punkt, wordnet, omw-1.4, punkt_tab)
  gpus             MMAU_PRO_SCORE_GPUS     comma-separated GPU ids, one scorer shard each (default "0")
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from fish_realtime_eval.items import Item

OFFICIAL_SHA256 = "ba9c7b8ffe800b4542353954ac06ec14314b492cb35c5171bbe5d9daabdc9cf0"  # sonalkum/MMAUPro 960e93a4
SCRIPTS = Path(__file__).resolve().with_name("mmau_pro_scripts")
COLUMN = "model_output"


def _setting(value: Optional[str], name: str, default: Optional[str] = None) -> Optional[str]:
    if value not in (None, ""):
        return str(value)
    return os.environ.get(name) or default


class MMAUProScorer:
    metric_name = "mmau_pro_official"

    def __init__(
        self,
        score_python: Optional[str] = None,
        official_script: Optional[str] = None,
        hf_home: Optional[str] = None,
        nltk_data: Optional[str] = None,
        gpus: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.score_python = _setting(score_python, "MMAU_PRO_SCORE_PYTHON")
        self.official_script = _setting(official_script, "MMAU_PRO_OFFICIAL")
        self.hf_home = _setting(hf_home, "MMAU_PRO_HF_HOME")
        self.nltk_data = _setting(nltk_data, "MMAU_PRO_NLTK_DATA")
        self.gpus = [gpu.strip() for gpu in str(_setting(gpus, "MMAU_PRO_SCORE_GPUS", "0")).split(",") if gpu.strip()]
        self.output_dir: Optional[Path] = None

    def set_output_dir(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)

    # -- predictions -------------------------------------------------------------------------------------------

    def write_predictions(self, items: List[Item], directory: Path) -> Dict[str, Any]:
        import pyarrow as pa
        import pyarrow.parquet as pq

        sources = {item.metadata.get("mmau_pro_parquet") for item in items}
        if len(sources) != 1 or None in sources:
            raise ValueError("MMAU-Pro items must all come from one released parquet (metadata mmau_pro_parquet)")
        by_key = {item.key: item for item in items}
        if len(by_key) != len(items):
            raise ValueError("duplicate MMAU-Pro item keys")
        table = pq.read_table(sources.pop())
        ids = table.column("id").to_pylist()
        keep = [index for index, key in enumerate(ids) if key in by_key]
        if len(keep) != len(by_key):
            raise ValueError("some evaluated items are not rows of the released parquet")
        table = table.take(keep)
        outputs = [(by_key[key].hyp_text or "") for key in table.column("id").to_pylist()]
        table = table.append_column(COLUMN, pa.array(outputs, type=pa.string()))
        directory.mkdir(parents=True, exist_ok=True)
        predictions = directory / "predictions.parquet"
        temporary = predictions.with_suffix(".parquet.tmp")
        pq.write_table(table, temporary)
        temporary.replace(predictions)
        records = directory / "predictions.jsonl"
        statuses: Dict[str, int] = {}
        with records.open("w") as stream:
            for key in table.column("id").to_pylist():
                metadata = by_key[key].metadata
                status = metadata.get("status") or ("ok" if by_key[key].hyp_text else "error")
                statuses[status] = statuses.get(status, 0) + 1
                stream.write(json.dumps({"id": key, "status": status, "answer": by_key[key].hyp_text or "",
                                         "finish_reason": metadata.get("finish_reason"),
                                         "thinking_state": metadata.get("thinking_state")}, ensure_ascii=False) + "\n")
        return {"predictions": str(predictions), "records": str(records), "items": len(outputs),
                "empty_model_outputs": sum(1 for text in outputs if not text.strip()), "request_status": statuses}

    # -- scoring -----------------------------------------------------------------------------------------------

    def _env(self, gpu: Optional[str] = None) -> Dict[str, str]:
        env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                   TOKENIZERS_PARALLELISM="false")
        if self.hf_home:
            env["HF_HOME"] = self.hf_home
        if self.nltk_data:
            env["NLTK_DATA"] = self.nltk_data
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        return env

    def commands(self, directory: Path) -> List[List[str]]:
        python = self.score_python or "<scorer python>"
        official = self.official_script or "<evaluate_mmau_pro_comprehensive.py>"
        driver, predictions, score = str(SCRIPTS / "mmau_pro_score.py"), str(directory / "predictions.parquet"), str(directory / "score")
        count = len(self.gpus)
        shards = [[python, driver, "shard", "--predictions", predictions, "--official", official, "--output", score,
                   "--shard", f"{index}/{count}"] for index in range(count)]
        merge = [python, driver, "merge", "--predictions", predictions, "--official", official, "--output", score,
                 "--shards", str(count), "--records", str(directory / "predictions.jsonl")]
        return shards + [merge]

    def shell_commands(self, directory: Path) -> List[str]:
        """The scoring steps as the lines of one bash script, each with the environment _env() gives it: a fresh
        score directory, the shards in parallel, every shard reaped and its status checked, then the merge."""
        def prefix(gpu: Optional[str]) -> str:
            settings = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                        "TOKENIZERS_PARALLELISM": "false", "HF_HOME": self.hf_home or "<HF cache with the pinned models>",
                        "NLTK_DATA": self.nltk_data or "<private NLTK data dir>"}
            if gpu is not None:
                settings["CUDA_VISIBLE_DEVICES"] = gpu
            return "env -u PYTHONPATH -u PYTHONHOME " + " ".join(f"{key}={shlex.quote(value)}" for key, value in settings.items())
        *shards, merge = self.commands(directory)
        score = shlex.quote(str(directory / "score"))
        lines = ["set -euo pipefail", f"rm -rf {score}", f"mkdir -p {score}"]
        lines += [f"{prefix(gpu)} {shlex.join(command)} & pid{index}=$!"
                  for index, (gpu, command) in enumerate(zip(self.gpus, shards))]
        # every shard is reaped before the script stops, so none can write into a later retry's directory
        lines += ["failed=0"] + [f"wait $pid{index} || failed=1" for index in range(len(shards))]
        diagnostics = [str(self.score_python or "<scorer python>"), str(SCRIPTS / "mmau_pro_diagnostics.py"), "--run-score",
                       str(directory / "score"), "--parquet", str(directory / "predictions.parquet"),
                       "--output", str(directory / "score" / "diagnostics.json")]
        return lines + ['test "$failed" = 0', f"{prefix(None)} {shlex.join(merge)}",
                        f"{prefix(None)} {shlex.join(diagnostics)}"]

    def score(self, directory: Path) -> Dict[str, Any]:
        official = Path(str(self.official_script or ""))
        if not official.is_file():
            raise FileNotFoundError(f"MMAU-Pro released scorer not found: {official} (MMAU_PRO_OFFICIAL)")
        if hashlib.sha256(official.read_bytes()).hexdigest() != OFFICIAL_SHA256:
            raise ValueError(f"{official} is not sonalkum/MMAUPro 960e93a4 evaluate_mmau_pro_comprehensive.py")
        score_dir = directory / "score"
        if score_dir.exists():
            shutil.rmtree(score_dir)
        score_dir.mkdir(parents=True)
        *shards, merge = self.commands(directory)
        running = []
        for index, (gpu, command) in enumerate(zip(self.gpus, shards)):
            log = (score_dir / f"shard-{index}.log").open("w")
            running.append((subprocess.Popen(command, env=self._env(gpu), stdout=log, stderr=subprocess.STDOUT), log))
        failed = []
        for index, (process, log) in enumerate(running):
            if process.wait() != 0:
                failed.append(index)
            log.close()
        if failed:
            raise RuntimeError(f"MMAU-Pro scorer shard(s) {failed} failed; see {score_dir}/shard-*.log")
        with (score_dir / "merge.log").open("w") as log:
            subprocess.run(merge, env=self._env(), stdout=log, stderr=subprocess.STDOUT, check=True)
        results = json.loads((score_dir / "results.json").read_text())
        kinds = {entry.get("type") for entry in results["category_results"].values()}
        if {"openended", "closed"} <= kinds:  # the diagnostics read both kinds
            with (score_dir / "diagnostics.log").open("w") as log:
                subprocess.run([str(self.score_python), str(SCRIPTS / "mmau_pro_diagnostics.py"), "--run-score",
                                str(score_dir), "--parquet", str(directory / "predictions.parquet"),
                                "--output", str(score_dir / "diagnostics.json")],
                               env=self._env(), stdout=log, stderr=subprocess.STDOUT, check=True)
        return self.read_scores(directory)

    @staticmethod
    def empty_counted_wrong(score_dir: Path) -> Optional[Dict[str, Any]]:
        """Reference score: the released total with every empty answer scored as wrong.

        The released scorer also scores empty answers: NV-Embed-v2 matches "" to some choice (sometimes the right
        one), the Qwen judge rates an empty reply, and some instruction-following rules pass "". Here an empty
        answer (model_output with no non-whitespace text; thinking is already stripped and a failed request is
        "") is a wrong closed answer, a failed instruction-following item, and an open answer at the judge's
        lowest score, 1 on its 1-5 scale (the released total uses avg_overall / 5, so 0.2). Everything else is
        score/per_item.jsonl as the released scorer wrote it, aggregated as the released
        calculate_weighted_performance does (each category's score weighted by its row count, which sums to
        (sum of open overall/5 + passed instruction items + correct closed items) / scored rows). The same sum
        over the unchanged rows must reproduce the released total, else None (the file is not what we expect).
        """
        path = score_dir / "per_item.jsonl"
        results = score_dir / "results.json"
        if not path.exists() or not results.exists():
            return None
        released = 100.0 * float(json.loads(results.read_text())["evaluation_summary"]["overall_weighted_performance"])
        rows = empty = 0
        total = reference = 0.0
        by_kind = {"closed": 0, "open": 0, "aif": 0}
        with path.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                kind = row.get("kind")
                if kind == "open":
                    value = float(row["scores"].get("overall", 3.0)) / 5.0
                    floor = 1.0 / 5.0
                elif kind == "aif":
                    value, floor = float(bool(row["success"])), 0.0
                elif kind == "closed":
                    value, floor = float(bool(row["correct"])), 0.0
                else:
                    continue  # dropped by the released filter
                rows += 1
                is_empty = not str(row.get("model_output") or "").strip()
                total += value
                reference += floor if is_empty else value
                if is_empty:
                    empty += 1
                    by_kind[kind] += 1
        if not rows or abs(100.0 * total / rows - released) > 1e-6:
            return None
        return {"score": 100.0 * reference / rows, "official": released, "scored_rows": rows,
                "empty_answers": empty, "empty_by_kind": by_kind,
                "rule": "empty answer = wrong closed, failed instruction item, open at judge score 1/5"}

    @staticmethod
    def read_scores(directory: Path) -> Dict[str, Any]:
        """The numbers from a finished score directory (directory/score: results.json, diagnostics.json when
        the run has both closed and open items); also used for runs scored after inference."""
        score_dir = directory / "score"
        results = json.loads((score_dir / "results.json").read_text())
        summary = results["evaluation_summary"]
        categories = results["category_results"]
        extras = results.get("extras", {})
        out: Dict[str, Any] = {
            "mmau_pro_official": 100.0 * float(summary["overall_weighted_performance"]),
            "evaluated_samples": summary["evaluated_samples"],
            "total_samples": summary["total_samples"],
            "by_category": {name: {"count": int(entry["count"]), "score": 100.0 * float(entry["performance_score"])}
                            for name, entry in categories.items()},
            "empty_model_outputs_scored": extras.get("empty_model_outputs"),
            "closed_accuracy_with_empty_outputs_counted_wrong": extras.get("closed_accuracy_with_empty_outputs_counted_wrong"),
            "score_dir": str(score_dir),
        }
        try:  # an optional reading: an unreadable per_item.jsonl must not block publishing the released score
            reference = MMAUProScorer.empty_counted_wrong(score_dir)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            reference = None
        if reference is not None:
            out["mmau_pro_empty_counted_wrong"] = reference["score"]
            out["empty_counted_wrong"] = reference
        kinds = {entry.get("type") for entry in categories.values()}
        if {"openended", "closed"} <= kinds and (score_dir / "diagnostics.json").exists():  # a reference reading only
            reading = json.loads((score_dir / "diagnostics.json").read_text())["open"]
            out["open_bracket_aware_score"] = reading["bracket_aware_open_score_percent"]
            out["mmau_pro_official_with_bracket_aware_open"] = reading["overall_percent_with_the_bracket_aware_open_score"]
        return out

    def compute(self, items: List[Item]) -> Dict[str, Any]:
        directory = (self.output_dir or Path(".")) / "mmau_pro_official"
        result: Dict[str, Any] = self.write_predictions(items, directory)
        if not self.score_python:
            result["scored"] = False
            result["score_commands"] = self.shell_commands(directory)
            return result
        result.update(self.score(directory))
        result["scored"] = True
        result["overall"] = {"official": result["mmau_pro_official"]}
        if "mmau_pro_official_with_bracket_aware_open" in result:
            result["overall"]["with_bracket_aware_open"] = result["mmau_pro_official_with_bracket_aware_open"]
        return result
