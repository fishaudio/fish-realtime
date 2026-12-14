"""fish-rt-eval: run, score and report the audio-understanding benchmarks.

    fish-rt-eval run    --config configs/duplex/fish_realtime.yaml --bench all --runs 1 --out results
    fish-rt-eval score  --out results [--setting fish_realtime] [--cache-only] [--choice-judge]
    fish-rt-eval report --out results [--markdown tables.md] [--json tables.json]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import yaml

from fish_realtime_eval.benches import BENCHES


def _benches(values) -> list:
    if not values or "all" in values:
        return list(BENCHES)
    return values


def _run(args) -> None:
    from fish_realtime_eval.config import load_model_config
    from fish_realtime_eval.runner import run

    config = load_model_config(args.config)
    config["setting_id"] = Path(args.config).stem
    if config["setting_id"] == "config":
        sys.exit("pass the model config under configs/, not a saved results/<setting>/config.yaml")
    if not args.prepare_only:  # a data-only call leaves no setting directory behind
        target = Path(args.out) / config["setting_id"]
        target.mkdir(parents=True, exist_ok=True)
        snapshot = target / "config.yaml"
        if snapshot.exists():
            if yaml.safe_load(snapshot.read_text()) != yaml.safe_load(Path(args.config).read_text()):
                sys.exit(f"{snapshot} differs from {args.config}: use another --out or setting name")
        else:
            shutil.copyfile(args.config, snapshot)
    run(config, _benches(args.bench), args.runs, Path(args.out), Path(args.data_dir), args.limit, args.prepare_only)


def _settings(out: Path, names) -> list:
    found = sorted(p.parent for p in out.glob("*/config.yaml"))
    return [p for p in found if not names or p.name in names]


def _score(args) -> None:
    from fish_realtime_eval.score import score_setting

    out = Path(args.out)
    for root in _settings(out, args.setting):
        config = yaml.safe_load((root / "config.yaml").read_text())
        config["setting_id"] = root.name
        results = score_setting(out, config, _benches(args.bench), args.cache_only, args.choice_judge)
        print(json.dumps({root.name: results}))


def _report(args) -> None:
    from fish_realtime_eval.report import collect, tables

    settings = collect(Path(args.out), with_ci=not args.no_ci)
    built = tables(settings)
    summary = {sid: {b: r for b, r in entry["benches"].items()} for sid, entry in settings.items()}
    if args.markdown:
        Path(args.markdown).write_text(built["markdown"] + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps({"settings": summary, "tables": built["json"]}, indent=2,
                                              ensure_ascii=False) + "\n")
    print(built["markdown"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="fish-rt-eval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="ask a model setting every item (resumable)")
    p.add_argument("--config", required=True, help="model setting YAML (configs/...)")
    p.add_argument("--bench", action="append", help=f"one of {', '.join(BENCHES)} or all (repeatable; default all)")
    p.add_argument("--runs", type=int, default=1, help="independent runs (the tech report: 3, Audio MultiChallenge 6)")
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--limit", type=int, help="first N items only (smoke tests; never for published numbers)")
    p.add_argument("--prepare-only", action="store_true", help="download, prepare and verify the data, then stop")
    p.set_defaults(func=_run)

    p = sub.add_parser("score", help="score finished runs")
    p.add_argument("--out", required=True)
    p.add_argument("--setting", action="append", help="setting directory name(s) under --out (default: all)")
    p.add_argument("--bench", action="append")
    p.add_argument("--cache-only", action="store_true", help="use cached judge verdicts only; fail on a miss")
    p.add_argument("--choice-judge", action="store_true", help="also judge MMAU/MMAR with the LLM judge")
    p.set_defaults(func=_score)

    p = sub.add_parser("report", help="run means, 95%% intervals and the two tables")
    p.add_argument("--out", required=True)
    p.add_argument("--markdown")
    p.add_argument("--json")
    p.add_argument("--no-ci", action="store_true")
    p.set_defaults(func=_report)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
