"""fish-rt-interact: run, score and report the full-duplex interaction benchmarks.

    fish-rt-interact run    --config configs/fish_realtime_api.yaml --bench all --out results
    fish-rt-interact score  --out results [--setting fish_realtime_api] [--cache-only]
    fish-rt-interact report [--out results] [--markdown tables.md] [--json tables.json]

``report`` prints the published tables; with ``--out``, every scored run there adds a row "(this package)".
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import yaml

from fish_realtime_interaction_eval.config import (
    BENCHES,
    MissingEnv,
    check_resolved,
    load_model_config,
    resolved_sections,
)


def _benches(values, config=None) -> list:
    chosen = list(BENCHES) if not values or "all" in values else values
    if config is not None:
        chosen = [b for b in chosen if b in config["benches"]]
    return chosen


def _resolved(config, benches) -> dict:
    """The sections this run uses, as it will use them (see config.py)."""
    sections = ["fdb"] if any(b.startswith("fdb_") for b in benches) else []
    return resolved_sections(config, sections + (["cekura"] if "cekura" in benches else []))


def _run(args) -> None:
    from fish_realtime_interaction_eval.data import ensure_bench

    config = load_model_config(args.config)
    config["setting_id"] = Path(args.config).stem
    benches = _benches(args.bench, config)
    data_dir = Path(args.data_dir)
    roots = {b: ensure_bench(b, data_dir) for b in benches}
    if args.prepare_only:
        return
    resolved = _resolved(config, benches)
    setting_dir = Path(args.out) / config["setting_id"]
    setting_dir.mkdir(parents=True, exist_ok=True)
    snapshot = setting_dir / "config.yaml"
    if snapshot.exists():
        if yaml.safe_load(snapshot.read_text()) != yaml.safe_load(Path(args.config).read_text()):
            sys.exit(f"{snapshot} differs from {args.config}: use another --out")
    else:
        shutil.copyfile(args.config, snapshot)
    check_resolved(setting_dir, resolved)
    fdb = [b for b in benches if b.startswith("fdb_")]
    if fdb:
        from fish_realtime_interaction_eval.fdb.realtime import run_fdb_realtime

        versions = [b.replace("fdb_", "") for b in fdb]  # v1_0, v1_5
        run_fdb_realtime(config, setting_dir, {v: roots["fdb_" + v] for v in versions}, args.subset, args.limit)
    if "cekura" in benches:
        from fish_realtime_interaction_eval.cekura.run import run_cekura

        run_cekura(config, setting_dir, roots["cekura"], args.limit)


def _settings(out: Path, names) -> list:
    found = sorted(p.parent for p in out.glob("*/config.yaml"))
    return [p for p in found if not names or p.name in names]


def _score(args) -> None:
    for root in _settings(Path(args.out), args.setting):
        config = load_model_config(root / "config.yaml")
        config["setting_id"] = root.name
        benches = _benches(args.bench, config)
        versions = [b.replace("fdb_", "") for b in benches if b.startswith("fdb_")]
        if versions:
            from fish_realtime_interaction_eval.fdb.score import score_fdb

            score_fdb(config, root, cache_only=args.cache_only, versions=versions)
        if "cekura" in benches:
            from fish_realtime_interaction_eval.cekura.score import score_cekura

            score_cekura(config, root)
        print(json.dumps({"scored": root.name}))


def _report(args) -> None:
    from fish_realtime_interaction_eval.report import collect, tables

    built = tables(collect(Path(args.out) if args.out else None))
    if args.markdown:
        Path(args.markdown).write_text(built["markdown"] + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(built["json"], indent=2, ensure_ascii=False) + "\n")
    print(built["markdown"])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="fish-rt-interact", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run Fish Audio (one config) on the benchmarks (resumable)")
    p.add_argument("--config", required=True, help="configs/fish_realtime_api.yaml or configs/fish_realtime1_mini_open.yaml")
    p.add_argument("--bench", action="append", choices=(*BENCHES, "all"),
                   help=f"one of {', '.join(BENCHES)} or all (repeatable; default all)")
    p.add_argument("--subset", action="append", help="FDB subset name(s) only, e.g. candor_turn_taking")
    p.add_argument("--out", required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--limit", type=int, help="first N items per subset only (smoke tests; never for published numbers)")
    p.add_argument("--prepare-only", action="store_true", help="download, prepare and verify the data, then stop")
    p.set_defaults(func=_run)

    p = sub.add_parser("score", help="score finished runs")
    p.add_argument("--out", required=True)
    p.add_argument("--setting", action="append", help="setting directory name(s) under --out (default: all)")
    p.add_argument("--bench", action="append", choices=(*BENCHES, "all"),
                   help="score only these (repeatable; default all); the other benchmarks' scores are kept as they are")
    p.add_argument("--cache-only", action="store_true",
                   help="reuse transcripts and judge verdicts already on disk; fail instead of calling a judge")
    p.set_defaults(func=_score)

    p = sub.add_parser("report", help="the published interaction tables, plus a row for every scored run under --out")
    p.add_argument("--out", help="results directory of `run` / `score` (default: the published tables only)")
    p.add_argument("--markdown")
    p.add_argument("--json")
    p.set_defaults(func=_report)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        args.func(args)
    except MissingEnv as exc:
        sys.exit(exc.args[0])


if __name__ == "__main__":
    main()
