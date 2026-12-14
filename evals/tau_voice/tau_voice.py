"""Runs tau-Voice 2.0 or 1.0 with the patches of patches.py; run.sh starts it in the benchmark's own environment.

    tau_voice.py 2.0|1.0 OUTPUT_DIR [--domain D ...] [more arguments of "tau2 run"]
"""

import json
import os
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import patches  # noqa: E402

DOMAINS = ("airline", "retail", "telecom")


def workers_with_patches() -> None:
    """tau-Voice 2.0 makes its calls in worker processes: start them through worker.py, which installs the patches."""
    from tau2.runner import controller

    def _spawn_worker(controller_url, slots, index, log_dir):
        log_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, os.path.join(HERE, "worker.py"), "--controller", controller_url, "--slots", str(slots),
                   "--worker-id", f"local-{index}"]
        return subprocess.Popen(command, stdout=open(log_dir / f"worker_{index}.log", "w"), stderr=subprocess.STDOUT,
                                env=os.environ.copy())
    controller._spawn_worker = _spawn_worker


def insist(run, what: str, attempts: int = 3) -> None:
    """tau2-bench 1.0.1 raises an error in the grading of a single call once all the other calls are done. ``run`` is called again
    then; it makes only the calls that are missing."""
    for attempt in range(1, attempts + 1):
        try:
            return run()
        except Exception:  # noqa: BLE001 - the domains after this one still have to be run
            traceback.print_exc()
            print(f"{what}: an error inside tau2-bench, attempt {attempt} of {attempts}", file=sys.stderr, flush=True)


def main() -> None:
    version, out, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    domains = []
    while "--domain" in rest:
        i = rest.index("--domain")
        domains.append(rest[i + 1])
        del rest[i:i + 2]
    domains = domains or list(DOMAINS)
    patches.prepare_environment()
    patches.install(version)
    names = patches.models(version)
    common = ["--audio-native", "--audio-native-provider", "openai", "--audio-native-model", os.environ["REALTIME_MODEL"],
              "--speech-complexity", "regular", "--max-concurrency", os.environ.get("CONCURRENCY", "8"),
              "--user-llm", names["caller"], "--review-model", names["review"], "--verbose-logs"]
    if "--num-trials" not in rest:
        common += ["--num-trials", "1"]
    from tau2.cli import main as tau2

    if version == "2.0":
        workers_with_patches()
        effort = {"reasoning_effort": "low"}
        chosen = [a for d in domains for a in ("--domain", d)]
        sys.argv = ["tau2", "run", "--benchmark", "voice", "--language", "en", *chosen, *common, "--max-steps-seconds", "2400",
                    "--user-llm-args", json.dumps(effort),
                    "--communicate-judge", json.dumps({"model": names["judge"], "model_args": effort}),
                    "--save-to", os.path.join(out, "tau"), *rest]
        tau2()
        return
    for domain in domains:
        def run(domain=domain, target=os.path.join(out, f"tau-{domain}")) -> None:
            resume = ["--auto-resume"] if os.path.isdir(target) else []
            sys.argv = ["tau2", "run", "--domain", domain, *common, "--max-steps-seconds", "600",
                        "--user-llm-args", json.dumps({"temperature": 0.0}), "--save-to", target, *resume, *rest]
            tau2()
        insist(run, domain)


if __name__ == "__main__":
    main()
