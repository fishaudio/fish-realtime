"""pass@1 per domain and the mean of the three domains, from the calls tau2 saved.  score.py 2.0|1.0 OUTPUT_DIR

A call that ended in an infrastructure error is not scored: run the same run.sh command again and tau2 makes it again.
Below the scores: how soon the agent answered. A server that cannot keep up loses calls without any error message."""

import collections
import glob
import json
import os
import statistics
import sys

TASKS = {"2.0": {"airline": 50, "retail": 50, "telecom": 50}, "1.0": {"airline": 50, "retail": 114, "telecom": 114}}
ERRORS = {"infrastructure_error", "unexpected_error"}
LATE_S = 4.0                  # after 5 s of silence the simulated caller speaks again, into the answer


def speech(ticks: list, side: str) -> list:
    """[first, end) of each stretch of speech, in ticks; gaps of less than a second belong to it."""
    spans: list = []
    for i, tick in enumerate(ticks):
        if (tick.get(side) or {}).get("contains_speech"):
            if spans and i - spans[-1][1] < 5:
                spans[-1][1] = i + 1
            else:
                spans.append([i, i + 1])
    return spans


def answer_times(call: dict) -> list:
    """Seconds from the end of what the caller said to the agent's answer, in the call's own time. Callers who spoke again before
    any answer came count with the time until then, unless they only paused."""
    ticks = call.get("ticks") or []
    agent = speech(ticks, "agent_chunk")
    caller = [span for span in speech(ticks, "user_chunk") if span[1] - span[0] >= 4]          # shorter than 0.8 s: "mm-hm"
    seconds = (ticks[0].get("tick_duration_seconds") or 0.2) if ticks else 0.2
    times, waiting = [], False                                         # waiting: what the caller said before is still unanswered
    for n, (_, end) in enumerate(caller):
        answer = next((first for first, _ in agent if first >= end - 2), len(ticks))
        again = caller[n + 1][0] if n + 1 < len(caller) else len(ticks)
        overdue, waiting = waiting and answer < end, False
        if answer < len(ticks) and answer <= again + 1:
            if not overdue:
                times.append(max(0, answer - end) * seconds)
        elif again < len(ticks) and (again - end) * seconds >= LATE_S:
            times.append((again - end) * seconds)
            waiting = True
    return times


def main(version: str, out: str) -> None:
    pattern = {"2.0": "tau/en-{}/simulations/*.json", "1.0": "tau-{}/simulations/*.json"}[version]
    trials: dict = collections.defaultdict(dict)
    times: list = []
    for domain, size in TASKS[version].items():
        cells = collections.defaultdict(dict)
        for path in sorted(glob.glob(os.path.join(out, pattern.format(domain))), key=os.path.getmtime):
            with open(path) as handle:
                call = json.load(handle)
            failed = str(call.get("termination_reason")).split(".")[-1].lower() in ERRORS or not call.get("reward_info")
            calls = cells[call.get("trial") or 0]
            if failed:
                calls.setdefault(str(call["task_id"]), None)           # made again later, or still to be made again
            else:
                calls[str(call["task_id"])] = float(call["reward_info"]["reward"] >= 1)
                times += answer_times(call)
        for trial, calls in sorted(cells.items()):
            scored = [r for r in calls.values() if r is not None]
            complete = len(scored) == size
            if scored:
                share = 100 * statistics.mean(scored)
                note = "" if complete else f"   incomplete: {len(scored)} of {size} tasks scored"
                print(f"trial {trial + 1}  {domain:8s} {sum(scored):.0f}/{len(scored)} = {share:.1f}%{note}")
            if complete:
                trials[trial][domain] = share
    full = [statistics.mean(t.values()) for t in trials.values() if len(t) == 3]
    if full:
        print(f"tau-Voice {version}: {statistics.mean(full):.1f} (mean of the three domains, {len(full)} trial(s))")
    if times:
        late = sum(t > LATE_S for t in times) / len(times)
        print(f"The agent answered after {statistics.median(times):.1f} s (median); "
              f"{100 * late:.0f}% of its answers took more than {LATE_S:.0f} s.")
        if late > 0.2:                                                  # 3 to 13% in healthy runs
            print("That is too slow for a fair score: the caller keeps talking into the answers. If the agent runs on your\n"
                  "own GPUs, one of its servers is probably overloaded, most often the speech server: lower CONCURRENCY or\n"
                  "give it more GPU, and run again.")


if __name__ == "__main__":
    main(*sys.argv[1:3])
