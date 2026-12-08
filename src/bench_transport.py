# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Measure the two mechanisms a harness can use to run a per-tool-call hook.

A harness that fires a hook before every tool call has two ways to run it:

    subprocess   spawn a process, hand it a message, read a reply
    in-process   call a function that is already loaded

The difference is transport, not intelligence: the same decision costs the same
arithmetic either way, and only the crossing differs.  This script measures the
crossing on the machine that runs it, so a claim about hook overhead rests on a
local number instead of on a remembered one.

What is measured
----------------
    spawn      subprocess.run() of this interpreter with -c pass, wall clock,
               which is the floor for any per-call subprocess hook
    call       a loaded function reached through a dictionary, which is the
               floor for an in-process hook dispatch

Neither number is the cost of a decision.  The decision itself is measured by
the kerv kernels and priced in src/tool_pricing.py; these are the crossings
that carry it.

Usage
-----
    python3 src/bench_transport.py
    python3 src/bench_transport.py --write data/raw/dispatch/transport.json

The default prints and writes nothing.  --write is how the bundled artifact in
data/raw/dispatch was produced; re-running it on other hardware is expected to
move the numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT = os.path.join(
    PROJECT_ROOT, "data", "raw", "dispatch", "transport.json")

TRIALS = 11
CALLS_PER_TRIAL = 2000
SPAWNS_PER_TRIAL = 5


def _dispatch_table():
    """A loaded function reached through a dict: the in-process hook shape."""
    def approve(message):
        return message.get("verdict", "approve")

    table = {"pre_tool_call": approve, "post_tool_call": approve}
    return table


def measure_in_process() -> dict:
    table = _dispatch_table()
    message = {"tool": "read", "verdict": "approve"}
    trials = []
    for _ in range(TRIALS):
        start = time.perf_counter_ns()
        for _ in range(CALLS_PER_TRIAL):
            table["pre_tool_call"](message)
        trials.append((time.perf_counter_ns() - start) / CALLS_PER_TRIAL)
    return {
        "mechanism": "in_process_dispatch",
        "what": "loaded function reached through a dict, per call",
        "trials": TRIALS,
        "calls_per_trial": CALLS_PER_TRIAL,
        "median_ns": statistics.median(trials),
        "best_ns": min(trials),
        "all_ns": trials,
    }


def measure_subprocess() -> dict:
    interpreter = sys.executable
    trials = []
    for _ in range(TRIALS):
        start = time.perf_counter_ns()
        for _ in range(SPAWNS_PER_TRIAL):
            subprocess.run([interpreter, "-c", "pass"],
                           check=True, capture_output=True)
        trials.append((time.perf_counter_ns() - start)
                      / SPAWNS_PER_TRIAL / 1e6)
    return {
        "mechanism": "subprocess_spawn",
        "what": "interpreter start and exit with -c pass, per spawn",
        "trials": TRIALS,
        "spawns_per_trial": SPAWNS_PER_TRIAL,
        "median_ms": statistics.median(trials),
        "best_ms": min(trials),
        "all_ms": trials,
    }


def measure(interpreter_note: str = "") -> dict:
    in_process = measure_in_process()
    subprocess_result = measure_subprocess()
    ratio = (subprocess_result["median_ms"] * 1e6
             / in_process["median_ns"])
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "host_note": interpreter_note or "the machine that ran this script",
        "in_process": in_process,
        "subprocess": subprocess_result,
        "ratio_subprocess_over_in_process": ratio,
        "method": (
            "medians of %d trials; in-process %d calls per trial, "
            "subprocess %d spawns per trial" % (
                TRIALS, CALLS_PER_TRIAL, SPAWNS_PER_TRIAL)),
        "caveat": (
            "a spawn is a floor for a per-call subprocess hook, not the hook "
            "itself: a real hook also loads, parses and replies. The ratio is "
            "the transport difference, and it says nothing about the cost of "
            "the decision the hook carries."),
    }


def print_report(result: dict) -> None:
    in_process = result["in_process"]
    spawned = result["subprocess"]
    print("transport, measured on %s (python %s)"
          % (result["host_note"], result["python"]))
    print()
    print("  %-22s %12.1f ns/call" % ("in-process dispatch",
                                      in_process["median_ns"]))
    print("  %-22s %12.3f ms/spawn" % ("interpreter spawn",
                                       spawned["median_ms"]))
    print()
    print("  ratio                  %12.0fx" % (
        result["ratio_subprocess_over_in_process"]))
    print()
    print("  %s" % result["caveat"].replace(". ", ".\n  "))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure in-process dispatch against subprocess spawn.")
    parser.add_argument("--write", nargs="?", const=DEFAULT_OUTPUT,
                        help="write the measurement as json")
    parser.add_argument("--note", default="",
                        help="how this host should be described in the record")
    arguments = parser.parse_args()

    result = measure(arguments.note)
    print_report(result)

    if arguments.write:
        directory = os.path.dirname(os.path.abspath(arguments.write))
        os.makedirs(directory, exist_ok=True)
        with open(arguments.write, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, sort_keys=False)
            handle.write("\n")
        print()
        print("wrote %s" % arguments.write)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
