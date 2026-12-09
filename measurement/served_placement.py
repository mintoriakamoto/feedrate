#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure which server placement makes a tool call fastest.

A placement is (slots, drafter, context pool).  The same binary and the same
weights admit all of them, and they do not agree: one slot with the drafter
wins one stream, eight slots without it wins aggregate, and every request pays
a fixed prompt charge none of them removes.

This driver produces `data/raw/served-placement/`.  It needs a live
`llama-server`; it does not load the model itself.  Give it a command that
restarts the lane into a new placement and it walks the matrix; leave it out and
it probes whatever is already running.

    # walk the matrix (the command is yours; any shell string works)
    python3 measurement/served_placement.py \\
        --restart-cmd 'systemctl --user restart lab-lane' \\
        --placement 1:none 1:draft8 4:none 4:draft8 8:none \\
        --out data/raw/served-placement/raw.jsonl

    # probe the lane as it is
    python3 measurement/served_placement.py --placement 1:none

The lane must be started with the placement's flags before each step.  This
driver cannot change them, because how a server is launched is not portable.

Placement syntax is `<slots>:<none|draftN|ngram>`, for example `8:draft8`.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
PROPS = "http://127.0.0.1:8082/props"
HEALTH = "http://127.0.0.1:8082/health"

PROMPT = "Reply with one short sentence about the number seven."
TOOL_PROMPT = "Reply with the name of one tool."

SYSTEM = """You are a coding agent. Use the tools provided.
Available tools:
  read_file(path: string) -> string
  write_file(path: string, content: string) -> boolean
  run_command(command: string, timeout_ms: integer) -> object
  search_repo(query: string, glob: string) -> array
  list_directory(path: string) -> array
Reply with exactly one JSON object and nothing else:
{"name": "<tool name>", "arguments": {<arguments>}}"""

CASES = [
    "Read the file src/main.rs.",
    "Write the text 'hello' to notes.txt.",
    "Run cargo test with a 60 second timeout.",
    "Search the repo for TODO in **/*.rs.",
    "List the directory src/.",
    "Read the file README.md.",
]


def call(prompt, max_tokens=128, system=None):
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    payload = json.dumps({"messages": messages, "max_tokens": max_tokens,
                          "temperature": 0.0}).encode()
    request = urllib.request.Request(
        ENDPOINT, data=payload, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.loads(response.read())
    timings = body.get("timings", {})
    return {
        "wall_ms": (time.perf_counter() - started) * 1000.0,
        "tokens": body["usage"]["completion_tokens"],
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "draft_n": timings.get("draft_n") or 0,
        "accepted": timings.get("draft_n_accepted") or 0,
    }


def burst(count, max_tokens, prompt):
    results = [None] * count
    barrier = threading.Barrier(count)

    def worker(index):
        barrier.wait()
        try:
            results[index] = call(prompt, max_tokens)
        except Exception as error:                       # noqa: BLE001
            results[index] = {"error": repr(error), "wall_ms": 0.0,
                              "tokens": 0, "prompt_ms": 0.0, "draft_n": 0,
                              "accepted": 0}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = (time.perf_counter() - started) * 1000.0
    tokens = sum(row["tokens"] for row in results)
    return {
        "requests": count,
        "tokens": tokens,
        "wall_ms": wall,
        "aggregate_tokens_per_second": 1000.0 * tokens / wall if wall else 0.0,
        "slowest_ms": max(row["wall_ms"] for row in results),
        "fastest_ms": min(row["wall_ms"] for row in results),
        "rows": results,
    }


def summarise_tools(rows):
    drafted = sum(row["draft_n"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    passes = max(tokens - accepted, 1e-9)
    return {
        "requests": len(rows),
        "tokens": tokens,
        "draft_n": drafted,
        "accepted": accepted,
        "acceptance": (accepted / drafted) if drafted else None,
        "rows_per_pass": tokens / passes if accepted else 1.0,
        "tokens_per_second_median": statistics.median(
            1000.0 * row["tokens"] / row["wall_ms"] for row in rows),
        "wall_ms_median": statistics.median(row["wall_ms"] for row in rows),
        "prompt_ms_median": statistics.median(row["prompt_ms"] or 0.0
                                              for row in rows),
    }


def lane_props():
    with urllib.request.urlopen(PROPS, timeout=10) as response:
        document = json.loads(response.read())
    return {
        "total_slots": document.get("total_slots"),
        "n_ctx_per_slot": document.get("default_generation_settings", {}).get(
            "n_ctx"),
    }


def probe(name):
    """Everything one placement is asked for."""
    call(PROMPT, 8)                                   # warm
    singles = [call(PROMPT, 128) for _ in range(3)]
    single_tps = statistics.median(
        1000.0 * row["tokens"] / row["wall_ms"] for row in singles)
    tool_rows = [call(case, 96, SYSTEM) for case in CASES]
    prose_rows = [call("Explain in one sentence why the sky appears blue.",
                       96) for _ in range(4)]
    return {
        "name": name,
        "lane": lane_props(),
        "single_tokens_per_second": single_tps,
        "single_acceptance": (singles[0]["accepted"] / singles[0]["draft_n"]
                              if singles[0]["draft_n"] else None),
        "burst4": burst(4, 128, PROMPT),
        "burst8": burst(8, 128, PROMPT),
        "tool8": burst(8, 30, TOOL_PROMPT),
        "tool_calls": summarise_tools(tool_rows),
        "prose": summarise_tools(prose_rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placement", nargs="+", default=["1:none"],
                        help="<slots>:<none|draftN|ngram>, one per step")
    parser.add_argument("--restart-cmd", default=None,
                        help="shell command that restarts the lane; omit to "
                             "probe the running one")
    parser.add_argument("--out", default=None,
                        help="append one JSON line per placement here")
    arguments = parser.parse_args()

    import subprocess

    for spec in arguments.placement:
        slots, kind = spec.split(":", 1)
        name = "%sslots-%s" % (slots, kind)
        print("=== %s" % name, flush=True)
        if arguments.restart_cmd:
            subprocess.run(arguments.restart_cmd, shell=True, check=True)
            deadline = time.time() + 300
            ready = False
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(HEALTH, timeout=3) as response:
                        if response.status == 200:
                            ready = True
                            break
                except Exception:                        # noqa: BLE001
                    time.sleep(2.0)
            if not ready:
                record = {"name": name, "error": "lane did not become healthy"}
                print("    ERROR %s" % record["error"], flush=True)
                if arguments.out:
                    with open(arguments.out, "a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                continue
            time.sleep(1.5)
        record = probe(name)
        print("    single %.1f t/s | 8-way %.2fx | 8 calls %.0f ms | "
              "call %.0f ms (acc %s)" % (
                  record["single_tokens_per_second"],
                  record["burst8"]["aggregate_tokens_per_second"]
                  / record["single_tokens_per_second"],
                  record["tool8"]["wall_ms"],
                  record["tool_calls"]["wall_ms_median"],
                  ("%.3f" % record["tool_calls"]["acceptance"])
                  if record["tool_calls"]["acceptance"] else "n/a"),
              flush=True)
        if arguments.out:
            with open(arguments.out, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
    if arguments.out:
        print("appended to %s" % arguments.out)


if __name__ == "__main__":
    main()