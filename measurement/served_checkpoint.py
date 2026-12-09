#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure the per-request context checkpoint and the flag that removes it.

The server copies its recurrent state into a context checkpoint before it
answers, then restores and discards it on the next request. On a 65-layer
hybrid model 48 of those layers are SSM, so the state is 149.6 MiB and the copy
is about 117 ms of a 246 ms prompt eval.

This driver produces `data/raw/served-checkpoint/`. It needs a live
`llama-server` and it cannot change that server's flags itself, because how a
server is launched is not portable. Give it a command that restarts the lane
with `{ctxcp}` substituted, and it walks the values:

    python3 measurement/served_checkpoint.py \
        --restart-cmd 'systemctl --user restart lane@ctxcp-{ctxcp}' \
        --ctxcp 32 0 1 --out data/raw/served-checkpoint/raw.json

For each value it measures, in milliseconds of `prompt_ms` from the server's own
timings:

    short        three fresh four-token prompts
    long_cold    three different 1.1 k-token prompts (prefix not shared)
    long_warm    the same 1.1 k-token prompt three times (prefix cached)

`per_call_ms` and the eight-call wall are measured separately, on a 30-token
generation, because that is the number a client feels:

    --tool-calls 6 --burst 8

The per-phase trace that shows the copy is a server log, not an API field. Run
the lane with `-lv 4` and pass the journal:

    --journal /var/log/lane/server.log        # wherever your unit writes

`--journal` prints the phase table alone and exits.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"

SHORT = "Say hi."
TOOL_CALL = ("Read the file /etc/hosts and report how many lines mention "
             "localhost. Answer with the number only.")

BASE = ("You are reviewing a C file. Report the first memory-safety defect, "
        "with the line and the fix.\n\n")
BODY = "\n".join("int f%d(char *p) { char buf[16]; strcpy(buf, p); "
                 "return buf[0]; }" % i for i in range(40))

PHASES = ("restored context checkpoint", "created context checkpoint",
          "init sampler", "reserve took", "prompt eval time")


def long_prompt(salt: int) -> str:
    return BASE + ("variant %d\n" % salt) + BODY


def call(prompt: str, max_tokens: int = 4) -> dict:
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    request = urllib.request.Request(
        ENDPOINT, data=payload, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        parsed = json.loads(response.read())
    timings = parsed.get("timings") or {}
    return {
        "wall_ms": (time.perf_counter() - started) * 1000.0,
        "prompt_ms": timings.get("prompt_ms") or 0.0,
        "predicted_ms": timings.get("predicted_ms") or 0.0,
        "tokens": parsed["usage"]["completion_tokens"],
        "accepted": timings.get("draft_n_accepted") or 0,
        "drafted": timings.get("draft_n") or 0,
    }


def healthy(deadline_seconds: int = 300) -> bool:
    deadline = time.time() + deadline_seconds
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                    ENDPOINT.replace("/v1/chat/completions", "/health"),
                    timeout=3) as response:
                if response.status == 200:
                    time.sleep(1.5)          # let the slot settle
                    return True
        except OSError:
            time.sleep(2.0)
    return False


def token_count(prompt: str) -> int:
    """The prompt's own token count, from the server's tokenizer."""
    url = ENDPOINT.replace("/v1/chat/completions", "/tokenize")
    request = urllib.request.Request(
        url, data=json.dumps({"content": prompt}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return len(json.loads(response.read())["tokens"])


def measure_run(label: str, ctxcp: str, extra: list, rounds: int,
                tool_calls: int, burst: int) -> dict:
    print("=== %s  (-ctxcp %s %s)"
          % (label, ctxcp, " ".join(extra)), flush=True)
    records = []
    for number in range(rounds):
        records.append({
            "case": "short",
            "prompt_ms": call(SHORT)["prompt_ms"],
        })
    for number in range(rounds):
        records.append({
            "case": "long_cold",
            "prompt_ms": call(long_prompt(number))["prompt_ms"],
        })
    for number in range(rounds):
        records.append({
            "case": "long_warm",
            "prompt_ms": call(long_prompt(0))["prompt_ms"],
        })

    entry = {
        "label": label,
        "flags": ["-ctxcp", ctxcp] + extra,
        "short_ms": statistics.median(r["prompt_ms"] for r in records
                                      if r["case"] == "short"),
        "long_cold_ms": statistics.median(r["prompt_ms"] for r in records
                                          if r["case"] == "long_cold"),
        "long_warm_ms": statistics.median(r["prompt_ms"] for r in records
                                          if r["case"] == "long_warm"),
        "records": records,
    }

    if tool_calls:
        call(TOOL_CALL, max_tokens=8)                     # warm, discarded
        rows = [call(TOOL_CALL, max_tokens=30)
                for _ in range(tool_calls)]
        entry["per_call_ms"] = statistics.median(r["wall_ms"] for r in rows)
        entry["prompt_ms"] = statistics.median(r["prompt_ms"] for r in rows)
        entry["predicted_ms"] = statistics.median(r["predicted_ms"]
                                                  for r in rows)
        entry["acceptance"] = (sum(r["accepted"] for r in rows)
                               / max(sum(r["drafted"] for r in rows), 1))
        entry["tokens_per_second"] = 1000.0 * statistics.median(
            r["tokens"] for r in rows) / entry["per_call_ms"]

    if burst:
        import concurrent.futures as futures

        def one(_):
            return call(TOOL_CALL, max_tokens=30)

        started = time.perf_counter()
        with futures.ThreadPoolExecutor(max_workers=burst) as pool:
            list(pool.map(one, range(burst)))
        entry["burst"] = burst
        entry["burst_ms"] = (time.perf_counter() - started) * 1000.0
    return entry


def trace_table(path: str, which: int = 0) -> int:
    """The phase table for one request, read from a `-lv 4` journal.

    A journal line carries a syslog prefix, so the server's clock stamp is
    found anywhere in the line, not at its start.  The kept slice runs from one
    `restored context checkpoint` line to the next, which is exactly one
    request.
    """
    with open(path, encoding="utf-8", errors="replace") as handle:
        raw = [line.rstrip("\n") for line in handle]

    kept = []
    for line in raw:
        if not any(phase in line for phase in PHASES):
            continue
        stamp = re.search(r"\b(\d+)\.(\d+)\.(\d+)\.(\d+)\b", line)
        kept.append((stamp, line.strip()))
    if not kept:
        print("no phase lines in %s" % path)
        return 1

    starts = [index for index, (_s, line) in enumerate(kept)
              if "restored context checkpoint" in line]
    if not starts:
        print("no `restored context checkpoint` line to anchor the slice")
        return 1
    if which >= len(starts):
        print("only %d requests in the journal" % len(starts))
        return 1
    start = starts[which]
    end = starts[which + 1] if which + 1 < len(starts) else len(kept)
    kept = kept[start:end]

    def millis(stamp) -> float:
        if not stamp:
            return 0.0
        minutes, seconds, millis_field, micros = (int(g) for g in stamp.groups())
        return (minutes * 60 + seconds) * 1000 + millis_field + micros / 1000.0

    print("phase table for one request (%d phase lines)" % len(kept))
    for index in range(len(kept) - 1):
        label = "?"
        for phase in PHASES:
            if phase in kept[index + 1][1]:
                label = phase
        print("  %8.1f ms  %s"
              % (millis(kept[index + 1][0]) - millis(kept[index][0]), label))
    for _stamp, line in kept:
        print("  | " + line)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart-cmd",
                        help="shell command; {ctxcp} is substituted")
    parser.add_argument("--ctxcp", nargs="+", default=["32", "0"],
                        help="values to walk, default 32 0")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--tool-calls", type=int, default=6)
    parser.add_argument("--burst", type=int, default=8)
    parser.add_argument("--journal", help="print the phase table and exit")
    parser.add_argument("--request", type=int, default=0,
                        help="which anchored request to print, default 0")
    parser.add_argument("--out", help="write the capture here")
    arguments = parser.parse_args()

    if arguments.journal:
        return trace_table(arguments.journal, arguments.request)

    if not arguments.restart_cmd:
        parser.error("--restart-cmd is required unless --journal is given")

    prompts = {"short": token_count(SHORT), "long": token_count(long_prompt(0))}
    print("prompt tokens: %s" % prompts, flush=True)

    report = []
    for value in arguments.ctxcp:
        command = arguments.restart_cmd.replace("{ctxcp}", value)
        subprocess.run(command, shell=True, check=True)
        if not healthy():
            print("   lane did not become healthy", flush=True)
            report.append({"label": "ctxcp-%s" % value,
                           "flags": ["-ctxcp", value],
                           "error": "unhealthy"})
            continue
        report.append(measure_run("ctxcp-%s" % value, value, [],
                                  arguments.rounds, arguments.tool_calls,
                                  arguments.burst))

    document = {"prompt_tokens": prompts, "runs": report}
    if arguments.out:
        with open(arguments.out, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=1)
            handle.write("\n")
        print("wrote %s" % arguments.out)

    print("\n%-12s %8s %10s %10s %10s %10s"
          % ("run", "short", "long cold", "long warm", "per call", "8 calls"))
    for entry in report:
        if entry.get("error"):
            print("%-12s %s" % (entry["label"], entry["error"]))
            continue
        print("%-12s %8.1f %10.1f %10.1f %10s %10s"
              % (entry["label"], entry["short_ms"], entry["long_cold_ms"],
                 entry["long_warm_ms"],
                 "%.0f" % entry["per_call_ms"]
                 if "per_call_ms" in entry else "-",
                 "%.0f" % entry["burst_ms"] if "burst_ms" in entry else "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
