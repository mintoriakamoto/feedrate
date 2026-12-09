#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Concurrency against a lane started with N slots.

`served_workload.py` measured a lane with one slot and found 1.01x.  This one
is for the same lane after it was restarted with `-np N`, and it reports what
changes: aggregate throughput, whether prefill is shared, and what eight
concurrent tool calls cost as a batch.

Usage:
    python3 measurement/served_slots.py > data/raw/served-lane/slots.json
"""
import json
import statistics
import sys
import threading
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
PROBE = "Reply with one short sentence about the number seven."


def one(max_tokens=128, prompt=PROBE):
    payload = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    request = urllib.request.Request(
        ENDPOINT, data=payload, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        body = json.loads(response.read())
    wall = (time.perf_counter() - started) * 1000.0
    timings = body.get("timings", {})
    return {
        "wall_ms": wall,
        "completion_tokens": body["usage"]["completion_tokens"],
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "draft_n": timings.get("draft_n"),
        "accepted": timings.get("draft_n_accepted"),
    }


def burst(count, max_tokens=128, prompt=PROBE):
    results = [None] * count
    barrier = threading.Barrier(count)

    def worker(index):
        barrier.wait()
        try:
            results[index] = one(max_tokens, prompt)
        except Exception as error:                        # noqa: BLE001
            results[index] = {"error": repr(error), "wall_ms": 0.0,
                              "completion_tokens": 0}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = (time.perf_counter() - started) * 1000.0
    tokens = sum(r["completion_tokens"] for r in results if r)
    return {
        "requests": count,
        "burst_wall_ms": wall,
        "tokens": tokens,
        "aggregate_tokens_per_second": 1000.0 * tokens / wall,
        "slowest_ms": max(r["wall_ms"] for r in results if r),
        "fastest_ms": min(r["wall_ms"] for r in results if r),
        "prompt_ms_sum": sum((r.get("prompt_ms") or 0.0) for r in results if r),
        "predicted_ms_median": statistics.median(
            [(r.get("predicted_ms") or 0.0) for r in results if r]),
        "errors": [r["error"] for r in results if r and "error" in r],
    }


def slots():
    with urllib.request.urlopen("http://127.0.0.1:8082/props", timeout=10) as r:
        document = json.loads(r.read())
    return {
        "total_slots": document.get("total_slots"),
        "n_ctx": document.get("default_generation_settings", {}).get("n_ctx"),
        "alias": document.get("model_alias"),
    }


def main():
    one(8)                                                # warm
    report = {"lane": slots(), "probe": PROBE}

    single = []
    for _ in range(3):
        single.append(one(128))
    report["one_stream"] = {
        "tokens_per_second_median": statistics.median(
            1000.0 * row["completion_tokens"] / row["wall_ms"]
            for row in single),
        "wall_ms_median": statistics.median(row["wall_ms"] for row in single),
        "tokens": single[0]["completion_tokens"],
    }

    report["bursts"] = []
    for count in (1, 2, 4, 8, 16):
        if count > (report["lane"]["total_slots"] or 1) * 4:
            continue
        rows = [burst(count) for _ in range(2)]
        best = max(rows, key=lambda row: row["aggregate_tokens_per_second"])
        report["bursts"].append({
            "requests": count,
            "aggregate_tokens_per_second": best["aggregate_tokens_per_second"],
            "burst_wall_ms": best["burst_wall_ms"],
            "slowest_ms": best["slowest_ms"],
            "fastest_ms": best["fastest_ms"],
            "speedup_over_one_stream": (
                best["aggregate_tokens_per_second"]
                / report["one_stream"]["tokens_per_second_median"]),
            "prefill_shared": best["prompt_ms_sum"] < 0.5 * count * 400.0,
        })

    # eight tool-call-shaped generations in one burst: what a parallel-calling
    # agent pays for the turn's calls.
    tool_wall = []
    for _ in range(2):
        tool_wall.append(burst(8, max_tokens=30,
                               prompt="Reply with the name of one tool."))
    best = max(tool_wall, key=lambda row: row["aggregate_tokens_per_second"])
    report["eight_tool_calls"] = {
        "burst_wall_ms": best["burst_wall_ms"],
        "slowest_ms": best["slowest_ms"],
        "fastest_ms": best["fastest_ms"],
        "tokens": best["tokens"],
        "aggregate_tokens_per_second": best["aggregate_tokens_per_second"],
    }

    json.dump(report, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
