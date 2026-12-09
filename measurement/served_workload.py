#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Measure the served lane as a user meets it, then check the law against it.

Three questions, all answered by wall clock on 127.0.0.1:8082:

  1. What does one stream actually deliver, and how many passes do those
     tokens cost (the drafter makes one pass yield several tokens)?
  2. Does concurrency batch, or does it queue?  total_slots says 1, so the
     prediction is: N concurrent requests cost N x one request.
  3. Does the repo's own tool-call price (8 calls x 30 tokens) match what the
     lane charges for exactly that workload?

Stdlib only.  No writes to the server, no model changes, no process control.
"""
import json
import statistics
import sys
import threading
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
PROMPT = "List three one-word facts about the number 7, comma separated."


def one_request(max_tokens, timeout=300):
    body = json.dumps({
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    wall_ms = (time.perf_counter() - started) * 1000.0
    timings = payload.get("timings", {})
    usage = payload.get("usage", {})
    return {
        "wall_ms": wall_ms,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": timings.get("predicted_ms"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": timings.get("prompt_ms"),
        "draft_n": timings.get("draft_n"),
        "draft_accepted": timings.get("draft_n_accepted"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def fire_concurrent(count, max_tokens):
    """Start `count` requests as close together as the interpreter allows."""
    results = [None] * count
    barrier = threading.Barrier(count)

    def worker(index):
        barrier.wait()
        try:
            results[index] = one_request(max_tokens)
        except Exception as error:                       # noqa: BLE001
            results[index] = {"error": repr(error), "wall_ms": float("nan")}

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall_ms = (time.perf_counter() - started) * 1000.0
    return wall_ms, results


def fire_sequential(count, max_tokens):
    started = time.perf_counter()
    results = [one_request(max_tokens) for _ in range(count)]
    return (time.perf_counter() - started) * 1000.0, results


def tokens(results):
    return sum(r.get("completion_tokens") or 0 for r in results if r)


def median(values):
    return statistics.median([v for v in values if v == v])


def main():
    report = {"endpoint": ENDPOINT}

    one_request(8)                                       # warm the graph

    # 1. one stream, three output lengths
    streams = {}
    for length in (32, 128, 512):
        samples = [one_request(length) for _ in range(3)]
        accepted = [s["draft_accepted"] or 0 for s in samples]
        drafted = [s["draft_n"] or 0 for s in samples]
        streams[length] = {
            "predicted_per_second": median([s["predicted_per_second"] for s in samples]),
            "predicted_per_second_min": min(s["predicted_per_second"] for s in samples),
            "predicted_per_second_max": max(s["predicted_per_second"] for s in samples),
            "wall_ms": median([s["wall_ms"] for s in samples]),
            "completion_tokens": samples[0]["completion_tokens"],
            "draft_n": median(drafted),
            "draft_accepted": median(accepted),
            "acceptance": (statistics.fmean(accepted) / statistics.fmean(drafted)
                           if statistics.fmean(drafted) else None),
            "tokens_per_pass": (samples[0]["completion_tokens"]
                                / max(1.0, samples[0]["predicted_n"]
                                      / max(1.0, samples[0]["draft_n"] or 1))),
        }
    report["single_stream"] = streams

    # 2. concurrency: does it batch or queue?
    concurrency = {}
    for count in (1, 2, 4, 8):
        concurrent_wall, concurrent_results = fire_concurrent(count, 128)
        sequential_wall, sequential_results = fire_sequential(count, 128)
        concurrency[count] = {
            "concurrent_wall_ms": concurrent_wall,
            "sequential_wall_ms": sequential_wall,
            "concurrent_aggregate_tokens_per_second": (
                1000.0 * tokens(concurrent_results) / concurrent_wall),
            "sequential_aggregate_tokens_per_second": (
                1000.0 * tokens(sequential_results) / sequential_wall),
            "speedup_of_concurrent_over_sequential": (
                sequential_wall / concurrent_wall),
            "slowest_request_ms": max(r["wall_ms"] for r in concurrent_results
                                      if r and "wall_ms" in r),
            "fastest_request_ms": min(r["wall_ms"] for r in concurrent_results
                                      if r and "wall_ms" in r),
            "errors": [r.get("error") for r in concurrent_results
                       if r and "error" in r],
        }
    report["concurrency"] = concurrency

    # 3. eight tool-call-shaped generations, the price the repo publishes
    tool_wall, tool_results = fire_sequential(8, 30)
    tool_tokens = tokens(tool_results)
    report["tool_calls"] = {
        "calls": 8,
        "tokens_per_call_cap": 30,
        "completion_tokens": tool_tokens,
        "wall_ms_total": tool_wall,
        "wall_ms_per_call": tool_wall / 8.0,
        "aggregate_tokens_per_second": 1000.0 * tool_tokens / tool_wall,
        "predicted_ms_median": median([r["predicted_ms"] for r in tool_results]),
    }

    json.dump(report, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
