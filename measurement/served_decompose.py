#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Decompose a real tool-call-shaped request end to end.

The repo prices a tool call as generation + decision + transport, with
transport measured as a process spawn (12.438 ms).  A harness does not spawn a
process, it makes an HTTP request and waits for the server to prefill the
prompt.  This measures the pieces the server itself reports:

    wall  =  prompt_ms  +  predicted_ms  +  unaccounted

and prints the ratio of each to what the artifact charges.
"""
import json
import statistics
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
SYSTEM = "You are a tool-using agent. Reply with one JSON tool call and nothing else."


def call(index, max_tokens=30):
    # Each call carries different content, the way a real loop does: a fresh
    # prompt is a cache miss, a repeated prompt is a hit.  Both are measured.
    prompt = f"Step {index}: look up record {1000 + index} and reply with the tool call."
    body = json.dumps({
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        payload = json.loads(response.read())
    wall_ms = (time.perf_counter() - started) * 1000.0
    t = payload.get("timings", {})
    u = payload.get("usage", {})
    prompt_ms = t.get("prompt_ms", 0.0)
    predicted_ms = t.get("predicted_ms", 0.0)
    return {
        "index": index,
        "wall_ms": wall_ms,
        "prompt_n": t.get("prompt_n"),
        "cache_n": t.get("cache_n"),
        "prompt_ms": prompt_ms,
        "predicted_ms": predicted_ms,
        "completion_tokens": u.get("completion_tokens"),
        "accounted_ms": prompt_ms + predicted_ms,
        "unaccounted_ms": wall_ms - prompt_ms - predicted_ms,
        "draft_n": t.get("draft_n"),
        "draft_accepted": t.get("draft_n_accepted"),
    }


def main():
    call(0)                                              # warm
    fresh = [call(i) for i in range(1, 9)]                # all distinct prompts
    repeated = [call(1) for _ in range(8)]                # same prompt: cache hit

    def summary(rows):
        walls = [r["wall_ms"] for r in rows]
        return {
            "calls": len(rows),
            "median_wall_ms": statistics.median(walls),
            "min_wall_ms": min(walls),
            "max_wall_ms": max(walls),
            "median_prompt_ms": statistics.median([r["prompt_ms"] for r in rows]),
            "median_predicted_ms": statistics.median([r["predicted_ms"] for r in rows]),
            "median_unaccounted_ms": statistics.median([r["unaccounted_ms"] for r in rows]),
            "median_prompt_tokens": statistics.median([r["prompt_n"] for r in rows]),
            "median_cache_tokens": statistics.median([r["cache_n"] for r in rows]),
            "total_wall_ms": sum(walls),
            "total_completion_tokens": sum(r["completion_tokens"] or 0 for r in rows),
        }

    out = {
        "fresh_prompts": summary(fresh),
        "cached_prompts": summary(repeated),
        "detail_fresh": fresh,
        "builtin_transport_ms_per_call": 12.438,
    }
    out["overhead_ratio_vs_builtin_transport"] = (
        out["fresh_prompts"]["median_unaccounted_ms"] / 12.438)
    json.dump(out, __import__("sys").stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
