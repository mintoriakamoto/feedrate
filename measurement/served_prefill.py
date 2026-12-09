#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The cost the pass law does not price: prefilling the prompt.

A decode pass is a fixed weight read plus rows.  A prefill is M rows of *new*
tokens in one pass, which the same law should price at T(M) - except the law
was fit on 9-32 rows and prefill runs in the hundreds.  Measure it.

cache_prompt=false forces the whole prompt through every time, so prompt_n is
the real prefill count and prompt_ms the real prefill time.
"""
import json
import sys
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango uniform "
         "victor whiskey xray yankee zulu").split()


def filler(prompt_tokens):
    # ~1.15 tokens per word for this list; the response's prompt_n is truth.
    words = [WORDS[i % len(WORDS)] for i in range(int(prompt_tokens * 0.87))]
    return " ".join(words)


def prefill(target_tokens, max_tokens=4):
    body = json.dumps({
        "messages": [{"role": "user", "content": filler(target_tokens)}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": False,
    }).encode()
    request = urllib.request.Request(
        ENDPOINT, data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=900) as response:
        payload = json.loads(response.read())
    wall_ms = (time.perf_counter() - started) * 1000.0
    t = payload.get("timings", {})
    return {
        "target": target_tokens,
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "prompt_per_token_ms": t.get("prompt_per_token_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "predicted_ms": t.get("predicted_ms"),
        "wall_ms": wall_ms,
    }


def main():
    rows = []
    for target in (64, 256, 1024, 4096, 16384):
        row = prefill(target)
        rows.append(row)
        sys.stderr.write("%6d -> prompt_n %6d  %8.1f ms  %6.2f ms/token  "
                         "%7.1f tok/s  wall %.0f ms\n" % (
                             target, row["prompt_n"], row["prompt_ms"],
                             row["prompt_per_token_ms"] or 0.0,
                             row["prompt_per_second"] or 0.0, row["wall_ms"]))
        sys.stderr.flush()
    json.dump(rows, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
