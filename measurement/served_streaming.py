#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Streaming against not streaming, same prompt, same cap, repeated.

The first measurement had a streaming request finish in 1327 ms against 606 ms
for the same request without streaming, with a time-to-first-content of
1134 ms -- later than the whole non-streaming call.  One sample is not a
finding, so this repeats it.
"""
import json
import statistics
import sys
import time
import urllib.request

ENDPOINT = "http://127.0.0.1:8082/v1/chat/completions"
PROMPT = "Name three prime numbers between 10 and 30, comma separated."
SAMPLES = 5


def payload(stream, max_tokens=32):
    return json.dumps({
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }).encode()


def plain():
    request = urllib.request.Request(
        ENDPOINT, data=payload(False),
        headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        body = json.loads(response.read())
    return {
        "total_ms": (time.perf_counter() - started) * 1000.0,
        "server_ms": (body["timings"]["prompt_ms"]
                      + body["timings"]["predicted_ms"]),
        "tokens": body["usage"]["completion_tokens"],
    }


def streamed():
    request = urllib.request.Request(
        ENDPOINT, data=payload(True),
        headers={"Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    started = time.perf_counter()
    first = None
    count = 0
    with urllib.request.urlopen(request, timeout=300) as response:
        while True:
            line = response.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").strip()
            if not text.startswith("data: "):
                continue
            data = text[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            if first is None and (delta.get("content")
                                  or delta.get("reasoning_content")):
                first = (time.perf_counter() - started) * 1000.0
            count += 1
    return {
        "time_to_first_content_ms": first,
        "total_ms": (time.perf_counter() - started) * 1000.0,
        "chunks": count,
    }


def main():
    plain()                                              # warm
    plain_rows = [plain() for _ in range(SAMPLES)]
    stream_rows = [streamed() for _ in range(SAMPLES)]

    report = {
        "samples": SAMPLES,
        "prompt": PROMPT,
        "max_tokens": 32,
        "plain": {
            "total_ms_median": statistics.median(r["total_ms"] for r in plain_rows),
            "server_ms_median": statistics.median(r["server_ms"] for r in plain_rows),
            "tokens": plain_rows[0]["tokens"],
            "rows": plain_rows,
        },
        "streamed": {
            "time_to_first_ms_median": statistics.median(
                r["time_to_first_content_ms"] for r in stream_rows),
            "total_ms_median": statistics.median(r["total_ms"] for r in stream_rows),
            "chunks_median": statistics.median(r["chunks"] for r in stream_rows),
            "rows": stream_rows,
        },
    }
    report["streaming_overhead_total_ms"] = (
        report["streamed"]["total_ms_median"] - report["plain"]["total_ms_median"])
    report["streaming_overhead_percent"] = 100.0 * (
        report["streamed"]["total_ms_median"] / report["plain"]["total_ms_median"]
        - 1.0)
    json.dump(report, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
