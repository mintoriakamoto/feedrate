#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The transport tax, measured in the pieces a real client pays.

The first pass measured 1.2-1.4 ms of unaccounted time per call on loopback
with a fresh connection each time.  That undercounts four things a deployment
pays for:

  * a TCP connection, or worse a TLS handshake, per call when the client does
    not reuse a connection;
  * the prompt bytes uploaded on every call, which grow with the conversation;
  * a round trip to the server, which is 0 ms on loopback and not 0 anywhere
    else;
  * streaming, which the server must serialise and the client must parse.

Everything here except the wide-area terms is measured.  The wide-area terms
are arithmetic on the measured body size.
"""
import http.client
import json
import statistics
import sys
import time
import urllib.request

HOST = "127.0.0.1"
PORT = 8082
PATH = "/v1/chat/completions"
WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo "
         "lima mike november oscar papa quebec romeo sierra tango uniform "
         "victor whiskey xray yankee zulu").split()


def body(prompt, max_tokens=8, stream=False):
    return json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
        "cache_prompt": False,
    }).encode()


def fresh(prompt, max_tokens=8):
    """One request on a new connection, the way urllib does it."""
    payload = body(prompt, max_tokens)
    request = urllib.request.Request(
        "http://%s:%d%s" % (HOST, PORT, PATH), data=payload,
        headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        response.read()
    return (time.perf_counter() - started) * 1000.0


class KeepAlive:
    """One connection, many requests."""

    def __init__(self):
        self.connection = http.client.HTTPConnection(HOST, PORT, timeout=300)

    def call(self, prompt, max_tokens=8):
        payload = body(prompt, max_tokens)
        started = time.perf_counter()
        self.connection.request("POST", PATH, body=payload,
                                headers={"Content-Type": "application/json"})
        response = self.connection.getresponse()
        response.read()
        return (time.perf_counter() - started) * 1000.0

    def close(self):
        self.connection.close()


def streamed(prompt, max_tokens=16):
    """Server-sent events: time to first content token against time to last."""
    payload = body(prompt, max_tokens, stream=True)
    request = urllib.request.Request(
        "http://%s:%d%s" % (HOST, PORT, PATH), data=payload,
        headers={"Content-Type": "application/json",
                 "Accept": "text/event-stream"})
    started = time.perf_counter()
    first_content_ms = None
    with urllib.request.urlopen(request, timeout=300) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            if first_content_ms is None:
                chunk = json.loads(data)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    first_content_ms = (time.perf_counter() - started) * 1000.0
    return {
        "time_to_first_content_ms": first_content_ms,
        "total_ms": (time.perf_counter() - started) * 1000.0,
    }


def sizes():
    """Body bytes per prompt token, measured on the wire."""
    table = []
    for target in (200, 1000, 6000, 20000):
        prompt = " ".join(WORDS[i % len(WORDS)] for i in range(target))
        payload = body(prompt)
        request = urllib.request.Request(
            "http://%s:%d%s" % (HOST, PORT, PATH), data=payload,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            parsed = json.loads(response.read())
        prompt_tokens = parsed["timings"]["prompt_n"]
        table.append({
            "prompt_tokens": prompt_tokens,
            "body_bytes": len(payload),
            "bytes_per_prompt_token": len(payload) / prompt_tokens,
        })
    return table


def main():
    report = {}
    prompt = "Reply with the single word: ready"

    # warm
    fresh(prompt)

    fresh_times = [fresh(prompt) for _ in range(12)]
    keep = KeepAlive()
    keep.call(prompt)
    keep_times = [keep.call(prompt) for _ in range(12)]
    keep.close()

    report["connection"] = {
        "fresh_connection_ms_median": statistics.median(fresh_times),
        "fresh_connection_ms_min": min(fresh_times),
        "keep_alive_ms_median": statistics.median(keep_times),
        "keep_alive_ms_min": min(keep_times),
        "setup_cost_ms": (statistics.median(fresh_times)
                          - statistics.median(keep_times)),
        "samples": 12,
    }

    report["sizes"] = sizes()

    per_token = statistics.median(
        [row["bytes_per_prompt_token"] for row in report["sizes"]])

    # Wide-area arithmetic on the measured body size.  A harness that resends
    # the conversation uploads every byte of it on every call.
    report["wide_area_ms"] = {}
    for context in (1000, 8000, 32000):
        uploaded = per_token * context
        for link_mbps in (10, 100, 1000):
            for rtt_ms in (1, 20, 80):
                key = "%d tok on %d Mbit/s, %d ms rtt" % (
                    context, link_mbps, rtt_ms)
                report["wide_area_ms"][key] = {
                    "upload_bytes": uploaded,
                    "upload_ms": uploaded * 8.0 / (link_mbps * 1e6) * 1000.0,
                    "round_trips": 2,          # request head, then response
                    "rtt_ms": rtt_ms * 2,
                }

    report["streaming"] = streamed(prompt, 32)
    report["non_streaming_ms"] = statistics.median(
        [fresh(prompt, 32) for _ in range(3)])

    json.dump(report, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
