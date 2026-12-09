# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""What the served lane actually delivers, priced against the law.

Every other module in this project measures a pass in isolation.  This one
reads three captures taken from a live `llama-server` on the same card and asks
the only question a user cares about: does the law predict what the API returns?

The captures are in `data/raw/served-lane/`:

  workload.json   single-stream throughput, concurrency at 1/2/4/8,
                  and eight tool-call-shaped generations
  decompose.json  one request decomposed into prompt, generation and the
                  remainder the server does not account for
  prefill.json    prompt processing at 124 to 21 969 tokens

Three findings, all arithmetic on those files:

  1. The law predicts a real served pass to within 10 %, high side, on rows it
     was not fitted on and through a different binary running a drafter.
  2. Concurrency on the captured lane delivers 1.00x, because the server was
     started with one slot.  The batching lever is a configuration choice.
  3. A real tool call pays a fixed per-request charge (prompt handling and slot
     setup, ~290 ms even on a cache hit) that the three-term tool price does
     not contain.

Usage
-----
    python3 src/served_lane.py                      # print the comparison
    python3 src/served_lane.py --json tables/served_lane.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from typing import Dict, List

try:  # import shape depends on how this module is invoked
    from .cost_law import CostLaw, fit_cost_law, load_benchmark_rows
except ImportError:  # pragma: no cover
    from cost_law import CostLaw, fit_cost_law, load_benchmark_rows

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw", "served-lane")

# The lane these captures came from, for anyone re-measuring: one slot, a
# dflash2 drafter capped at eight draft tokens, 262144 tokens of context.
LANE = {
    "alias": "qwen38-27b-cyber",
    "context": 262144,
    "slots": 1,
    "drafter": "draft-dflash2, --spec-draft-n-max 8, probabilistic sampling",
}


def load_capture(name: str, directory: str = DEFAULT_DIRECTORY) -> dict:
    """Read one captured measurement."""
    with open(os.path.join(directory, name), encoding="utf-8") as handle:
        return json.load(handle)


def served_pass(stream: dict, law: CostLaw) -> dict:
    """Recover the pass count, the rows it carried, and what it cost.

    llama-server reports tokens and accepted drafts, not passes.  It does not
    need to: every pass emits exactly one base token plus the drafts it
    accepted, so `passes = predicted_n - accepted`.  The rows a pass carried
    are that one base row plus the drafts attempted.
    """
    predicted_n = stream["completion_tokens"]
    accepted = stream["draft_accepted"] or 0
    drafted = stream["draft_n"] or 0
    passes = predicted_n - accepted
    if passes <= 0:
        raise ValueError("no pass to price: %r" % (stream,))
    rows = 1.0 + drafted / passes
    predicted_ms = 1000.0 * predicted_n / stream["predicted_per_second"]
    served_ms = predicted_ms / passes
    law_ms = law.step_ms(rows)
    return {
        "tokens": predicted_n,
        "accepted_drafts": accepted,
        "drafted_tokens": drafted,
        "passes": passes,
        "rows_per_pass": rows,
        "tokens_per_pass": predicted_n / passes,
        "served_ms_per_pass": served_ms,
        "law_ms_per_pass": law_ms,
        "law_error_percent": 100.0 * (law_ms - served_ms) / served_ms,
        "served_tokens_per_second": stream["predicted_per_second"],
    }


def concurrency(workload: dict) -> Dict[int, dict]:
    """Speedup of N concurrent requests over the same N served serially."""
    table = {}
    for count, row in sorted(workload["concurrency"].items()):
        table[int(count)] = {
            "concurrent_wall_ms": row["concurrent_wall_ms"],
            "sequential_wall_ms": row["sequential_wall_ms"],
            "speedup": row["speedup_of_concurrent_over_sequential"],
            "slowest_ms": row["slowest_request_ms"],
            "fastest_ms": row["fastest_request_ms"],
        }
    return table


def prefill(prefill_rows: List[dict]) -> dict:
    """Prefill rate at the largest prompt, and the fixed part below it."""
    last = max(prefill_rows, key=lambda row: row["prompt_n"])
    first = min(prefill_rows, key=lambda row: row["prompt_n"])
    slope = ((last["prompt_ms"] - first["prompt_ms"])
             / (last["prompt_n"] - first["prompt_n"]))
    intercept = first["prompt_ms"] - slope * first["prompt_n"]
    return {
        "asymptote_ms_per_token": slope,
        "asymptote_tokens_per_second": 1000.0 / slope,
        "fixed_ms": intercept,
        "largest_prompt_tokens": last["prompt_n"],
        "largest_prompt_ms": last["prompt_ms"],
        "largest_tokens_per_second": 1000.0 * last["prompt_n"] / last["prompt_ms"],
    }


def per_request(decompose: dict) -> dict:
    """The split a user waits through, for a fresh and a repeated prompt."""
    out = {}
    for name in ("fresh_prompts", "cached_prompts"):
        summary = decompose[name]
        out[name] = {
            "median_wall_ms": summary["median_wall_ms"],
            "median_prompt_ms": summary["median_prompt_ms"],
            "median_predicted_ms": summary["median_predicted_ms"],
            "median_unaccounted_ms": summary["median_unaccounted_ms"],
            "prompt_tokens": summary["median_prompt_tokens"],
            "cached_tokens": summary["median_cache_tokens"],
            "total_wall_ms": summary["total_wall_ms"],
        }
    out["builtin_transport_ms_per_call"] = decompose["builtin_transport_ms_per_call"]
    return out


def summarise(directory: str = DEFAULT_DIRECTORY) -> dict:
    """Everything this module knows, as one document."""
    workload = load_capture("workload.json", directory)
    decompose = load_capture("decompose.json", directory)
    prefill_rows = load_capture("prefill.json", directory)

    law, _fit_rows, _held_out = fit_cost_law(
        load_benchmark_rows(os.path.join(PROJECT_ROOT, "data", "raw",
                                         "lane-sweep7b")))

    passes = {}
    for cap, stream in workload["single_stream"].items():
        passes[str(cap)] = served_pass(stream, law)

    concurrency_table = concurrency(workload)
    prefill_summary = prefill(prefill_rows)
    request_split = per_request(decompose)

    actual_ms = request_split["fresh_prompts"]["total_wall_ms"]
    artifact_serial_ms = 2856.065          # tables/tool_pricing.json, 8 x 30 tok
    artifact_batched_ms = 658.652

    return {
        "lane": LANE,
        "law": {
            "fixed_cost_ms": law.fixed_cost_ms,
            "linear_coefficient_ms_per_row": law.linear_coefficient_ms_per_row,
            "quadratic_coefficient_ms_per_row_squared":
                law.quadratic_coefficient_ms_per_row_squared,
        },
        "served_pass": passes,
        "concurrency": concurrency_table,
        "prefill": prefill_summary,
        "per_request": request_split,
        "tool_call_check": {
            "calls": 8,
            "measured_ms": actual_ms,
            "artifact_serial_ms": artifact_serial_ms,
            "artifact_batched_ms": artifact_batched_ms,
            "optimism_vs_serial": actual_ms / artifact_serial_ms,
            "optimism_vs_batched": actual_ms / artifact_batched_ms,
        },
    }


def report(document: dict) -> str:
    """The comparison as text a person can read."""
    lines = []
    lines.append("served lane: %s, %d slot(s), ctx %d"
                 % (document["lane"]["alias"], document["lane"]["slots"],
                    document["lane"]["context"]))
    lines.append("")
    lines.append("%-9s %-7s %-8s %-9s %-9s %-9s" % (
        "cap", "passes", "rows", "served ms", "law ms", "error"))
    for cap, row in sorted(document["served_pass"].items(), key=lambda kv: int(kv[0])):
        lines.append("%-9s %-7d %-8.2f %-9.2f %-9.2f %+.1f %%   (%.1f tok/s)" % (
            cap, row["passes"], row["rows_per_pass"],
            row["served_ms_per_pass"], row["law_ms_per_pass"],
            row["law_error_percent"], row["served_tokens_per_second"]))
    lines.append("")
    lines.append("concurrency: " + "  ".join(
        "%dx %.2fx" % (count, row["speedup"])
        for count, row in sorted(document["concurrency"].items())))
    lines.append("prefill:     %.0f tok/s at %d tokens, %.2f ms/token, fixed %.0f ms"
                 % (document["prefill"]["largest_tokens_per_second"],
                    document["prefill"]["largest_prompt_tokens"],
                    document["prefill"]["asymptote_ms_per_token"],
                    document["prefill"]["fixed_ms"]))
    fresh = document["per_request"]["fresh_prompts"]
    cached = document["per_request"]["cached_prompts"]
    lines.append("one call:    fresh %.0f ms (prompt %.0f + gen %.0f + %.1f), "
                 "repeated %.0f ms"
                 % (fresh["median_wall_ms"], fresh["median_prompt_ms"],
                    fresh["median_predicted_ms"], fresh["median_unaccounted_ms"],
                    cached["median_wall_ms"]))
    check = document["tool_call_check"]
    lines.append("8 tool calls: measured %.0f ms vs artifact %.0f serial / %.0f "
                 "batched  (%.1fx / %.1fx optimistic)"
                 % (check["measured_ms"], check["artifact_serial_ms"],
                    check["artifact_batched_ms"], check["optimism_vs_serial"],
                    check["optimism_vs_batched"]))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH",
                        help="write the summary as JSON to PATH")
    parser.add_argument("--directory", default=DEFAULT_DIRECTORY,
                        help="where the captures live")
    arguments = parser.parse_args()

    document = summarise(arguments.directory)
    print(report(document))
    if arguments.json:
        os.makedirs(os.path.dirname(os.path.abspath(arguments.json)),
                    exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(document, handle, indent=1, sort_keys=True)
            handle.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
