# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Price a tool-call workload as three separable terms.

An agent that calls tools pays for three different machines, and a claim about
"faster tool calls" is meaningless until it names which one it moved:

    generation  the model writes the call.  Priced by the pass law: a fixed
                weight read per pass plus a marginal row price, bounded by the
                acceptance curve.  Dominant, and measured here.
    decision    something decides whether to allow the call.  Priced by the
                kerv kernels: no shared weights, so no fixed term, and the
                rate is a pure feed question.  Measured here, per row.
    transport   how the hook crosses from the harness into whatever computes
                the decision.  Priced by a local benchmark of the two
                mechanisms.  Measured on this machine.

Only the first term lives on the card's weight read, and only the third is
under a harness author's control.  A change that reports one multiplier for
"tool calls" is almost always moving transport while the generation term —
seconds of model time — sits unmoved beside it.

Two source defects are priced here rather than repeated.  A historic note
reported an ~83,000x hook speedup whose own table gives 50 ms before and
5.3 us after, which is 9,434x.  The 83,019x figure is 440 ms divided by
5.3 us, so the note's multiplier implies a baseline 8.8x larger than the
baseline printed in the same row.  The transport benchmark below replaces the
multiplier with a measurement and states what each number is a floor for.

Usage
-----
    python3 src/tool_pricing.py
    python3 src/tool_pricing.py --calls 24 --tokens 30 --rows 8
    python3 src/tool_pricing.py --transport in_process --regime multi
    python3 src/tool_pricing.py --json tables/tool_pricing.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRECTORY = os.path.join(PROJECT_ROOT, "src")
sys.path.insert(0, SOURCE_DIRECTORY)

import admission  # noqa: E402

KERV_SUSTAINED_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "kerv", "sustained.json")
TRANSPORT_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "dispatch", "transport.json")

TRANSPORT_SUBPROCESS = "subprocess"
TRANSPORT_IN_PROCESS = "in_process"


def read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def kerv_rows_per_second() -> Dict[str, float]:
    """The fastest shipped kernel rate, and the card it was measured on."""
    records = read_json(KERV_SUSTAINED_PATH)
    row_rates = [record["rows_per_s"] for record in records
                 if "rows_per_s" in record]
    best_rows = max(row_rates)
    best_record = max(records, key=lambda r: r.get("rows_per_s", 0.0))
    return {
        "rows_per_second": best_rows,
        "working_set_megabytes": best_record["ws_mb"],
        "gigabytes_per_second": best_record["implied_gbs"],
        "source": os.path.relpath(KERV_SUSTAINED_PATH, PROJECT_ROOT),
    }


def transport_cost(mechanism: str) -> Dict[str, float]:
    """Per-call crossing cost, from the local benchmark artifact."""
    document = read_json(TRANSPORT_PATH)
    if mechanism == TRANSPORT_SUBPROCESS:
        milliseconds = document["subprocess"]["median_ms"]
        return {
            "mechanism": TRANSPORT_SUBPROCESS,
            "per_call_ms": milliseconds,
            "what": document["subprocess"]["what"],
            "ratio": document["ratio_subprocess_over_in_process"],
            "source": os.path.relpath(TRANSPORT_PATH, PROJECT_ROOT),
        }
    if mechanism == TRANSPORT_IN_PROCESS:
        nanoseconds = document["in_process"]["median_ns"]
        return {
            "mechanism": TRANSPORT_IN_PROCESS,
            "per_call_ms": nanoseconds / 1e6,
            "what": document["in_process"]["what"],
            "ratio": document["ratio_subprocess_over_in_process"],
            "source": os.path.relpath(TRANSPORT_PATH, PROJECT_ROOT),
        }
    raise ValueError("unknown transport %r" % (mechanism,))


def price_workload(
    calls: int = 8,
    tokens_per_call: int = 30,
    rows_per_call: int = 8,
    regime: str = admission.REGIME_SINGLE,
    transport: str = TRANSPORT_SUBPROCESS,
) -> dict:
    """Price one workload under batched and serial admission.

    The generation term comes from the admission controller, which is the same
    arithmetic the served lane uses: passes times step time, with a per-pass
    token yield taken from the measured acceptance curve.  The decision term
    is rows divided by the measured kernel rate.  The transport term is a per
    call crossing.
    """
    controller = admission.AdmissionController(
        admission.COST_LAWS[regime], admission.PROSE_ACCEPTANCE_CURVE, regime)

    generation = admission.price_tool_calls(
        controller, calls, tokens_per_call, rows_per_call)

    kerv = kerv_rows_per_second()
    rows_decided = calls  # one row per admitted call, the kernel's unit
    decision_ms = 1000.0 * rows_decided / kerv["rows_per_second"]

    crossing = transport_cost(transport)
    transport_ms = calls * crossing["per_call_ms"]

    batched_total = (generation["batched_total_ms"]
                     + decision_ms + transport_ms)
    serial_total = (generation["serial_total_ms"]
                    + decision_ms + transport_ms)

    def share(part: float, whole: float) -> float:
        return 100.0 * part / whole if whole else 0.0

    return {
        "workload": {
            "calls": calls,
            "tokens_per_call": tokens_per_call,
            "rows_per_call": rows_per_call,
            "regime": regime,
            "transport": transport,
        },
        "generation": {
            "batched_ms": generation["batched_total_ms"],
            "serial_ms": generation["serial_total_ms"],
            "tokens_per_pass": generation["tokens_per_pass"],
            "passes_per_call": generation["passes_per_call"],
            "admitted_per_pass": generation["admitted_per_pass"],
            "batched_gain_over_serial": generation["gain"],
        },
        "decision": {
            "rows": rows_decided,
            "ms": decision_ms,
            "rows_per_second": kerv["rows_per_second"],
            "gigabytes_per_second": kerv["gigabytes_per_second"],
            "source": kerv["source"],
        },
        "transport": {
            "mechanism": crossing["mechanism"],
            "per_call_ms": crossing["per_call_ms"],
            "total_ms": transport_ms,
            "what": crossing["what"],
            "ratio": crossing["ratio"],
            "source": crossing["source"],
        },
        "totals": {
            "batched_ms": batched_total,
            "serial_ms": serial_total,
            "gain": serial_total / batched_total if batched_total else 0.0,
            "generation_share_pct": share(generation["batched_total_ms"],
                                          batched_total),
            "decision_share_pct": share(decision_ms, batched_total),
            "transport_share_pct": share(transport_ms, batched_total),
        },
    }


def print_report(pricing: dict) -> None:
    workload = pricing["workload"]
    totals = pricing["totals"]
    generation = pricing["generation"]
    decision = pricing["decision"]
    transport = pricing["transport"]

    print("tool-call workload: %d calls x %d tokens, %d rows each, %s regime"
          % (workload["calls"], workload["tokens_per_call"],
             workload["rows_per_call"], workload["regime"]))
    print()
    print("  %-12s %14s %14s %9s" % ("term", "batched", "serial", "share"))
    print("  %-12s %11.3f ms %11.3f ms %8.2f%%"
          % ("generation", generation["batched_ms"],
             generation["serial_ms"], totals["generation_share_pct"]))
    print("  %-12s %14.3e %14.3e %8.4f%%"
          % ("decision", decision["ms"], decision["ms"],
             totals["decision_share_pct"]))
    print("  %-12s %14.3e %14.3e %8.4f%%"
          % ("transport", transport["total_ms"], transport["total_ms"],
             totals["transport_share_pct"]))
    print("  %-12s %11.3f ms %11.3f ms"
          % ("total", totals["batched_ms"], totals["serial_ms"]))
    print()
    print("  batching the generation term alone: %.2fx over serial"
          % generation["batched_gain_over_serial"])
    print("  including the crossings:            %.2fx over serial"
          % totals["gain"])
    print()
    print("  generation is %.1f%% of the batched cost.  The decision is %.2e%%"
          % (totals["generation_share_pct"], totals["decision_share_pct"]))
    print("  and the transport is %.1f%% at %s, %.3f ms per call."
          % (totals["transport_share_pct"], transport["mechanism"],
             transport["per_call_ms"]))
    print()
    print("  prices used")
    print("    decision kernel   %.1f x 10^9 rows/s, %.0f GB/s  (%s)"
          % (decision["rows_per_second"] / 1e9,
             decision["gigabytes_per_second"], decision["source"]))
    print("    transport         %s  (%s)"
          % (transport["what"], transport["source"]))
    print()
    print("  The generation term is model time and no hook can move it.  The")
    print("  decision term is 10^4 below it.  Only the transport term responds")
    print("  to a harness change, so a single multiplier quoted for tool calls")
    print("  is a transport number wearing the workload's name.")


def run_self_test() -> int:
    """Arithmetic on the bundled artifacts, not restatements of it."""
    checks = []

    def check(name: str, passed: bool) -> None:
        checks.append((name, passed))

    batched = price_workload(transport=TRANSPORT_SUBPROCESS)
    in_process = price_workload(transport=TRANSPORT_IN_PROCESS)

    check("generation dominates with a per-call subprocess transport",
          batched["totals"]["generation_share_pct"] > 80.0)
    check("generation is nearly all of it once transport is in-process",
          in_process["totals"]["generation_share_pct"] > 99.9)
    check("decision is negligible against generation",
          batched["totals"]["decision_share_pct"] < 0.01)
    check("in-process transport is cheaper than subprocess",
          in_process["transport"]["total_ms"]
          < batched["transport"]["total_ms"])
    check("switching transport does not change the generation term",
          abs(in_process["generation"]["batched_ms"]
              - batched["generation"]["batched_ms"]) < 1e-9)
    check("decision cost is one row per call at the measured rate",
          abs(batched["decision"]["ms"]
              - 1000.0 * 8 / batched["decision"]["rows_per_second"]) < 1e-12)

    # The retired multiplier: the doc's own rows give 50 ms / 5.3 us.
    retired = 50.0 / 0.0053
    check("the historic 83,000x resolves to 9,434x on its own rows",
          abs(retired - 9433.96) < 0.1)
    check("the 83,019x figure is 440 ms over 5.3 us",
          abs(440.0 / 0.0053 - 83018.87) < 0.1)
    check("so the multiplier implies a baseline 8.8x the printed one",
          abs((440.0 / 50.0) - 8.8) < 0.01)

    measured = read_json(TRANSPORT_PATH)
    check("transport artifact records both mechanisms",
          measured["in_process"]["median_ns"] > 0
          and measured["subprocess"]["median_ms"] > 0)
    check("transport ratio matches the two medians",
          abs(measured["subprocess"]["median_ms"] * 1e6
              / measured["in_process"]["median_ns"]
              - measured["ratio_subprocess_over_in_process"]) < 1.0)

    failed = [name for name, passed in checks if not passed]
    for name, passed in checks:
        print("  %s  %s" % ("PASS" if passed else "FAIL", name))
    print("SELFTEST %s (%d/%d)"
          % ("PASS" if not failed else "FAIL",
             len(checks) - len(failed), len(checks)))
    return 0 if not failed else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Price a tool-call workload as generation, decision and "
                    "transport.")
    parser.add_argument("--calls", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=30,
                        dest="tokens_per_call")
    parser.add_argument("--rows", type=int, default=8, dest="rows_per_call")
    parser.add_argument("--regime", choices=(admission.REGIME_SINGLE,
                                             admission.REGIME_MULTI),
                        default=admission.REGIME_SINGLE)
    parser.add_argument("--transport", choices=(TRANSPORT_SUBPROCESS,
                                                TRANSPORT_IN_PROCESS),
                        default=TRANSPORT_SUBPROCESS)
    parser.add_argument("--json", metavar="PATH")
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()

    if arguments.self_test:
        return run_self_test()

    pricing = price_workload(arguments.calls, arguments.tokens_per_call,
                             arguments.rows_per_call, arguments.regime,
                             arguments.transport)
    print_report(pricing)

    if arguments.json:
        directory = os.path.dirname(os.path.abspath(arguments.json))
        os.makedirs(directory, exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(pricing, handle, indent=1)
            handle.write("\n")
        print()
        print("wrote %s" % arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
