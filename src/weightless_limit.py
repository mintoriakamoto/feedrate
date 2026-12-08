# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""The zero-weight limit of the pass-priced law, measured on the same card.

A pass-priced machine pays its fixed cost because its immutable weights have to
be streamed once per forward.  Kerv's decision kernel has no shared weights at
all: its parameters are three scalars in registers, so every byte it reads is
tenant data and the fixed term is not paid.  The law degenerates to the
quadratic branch, and the measured rate becomes a pure feed question:

    rate = feed / bytes_per_decision

This module takes kerv's shipped kernels, run unmodified on this card, and
computes:

    rows per second and implied gigabytes per second for each encoding,
    against the read ceiling measured in data/raw/pass-probe;

    how many cards an 8e12 decisions/s claim needs, under every honest
    reading of the word decision;

    the bridge back to the pass law; one fixed cost in milliseconds is how
    many kerv decisions, and 8e12/s is how many pass-equivalents.

All measurements are medians of eleven trials of twenty launches, which is
kerv's own method.  The one-call-at-a-time run is included only to price the
launch overhead, which is why its rate is lower.

Usage
-----
    python3 src/weightless_limit.py
    python3 src/weightless_limit.py --json tables/kerv.json
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEASUREMENT_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw", "kerv")

CLAIM_PER_SECOND = 8e12

# A z-space row is one f32 reduced to 1.25 bytes packed; a 2-bit feature row is
# 2.25 bytes.  These are the encodings kerv's kernels consume.
BYTES_PER_ZSPACE_DECISION = 1.25
BYTES_PER_TWO_BIT_DECISION = 2.25

# One kernel reading any size of buffer, data/raw/pass-probe/scales.log.
READ_CEILING_GIGABYTES_PER_SECOND = 1482.0

# The lane's fixed cost, data/raw/lane-sweep7b.
LANE_FIXED_COST_MS = 26.5776

# The largest single-request working set kerv reports, for the launch-overhead
# comparison; both files contain a measurement at exactly this row count.
COMPARISON_ROWS = 16_777_216


@dataclass(frozen=True)
class DecisionRate:
    """One measured kernel throughput, with its encoding cost."""

    kernel: str
    rows_per_second: float
    gigabytes_per_second: Optional[float]
    bytes_per_decision: Optional[float]
    working_set_megabytes: Optional[float] = None


def read_measurement(filename: str) -> dict:
    """Read one bundled kerv measurement file."""
    path = os.path.join(MEASUREMENT_DIRECTORY, filename)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def sustained_rates() -> List[DecisionRate]:
    """The amortised decide_z ladder: 21, 42 and 84 MB working sets."""
    rates = []
    for record in read_measurement("sustained.json"):
        rates.append(DecisionRate(
            kernel="decide_z",
            rows_per_second=record["rows_per_s"],
            gigabytes_per_second=record["implied_gbs"],
            bytes_per_decision=BYTES_PER_ZSPACE_DECISION,
            working_set_megabytes=record["ws_mb"],
        ))
    return rates


def two_bit_rate() -> DecisionRate:
    """decide_2bit at the same row count as the comparison run."""
    record = read_measurement("sustained2.json")["2bit"]
    return DecisionRate(
        kernel="decide_2bit",
        rows_per_second=record["rows_per_s"],
        gigabytes_per_second=record["gbs"],
        bytes_per_decision=BYTES_PER_TWO_BIT_DECISION,
        working_set_megabytes=record["n"] * BYTES_PER_TWO_BIT_DECISION / 1e6,
    )


def multi_threshold_rate() -> DecisionRate:
    """decide_multi at M=16: one row yields fifteen threshold answers."""
    record = read_measurement("sustained2.json")["multi16"]
    return DecisionRate(
        kernel="decide_multi_M16",
        rows_per_second=record["answers_per_s"],
        gigabytes_per_second=None,
        bytes_per_decision=None,
        working_set_megabytes=record["n"] * BYTES_PER_ZSPACE_DECISION / 1e6,
    )


def single_call_rate() -> DecisionRate:
    """The same kernel timed one call at a time, to price launch overhead."""
    document = read_measurement("measured.json")
    for record in document["runs"]:
        if (record["kernel"] == "zspace"
                and record["n"] == COMPARISON_ROWS):
            return DecisionRate(
                kernel="decide_z_single_call",
                rows_per_second=record["rows_per_s"],
                gigabytes_per_second=record["implied_gbs"],
                bytes_per_decision=BYTES_PER_ZSPACE_DECISION,
                working_set_megabytes=record["n"] * BYTES_PER_ZSPACE_DECISION / 1e6,
            )
    raise SystemExit("no zspace record at %d rows" % COMPARISON_ROWS)


def cards_needed(claim_per_second: float) -> Dict[str, float]:
    """How many cards the claim needs under each reading of decision."""
    sustained = sustained_rates()
    fastest_l2 = max(sustained, key=lambda rate: rate.rows_per_second)
    largest_working_set = max(
        sustained, key=lambda rate: rate.working_set_megabytes or 0)
    return {
        "as z-space rows, L2 resident": claim_per_second
        / fastest_l2.rows_per_second,
        "as z-space rows, past L2": claim_per_second
        / largest_working_set.rows_per_second,
        "as 2-bit feature rows": claim_per_second
        / two_bit_rate().rows_per_second,
        "as M=16 threshold answers": claim_per_second
        / multi_threshold_rate().rows_per_second,
    }


def summarise(claim_per_second: float = CLAIM_PER_SECOND) -> dict:
    """Compute every number the paper quotes about the zero-weight limit."""
    sustained = sustained_rates()
    fastest = max(sustained, key=lambda rate: rate.rows_per_second)
    single = single_call_rate()
    # rows_per_second is rows / seconds, so seconds per launch is rows / rate.
    overhead_microseconds = (COMPARISON_ROWS / single.rows_per_second
                             - COMPARISON_ROWS / fastest.rows_per_second) * 1e6

    decisions_per_pass = (fastest.rows_per_second
                          * LANE_FIXED_COST_MS / 1000.0)
    pass_equivalents = claim_per_second / decisions_per_pass
    cross_check = (claim_per_second / fastest.rows_per_second
                   / (LANE_FIXED_COST_MS / 1000.0))

    return {
        "claim_per_second": claim_per_second,
        "sustained_rates": [
            {
                "kernel": rate.kernel,
                "rows_per_second": rate.rows_per_second,
                "gigabytes_per_second": rate.gigabytes_per_second,
                "bytes_per_decision": rate.bytes_per_decision,
                "working_set_megabytes": rate.working_set_megabytes,
                "fraction_of_read_ceiling": (
                    100.0 * rate.gigabytes_per_second
                    / READ_CEILING_GIGABYTES_PER_SECOND),
            }
            for rate in sustained
        ],
        "two_bit": {
            "rows_per_second": two_bit_rate().rows_per_second,
            "gigabytes_per_second": two_bit_rate().gigabytes_per_second,
            "fraction_of_read_ceiling":
                100.0 * two_bit_rate().gigabytes_per_second
                / READ_CEILING_GIGABYTES_PER_SECOND,
        },
        "multi_threshold": {
            "answers_per_second": multi_threshold_rate().rows_per_second,
        },
        "launch_overhead": {
            "single_call_rows_per_second": single.rows_per_second,
            "amortised_rows_per_second": fastest.rows_per_second,
            "overhead_microseconds": overhead_microseconds,
            "single_call_slower_percent":
                100.0 * (fastest.rows_per_second
                         / single.rows_per_second - 1.0),
        },
        "cards": cards_needed(claim_per_second),
        "feed_bytes_per_second": claim_per_second
        * BYTES_PER_ZSPACE_DECISION,
        "feed_terabytes_per_second": claim_per_second
        * BYTES_PER_ZSPACE_DECISION / 1e12,
        "seconds_for_one_card": claim_per_second
        / fastest.rows_per_second,
        "claim_per_day": claim_per_second / 86400.0,
        "decisions_per_fixed_cost": decisions_per_pass,
        "pass_equivalents_per_second": pass_equivalents,
        "cross_check_pass_equivalents_per_second": cross_check,
        "read_ceiling_gigabytes_per_second":
            READ_CEILING_GIGABYTES_PER_SECOND,
        "lane_fixed_cost_ms": LANE_FIXED_COST_MS,
        "lane_fraction_of_read_ceiling":
            100.0 * (16_994_361_344 / (LANE_FIXED_COST_MS / 1000.0) / 1e9)
            / READ_CEILING_GIGABYTES_PER_SECOND,
    }


def print_report(summary: dict) -> None:
    """Print the measurement, the pricing of the claim, and the bridge."""
    print("KERV ON THIS CARD (NVIDIA CMP 170HX, 74 SMs, 40 MiB L2)")
    print("%-38s %12s %10s %9s"
          % ("kernel", "rows/s", "GB/s", "% ceiling"))
    for rate in summary["sustained_rates"]:
        print("%-38s %12.3e %10.1f %8.0f%%"
              % ("%s, %d MB working set" % (rate["kernel"],
                                            round(rate["working_set_megabytes"])),
                 rate["rows_per_second"], rate["gigabytes_per_second"],
                 rate["fraction_of_read_ceiling"]))
    two_bit = summary["two_bit"]
    print("%-38s %12.3e %10.1f %8.0f%%"
          % ("decide_2bit", two_bit["rows_per_second"],
             two_bit["gigabytes_per_second"],
             two_bit["fraction_of_read_ceiling"]))
    print("%-38s %12.3e %10s %9s"
          % ("decide_multi, M=16 (answers)",
             summary["multi_threshold"]["answers_per_second"], "-", "-"))
    print()

    overhead = summary["launch_overhead"]
    print("LAUNCH OVERHEAD")
    print("  same kernel, same size, one call at a time: %.3e rows/s"
          % overhead["single_call_rows_per_second"])
    print("  twenty launches back to back:               %.3e rows/s"
          % overhead["amortised_rows_per_second"])
    print("  one timed call is %.0f%% slower (%.1f us of launch per call)"
          % (overhead["single_call_slower_percent"],
             overhead["overhead_microseconds"]))
    print()

    print("THE CLAIM OF 8e12 DECISIONS PER SECOND, PRICED")
    print("  8e12/s x %.2f B/decision = %.1f TB/s of feed\n"
          % (BYTES_PER_ZSPACE_DECISION, summary["feed_terabytes_per_second"]))
    print("%-34s %10s" % ("reading", "cards"))
    for reading, cards in summary["cards"].items():
        print("%-34s %10.1f" % (reading, cards))
    print("%-34s %10s" % ("if the claim is per day", "1 card, 10 s"))
    print("  (8e12 decisions per day needs %.1f decisions/s, so one card does"
          "\n   the whole claim in %.1f s)"
          % (summary["claim_per_day"],
             summary["seconds_for_one_card"]))
    print()

    print("BRIDGE TO THE PASS LAW")
    print("  one %.3f ms weight pass = %.3e kerv decisions"
          % (summary["lane_fixed_cost_ms"],
             summary["decisions_per_fixed_cost"]))
    print("  8e12/s = %.1f weight-pass equivalents per second"
          % summary["pass_equivalents_per_second"])
    print("  cross-check: %.2f cards x %.1f passes/s = %.1f"
          % (summary["cards"]["as z-space rows, L2 resident"],
             1000.0 / summary["lane_fixed_cost_ms"],
             summary["cross_check_pass_equivalents_per_second"]))
    print("  the lane reaches %.0f%% of the read ceiling, kerv %.0f%%; the ratio"
          " is the price of"
          "\n  dequantisation, multiply-add and KV traffic (data/raw/pass-probe)."
          % (summary["lane_fraction_of_read_ceiling"],
             summary["sustained_rates"][0]["fraction_of_read_ceiling"]))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Price a decision-rate claim on measured silicon.")
    parser.add_argument("--claim", type=float, default=CLAIM_PER_SECOND)
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()

    summary = summarise(arguments.claim)
    print_report(summary)
    if arguments.json:
        os.makedirs(os.path.dirname(os.path.abspath(arguments.json)),
                    exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print("wrote " + arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
