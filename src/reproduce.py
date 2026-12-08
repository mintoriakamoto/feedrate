# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Regenerate every number the paper quotes, from the bundled raw data.

Run it and read the table.  Each row names the script that computes the value
and the raw file it came from, so a change in any number is traceable to a file
in `data/raw`.

Nothing here needs a GPU or a network.  The raw measurements travel with the
repository, which is what makes the paper auditable on a laptop.  Re-running the
measurement itself needs the hardware and is described in `docs/MEASUREMENT.md`.

Usage
-----
    python3 src/reproduce.py            # print, write tables/
    python3 src/reproduce.py --check    # exit 1 if a quoted number moved
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRECTORY = os.path.join(PROJECT_ROOT, "src")
TABLE_DIRECTORY = os.path.join(PROJECT_ROOT, "tables")


def run(script: str, *arguments: str) -> str:
    """Run one module with the current interpreter and return its output."""
    command = [sys.executable, os.path.join(SOURCE_DIRECTORY, script),
               *arguments]
    completed = subprocess.run(command, capture_output=True, text=True,
                               timeout=300)
    if completed.returncode != 0:
        sys.stderr.write(completed.stdout + completed.stderr)
        raise SystemExit("%s failed with rc=%d" % (script, completed.returncode))
    return completed.stdout


def load_table(filename: str) -> dict:
    with open(os.path.join(TABLE_DIRECTORY, filename), encoding="utf-8") as f:
        return json.load(f)


def build_number_rows(law: dict, multi: dict, weightless: dict,
                      pricing: dict) -> List[Tuple]:
    """(value, unit, description, script, raw source) for every quoted number."""
    return [
        (law["fixed_cost_ms"], "ms", "fixed pass, single regime",
         "src/cost_law.py", "data/raw/lane-sweep7b/verify*.jsonl"),
        (law["linear_coefficient_ms_per_row"], "ms/row",
         "linear row price, single", "src/cost_law.py",
         "data/raw/lane-sweep7b/verify*.jsonl"),
        (law["quadratic_coefficient_ms_per_row_squared"], "ms/row^2",
         "attention term, single", "src/cost_law.py",
         "data/raw/lane-sweep7b/verify*.jsonl"),
        (law["phase_boundary_rows"], "rows", "phase boundary, single",
         "src/cost_law.py", "data/raw/lane-sweep7b/verify*.jsonl"),
        (law["achieved_bandwidth_bytes_per_second"] / 1e9, "GB/s",
         "feed of one weight pass", "src/cost_law.py",
         "16,994,361,344 B divided by the fixed cost"),
        (multi["fixed_cost_ms"], "ms", "fixed pass, multi-tenant",
         "src/multi_tenant_fit.py", "data/raw/hetero/*.jsonl"),
        (multi["linear_coefficient_ms_per_row"], "ms/row",
         "linear row price, multi-tenant", "src/multi_tenant_fit.py",
         "data/raw/hetero/*.jsonl"),
        (multi["quadratic_coefficient_ms_per_row_squared"], "ms/row^2",
         "attention term, multi-tenant", "src/multi_tenant_fit.py",
         "data/raw/hetero/*.jsonl"),
        (multi["phase_boundary_rows"], "rows", "phase boundary, multi-tenant",
         "src/multi_tenant_fit.py", "data/raw/hetero/*.jsonl"),
        (weightless["sustained_rates"][0]["rows_per_second"], "rows/s",
         "kerv decide_z, L2 resident", "src/weightless_limit.py",
         "data/raw/kerv/sustained.json"),
        (weightless["sustained_rates"][0]["gigabytes_per_second"], "GB/s",
         "kerv decide_z feed, L2 resident", "src/weightless_limit.py",
         "data/raw/kerv/sustained.json"),
        (weightless["sustained_rates"][-1]["rows_per_second"], "rows/s",
         "kerv decide_z, past L2", "src/weightless_limit.py",
         "data/raw/kerv/sustained.json"),
        (weightless["two_bit"]["rows_per_second"], "rows/s",
         "kerv decide_2bit", "src/weightless_limit.py",
         "data/raw/kerv/sustained2.json"),
        (weightless["multi_threshold"]["answers_per_second"], "answers/s",
         "kerv decide_multi, M=16", "src/weightless_limit.py",
         "data/raw/kerv/sustained2.json"),
        (weightless["launch_overhead"]["overhead_microseconds"], "us",
         "launch overhead per call", "src/weightless_limit.py",
         "data/raw/kerv/measured.json compared with sustained.json"),
        (weightless["cards"]["as z-space rows, L2 resident"], "cards",
         "cards needed for 8e12 decisions/s", "src/weightless_limit.py",
         "8e12 divided by the measured rate"),
        (weightless["decisions_per_fixed_cost"], "decisions",
         "kerv decisions per lane fixed cost", "src/weightless_limit.py",
         "measured rate times 26.5776 ms"),
        (weightless["pass_equivalents_per_second"], "pass/s",
         "8e12 decisions/s in weight passes", "src/weightless_limit.py",
         "8e12 divided by decisions per fixed cost"),
        (pricing["totals"]["batched_ms"], "ms",
         "eight tool calls, batched", "src/tool_pricing.py",
         "the pass law plus the acceptance curve"),
        (pricing["totals"]["serial_ms"], "ms",
         "eight tool calls, one per pass", "src/tool_pricing.py",
         "the pass law plus the acceptance curve"),
        (pricing["generation"]["batched_gain_over_serial"], "x",
         "batching the generation term alone", "src/tool_pricing.py",
         "the pass law plus the acceptance curve"),
        (pricing["totals"]["gain"], "x",
         "batching with crossings included", "src/tool_pricing.py",
         "generation plus decision plus transport"),
        (pricing["totals"]["generation_share_pct"], "%",
         "model time as a share of the batched cost", "src/tool_pricing.py",
         "the pass law plus the acceptance curve"),
        (pricing["decision"]["rows_per_second"], "rows/s",
         "decision kernel, one row per call", "src/tool_pricing.py",
         "data/raw/kerv/sustained.json"),
        (pricing["transport"]["per_call_ms"], "ms",
         "subprocess spawn, per hook", "src/bench_transport.py",
         "data/raw/dispatch/transport.json"),
    ]


def format_value(value) -> str:
    """Enough digits to identify the number, no more.

    A fixed-point format would print the 0.0260758 attention term as 0.0261,
    which is a different number once it is multiplied by M squared.
    """
    if isinstance(value, float):
        return "%.8g" % value
    return str(value)


def write_number_table(rows: List[Tuple]) -> str:
    lines = [
        "# Every number the paper quotes",
        "",
        "Regenerate with `make tables`.  Each row names the script that computes",
        "the value and the raw file it reads, so a moved number is traceable.",
        "",
        "| value | unit | what | script | raw |",
        "|---:|---|---|---|---|",
    ]
    for value, unit, description, script, raw in rows:
        lines.append("| %s | %s | %s | `%s` | `%s` |"
                     % (format_value(value), unit, description, script, raw))
    path = os.path.join(TABLE_DIRECTORY, "PAPER-NUMBERS.md")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


def check_contract(law: dict, multi: dict, weightless: dict,
                   pricing: dict) -> int:
    """The values the paper's claims rest on, with tolerances."""
    checks = [
        ("fixed cost, single, 26.58 ms",
         abs(law["fixed_cost_ms"] - 26.578) < 0.01),
        ("linear row price, single, 0.3848",
         abs(law["linear_coefficient_ms_per_row"] - 0.3848) < 0.001),
        ("attention term, single, 0.02608",
         abs(law["quadratic_coefficient_ms_per_row_squared"] - 0.02608)
         < 0.0001),
        ("phase boundary, single, 31.9 rows",
         abs(law["phase_boundary_rows"] - 31.93) < 0.05),
        ("fixed cost, multi-tenant, 25.51 ms",
         abs(multi["fixed_cost_ms"] - 25.51) < 0.05),
        ("phase boundary, multi-tenant, 21.90 rows",
         abs(multi["phase_boundary_rows"] - 21.90) < 0.05),
        ("kerv decide_z, 764.9e9 rows/s",
         abs(weightless["sustained_rates"][0]["rows_per_second"] / 7.649e11
             - 1.0) < 0.01),
        ("kerv decide_z, 956.1 GB/s",
         abs(weightless["sustained_rates"][0]["gigabytes_per_second"] - 956.1)
         < 2.0),
        ("8e12 decisions/s is 10.5 cards",
         abs(weightless["cards"]["as z-space rows, L2 resident"] - 10.46)
         < 0.05),
        ("8e12 decisions/s is 393.5 pass-equivalents",
         abs(weightless["pass_equivalents_per_second"] - 393.5) < 2.0),
        ("eight batched tool calls, 658.6 ms",
         abs(pricing["totals"]["batched_ms"] - 658.65) < 6.0),
        ("eight serial tool calls, 2856 ms",
         abs(pricing["totals"]["serial_ms"] - 2856.1) < 30.0),
        ("generation is 84.9% of the batched cost",
         abs(pricing["totals"]["generation_share_pct"] - 84.89) < 1.0),
        ("batching the generation term alone is 4.93x",
         abs(pricing["generation"]["batched_gain_over_serial"] - 4.93)
         < 0.05),
        ("one subprocess hook costs 12.44 ms on this machine",
         abs(pricing["transport"]["per_call_ms"] - 12.438) < 0.5),
        ("the decision term is 1.6e-9 percent of the batched cost",
         abs(pricing["totals"]["decision_share_pct"] - 1.588e-9) < 1e-10),
        ("the transport term is 15.1 percent of the batched cost",
         abs(pricing["totals"]["transport_share_pct"] - 15.11) < 0.5),
        ("batching with crossings included is 4.34x",
         abs(pricing["totals"]["gain"] - 4.336) < 0.05),
    ]
    failed = [name for name, passed in checks if not passed]
    for name, passed in checks:
        print("  %s  %s" % ("PASS" if passed else "FAIL", name))
    print("CHECK %s (%d/%d)"
          % ("PASS" if not failed else "FAIL",
             len(checks) - len(failed), len(checks)))
    return 0 if not failed else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    os.makedirs(TABLE_DIRECTORY, exist_ok=True)

    law_document = os.path.join(TABLE_DIRECTORY, "law.json")
    multi_document = os.path.join(TABLE_DIRECTORY, "hetero.json")
    weightless_document = os.path.join(TABLE_DIRECTORY, "kerv.json")

    print(run("cost_law.py", "--json", law_document))
    print(run("multi_tenant_fit.py", "--json", multi_document))
    print(run("weightless_limit.py", "--json", weightless_document))
    print(run("admission.py", "--regime", "single",
              "--json", os.path.join(TABLE_DIRECTORY, "admission_single.json")))
    print(run("admission.py", "--regime", "multi",
              "--json", os.path.join(TABLE_DIRECTORY, "admission_multi.json")))
    print(run("tool_pricing.py", "--json",
              os.path.join(TABLE_DIRECTORY, "tool_pricing.json")))

    law = load_table("law.json")["law"]
    multi = load_table("hetero.json")["law"]
    weightless = load_table("kerv.json")
    pricing = load_table("tool_pricing.json")

    rows = build_number_rows(law, multi, weightless, pricing)
    path = write_number_table(rows)
    for value, unit, description, script, _raw in rows:
        print("%14s %-9s %s  (%s)" % (format_value(value), unit, description,
                                      script))
    print("\nwrote " + path)

    if arguments.check:
        return check_contract(law, multi, weightless, pricing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
