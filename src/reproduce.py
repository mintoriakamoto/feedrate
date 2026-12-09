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
from typing import List, Tuple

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
                      pricing: dict, served: dict,
                      placement: dict = None,
                      checkpoint: dict = None) -> List[Tuple]:
    """(value, unit, description, script, raw source) for every quoted number."""
    rows = [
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
        (served["concurrency"]["8"]["speedup"], "x",
         "concurrency on one slot, eight requests", "src/served_lane.py",
         "data/raw/served-lane/workload.json"),
        (served["served_pass"]["512"]["law_error_percent"], "%",
         "law error on a real served pass", "src/served_lane.py",
         "data/raw/served-lane/workload.json"),
        (served["served_pass"]["512"]["served_tokens_per_second"], "tok/s",
         "one served stream, drafter on", "src/served_lane.py",
         "data/raw/served-lane/workload.json"),
        (served["prefill"]["largest_tokens_per_second"], "tok/s",
         "prefill at 21969 tokens", "src/served_lane.py",
         "data/raw/served-lane/prefill.json"),
        (served["per_request"]["fresh_prompts"]["median_wall_ms"], "ms",
         "one fresh tool call on the lane", "src/served_lane.py",
         "data/raw/served-lane/decompose.json"),
        (served["tool_call_check"]["optimism_vs_serial"], "x",
         "artifact optimism against eight real calls", "src/served_lane.py",
         "data/raw/served-lane/decompose.json"),
    ]
    if placement:
        charge = placement["fixed_charge"]
        rows += [
            (charge["plain_charge_ms"], "ms",
             "per-request charge, plain", "src/served_placement.py",
             "data/raw/served-placement/prompt.json"),
            (charge["drafted_charge_ms"], "ms",
             "per-request charge, drafter on", "src/served_placement.py",
             "data/raw/served-placement/prompt.json"),
            (charge["bench_ratio"], "x",
             "charge against the benchmark pass", "src/served_placement.py",
             "data/raw/served-placement/prompt.json"),
            (placement["fastest_aggregate"]["burst8_speedup"], "x",
             "eight requests, plain, eight slots", "src/served_placement.py",
             "data/raw/served-placement/matrix.json"),
            (placement["drafter_tradeoff"]["drafted_aggregate_speedup"], "x",
             "eight requests, drafter on", "src/served_placement.py",
             "data/raw/served-placement/matrix.json"),
            (placement["tool_call"]["fastest"]["tokens_per_second"], "tok/s",
             "one tool call, best placement", "src/served_placement.py",
             "data/raw/served-placement/toolcalls.json"),
        ]
    if checkpoint:
        phase = checkpoint["checkpoint"]
        effect = checkpoint["effect"]
        rows += [
            (phase["create_ms"], "ms",
             "context checkpoint inside one request", "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
            (100.0 * (phase["create_share"] or 0.0), "percent",
             "checkpoint share of the prompt-eval window",
             "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
            (phase["copy_gbps"], "GB/s",
             "checkpoint copy rate", "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
            (checkpoint["arithmetic"]["computed_mib"], "MiB",
             "recurrent state computed from the header",
             "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
            (effect.get("short_saving_ms"), "ms",
             "saved per short request by `-ctxcp 0`",
             "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
            (effect.get("long_reuse_lost"), "x",
             "cost of `-ctxcp 0` on a repeated long prompt",
             "src/served_checkpoint.py",
             "data/raw/served-checkpoint/capture.json"),
        ]
        bus = checkpoint.get("bus") or {}
        if bus:
            rows += [
                (bus["device_copy_ms"], "ms",
                 "the same buffer, device to device",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["host_copy_ms"], "ms",
                 "the same buffer, device to host",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["device_over_host"], "x",
                 "device copy against host copy",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (100.0 * bus["of_raw_copy"], "percent",
                 "checkpoint charge against a raw host copy",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["marginal_gbps"], "GB/s",
                 "marginal rate as the checkpoint grows",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["device_gbps"], "GB/s",
                 "the same buffer, device to device, decimal",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["at_x16_ms"], "ms",
                 "the same charge in a x16 Gen2 slot",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
                (bus["at_x16_gen1_ms"], "ms",
                 "the same charge if the endpoint is Gen1 x16",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/bus.json"),
            ]
        canonical = checkpoint.get("canonical") or {}
        if canonical:
            rows += [
                (canonical["default_per_call_ms"], "ms",
                 "one drafted call, checkpoints on",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/capture.json"),
                (canonical["disabled_per_call_ms"], "ms",
                 "one drafted call, checkpoints off",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/capture.json"),
                (canonical["default_eight_calls_ms"], "ms",
                 "eight drafted calls, checkpoints on",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/capture.json"),
                (canonical["disabled_eight_calls_ms"], "ms",
                 "eight drafted calls, checkpoints off",
                 "src/served_checkpoint.py",
                 "data/raw/served-checkpoint/capture.json"),
            ]
    return rows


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
                   pricing: dict, served: dict,
                   placement: dict = None,
                   checkpoint: dict = None) -> int:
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
        ("the served lane has one slot",
         served["lane"]["slots"] == 1),
        ("concurrency on one slot is 1.01x",
         abs(served["concurrency"]["8"]["speedup"] - 1.01) < 0.05),
        ("the law is 8.8 percent high on a served pass, 7.7 rows",
         abs(served["served_pass"]["512"]["law_error_percent"] - 8.8) < 2.0),
        ("prefill reaches 933 tok/s at 21969 tokens",
         abs(served["prefill"]["largest_tokens_per_second"] - 933.0) < 25.0),
        ("one fresh tool call costs 775 ms on the lane",
         abs(served["per_request"]["fresh_prompts"]["median_wall_ms"] - 775.0)
         < 25.0),
        ("the artifact is 2.17x optimistic on eight real calls",
         abs(served["tool_call_check"]["optimism_vs_serial"] - 2.17) < 0.15),
    ]
    if placement:
        charge = placement["fixed_charge"]
        trade = placement["drafter_tradeoff"]
        starved = {row["tokens_per_slot"]
                   for row in placement["context_starvation"]}
        checks += [
            ("a plain request is charged 244 ms before it writes a token",
             abs(charge["plain_charge_ms"] - 244.0) < 5.0),
            ("the charge is 9.6x the benchmark's identical pass",
             abs(charge["bench_ratio"] - 9.6) < 0.4),
            ("the drafter raises the charge to about 350 ms",
             abs(charge["drafted_charge_ms"] - 350.0) < 15.0),
            ("the prefix cache is worth about 138 ms a request",
             abs(charge["cache_off_penalty_ms"] - 138.0) < 25.0),
            ("eight slots reach 2.6x plain",
             abs(trade["plain_aggregate_speedup"] - 2.63) < 0.10),
            ("the drafter cuts aggregate to 1.2x",
             abs(trade["drafted_aggregate_speedup"] - 1.23) < 0.10),
            ("the drafter makes one stream 1.6x faster",
             abs(trade["single_gain_from_drafter"] - 1.57) < 0.10),
            ("a 262144 pool split eight ways starves a 32 k turn",
             32768 in starved),
            ("a pool above the trained context is capped, not used",
             placement["pool_ceiling"]["capped"] is True),
            ("requesting 524288 tokens wastes 6.5 GiB of residency",
             abs(placement["pool_ceiling"]["wasted_gb"] - 6.5) < 0.2),
        ]
    if checkpoint:
        phase = checkpoint["checkpoint"]
        arith = checkpoint["arithmetic"]
        effect = checkpoint["effect"]
        disabled = None
        for row in checkpoint["ctxcp"]:
            flags = row.get("flags") or []
            if "-ctxcp" in flags and flags.index("-ctxcp") + 1 < len(flags) \
                    and flags[flags.index("-ctxcp") + 1] == "0":
                disabled = row
        checks += [
            ("the checkpoint is created at the position just restored",
             checkpoint["duplicate_position"] is True),
            ("the checkpoint copies 149.6 MiB in 116.9 ms",
             abs(phase["create_ms"] - 116.868) < 0.01),
            ("the checkpoint is about half the prompt-eval window",
             0.42 <= (phase["create_share"] or 0) <= 0.52),
            ("its size matches 48 recurrent layers at f32",
             arith["error_fraction"] < 0.02),
            ("the copy runs at 1.35 GB/s",
             abs((phase["copy_gbps"] or 0) - 1.347) < 0.05),
            ("disabling checkpoints cuts a short request to about 81 ms",
             disabled is not None
             and abs(disabled["short_ms"] - 81.2) < 5.0),
            ("disabling checkpoints costs a repeated long prompt 4.5x",
             abs((effect.get("long_reuse_lost") or 0) - 4.49) < 0.30),
        ]
        bus = checkpoint.get("bus") or {}
        if bus:
            checks += [
                ("the card moves the buffer 390x faster than the link",
                 abs(bus["device_over_host"] - 390.1) < 5.0),
                ("the checkpoint charges 80 % of a raw host copy",
                 abs(100.0 * bus["of_raw_copy"] - 80.4) < 1.5),
                ("the marginal rate as the checkpoint grows is the link's",
                 abs(bus["marginal_gbps"] - 1.51) < 0.08),
                ("two moves quote decimal GB/s, not GiB/s",
                 1.60 < bus["host_gbps"] < 1.75
                 and 600.0 < bus["device_gbps"] < 700.0),
                ("one rate predicts three checkpoint sizes within 2 %",
                 bus["law_worst_error_fraction"] < 0.015),
                ("the link is x4 of an x16 card in a x4 port",
                 bus["link_width"] == 4 and bus["device_max_width"] == 16
                 and bus["port_max_width"] == 4),
                ("a x16 Gen2 slot would charge 29.2 ms, Gen1 x16 58.4 ms",
                 abs(bus["at_x16_ms"] - 29.2) < 0.6
                 and abs(bus["at_x16_gen1_ms"] - 58.4) < 1.2),
                ("--cache-ram 0 keeps the checkpoint",
                 bus["cache_ram_0"]["checkpoint_still_created"] is True),
                ("the link rate is flat from 4 MiB to 600 MiB",
                 bus["scaling_gbps_max"] - bus["scaling_gbps_min"] < 0.2),
                ("600 MiB takes four times the 150 MiB transfer",
                 abs(bus["scaling_ratio_600_over_150"] - 4.0) < 0.3),
            ]
        default_row = None
        cms_row = None
        for row in sorted(checkpoint["ctxcp"],
                          key=lambda item: item.get("source") != "stage17"):
            flags = row.get("flags") or []
            if "-cms" in flags:
                cms_row = cms_row or row
                continue
            value = flags[flags.index("-ctxcp") + 1] \
                if "-ctxcp" in flags and flags.index("-ctxcp") + 1 < len(flags) \
                else "32"
            if value == "32" and row.get("short_ms") and not default_row:
                default_row = row
        if cms_row and default_row:
            checks.append(
                ("a huge -cms does not suppress the checkpoint",
                 abs(cms_row["short_ms"] - default_row["short_ms"])
                 < 0.05 * default_row["short_ms"]))
        canonical = checkpoint.get("canonical") or {}
        if canonical:
            checks += [
                ("the flag takes a drafted call from 510 ms to 326 ms",
                 abs(canonical["default_per_call_ms"] - 509.7) < 25.0
                 and abs(canonical["disabled_per_call_ms"] - 325.7) < 25.0),
                ("the flag cuts eight drafted calls by 1.6x",
                 abs(canonical["eight_speedup"] - 1.60) < 0.10),
                ("the speedup leaves the drafter untouched",
                 canonical["drafter_untouched"] is True),
                ("the speedup leaves acceptance unchanged",
                 abs(canonical["default_acceptance"]
                     - canonical["disabled_acceptance"]) < 0.02),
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
    print(run("served_lane.py", "--json",
              os.path.join(TABLE_DIRECTORY, "served_lane.json")))
    print(run("served_placement.py", "--json",
              os.path.join(TABLE_DIRECTORY, "served_placement.json")))
    print(run("served_checkpoint.py", "--json",
              os.path.join(TABLE_DIRECTORY, "served_checkpoint.json")))

    law = load_table("law.json")["law"]
    multi = load_table("hetero.json")["law"]
    weightless = load_table("kerv.json")
    pricing = load_table("tool_pricing.json")
    served = load_table("served_lane.json")
    try:
        placement = load_table("served_placement.json")
    except FileNotFoundError:
        placement = None
    try:
        checkpoint = load_table("served_checkpoint.json")
    except FileNotFoundError:
        checkpoint = None

    rows = build_number_rows(law, multi, weightless, pricing, served,
                             placement, checkpoint)
    path = write_number_table(rows)
    for value, unit, description, script, _raw in rows:
        print("%14s %-9s %s  (%s)" % (format_value(value), unit, description,
                                      script))
    print("\nwrote " + path)

    if arguments.check:
        return check_contract(law, multi, weightless, pricing, served,
                              placement, checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
