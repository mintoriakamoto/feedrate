# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Which server configuration makes a tool call fastest, and what the floor is.

`served_lane.py` priced one lane as it was started.  This module answers the
other question: of every configuration the same binary and the same weights
admit, which one wins, for which workload, and what none of them can beat.

Three captures in `data/raw/served-placement/`:

  matrix.json     placements (slots x drafter x pool) measured for single
                  stream, four and eight concurrent requests, and eight
                  30-token calls; plus the GPU duty sample and the KV budget
  prompt.json     the fixed per-request charge under every flag that could have
                  moved it, prefix reuse at three context lengths, and the
                  prompt-scaling fit
  toolcalls.json  one tool call at a time, per placement

Four findings, all arithmetic on those files:

  1. Batching pays only with the drafter off.  Eight slots reach 2.6x plain;
     with the drafter attached the same eight slots reach 1.2x, because the
     drafter fills every pass with its own rows.
  2. The fastest single stream and the fastest aggregate are different
     placements.  One slot with the drafter wins one stream; eight slots plain
     wins aggregate.
  3. Every request pays a fixed charge of about 244 ms on this build (about
     353 ms with the drafter), and no server flag in this matrix moves it.  It
     is GPU work at full duty, so within this matrix it is a floor.  The
     benchmark binary does the same four-token pass in 25 ms.  A flag outside
     this matrix does move it: `served_checkpoint.py` names 117 ms of the charge
     as a context checkpoint and `-ctxcp 0` removes it.
  4. `-np N` divides the context pool, so eight slots at a 262144 pool leave
     32768 tokens each and reject a 32 k-context turn.  The checkpoint keeps
     full KV on 16 of 65 layers, so raising the pool to 524288 costs 9.7 GiB
     of KV and fits: eight slots at 65536 each.

Usage
-----
    python3 src/served_placement.py                 # print the verdict
    python3 src/served_placement.py --json tables/served_placement.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw",
                                 "served-placement")


def load_capture(name: str, directory: str = DEFAULT_DIRECTORY) -> dict:
    """Read one captured document."""
    with open(os.path.join(directory, name), encoding="utf-8") as handle:
        return json.load(handle)


def _drafter(name: str) -> bool:
    return "draft" in name


def fastest_single(placements: List[dict]) -> dict:
    """The placement with the highest one-stream decode rate."""
    return max(placements, key=lambda row: row["single_tokens_per_second"])


def fastest_aggregate(placements: List[dict]) -> dict:
    """The placement with the highest eight-request aggregate rate."""
    return max(placements, key=lambda row: row["burst8_tokens_per_second"])


def fastest_eight_calls(placements: List[dict]) -> dict:
    """The placement that returns eight 30-token calls soonest."""
    return min(placements, key=lambda row: row["eight_calls_ms"])


def drafter_tradeoff(placements: List[dict]) -> dict:
    """What the drafter buys one stream and what it costs in aggregate.

    Compares the best plain placement against the best drafted placement, so
    the two sides are each at their own optimum rather than at a fixed slot
    count.
    """
    plain = [row for row in placements if not row["drafter"]]
    drafted = [row for row in placements if row["drafter"]]
    best_plain_aggregate = fastest_aggregate(plain) if plain else None
    best_drafted_aggregate = fastest_aggregate(drafted) if drafted else None
    best_plain_single = fastest_single(plain) if plain else None
    best_drafted_single = fastest_single(drafted) if drafted else None
    out = {
        "plain_aggregate_speedup": best_plain_aggregate["burst8_speedup"]
        if best_plain_aggregate else None,
        "plain_aggregate_name": best_plain_aggregate["name"]
        if best_plain_aggregate else None,
        "drafted_aggregate_speedup": best_drafted_aggregate["burst8_speedup"]
        if best_drafted_aggregate else None,
        "drafted_aggregate_name": best_drafted_aggregate["name"]
        if best_drafted_aggregate else None,
        "plain_single_tokens_per_second": best_plain_single[
            "single_tokens_per_second"] if best_plain_single else None,
        "drafted_single_tokens_per_second": best_drafted_single[
            "single_tokens_per_second"] if best_drafted_single else None,
    }
    if best_plain_aggregate and best_drafted_aggregate:
        out["aggregate_lost_to_drafter"] = (
            best_plain_aggregate["burst8_speedup"]
            / best_drafted_aggregate["burst8_speedup"])
    if best_plain_single and best_drafted_single:
        out["single_gain_from_drafter"] = (
            best_drafted_single["single_tokens_per_second"]
            / best_plain_single["single_tokens_per_second"])
    return out


def fixed_charge(prompt: dict) -> dict:
    """The per-request charge, plain and drafted, against the law's pass."""
    plain_charge = [row["prompt_ms"] for row in prompt["fixed_charge"]
                    if row.get("prompt_ms")
                    and (row.get("prompt_tokens") or 0) <= 8]
    drafted_hits = [row["prefix_hit_prompt_ms"]
                    for row in prompt["prefix_reuse"]
                    if row.get("prefix_hit_prompt_ms") and _drafter(row["name"])]
    plain_hits = [row["prefix_hit_prompt_ms"]
                  for row in prompt["prefix_reuse"]
                  if row.get("prefix_hit_prompt_ms")
                  and not _drafter(row["name"])]
    charge = statistics.median(plain_charge) if plain_charge else None
    law_fixed = 26.57761733354835
    probe = prompt.get("cache_probe") or {}
    cached_on = [row["prompt_ms_median"] for key, row in probe.items()
                 if key.endswith("cache_true")]
    cached_off = [row["prompt_ms_median"] for key, row in probe.items()
                  if key.endswith("cache_false")]
    return {
        "plain_charge_ms": round(charge, 2) if charge else None,
        "plain_charge_samples": len(plain_charge),
        "plain_charge_spread_ms": [round(min(plain_charge), 2),
                                   round(max(plain_charge), 2)]
        if plain_charge else None,
        "charge_cache_on_ms": round(statistics.median(cached_on), 2)
        if cached_on else None,
        "charge_cache_off_ms": round(statistics.median(cached_off), 2)
        if cached_off else None,
        "cache_off_penalty_ms": round(statistics.median(cached_off)
                                      - statistics.median(cached_on), 2)
        if cached_on and cached_off else None,
        "drafted_charge_ms": round(statistics.median(drafted_hits), 2)
        if drafted_hits else None,
        "plain_prefix_hit_ms": round(statistics.median(plain_hits), 2)
        if plain_hits else None,
        "law_fixed_pass_ms": law_fixed,
        "charge_in_passes": round(charge / law_fixed, 2) if charge else None,
        "bench_same_pass_ms": 25.3,
        "bench_ratio": round(charge / 25.3, 2) if charge else None,
    }


def prefix_reuse(prompt: dict) -> List[dict]:
    """What a stable prefix saves, per placement and context length."""
    grouped: Dict[str, dict] = {}
    for row in prompt["prefix_reuse"]:
        if row.get("cold_wall_ms") is None:
            continue
        key = row["name"]
        entry = grouped.setdefault(key, {"name": key, "points": []})
        entry["points"].append({
            "context_tokens": row["context_tokens"],
            "cold_wall_ms": row["cold_wall_ms"],
            "prefix_hit_ms": row["prefix_hit_prompt_ms"],
            "reuse_factor": round(row["cold_wall_ms"]
                                  / row["prefix_hit_prompt_ms"], 1)
            if row["prefix_hit_prompt_ms"] else None,
        })
    out = list(grouped.values())
    for entry in out:
        entry["points"].sort(key=lambda point: point["context_tokens"])
    out.sort(key=lambda entry: entry["name"])
    return out


def pool_ceiling(matrix: dict) -> dict:
    """The pool ceiling: the trained context, not the card.

    `kv_budget` is arithmetic on the GGUF header, and by bytes 786432 tokens of
    KV fit.  `pool_probe` is the measurement that overrules it for one slot.
    `-c 524288` loads, the server caps the slot at `n_ctx_train` and answers
    `/props` with 262144, and the card holds about 6.5 GiB more than the
    canonical lane while serving no more context.  The cap is per slot: at
    np8 the total pool is affordable above 262144, so the trained context
    binds only where one slot's share would exceed it.
    """
    budget = matrix["kv_budget"]
    feasible = [(int(pool), row) for pool, row in budget["by_pool"].items()
                if row["fits_card"]]
    feasible.sort()
    largest_pool = feasible[-1][0] if feasible else None
    probe = matrix.get("pool_probe") or {}
    return {
        "per_slot_cap": probe.get("props_n_ctx"),
        "capped": bool(probe and probe["props_n_ctx"] < probe["requested_ctx"]),
        "wasted_gb": probe.get("wasted_gb"),
        "measured": probe or None,
        "arithmetic_largest_pool": largest_pool,
        "arithmetic_resident_gb": feasible[-1][1]["resident_gb"]
        if feasible else None,
        # A 64k slot is affordable from the total pool, not from a per-slot
        # cap; the cap limits how large one slot may be.
        "slots_at_64k": largest_pool // 65536 if largest_pool else None,
        "note": ("full KV on %d of %d layers, %d bytes per token; the ceiling "
                 "is n_ctx_train, because a larger -c is capped per slot"
                 % (budget["full_attention_layers"], budget["total_layers"],
                    budget["bytes_per_token"])),
    }


def starvation(placements: List[dict], needed: int = 32768) -> List[dict]:
    """Placements whose per-slot context cannot hold a `needed`-token turn.

    The comparison includes equality on purpose: a slot sized at exactly the
    turn still rejects it, because the chat template and the BOS token are
    charged on top of the turn itself.
    """
    return [{"name": row["name"], "tokens_per_slot": row["tokens_per_slot"]}
            for row in placements if row["tokens_per_slot"] <= needed]


def _newest(rows: List[dict]) -> List[dict]:
    """One row per placement name, keeping the last capture of it.

    Several stages re-measure a placement already in the matrix (the same
    flags at a larger context, for example).  A summary that lists both
    double-counts it, so the later measurement replaces the earlier one.
    """
    order: List[str] = []
    latest: Dict[str, dict] = {}
    for row in rows:
        name = row["name"]
        if name not in latest:
            order.append(name)
        latest[name] = row
    return [latest[name] for name in order]


def _join_calls(placements: List[dict],
                calls: List[dict]) -> List[dict]:
    """Placements with the single-call latency attached where it exists."""
    by_name = {row["name"]: row for row in calls}
    out = []
    for row in placements:
        merged = dict(row)
        call = by_name.get(row["name"])
        merged["call_wall_ms_median"] = (
            call["wall_ms_median"] if call else None)
        merged["call_tokens_per_second"] = (
            call["tokens_per_second"] if call else None)
        merged["call_rows_per_pass"] = call["rows_per_pass"] if call else None
        merged["call_acceptance"] = call["acceptance"] if call else None
        out.append(merged)
    return out


def summarise(directory: str = DEFAULT_DIRECTORY) -> dict:
    """Everything this module knows, as one document."""
    matrix = load_capture("matrix.json", directory)
    prompt = load_capture("prompt.json", directory)
    toolcalls = load_capture("toolcalls.json", directory)

    placements = _newest(matrix["placements"])
    calls = _newest(toolcalls["placements"])
    best_call = min(calls, key=lambda row: row["wall_ms_median"]) if calls else None
    charge = fixed_charge(prompt)

    # The floor is the charge itself: a request cannot cost less than the prompt
    # pass it must run before it can emit its first token.
    floor_ms = charge["plain_charge_ms"]

    return {
        "lane": matrix["lane"],
        "fastest_single": fastest_single(placements),
        "fastest_aggregate": fastest_aggregate(placements),
        "fastest_eight_calls": fastest_eight_calls(placements),
        "placements": _join_calls(placements, calls),
        "drafter_tradeoff": drafter_tradeoff(placements),
        "fixed_charge": charge,
        "prefix_reuse": prefix_reuse(prompt),
        "pool_ceiling": pool_ceiling(matrix),
        "context_starvation": starvation(placements),
        "tool_call": {
            "fastest": best_call,
            "floor_ms": floor_ms,
            "placements": sorted(calls, key=lambda row: row["wall_ms_median"]),
        },
        "gpu_duty": matrix.get("gpu_duty"),
    }


def report(document: dict) -> str:
    """The verdict as text a person can read."""
    lines = []
    single = document["fastest_single"]
    aggregate = document["fastest_aggregate"]
    calls = document["fastest_eight_calls"]
    trade = document["drafter_tradeoff"]
    charge = document["fixed_charge"]
    ceiling = document["pool_ceiling"]

    lines.append("served placement: %s, %s"
                 % (document["lane"]["alias"], document["lane"]["binary"]))
    lines.append("")
    lines.append("%-24s %-5s %-5s %-9s %-8s %-7s %-9s"
                 % ("placement", "slots", "draft", "single t/s", "rows/pass",
                    "8-way", "call ms"))
    for row in sorted(document["placements"],
                      key=lambda item: (item["call_wall_ms_median"] is None,
                                        item["call_wall_ms_median"] or 0.0)):
        rows_per_pass = row["call_rows_per_pass"]
        call_ms = row["call_wall_ms_median"]
        lines.append("%-24s %-5d %-5s %-9.1f %-8s %-7.2f %-9s" % (
            row["name"], row["slots"], "yes" if row["drafter"] else "no",
            row["single_tokens_per_second"],
            ("%.2f" % rows_per_pass) if rows_per_pass else "-",
            row["burst8_speedup"],
            ("%.0f" % call_ms) if call_ms is not None else "-"))
    lines.append("")
    lines.append("fastest one stream : %-22s %.1f tok/s"
                 % (single["name"], single["single_tokens_per_second"]))
    lines.append("fastest aggregate  : %-22s %.1f tok/s (%.2fx)"
                 % (aggregate["name"], aggregate["burst8_tokens_per_second"],
                    aggregate["burst8_speedup"]))
    lines.append("eight 30-token calls: %-22s %.0f ms"
                 % (calls["name"], calls["eight_calls_ms"]))
    lines.append("")
    lines.append("drafter: %.2fx one stream, aggregate %.2fx -> %.2fx (%.2fx lost)"
                 % (trade.get("single_gain_from_drafter") or 0.0,
                    trade.get("plain_aggregate_speedup") or 0.0,
                    trade.get("drafted_aggregate_speedup") or 0.0,
                    trade.get("aggregate_lost_to_drafter") or 0.0))
    lines.append("charge : %.1f ms plain, %.1f ms drafted, %.1f law passes "
                 "(%.1fx the benchmark pass)"
                 % (charge["plain_charge_ms"] or 0.0,
                    charge["drafted_charge_ms"] or 0.0,
                    charge["charge_in_passes"] or 0.0,
                    charge["bench_ratio"] or 0.0))
    if charge.get("cache_off_penalty_ms") is not None:
        lines.append("cache  : %.1f ms with the prefix cache, %.1f ms without "
                     "(+%.1f ms)"
                     % (charge["charge_cache_on_ms"],
                        charge["charge_cache_off_ms"],
                        charge["cache_off_penalty_ms"]))
    duty = document.get("gpu_duty") or {}
    if duty:
        lines.append("duty   : %s %% busy, util %s %%, clock %s MHz, %s"
                     % (duty.get("duty_cycle_percent"), duty.get("util_median"),
                        duty.get("clock_median"), duty.get("pstate")))
    if ceiling.get("per_slot_cap"):
        lines.append("pool   : %s per slot is the trained cap; -c %s at np%d "
                     "gives back %s and wastes %.1f GiB"
                     % (ceiling["per_slot_cap"],
                        ceiling["measured"]["requested_ctx"],
                        ceiling["measured"]["slots"],
                        ceiling["per_slot_cap"], ceiling["wasted_gb"]))
    else:
        lines.append("pool   : %s tokens fit by arithmetic (%.1f GiB resident)"
                     % (ceiling["arithmetic_largest_pool"],
                        ceiling["arithmetic_resident_gb"] or 0.0))
    if document["context_starvation"]:
        lines.append("starved: " + ", ".join(
            "%s %d" % (row["name"], row["tokens_per_slot"])
            for row in document["context_starvation"]))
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