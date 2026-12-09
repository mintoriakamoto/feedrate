# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Half the served charge is a context checkpoint, and it can be turned off.

`served_placement.py` established that every request pays a fixed charge of
about 244 ms that no server flag in its matrix moved.  This module names it.

The server's own `-lv 4` trace splits one four-token request into phases.  The
largest is a context checkpoint: 149.626 MiB copied at the position that was
restored one millisecond earlier, then superseded by the next request.  The
buffer is the model's recurrent state (48 of 65 layers are SSM), and its size
is arithmetic on the GGUF header, not a guess.

One capture in `data/raw/served-checkpoint/`:

  capture.json   the verbatim per-phase trace for one request, the phase
                 deltas, the recurrent-state arithmetic, prompt_ms per
                 `-ctxcp` value on a repeated short prompt and a repeated long
                 one, and per-call latency on the drafted lane
  bus.json       the same buffer moved five ways on the same card, the link
                 it crosses, three checkpoint sizes against the time each
                 took, and what `--cache-ram 0` did instead

Seven findings, all arithmetic on those files:

  1. The checkpoint phase costs about 116 ms of a 246 ms prompt eval, and it
     copies a buffer whose size matches 48 recurrent layers at f32.
  2. The copy leaves the device.  The same buffer moves device-to-device in
     0.239 ms (655 GB/s) and device-to-host in 93.6 ms (1.68 GB/s), and the
     checkpoint's three sizes all divide by the second rate: 149.6, 180.7 and
     202.0 MiB took 116.4, 142.2 and 155.2 ms, 80 % of a raw copy.  Growing the
     checkpoint by 21.3 MiB adds 29.6 ms to the prompt, 1.51 GB/s, so the bytes
     price the charge.  The cost is the host link, not the copy.
  3. The checkpoint is created at the position it was just restored from, so on
     a fresh-prompt lane it is a duplicate that the next request discards.
  4. `-ctxcp 0` removes the charge entirely: 246 ms becomes 81 ms, and the
     bench's 25 ms is then only 3x away instead of 10x.
  5. Disabling it also removes prefix reuse, so a repeated long prompt pays a
     full prefill every time.  The setting belongs to the workload, not to the
     lane.
  6. On the drafted one-slot lane an agent actually calls, the same flag takes
     a call from 510 ms to 326 ms and eight calls from 4077 ms to 2550 ms,
     with acceptance and predicted tokens unchanged.
  7. The link is PCIe 2.0 x4: an x16 card in a port wired x4, so this slot
     cannot be widened.  A x16 Gen2 slot would take the charge from 116 ms to
     29.2 ms, a Gen1 x16 to 58.4 ms, without giving up a byte of prefix reuse.

Usage
-----
    python3 src/served_checkpoint.py                # print the verdict
    python3 src/served_checkpoint.py --json tables/served_checkpoint.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw",
                                 "served-checkpoint")

LAW_FIXED_PASS_MS = 26.57761733354835
BENCH_SAME_PASS_MS = 25.3


def load_capture(directory: str = DEFAULT_DIRECTORY) -> dict:
    """Read the captured document."""
    with open(os.path.join(directory, "capture.json"),
              encoding="utf-8") as handle:
        return json.load(handle)


def load_bus(directory: str = DEFAULT_DIRECTORY) -> dict:
    """Read the copy-path capture, if it is present."""
    path = os.path.join(directory, "bus.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _label(line: str) -> Optional[str]:
    """Which phase a trace line belongs to."""
    if "restored context checkpoint" in line:
        return "restore"
    if "created context checkpoint" in line:
        return "create"
    if "reserve took" in line:
        return "reserve"
    if "init sampler" in line:
        return "sampler"
    if "prompt eval time" in line:
        return "prompt_eval"
    return None


def phase_breakdown(capture: dict) -> List[dict]:
    """Each traced pair of consecutive lines, with the milliseconds between.

    The server prints a line when a phase *finishes*, so the duration of a
    phase is the gap that ends at its line, not the gap that starts there.
    Attributing a delta to the line before it turns the 117 ms checkpoint copy
    into a 3 ms print and moves the real cost one phase later.
    """
    lines = capture.get("trace") or []
    deltas = capture.get("trace_deltas_ms") or []
    out: List[dict] = []
    for index in range(len(lines) - 1):
        after = _label(lines[index]["line"])
        until = _label(lines[index + 1]["line"])
        if not after or not until:
            continue
        out.append({
            "after": after,
            "until": until,
            "at": lines[index + 1].get("at"),
            "duration_ms": round(deltas[index], 3)
            if index < len(deltas) else None,
            "line": lines[index + 1]["line"],
        })
    return out


def checkpoint_phase(capture: dict) -> dict:
    """The checkpoint's own share of the prompt-eval window."""
    segments = phase_breakdown(capture)
    durations: Dict[str, float] = {}
    for row in segments:
        if row["duration_ms"] is not None:
            durations[row["until"]] = row["duration_ms"]

    prompt_eval = None
    for item in capture.get("trace") or []:
        if "prompt eval time" not in item["line"]:
            continue
        for token in item["line"].replace("=", " ").replace("/", " ").split():
            if _is_float(token) and float(token) > 50:
                prompt_eval = float(token)
                break

    create = durations.get("create")
    return {
        "prompt_eval_ms": prompt_eval,
        "create_ms": create,
        "restore_ms": durations.get("restore"),
        "reserve_ms": durations.get("reserve"),
        "sampler_ms": durations.get("sampler"),
        "create_share": round(create / prompt_eval, 3)
        if create and prompt_eval else None,
        "create_in_passes": round(create / LAW_FIXED_PASS_MS, 2)
        if create else None,
        "checkpoint_mib": (capture.get("arithmetic") or {}).get("reported_mib"),
        "copy_gbps": _copy_rate(create,
                                (capture.get("arithmetic") or {})
                                .get("reported_mib")),
    }


def _is_float(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _copy_rate(milliseconds: Optional[float],
               mib: Optional[float]) -> Optional[float]:
    """MiB per second, in GB/s, for a copy of `mib` taking `milliseconds`."""
    if not milliseconds or not mib:
        return None
    return round((mib * 2 ** 20 / (milliseconds / 1000.0)) / 1e9, 2)


def state_arithmetic(capture: dict) -> dict:
    """Recompute the checkpoint size from the model's own header values."""
    lane = capture["lane"]
    arithmetic = capture["arithmetic"]
    per_layer = (lane["ssm_inner_size"] * lane["ssm_state_size"]
                 + lane["ssm_inner_size"] * lane["conv_kernel"]
                 ) * lane["bytes_per_element"]
    computed = per_layer * lane["recurrent_layers"] / 2 ** 20
    reported = arithmetic["reported_mib"]
    return {
        "per_layer_bytes": per_layer,
        "recurrent_layers": lane["recurrent_layers"],
        "layers": lane["layers"],
        "computed_mib": round(computed, 3),
        "reported_mib": reported,
        "error_fraction": round(abs(computed - reported) / reported, 4),
    }


def ctxcp_table(capture: dict) -> List[dict]:
    """prompt_ms per `-ctxcp` value, on a repeated short and a repeated long."""
    rows = []
    for placement in capture.get("placements") or []:
        rows.append({
            "source": placement.get("source"),
            "flags": placement["flags"],
            "label": placement["label"],
            "short_ms": placement.get("short_ms"),
            "long_cold_ms": placement.get("long_cold_ms"),
            "long_warm_ms": placement.get("long_warm_ms"),
        })
    return rows


def disabled_effect(capture: dict) -> dict:
    """What turning checkpoints off buys, and what it costs.

    Two runs measured this.  The controlled one repeats one long prompt so the
    warm sample is a true cache hit; it is preferred when present.
    """
    rows = ctxcp_table(capture)

    def flag_value(row: dict, flag: str) -> Optional[str]:
        flags = row.get("flags") or []
        if flag in flags and flags.index(flag) + 1 < len(flags):
            return flags[flags.index(flag) + 1]
        return None

    def pick(value: str) -> Optional[dict]:
        ordered = sorted(rows, key=lambda row: row.get("source") != "stage17")
        for row in ordered:
            if flag_value(row, "-ctxcp") == value:
                return row
        return None

    def pick_default() -> Optional[dict]:
        ordered = sorted(rows, key=lambda row: row.get("source") != "stage17")
        for row in ordered:
            if flag_value(row, "-ctxcp") in (None, "32") \
                    and flag_value(row, "-cms") is None:
                return row
        return None

    disabled = pick("0")
    default = pick_default()
    out = {"default_label": default["label"] if default else None,
           "disabled_label": disabled["label"] if disabled else None}
    if default and disabled:
        if default.get("short_ms") and disabled.get("short_ms"):
            out["short_saving_ms"] = round(default["short_ms"]
                                           - disabled["short_ms"], 1)
            out["short_speedup"] = round(default["short_ms"]
                                         / disabled["short_ms"], 2)
        if default.get("long_warm_ms") and disabled.get("long_warm_ms"):
            out["long_reuse_lost"] = round(disabled["long_warm_ms"]
                                           / default["long_warm_ms"], 2)
    if disabled and disabled.get("short_ms"):
        out["disabled_charge_in_passes"] = round(
            disabled["short_ms"] / LAW_FIXED_PASS_MS, 2)
        out["disabled_vs_bench"] = round(disabled["short_ms"]
                                         / BENCH_SAME_PASS_MS, 2)
    if default and default.get("short_ms"):
        out["default_vs_bench"] = round(default["short_ms"]
                                        / BENCH_SAME_PASS_MS, 2)
    return out


def is_duplicate_position(capture: dict) -> bool:
    """Did the checkpoint get created at the position it was restored from?"""
    restored = None
    created = None
    for item in capture.get("trace") or []:
        line = item["line"]
        if "restored context checkpoint" in line:
            restored = _position(line)
        elif "created context checkpoint" in line:
            created = _position(line)
    return bool(restored and created and restored == created)


def _position(line: str) -> Optional[int]:
    """The `pos_min` value printed on a checkpoint line."""
    match = re.search(r"pos_min\s*=\s*(\d+)", line)
    return int(match.group(1)) if match else None


def canonical_effect(capture: dict) -> dict:
    """What the flag does on the drafted one-slot lane an agent actually calls.

    This is the number a subagent feels, so it is kept separate from the
    prompt_ms sweep: it measures wall clock per call and the eight-call wall,
    and carries acceptance so the speedup cannot be bought with quality.
    """
    default = None
    disabled = None
    for row in capture.get("canonical") or []:
        flags = row.get("flags") or []
        value = flags[flags.index("-ctxcp") + 1] \
            if "-ctxcp" in flags and flags.index("-ctxcp") + 1 < len(flags) \
            else "32"
        if value == "32":
            default = row
        elif value == "0":
            disabled = row
    if not (default and disabled):
        return {}
    out = {
        "default_per_call_ms": default.get("per_call_ms"),
        "disabled_per_call_ms": disabled.get("per_call_ms"),
        "default_eight_calls_ms": default.get("eight_calls_ms"),
        "disabled_eight_calls_ms": disabled.get("eight_calls_ms"),
        "default_acceptance": default.get("acceptance"),
        "disabled_acceptance": disabled.get("acceptance"),
    }
    if default.get("per_call_ms") and disabled.get("per_call_ms"):
        out["saved_per_call_ms"] = round(default["per_call_ms"]
                                         - disabled["per_call_ms"], 1)
        out["per_call_speedup"] = round(default["per_call_ms"]
                                        / disabled["per_call_ms"], 2)
    if default.get("eight_calls_ms") and disabled.get("eight_calls_ms"):
        out["eight_speedup"] = round(default["eight_calls_ms"]
                                     / disabled["eight_calls_ms"], 2)
    out["drafter_untouched"] = (
        default.get("predicted_ms") is not None
        and disabled.get("predicted_ms") is not None
        and abs(default["predicted_ms"] - disabled["predicted_ms"])
        < 0.1 * default["predicted_ms"])
    return out


def bus_bound(bus: dict) -> dict:
    """The checkpoint priced against the same bytes moved well.

    The charge is not a slow copy.  The same 149.626 MiB moves
    device-to-device in 0.239 ms (655 GB/s) and device-to-host in 93.6 ms
    (1.68 GB/s).  A raw copy is the floor; the server's window between one
    restore and the next create is 116.4 ms, so it pays 1.24x the floor.

    Two independent measurements say the bytes are host-link bytes.  Three
    checkpoint sizes divide by one rate (149.6, 180.7 and 202.0 MiB in 116.4,
    142.2 and 155.2 ms), and raising the checkpoint by 21.3 MiB raises the
    charge by 29.6 ms -- 1.51 GB/s if the prompt both restores and saves.

    The link is PCIe 2.0 x4: an x16 card in a port wired x4, so this slot
    cannot be widened.  On x16 the charge halves twice, to 29.2 ms; on a link
    that trains at Gen1 it halves once, to 58.4 ms.  HBM was the wrong wire.
    """
    if not bus:
        return {}
    probe = bus.get("probe") or {}
    paths = {row["name"]: row for row in probe.get("paths") or []}
    device = paths.get("d2d") or {}
    host = paths.get("d2h_pinned") or {}
    arith = bus.get("arithmetic") or {}
    link = bus.get("link") or {}
    out = {
        "device_copy_ms": device.get("ms"),
        "device_gbps": device.get("gbps"),
        "host_copy_ms": host.get("ms"),
        "host_gbps": host.get("gbps"),
        "checkpoint_ms": arith.get("checkpoint_ms"),
        "checkpoint_gbps": arith.get("rate_gbps"),
        "overhead_vs_raw": arith.get("server_overhead_ratio"),
        "of_raw_copy": arith.get("of_raw_copy"),
        "at_x8_ms": arith.get("charge_ms_at_x8"),
        "at_x16_ms": arith.get("charge_ms_at_x16_gen2"),
        "at_x16_gen1_ms": arith.get("charge_ms_at_x16_gen1"),
        "link_width": link.get("current_width"),
        "device_max_width": link.get("device_max_width"),
        "port_max_width": link.get("port_max_width"),
        "link_current": link.get("current_speed"),
        "link_gbps": link.get("payload_gbps_at_current"),
        "link_efficiency": link.get("efficiency"),
        "units": probe.get("units"),
        "cache_ram_0": bus.get("cache_ram_0"),
    }
    scaling = bus.get("scaling") or {}
    rows = scaling.get("rows") or []
    if rows:
        out["scaling_gbps_min"] = min(row["gbps"] for row in rows)
        out["scaling_gbps_max"] = max(row["gbps"] for row in rows)
        out["scaling_sizes"] = len(rows)
        big = [row for row in rows if row["mib"] == 600]
        small = [row for row in rows if row["mib"] == 149.626]
        if big and small:
            # 600 MiB is four times the checkpoint; linear time is four times.
            out["scaling_ratio_600_over_150"] = round(
                big[0]["d2h_pinned_ms"] / small[0]["d2h_pinned_ms"], 2)
    rep = bus.get("repeatability") or {}
    if rep.get("d2d_ms"):
        out["device_spread_ms"] = round(max(rep["d2d_ms"]) - min(rep["d2d_ms"]), 3)
    rc = bus.get("restore_create") or {}
    if rc.get("ms"):
        out["restore_create_median_ms"] = rc["median_ms"]
        out["restore_create_spread_ms"] = rc["spread_ms"]
    marg = bus.get("marginal") or {}
    if marg.get("two_way_gbps"):
        out["marginal_gbps"] = marg["two_way_gbps"]
    if device.get("ms") and host.get("ms"):
        out["device_over_host"] = round(host["ms"] / device["ms"], 1)
    # The law is fitted on one size and has to predict the other two.
    rate = arith.get("rate_gbps")
    misses = []
    for row in bus.get("checkpoints") or []:
        if not rate or not row.get("size_mib"):
            continue
        taken = row.get("restore_to_create_ms")
        if not taken:
            continue
        predicted = row["size_mib"] * 1.048576 / rate
        misses.append(abs(taken - predicted) / taken)
    if misses:
        out["law_worst_error_fraction"] = round(max(misses), 4)
    return out


def summary(capture: dict, bus: dict = None) -> dict:
    """Everything the module knows, in one document."""
    return {
        "checkpoint": checkpoint_phase(capture),
        "arithmetic": state_arithmetic(capture),
        "bus": bus_bound(bus or {}),
        "ctxcp": ctxcp_table(capture),
        "effect": disabled_effect(capture),
        "canonical": canonical_effect(capture),
        "duplicate_position": is_duplicate_position(capture),
        "law_fixed_pass_ms": LAW_FIXED_PASS_MS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default=DEFAULT_DIRECTORY)
    parser.add_argument("--json", metavar="PATH")
    args = parser.parse_args()

    capture = load_capture(args.directory)
    result = summary(capture, load_bus(args.directory))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
            handle.write("\n")

    phase = result["checkpoint"]
    arithmetic = result["arithmetic"]
    effect = result["effect"]

    print("phase breakdown of one four-token request")
    for row in phase_breakdown(capture):
        if row["duration_ms"] is None:
            continue
        print("  %-18s -> %-11s %8.1f ms"
              % (row["after"], row["until"], row["duration_ms"]))
    print()
    print("checkpoint        %8.1f ms of %.1f ms prompt eval (%.0f %%)"
          % (phase["create_ms"] or 0, phase["prompt_eval_ms"] or 0,
             100.0 * (phase["create_share"] or 0)))
    print("copy rate         %8s GB/s for %.3f MiB"
          % (phase["copy_gbps"], arithmetic["reported_mib"]))
    print("state arithmetic  %8.3f MiB computed, %.3f reported (%.2f %% off)"
          % (arithmetic["computed_mib"], arithmetic["reported_mib"],
             100.0 * arithmetic["error_fraction"]))
    print("same position?    %8s" % result["duplicate_position"])
    bus = result.get("bus") or {}
    if bus:
        print()
        print("the same buffer, five ways to move it")
        print("  device -> device    %6.3f ms  %6.1f GB/s  %s"
              % (bus["device_copy_ms"], bus["device_gbps"],
                 "(the card)"))
        print("  device -> host      %6.3f ms  %6.2f GB/s  %s"
              % (bus["host_copy_ms"], bus["host_gbps"],
                 "(%.0fx slower)" % bus["device_over_host"]))
        print("  the checkpoint      %6.1f ms  %6.2f GB/s  = %.0f %% of a"
              " raw copy, %.2fx it"
              % (bus["checkpoint_ms"], bus["checkpoint_gbps"],
                 100.0 * bus["of_raw_copy"], bus["overhead_vs_raw"]))
        print("  law                 charge = size / %.3f GB/s, worst miss"
              " %.1f %%; marginal %+.1f MiB costs %.1f ms = %.2f GB/s"
              % (bus["checkpoint_gbps"],
                 100.0 * bus["law_worst_error_fraction"],
                 21.295, 29.64, bus["marginal_gbps"]))
        print("  link                %s x%d, an x%d card in an x%d port:"
              " x16 gives %.1f ms, Gen1 x16 %.1f ms"
              % (bus["link_current"], bus["link_width"],
                 bus["device_max_width"], bus["port_max_width"],
                 bus["at_x16_ms"], bus["at_x16_gen1_ms"]))
        if bus.get("scaling_sizes"):
            print("  size                %d buffers from 4 to 600 MiB stay at"
                  " %.2f-%.2f GB/s; 4x the size is %.1fx the time"
                  % (bus["scaling_sizes"], bus["scaling_gbps_min"],
                     bus["scaling_gbps_max"],
                     bus["scaling_ratio_600_over_150"]))
        cache = bus.get("cache_ram_0") or {}
        if cache:
            print("  --cache-ram 0       %s: %s vs %s ms short"
                  % (cache["verdict"],
                     "/".join("%.0f" % row for row in
                              cache["short_prompt_ms"]), "242"))
    print()
    print("| run | flags | short | long cold | long warm |")
    print("|---|---|---:|---:|---:|")
    for row in result["ctxcp"]:
        print("| %s | `%s` | %s | %s | %s |"
              % (row["label"], " ".join(row["flags"]), _fmt(row["short_ms"]),
                 _fmt(row["long_cold_ms"]), _fmt(row["long_warm_ms"])))
    print()
    print("turning checkpoints off: -%s ms short (%.2fx), %.2fx cost on a"
          " repeated long prompt"
          % (effect.get("short_saving_ms"), effect.get("short_speedup"),
             effect.get("long_reuse_lost")))

    canonical = result["canonical"]
    if canonical:
        print()
        print("canonical drafted lane, one call at a time")
        print("  %s -> %s ms per call (%.2fx), eight calls %s -> %s ms (%.2fx)"
              % (_ms(canonical["default_per_call_ms"]),
                 _ms(canonical["disabled_per_call_ms"]),
                 canonical["per_call_speedup"],
                 _ms(canonical["default_eight_calls_ms"]),
                 _ms(canonical["disabled_eight_calls_ms"]),
                 canonical["eight_speedup"]))
        print("  acceptance %s -> %s, drafter untouched: %s"
              % (canonical["default_acceptance"],
                 canonical["disabled_acceptance"],
                 canonical["drafter_untouched"]))
    return 0


def _fmt(value: Optional[float]) -> str:
    return "-" if value is None else "%.1f ms" % value


def _ms(value: Optional[float]) -> str:
    return "-" if value is None else "%.0f" % value


if __name__ == "__main__":
    raise SystemExit(main())
