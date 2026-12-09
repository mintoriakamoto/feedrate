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

Five findings, all arithmetic on that file:

  1. The checkpoint phase costs about 117 ms of a 246 ms prompt eval, and it
     copies a buffer whose size matches 48 recurrent layers at f32.
  2. The copy runs at about 1.3 GB/s, roughly a thousand times under HBM, so
     the cost is the copy and not the arithmetic.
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


def summary(capture: dict) -> dict:
    """Everything the module knows, in one document."""
    return {
        "checkpoint": checkpoint_phase(capture),
        "arithmetic": state_arithmetic(capture),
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
    result = summary(capture)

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
