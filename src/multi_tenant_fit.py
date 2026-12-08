# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Second, independent measurement of the same law, and the two-regime fit.

`llama-batched-bench` shares no code path with `llama-bench`: it decodes rows
belonging to different sequences in one forward.  If the pass law is a property
of the machine rather than of one binary, its per-step time has to match the
law with the same fixed cost.

It does at 1 to 4 rows, and it does not above that.  Two facts follow.

The fixed cost is the same pass: 26.63 ms measured here against 26.58 ms in the
verify curve, two binaries, 0.2 percent apart.  So the fixed term is a machine
property, not a benchmark artefact.

The row price is 3.4 times higher when the rows come from different sequences,
because a foreign row cannot ride the generator's draft chain.  Refitting gives
a larger linear and quadratic coefficient and drops the phase boundary from
31.9 rows to 21.9.

The three-row run is reported but excluded from the fit.  It measured 37.6 ms
while the four-row run measured 30.1 ms, which is not monotone and so cannot be
a pass of the same shape.  The exclusion is stated here rather than hidden.

Usage
-----
    python3 src/multi_tenant_fit.py
    python3 src/multi_tenant_fit.py --json tables/hetero.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

try:  # imported as a package (tests) or run as a script (CLI)
    from .cost_law import CostLaw, fit_quadratic_least_squares
except ImportError:  # pragma: no cover - exercised by the CLI
    from cost_law import CostLaw, fit_quadratic_least_squares

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw", "hetero")

# The single-sequence law, for the error comparison (data/raw/lane-sweep7b).
SINGLE_SEQUENCE_LAW = CostLaw(
    fixed_cost_ms=26.5776,
    linear_coefficient_ms_per_row=0.384762,
    quadratic_coefficient_ms_per_row_squared=0.0260758,
    source="data/raw/lane-sweep7b",
)

# Non-monotone run, excluded from the fit.  See the module docstring.
EXCLUDED_ROW_COUNTS = frozenset({3})


@dataclass(frozen=True)
class BenchmarkRecord:
    """One `llama-batched-bench` result, normalised to a per-step cost."""

    run_label: str
    prompt_tokens: int
    rows: int
    milliseconds_per_step: float


def read_benchmark_records(directory: str) -> List[BenchmarkRecord]:
    """Read every jsonl file under `directory` into per-step records."""
    records: List[BenchmarkRecord] = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jsonl"))):
        label = os.path.basename(path)[:-6]
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                    rows = int(raw["pl"])
                    steps = float(raw["tg"])
                    decode_seconds = float(raw["t_tg"])
                except (KeyError, ValueError) as error:
                    print("skip %s: %s" % (label, error), file=sys.stderr)
                    continue
                records.append(BenchmarkRecord(
                    run_label=label,
                    prompt_tokens=int(raw["pp"]),
                    rows=rows,
                    milliseconds_per_step=1000.0 * decode_seconds / steps,
                ))
    return records


def mean_step_ms_by_rows(
    records: Sequence[BenchmarkRecord],
) -> Dict[int, float]:
    """Average the repeated measurements at each row count."""
    samples: Dict[int, List[float]] = {}
    for record in records:
        samples.setdefault(record.rows, []).append(
            record.milliseconds_per_step)
    return {rows: sum(values) / len(values)
            for rows, values in samples.items()}


def fit_multi_tenant_law(
    records: Sequence[BenchmarkRecord],
) -> Tuple[CostLaw, List[dict], Dict[int, float]]:
    """Fit the law to multi-sequence rows, excluding non-monotone counts."""
    means = mean_step_ms_by_rows(records)
    fit_points = [(rows, means[rows]) for rows in sorted(means)
                  if rows not in EXCLUDED_ROW_COUNTS]
    if len(fit_points) < 3:
        raise SystemExit("need at least three distinct row counts, have %d"
                         % len(fit_points))

    fixed, linear, quadratic = fit_quadratic_least_squares(fit_points)
    law = CostLaw(
        fixed_cost_ms=fixed,
        linear_coefficient_ms_per_row=linear,
        quadratic_coefficient_ms_per_row_squared=quadratic,
        source="llama-batched-bench, rows=%s" % (
            sorted(rows for rows in means if rows not in EXCLUDED_ROW_COUNTS),),
    )

    table: List[dict] = []
    for rows in sorted(means):
        predicted = law.step_ms(rows)
        single_predicted = SINGLE_SEQUENCE_LAW.step_ms(rows)
        table.append({
            "rows": rows,
            "samples": len([r for r in records if r.rows == rows]),
            "measured_ms": round(means[rows], 3),
            "multi_tenant_law_ms": round(predicted, 3),
            "multi_tenant_error_percent":
                round(100.0 * (predicted - means[rows]) / means[rows], 2),
            "single_sequence_law_ms": round(single_predicted, 3),
            "single_sequence_error_percent":
                round(100.0 * (single_predicted - means[rows]) / means[rows], 2),
            "used_in_fit": rows not in EXCLUDED_ROW_COUNTS,
        })
    return law, table, means


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit the multi-tenant regime of the pass law.")
    parser.add_argument("--directory", default=DEFAULT_DIRECTORY)
    parser.add_argument("--json", default=None)
    arguments = parser.parse_args()

    records = read_benchmark_records(arguments.directory)
    if not records:
        raise SystemExit("no jsonl under " + arguments.directory)

    law, table, _means = fit_multi_tenant_law(records)
    boundary = law.phase_boundary_rows()
    print("MULTI-TENANT LAW   T(rows) = fixed + linear*rows + quadratic*rows^2")
    print("  fitted on rows=%s (rows=3 excluded: non-monotone)"
          % sorted(row["rows"] for row in table if row["used_in_fit"]))
    print("  fixed = %.3f ms   linear = %.5f   quadratic = %.6f   boundary = %.2f"
          % (law.fixed_cost_ms, law.linear_coefficient_ms_per_row,
             law.quadratic_coefficient_ms_per_row_squared, boundary))
    print("  single-regime fixed cost = %.3f ms, same pass, %.1f%% apart\n"
          % (SINGLE_SEQUENCE_LAW.fixed_cost_ms,
             100.0 * abs(law.fixed_cost_ms
                         - SINGLE_SEQUENCE_LAW.fixed_cost_ms)
             / SINGLE_SEQUENCE_LAW.fixed_cost_ms))
    print("%4s %4s %10s %9s %8s %9s %8s"
          % ("rows", "n", "measured", "multi", "err", "single", "err"))
    for row in table:
        note = "" if row["used_in_fit"] else "  (excluded)"
        print("%4d %4d %10.2f %9.2f %+7.1f%% %9.2f %+7.1f%%%s"
              % (row["rows"], row["samples"], row["measured_ms"],
                 row["multi_tenant_law_ms"],
                 row["multi_tenant_error_percent"],
                 row["single_sequence_law_ms"],
                 row["single_sequence_error_percent"], note))

    print("\nwhere the single-sequence law stops working:")
    for row in table:
        if row["rows"] in (8, 16, 32):
            throughput_overstatement = (
                row["measured_ms"] / row["single_sequence_law_ms"] - 1.0)
            print("  rows=%2d  measured %7.2f ms   single law %7.2f ms   "
                  "%+6.1f%% step time, %+.1f%% throughput"
                  % (row["rows"], row["measured_ms"],
                     row["single_sequence_law_ms"],
                     row["single_sequence_error_percent"],
                     100.0 * throughput_overstatement))

    if arguments.json:
        payload = {
            "law": {
                "fixed_cost_ms": law.fixed_cost_ms,
                "linear_coefficient_ms_per_row":
                    law.linear_coefficient_ms_per_row,
                "quadratic_coefficient_ms_per_row_squared":
                    law.quadratic_coefficient_ms_per_row_squared,
                "phase_boundary_rows": boundary,
                "source": law.source,
            },
            "excluded_rows": sorted(EXCLUDED_ROW_COUNTS),
            "table": table,
            "record_count": len(records),
        }
        os.makedirs(os.path.dirname(os.path.abspath(arguments.json)),
                    exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print("wrote " + arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
