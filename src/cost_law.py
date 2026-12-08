# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Fit this machine's pass-priced cost law and test its predictions.

The law, for a forward pass that carries `rows` verified tokens:

    T(rows) = fixed_cost + linear_coefficient * rows
                        + quadratic_coefficient * rows**2

Each term has a physical meaning:

    fixed_cost          one full read of the model's immutable state
    linear_coefficient  KV read/write plus the parts of the forward that
                        scale with rows
    quadratic_coefficient
                        attention, whose cost grows with rows per row

The fit is falsifiable.  Two row counts (2 and 4) were measured and then
excluded from the fit, so the law has to predict them out of sample.

This module is read-only: it reads benchmark jsonl, prints a report, and
writes a json file only when --json is given.  It opens no sockets.

Usage
-----
    python3 src/cost_law.py
    python3 src/cost_law.py --json tables/law.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CURVE_DIRECTORY = os.path.join(PROJECT_ROOT, "data", "raw", "lane-sweep7b")

# GGUF tensor table of the served model, summed over 770 tensors.  This is a
# file size, not a timing, so it is independent of every benchmark here.
WEIGHT_BYTES = 16_994_361_344

# Card specification: 4096-bit HBM2e.  The measured ceiling is lower and lives
# in data/raw/pass-probe/scales.log.
SPEC_BANDWIDTH_BYTES_PER_SECOND = 1.56e12

# Row counts measured but deliberately held out of the fit.
HELD_OUT_ROW_COUNTS = frozenset({2, 4})

# Mean tokens produced per verify step on agent prose, measured in
# data/raw/lane-sweep10/a4_diverse.json (400 tokens over 146 steps).
TOKENS_PER_VERIFY_STEP = 2.740


@dataclass(frozen=True)
class BenchmarkRow:
    """One measured forward pass, as reported by llama-bench."""

    rows: int
    depth: int
    milliseconds: float
    source_file: str


@dataclass(frozen=True)
class CostLaw:
    """A fitted quadratic cost law in milliseconds per forward pass."""

    fixed_cost_ms: float
    linear_coefficient_ms_per_row: float
    quadratic_coefficient_ms_per_row_squared: float
    source: str

    def step_ms(self, rows: int) -> float:
        """Predicted milliseconds for one forward pass carrying `rows` rows."""
        return (self.fixed_cost_ms
                + self.linear_coefficient_ms_per_row * rows
                + self.quadratic_coefficient_ms_per_row_squared * rows * rows)

    def marginal_ms(self, rows: int) -> float:
        """dT/drows at `rows`: the price of admitting one more row."""
        return (self.linear_coefficient_ms_per_row
                + 2.0 * self.quadratic_coefficient_ms_per_row_squared * rows)

    def phase_boundary_rows(self) -> float:
        """Row count where attention cost equals the fixed pass, sqrt(W/b)."""
        return (self.fixed_cost_ms
                / self.quadratic_coefficient_ms_per_row_squared) ** 0.5

    def achieved_bandwidth_bytes_per_second(self, weight_bytes: int) -> float:
        """The feed implied by the fixed cost, if the fixed cost is a weight read."""
        return weight_bytes / (self.fixed_cost_ms / 1000.0)


def load_benchmark_rows(curve_directory: str) -> List[BenchmarkRow]:
    """Read every verify row from `verify*.jsonl` under `curve_directory`."""
    measurements: List[BenchmarkRow] = []
    pattern = os.path.join(curve_directory, "verify*.jsonl")
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                rows = record.get("n_prompt") or record.get("n_gen")
                tokens_per_second = record.get("avg_ts")
                if not rows or not tokens_per_second:
                    continue
                if record.get("n_prompt"):
                    milliseconds = 1000.0 * record["n_prompt"] / tokens_per_second
                else:
                    milliseconds = 1000.0 / tokens_per_second
                measurements.append(BenchmarkRow(
                    rows=int(rows),
                    depth=int(record.get("n_depth") or 0),
                    milliseconds=milliseconds,
                    source_file=os.path.basename(path),
                ))

    # Keep one record per (rows, depth): the last file in sorted order wins.
    unique = {(row.rows, row.depth): row for row in measurements}
    return sorted(unique.values(), key=lambda row: (row.depth, row.rows))


def fit_quadratic_least_squares(
    points: Sequence[Tuple[float, float]],
) -> Tuple[float, float, float]:
    """Ordinary least squares for y = c0 + c1*x + c2*x**2.

    Three unknowns, solved by Gaussian elimination with partial pivoting.
    Raises SystemExit when fewer than three points are given or the normal
    equations are singular.
    """
    sums = [0.0] * 5
    targets = [0.0] * 3
    for x_value, y_value in points:
        power = 1.0
        for index in range(5):
            sums[index] += power
            if index < 3:
                targets[index] += power * y_value
            power *= x_value

    matrix = [
        [sums[0], sums[1], sums[2]],
        [sums[1], sums[2], sums[3]],
        [sums[2], sums[3], sums[4]],
    ]
    vector = list(targets)

    for column in range(3):
        pivot = max(range(column, 3), key=lambda row: abs(matrix[row][column]))
        matrix[column], matrix[pivot] = matrix[pivot], matrix[column]
        vector[column], vector[pivot] = vector[pivot], vector[column]
        if abs(matrix[column][column]) < 1e-12:
            raise SystemExit("singular fit: need at least three distinct row counts")
        for row in range(column + 1, 3):
            factor = matrix[row][column] / matrix[column][column]
            for inner in range(column, 3):
                matrix[row][inner] -= factor * matrix[column][inner]
            vector[row] -= factor * vector[column]

    solution = [0.0] * 3
    for row in reversed(range(3)):
        known = sum(matrix[row][inner] * solution[inner]
                    for inner in range(row + 1, 3))
        solution[row] = (vector[row] - known) / matrix[row][row]
    return solution[0], solution[1], solution[2]


def fit_cost_law(
    measurements: Sequence[BenchmarkRow],
) -> Tuple[CostLaw, List[BenchmarkRow], List[BenchmarkRow]]:
    """Fit the law on depth-0 rows, holding out HELD_OUT_ROW_COUNTS."""
    fit_rows = [row for row in measurements
                if row.depth == 0 and row.rows not in HELD_OUT_ROW_COUNTS]
    held_out_rows = [row for row in measurements
                     if row.depth == 0 and row.rows in HELD_OUT_ROW_COUNTS]
    if len(fit_rows) < 3:
        raise SystemExit("need at least three fit points, have %d" % len(fit_rows))

    fixed, linear, quadratic = fit_quadratic_least_squares(
        [(row.rows, row.milliseconds) for row in fit_rows])
    law = CostLaw(
        fixed_cost_ms=fixed,
        linear_coefficient_ms_per_row=linear,
        quadratic_coefficient_ms_per_row_squared=quadratic,
        source="depth-0 verify forwards, held out %s"
               % sorted(HELD_OUT_ROW_COUNTS),
    )
    return law, fit_rows, held_out_rows


def print_report(
    law: CostLaw,
    measurements: Sequence[BenchmarkRow],
    fit_rows: Sequence[BenchmarkRow],
    weight_bytes: int,
    spec_bandwidth_bytes_per_second: float,
) -> Tuple[List[dict], dict, float, List[dict]]:
    """Print the law, its held-out errors, and its throughput predictions."""
    print("PASS LAW   T(rows) = fixed + linear*rows + quadratic*rows^2   [ms]")
    print("  fitted on rows=%s at depth 0"
          % sorted(row.rows for row in fit_rows))
    print("  fixed = %.3f ms   linear = %.4f ms/row   quadratic = %.5f ms/row^2"
          % (law.fixed_cost_ms,
             law.linear_coefficient_ms_per_row,
             law.quadratic_coefficient_ms_per_row_squared))
    achieved = law.achieved_bandwidth_bytes_per_second(weight_bytes)
    print("  fixed cost is the weight read: %.3f GB / %.3f ms = %.0f GB/s "
          "= %.1f%% of spec"
          % (weight_bytes / 1e9, law.fixed_cost_ms, achieved / 1e9,
             100.0 * achieved / spec_bandwidth_bytes_per_second))
    print()
    print("%4s %6s %9s %9s %7s %8s"
          % ("rows", "depth", "measured", "law", "err", "ms/token"))

    table: List[dict] = []
    worst_error = 0.0
    for row in measurements:
        if row.depth != 0 and row.rows != 9:
            continue
        predicted = law.step_ms(row.rows)
        error_percent = 100.0 * (predicted - row.milliseconds) / row.milliseconds
        if row.depth == 0:
            worst_error = max(worst_error, abs(error_percent))
        held_out = row.rows in HELD_OUT_ROW_COUNTS and row.depth == 0
        print("%4d %6d %9.2f %9.2f %+6.1f%% %8.3f%s"
              % (row.rows, row.depth, row.milliseconds, predicted,
                 error_percent, row.milliseconds / row.rows,
                 " held-out" if held_out else ""))
        table.append({
            "rows": row.rows,
            "depth": row.depth,
            "measured_ms": row.milliseconds,
            "law_ms": predicted,
            "error_percent": error_percent,
            "held_out": held_out,
        })
    print("  worst |error| over depth 0: %.1f%%" % worst_error)
    print()

    print("MARGINAL PRICE OF ONE MORE VERIFIED ROW   linear + 2*quadratic*rows")
    marginal = {}
    for rows in (9, 17, 33, 65):
        marginal[str(rows)] = law.marginal_ms(rows)
        print("  at rows=%3d: %6.2f ms/row" % (rows, law.marginal_ms(rows)))
    print()

    boundary = law.phase_boundary_rows()
    print("PHASE BOUNDARY   quadratic*rows^2 = fixed at rows = %.2f" % boundary)
    print("  below it one step is a weight pass; above it one step is attention")
    print()

    print("PREDICTED AGGREGATE THROUGHPUT, k concurrent requests")
    print("  (tokens/step per request = %.3f, measured on prose; batch rows = k*8)"
          % TOKENS_PER_VERIFY_STEP)
    print("%3s %4s %8s %9s %7s %8s"
          % ("k", "rows", "T(rows) ms", "agg t/s", "vs k=1", "latency"))
    scenarios = []
    baseline = None
    for concurrency in (1, 2, 4, 8):
        rows = concurrency * 8
        step_ms = law.step_ms(rows)
        aggregate = concurrency * TOKENS_PER_VERIFY_STEP / (step_ms / 1000.0)
        baseline = baseline or aggregate
        print("%3d %4d %8.2f %9.1f %6.2fx %6.0fms"
              % (concurrency, rows, step_ms, aggregate, aggregate / baseline,
                 step_ms))
        scenarios.append({
            "concurrency": concurrency,
            "rows": rows,
            "step_ms": step_ms,
            "aggregate_tokens_per_second": aggregate,
            "speedup_vs_one": aggregate / baseline,
        })
    print()
    return table, marginal, boundary, scenarios


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fit the pass-priced cost law from measured forwards.")
    parser.add_argument("--curve", default=DEFAULT_CURVE_DIRECTORY,
                        help="directory containing verify*.jsonl")
    parser.add_argument("--weights-bytes", type=int, default=WEIGHT_BYTES,
                        help="immutable model state in bytes")
    parser.add_argument("--spec-bandwidth", type=float,
                        default=SPEC_BANDWIDTH_BYTES_PER_SECOND,
                        help="card specification in bytes/second")
    parser.add_argument("--json", default=None,
                        help="write the fit and tables to this path")
    arguments = parser.parse_args()

    measurements = load_benchmark_rows(arguments.curve)
    if not measurements:
        raise SystemExit("no verify rows under " + arguments.curve)
    law, fit_rows, _held_out = fit_cost_law(measurements)
    table, marginal, boundary, scenarios = print_report(
        law, measurements, fit_rows, arguments.weights_bytes,
        arguments.spec_bandwidth)

    if arguments.json:
        payload = {
            "law": {
                **asdict(law),
                "phase_boundary_rows": boundary,
                "achieved_bandwidth_bytes_per_second":
                    law.achieved_bandwidth_bytes_per_second(
                        arguments.weights_bytes),
                "weights_bytes": arguments.weights_bytes,
            },
            "fit_rows": sorted(row.rows for row in fit_rows),
            "held_out_rows": sorted(HELD_OUT_ROW_COUNTS),
            "table": table,
            "marginal_ms_per_row": marginal,
            "scenarios": scenarios,
            "tokens_per_verify_step": TOKENS_PER_VERIFY_STEP,
        }
        os.makedirs(os.path.dirname(os.path.abspath(arguments.json)),
                    exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print("wrote " + arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
