# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""An admission controller for pass-priced compute.

Given work items that each need a number of rows in the next forward pass, the
controller picks the subset that maximises useful output per millisecond while
keeping the pass below the phase boundary, past which an extra row costs more
than the pass it rides in.

Two kinds of item are priced differently:

    generation  a speculative-decode request.  Its rows are draft positions and
                only some of them become accepted tokens, so its value is an
                expectation over the measured per-depth acceptance curve.
    classify    a classify or rerank row.  One row, one useful answer, no
                acceptance risk.  It cannot extend a pass by a full fixed cost.

The controller is pure arithmetic over measured constants.  It reads one
bundled json for the acceptance curve and opens no sockets.

Usage
-----
    python3 src/admission.py
    python3 src/admission.py --regime multi
    python3 src/admission.py --self-test
    python3 src/admission.py --json tables/admission.json
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:  # imported as a package (tests) or run as a script (CLI)
    from .cost_law import CostLaw
except ImportError:  # pragma: no cover - exercised by the CLI
    from cost_law import CostLaw

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACCEPTANCE_CURVE_PATH = os.path.join(
    PROJECT_ROOT, "data", "raw", "cache", "draft-curve.json")

REGIME_SINGLE = "single"
REGIME_MULTI = "multi"

KIND_GENERATION = "generation"
KIND_CLASSIFY = "classify"

# Measured regimes.  Both pay one weight read; the row price differs by 3.4x
# because a foreign row cannot ride the generator's draft chain.
COST_LAWS: Dict[str, CostLaw] = {
    REGIME_SINGLE: CostLaw(
        fixed_cost_ms=26.5776,
        linear_coefficient_ms_per_row=0.384762,
        quadratic_coefficient_ms_per_row_squared=0.0260758,
        source="data/raw/lane-sweep7b (one sequence's verify pass)",
    ),
    REGIME_MULTI: CostLaw(
        fixed_cost_ms=25.5126,
        linear_coefficient_ms_per_row=1.31465,
        quadratic_coefficient_ms_per_row_squared=0.0532139,
        source="data/raw/hetero (least squares over rows=1,2,4,8,16,32)",
    ),
}

# Per-depth acceptance on agent prose.  The sum reproduces the measured
# 2.740 tokens per step: 993 drafted, 254 accepted, 400 tokens over 146 steps
# (data/raw/lane-sweep10/a4_diverse.json).  Front-loaded decay is what was
# measured; a flat p**depth model understates it roughly 2x.
PROSE_ACCEPTANCE_CURVE: Tuple[float, ...] = (
    0.5415, 0.3899, 0.2807, 0.2021, 0.1455, 0.1048, 0.0754)

# Conditional acceptance of depth d given depth d-1 was accepted, from
# data/raw/cache/draft-curve.json ("p_accept_given_reached", flat at 0.81-0.83).
CONDITIONAL_ACCEPTANCE = 0.72

AcceptanceCurve = Union[float, Sequence[float]]


@dataclass(frozen=True)
class WorkItem:
    """One unit of pending work competing for rows in the next pass."""

    identifier: str
    kind: str
    rows: int

    def __post_init__(self) -> None:
        if self.kind not in (KIND_GENERATION, KIND_CLASSIFY):
            raise ValueError("unknown work item kind: %r" % (self.kind,))
        if self.rows < 1:
            raise ValueError("rows must be positive for %r" % (self.identifier,))


@dataclass(frozen=True)
class AdmissionDecision:
    """The outcome of admitting a set of items into one forward pass."""

    admitted: Tuple[str, ...]
    deferred: Tuple[str, ...]
    rows: int
    step_ms: float
    useful_tokens: float
    aggregate_tokens_per_second: float
    boundary_side: str
    marginal_row_ms: float
    pass_share: float
    regime: str


def coerce_acceptance_curve(curve: AcceptanceCurve) -> List[float]:
    """Accept a flat per-draft probability or a per-depth curve."""
    if isinstance(curve, (list, tuple)):
        return list(curve)
    return [curve ** (depth + 1) for depth in range(8)]


def acceptance_at_depth(depth: int, curve: Sequence[float]) -> float:
    """Unconditional acceptance probability of the token drafted at `depth`."""
    if depth < len(curve):
        return curve[depth]
    remaining = curve[-1] * (CONDITIONAL_ACCEPTANCE
                             ** (depth - len(curve) + 1))
    return remaining


def expected_accepted_tokens(rows: int, curve: Sequence[float]) -> float:
    """Useful tokens from a generation item with `rows` rows.

    The first token is free (it is the argmax of the forward), then each draft
    row is accepted with a depth-dependent probability, so the expectation is a
    sum rather than a geometric series.
    """
    return 1.0 + sum(acceptance_at_depth(depth, curve)
                     for depth in range(rows - 1))


def load_acceptance_curve(path: str = ACCEPTANCE_CURVE_PATH) -> List[float]:
    """Read the measured per-depth acceptance curve."""
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    rows = document.get("per_draft_accept_by_depth") or []
    curve = [float(row["accepts_per_draft"]) for row in rows]
    if not curve:
        raise ValueError("no per_draft_accept_by_depth in " + path)
    return curve


class AdmissionController:
    """Decide which work items share the next pass."""

    def __init__(self, law: CostLaw, acceptance_curve: AcceptanceCurve,
                 regime: str = REGIME_SINGLE,
                 budget_rows: Optional[int] = None):
        self.law = law
        self.regime = regime
        self.acceptance_curve = coerce_acceptance_curve(acceptance_curve)
        self.boundary_rows = (float(budget_rows) if budget_rows
                              else law.phase_boundary_rows())

    def useful_tokens(self, item: WorkItem) -> float:
        if item.kind == KIND_CLASSIFY:
            return float(item.rows)
        return expected_accepted_tokens(item.rows, self.acceptance_curve)

    @staticmethod
    def _is_latency_critical(item: WorkItem) -> bool:
        return item.kind == KIND_GENERATION

    def admit(self, items: Sequence[WorkItem]) -> AdmissionDecision:
        """Admit latency-critical work first, then fill the pass with guests."""
        critical = sorted(
            (item for item in items if self._is_latency_critical(item)),
            key=lambda item: -self.useful_tokens(item) / item.rows)
        guests = sorted(
            (item for item in items if not self._is_latency_critical(item)),
            key=lambda item: (-self.useful_tokens(item) / item.rows, item.rows))

        chosen: List[WorkItem] = []
        deferred: List[WorkItem] = []
        rows = 0
        for item in critical:
            if rows + item.rows <= self.boundary_rows:
                chosen.append(item)
                rows += item.rows
            else:
                deferred.append(item)
        for item in guests:
            if rows + item.rows <= self.boundary_rows:
                chosen.append(item)
                rows += item.rows
            else:
                deferred.append(item)
        if not chosen and items:
            chosen = [items[0]]
            rows = items[0].rows

        useful = sum(self.useful_tokens(item) for item in chosen)
        step_ms = self.law.step_ms(rows)
        return AdmissionDecision(
            admitted=tuple(item.identifier for item in chosen),
            deferred=tuple(item.identifier for item in deferred),
            rows=rows,
            step_ms=round(step_ms, 3),
            useful_tokens=round(useful, 3),
            aggregate_tokens_per_second=round(1000.0 * useful / step_ms, 1),
            boundary_side=("pass-priced" if rows <= self.boundary_rows
                           else "attention-priced"),
            marginal_row_ms=round(self.law.marginal_ms(rows), 3),
            pass_share=round(self.law.fixed_cost_ms / step_ms, 4),
            regime=self.regime,
        )


@dataclass(frozen=True)
class Scenario:
    """A named set of work items, for the reproducible examples."""

    name: str
    items: Tuple[WorkItem, ...]


def compare_with_serial(
    controller: AdmissionController, scenario: Scenario,
) -> dict:
    """Batched-by-pass against one-pass-per-item over the SAME admitted rows."""
    decision = controller.admit(scenario.items)
    admitted_ids = set(decision.admitted)
    admitted = [item for item in scenario.items
                if item.identifier in admitted_ids]
    serial_ms = sum(controller.law.step_ms(item.rows) for item in admitted)
    serial_tokens = sum(controller.useful_tokens(item) for item in admitted)
    serial_rate = (1000.0 * serial_tokens / serial_ms) if serial_ms else 0.0
    return {
        "scenario": scenario.name,
        "items": len(scenario.items),
        "batched": asdict(decision),
        "serial": {
            "passes": len(admitted),
            "step_ms_total": round(serial_ms, 3),
            "useful_tokens": round(serial_tokens, 3),
            "aggregate_tokens_per_second": round(serial_rate, 1),
        },
        "gain": (round(decision.aggregate_tokens_per_second / serial_rate, 3)
                 if serial_rate else 0.0),
    }


SCENARIOS: Tuple[Scenario, ...] = (
    Scenario("four_agent_turns", tuple(
        WorkItem("request-%d" % index, KIND_GENERATION, 8) for index in range(4))),
    Scenario("two_turns_plus_rerank", (
        WorkItem("request-0", KIND_GENERATION, 8),
        WorkItem("request-1", KIND_GENERATION, 8),
        WorkItem("rerank", KIND_CLASSIFY, 11),
    )),
    Scenario("over_boundary", tuple(
        WorkItem("request-%d" % index, KIND_GENERATION, 16) for index in range(4))),
    Scenario("one_turn_plus_twenty_four_classify", (
        WorkItem("request-0", KIND_GENERATION, 8),
    ) + tuple(WorkItem("classify-%d" % index, KIND_CLASSIFY, 1)
              for index in range(24))),
    Scenario("eight_parallel_tool_calls", tuple(
        WorkItem("tool-%d" % index, KIND_GENERATION, 4) for index in range(8))),
)


def price_tool_calls(
    controller: AdmissionController,
    calls: int,
    tokens_per_call: int,
    rows_per_call: int,
) -> dict:
    """Price N independent tool calls admitted into as few passes as possible.

    A tool call is a generation item: `rows_per_call` draft rows per pass, and
    `expected_accepted_tokens(rows_per_call)` useful tokens per pass.  It needs
    several passes to finish, so latency is passes times step time.

    Two admissions are compared over the same calls:

        batched  as many calls as the boundary allows in each pass
        serial   one call per pass

    This is arithmetic on the measured law and the measured acceptance curve.
    It is not a measurement of a tool-call trace: the acceptance curve was
    measured on agent prose, so the token yield per pass for JSON-shaped output
    is unverified until someone probes that distribution.
    """
    if calls < 1 or tokens_per_call < 1 or rows_per_call < 1:
        raise ValueError("calls, tokens_per_call and rows_per_call must be positive")

    per_pass_tokens = expected_accepted_tokens(
        rows_per_call, controller.acceptance_curve)
    passes_per_call = int(-(-tokens_per_call // per_pass_tokens))  # ceil

    concurrently_admitted = int(controller.boundary_rows // rows_per_call)
    if concurrently_admitted < 1:
        concurrently_admitted = 1
    admitted = min(calls, concurrently_admitted)
    rows = admitted * rows_per_call
    batched_step_ms = controller.law.step_ms(rows)
    batched_total_ms = passes_per_call * batched_step_ms
    batched_useful = admitted * tokens_per_call

    serial_step_ms = controller.law.step_ms(rows_per_call)
    serial_total_ms = calls * passes_per_call * serial_step_ms

    return {
        "calls": calls,
        "tokens_per_call": tokens_per_call,
        "rows_per_call": rows_per_call,
        "tokens_per_pass": round(per_pass_tokens, 3),
        "passes_per_call": passes_per_call,
        "admitted_per_pass": admitted,
        "deferred_per_pass": calls - admitted,
        "rows": rows,
        "batched_step_ms": round(batched_step_ms, 3),
        "batched_total_ms": round(batched_total_ms, 3),
        "batched_latency_per_call_ms": round(batched_total_ms, 3),
        "aggregate_tokens_per_second": round(
            1000.0 * batched_useful / batched_total_ms, 1),
        "serial_step_ms": round(serial_step_ms, 3),
        "serial_total_ms": round(serial_total_ms, 3),
        "gain": round(serial_total_ms / batched_total_ms, 3),
        "regime": controller.regime,
        "boundary_rows": round(controller.boundary_rows, 3),
    }



def run_self_test() -> int:
    """Every assertion is arithmetic on the measured law, not a restatement."""
    controller = AdmissionController(COST_LAWS[REGIME_SINGLE],
                                     PROSE_ACCEPTANCE_CURVE)
    multi = AdmissionController(COST_LAWS[REGIME_MULTI],
                                PROSE_ACCEPTANCE_CURVE, REGIME_MULTI)
    checks: List[Tuple[str, bool]] = []

    checks.append(("boundary solves quadratic*rows^2 = fixed",
                   abs(controller.law.quadratic_coefficient_ms_per_row_squared
                       * controller.boundary_rows ** 2
                       - controller.law.fixed_cost_ms) < 1e-9))
    checks.append(("law reproduces the measured 31.91 ms forward at 9 rows",
                   abs(controller.law.step_ms(9) - 31.91) / 31.91 < 0.01))
    checks.append(("one more row at 9 costs at least 25x less than a pass",
                   controller.law.fixed_cost_ms
                   / controller.law.marginal_ms(9) > 25))

    single_batch = compare_with_serial(controller, SCENARIOS[0])
    checks.append(("four turns batch to between 1.5x and 4x",
                   1.5 < single_batch["gain"] < 4.0))
    mixed = compare_with_serial(controller, SCENARIOS[1])
    checks.append(("mixed 27-row pass admits all three items",
                   len(mixed["batched"]["admitted"]) == 3))

    # 8 generation rows + 24 classify rows = 32 rows, one over the 31.9 boundary
    overflow = controller.admit(SCENARIOS[3].items)
    checks.append(("over-boundary pass never exceeds the boundary",
                   overflow.rows <= controller.boundary_rows))
    checks.append(("over-boundary pass defers exactly one item",
                   len(overflow.deferred) == 1))
    checks.append(("classify rows count as useful work",
                   overflow.useful_tokens > 23.0))
    checks.append(("step time is monotone in rows",
                   all(controller.law.step_ms(rows)
                       < controller.law.step_ms(rows + 1)
                       for rows in range(0, 64))))

    measured_steps = {1: 26.66, 2: 30.28, 4: 30.10, 8: 38.51,
                      16: 61.13, 32: 121.91}
    checks.append(("multi-tenant law reproduces rows 1..32 within 7%",
                   all(abs(multi.law.step_ms(rows) - measured) / measured < 0.07
                       for rows, measured in measured_steps.items())))
    checks.append(("both regimes pay the same fixed cost within 5%",
                   abs(controller.law.fixed_cost_ms
                       - multi.law.fixed_cost_ms)
                   / controller.law.fixed_cost_ms < 0.05))
    checks.append(("multi-tenant row price is about 3.4x single",
                   3.0 < multi.law.linear_coefficient_ms_per_row
                   / controller.law.linear_coefficient_ms_per_row < 3.8))
    checks.append(("multi-tenant boundary is lower",
                   multi.boundary_rows < controller.boundary_rows))

    failed = [name for name, passed in checks if not passed]
    for name, passed in checks:
        print("  %s  %s" % ("PASS" if passed else "FAIL", name))
    print("SELFTEST %s (%d/%d)"
          % ("PASS" if not failed else "FAIL",
             len(checks) - len(failed), len(checks)))
    return 0 if not failed else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Admission control for pass-priced compute.")
    parser.add_argument("--regime", choices=(REGIME_SINGLE, REGIME_MULTI),
                        default=REGIME_SINGLE)
    parser.add_argument("--budget-rows", type=int, default=None,
                        help="override the phase boundary")
    parser.add_argument("--workload", choices=("prose", "ceiling", "tools"),
                        default="prose",
                        help="acceptance curve; 'tools' also prices tool calls")
    parser.add_argument("--tool-calls", type=int, default=8,
                        help="independent tool calls to price (with --workload tools)")
    parser.add_argument("--tokens-per-call", type=int, default=30,
                        help="output tokens in one tool call")
    parser.add_argument("--rows-per-call", type=int, default=8,
                        help="draft rows one tool call contributes per pass")
    parser.add_argument("--flat-acceptance", type=float, default=None,
                        help="override with a flat per-draft probability")
    parser.add_argument("--json", default=None)
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()

    if arguments.self_test:
        return run_self_test()

    law = COST_LAWS[arguments.regime]
    if arguments.flat_acceptance is not None:
        curve = coerce_acceptance_curve(arguments.flat_acceptance)
        curve_source = "flat p=%s" % arguments.flat_acceptance
    elif arguments.workload in ("ceiling", "tools"):
        # Tools use the measured per-depth curve from the serving lane: it is
        # the only acceptance shape measured, and JSON output is not.
        curve = load_acceptance_curve()
        curve_source = "data/raw/cache/draft-curve.json"
    else:
        curve = list(PROSE_ACCEPTANCE_CURVE)
        curve_source = "measured agent prose (a4_diverse)"

    controller = AdmissionController(law, curve, arguments.regime,
                                     arguments.budget_rows)
    print("regime    %s - %s" % (arguments.regime, law.source))
    print("cost law  T(rows) = %g + %g*rows + %g*rows^2  [ms]"
          % (law.fixed_cost_ms, law.linear_coefficient_ms_per_row,
             law.quadratic_coefficient_ms_per_row_squared))
    print("boundary  rows = sqrt(fixed/quadratic) = %.2f"
          % controller.boundary_rows)
    print("pass      %.3f ms fixed; marginal row at 9 = %.3f ms (%.1f rows per pass)"
          % (law.fixed_cost_ms, law.marginal_ms(9),
             law.fixed_cost_ms / law.marginal_ms(9)))
    print("accept    per-depth %s (%s)"
          % ([round(value, 4) for value in curve], curve_source))
    print("          expected tokens for 8 rows = %.3f"
          % expected_accepted_tokens(8, curve))
    print()

    results = []
    for scenario in SCENARIOS:
        result = compare_with_serial(controller, scenario)
        results.append(result)
        batched = result["batched"]
        print(result["scenario"])
        print("  admitted  %d/%d items -> rows=%d (%s)"
              % (len(batched["admitted"]), result["items"], batched["rows"],
                 batched["boundary_side"]))
        print("  batched   %.2f ms  %.2f useful  %.1f t/s  pass_share=%.2f"
              % (batched["step_ms"], batched["useful_tokens"],
                 batched["aggregate_tokens_per_second"],
                 batched["pass_share"]))
        print("  serial    %d passes, %.2f ms  %.2f useful  %.1f t/s"
              % (result["serial"]["passes"],
                 result["serial"]["step_ms_total"],
                 result["serial"]["useful_tokens"],
                 result["serial"]["aggregate_tokens_per_second"]))
        print("  gain      %.2fx" % result["gain"])
        if batched["deferred"]:
            print("  deferred  %s" % list(batched["deferred"]))
        print()

    tool_pricing = None
    if arguments.workload == "tools":
        tool_pricing = price_tool_calls(controller, arguments.tool_calls,
                                        arguments.tokens_per_call,
                                        arguments.rows_per_call)
        print("tool calls (arithmetic on the prose acceptance curve; unverified "
              "for JSON output)")
        print("  calls %d x %d tokens, %d rows each"
              % (arguments.tool_calls, arguments.tokens_per_call,
                 arguments.rows_per_call))
        print("  tokens/pass %.3f -> %.0f passes per call"
              % (tool_pricing["tokens_per_pass"],
                 tool_pricing["passes_per_call"]))
        print("  batched  %d calls/pass, rows=%d, %.2f ms/pass, %.2f ms total, %.1f t/s"
              % (tool_pricing["admitted_per_pass"], tool_pricing["rows"],
                 tool_pricing["batched_step_ms"],
                 tool_pricing["batched_total_ms"],
                 tool_pricing["aggregate_tokens_per_second"]))
        print("  serial   %.2f ms total" % tool_pricing["serial_total_ms"])
        print("  gain     %.2fx" % tool_pricing["gain"])
        print()

    if arguments.json:
        payload = {
            "law": asdict(law),
            "regime": arguments.regime,
            "boundary_rows": controller.boundary_rows,
            "acceptance_curve": list(curve),
            "acceptance_curve_source": curve_source,
            "tool_calls": tool_pricing,
            "results": results,
        }
        os.makedirs(os.path.dirname(os.path.abspath(arguments.json)),
                    exist_ok=True)
        with open(arguments.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        print("wrote " + arguments.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
