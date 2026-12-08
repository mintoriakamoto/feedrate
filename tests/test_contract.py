# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 mintoriakamoto
"""Contract tests: every number the paper quotes, pinned to its artifact.

A test that restates a constant is theatre.  Each assertion below recomputes a
value from `data/raw` and compares it with what PAPER.md claims, so a corrupted
raw file or a silently changed fit turns the test red instead of turning the
paper into a lie.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRECTORY = os.path.join(PROJECT_ROOT, "src")
DATA_DIRECTORY = os.path.join(PROJECT_ROOT, "data")
sys.path.insert(0, SOURCE_DIRECTORY)

import admission  # noqa: E402
import cost_law  # noqa: E402
import multi_tenant_fit  # noqa: E402
import tool_pricing  # noqa: E402
import weightless_limit  # noqa: E402


def run_module(script, *arguments):
    return subprocess.run(
        [sys.executable, os.path.join(SOURCE_DIRECTORY, script), *arguments],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300)


class CostLawContract(unittest.TestCase):
    """PAPER.md section 3: the law and its held-out validation."""

    @classmethod
    def setUpClass(cls):
        cls.measurements = cost_law.load_benchmark_rows(
            cost_law.DEFAULT_CURVE_DIRECTORY)
        cls.law, cls.fit_rows, cls.held_out = cost_law.fit_cost_law(
            cls.measurements)

    def test_fitted_coefficients(self):
        self.assertAlmostEqual(self.law.fixed_cost_ms, 26.578, delta=0.01)
        self.assertAlmostEqual(
            self.law.linear_coefficient_ms_per_row, 0.3848, delta=0.001)
        self.assertAlmostEqual(
            self.law.quadratic_coefficient_ms_per_row_squared, 0.02608,
            delta=0.0001)

    def test_fixed_cost_is_the_weight_read(self):
        bandwidth = self.law.achieved_bandwidth_bytes_per_second(
            cost_law.WEIGHT_BYTES)
        self.assertAlmostEqual(bandwidth / 1e9, 639.4, delta=1.0)

    def test_held_out_points_are_predicted(self):
        held = {row.rows: row.milliseconds for row in self.held_out}
        self.assertEqual(sorted(held), [2, 4])
        error_two = abs(self.law.step_ms(2) - held[2]) / held[2]
        error_four = abs(self.law.step_ms(4) - held[4]) / held[4]
        self.assertLess(error_two, 0.06)    # 4.7 percent measured
        self.assertLess(error_four, 0.15)   # 13.5 percent measured

    def test_phase_boundary(self):
        self.assertAlmostEqual(self.law.phase_boundary_rows(), 31.93,
                               delta=0.05)

    def test_marginal_row_is_cheap_at_nine(self):
        marginal = self.law.marginal_ms(9)
        self.assertAlmostEqual(marginal, 0.854, delta=0.01)
        self.assertGreater(self.law.fixed_cost_ms / marginal, 30.0)

    def test_cli_passes_its_own_contract(self):
        completed = run_module("cost_law.py")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("held-out", completed.stdout)

    def test_bits_per_parameter_is_derived_not_asserted(self):
        # The paper once printed 4.85 bpw beside the byte count and parameter
        # count that give 4.976.  A file-level ratio is 8 * bytes / params.
        first = self.measurements[0]
        raw = {}
        path = os.path.join(DATA_DIRECTORY, "raw", "lane-sweep7b", "verify.jsonl")
        with open(path, encoding="utf-8") as handle:
            raw = json.loads(handle.readline())
        bits_per_parameter = 8.0 * raw["model_size"] / raw["model_n_params"]
        self.assertAlmostEqual(bits_per_parameter, 4.976, delta=0.005)
        self.assertAlmostEqual(cost_law.WEIGHT_BYTES, raw["model_size"], delta=0)
        self.assertGreater(first.rows, 0)


class AdmissionContract(unittest.TestCase):
    """PAPER.md section 5: the controller and the boundary."""

    @classmethod
    def setUpClass(cls):
        cls.controller = admission.AdmissionController(
            admission.COST_LAWS[admission.REGIME_SINGLE],
            admission.PROSE_ACCEPTANCE_CURVE)
        cls.multi = admission.AdmissionController(
            admission.COST_LAWS[admission.REGIME_MULTI],
            admission.PROSE_ACCEPTANCE_CURVE, admission.REGIME_MULTI)

    def test_self_test_passes(self):
        completed = run_module("admission.py", "--self-test")
        self.assertEqual(completed.returncode, 0, completed.stdout)
        self.assertIn("SELFTEST PASS (13/13)", completed.stdout)

    def test_eight_rows_are_worth_2_740_tokens(self):
        self.assertAlmostEqual(
            admission.expected_accepted_tokens(
                8, admission.PROSE_ACCEPTANCE_CURVE), 2.740, delta=0.001)

    def test_four_single_sequence_turns_admit_three(self):
        result = admission.compare_with_serial(
            self.controller, admission.SCENARIOS[0])
        self.assertEqual(result["batched"]["rows"], 24)
        self.assertEqual(len(result["batched"]["admitted"]), 3)
        self.assertAlmostEqual(
            result["batched"]["aggregate_tokens_per_second"], 161.7, delta=0.5)
        self.assertAlmostEqual(result["gain"], 1.85, delta=0.02)

    def test_four_foreign_turns_admit_two(self):
        result = admission.compare_with_serial(
            self.multi, admission.SCENARIOS[0])
        self.assertEqual(result["batched"]["rows"], 16)
        self.assertEqual(len(result["batched"]["admitted"]), 2)
        self.assertAlmostEqual(
            result["batched"]["aggregate_tokens_per_second"], 91.1, delta=0.5)
        self.assertAlmostEqual(result["batched"]["step_ms"], 60.17, delta=0.05)

    def test_classify_rows_are_the_cheap_fill(self):
        result = admission.compare_with_serial(
            self.controller, admission.SCENARIOS[3])
        self.assertEqual(len(result["batched"]["admitted"]), 24)
        self.assertAlmostEqual(result["gain"], 10.26, delta=0.05)

    def test_no_pass_exceeds_the_boundary(self):
        for scenario in admission.SCENARIOS:
            for controller in (self.controller, self.multi):
                decision = controller.admit(scenario.items)
                self.assertLessEqual(decision.rows, controller.boundary_rows,
                                     scenario.name)


class MultiTenantContract(unittest.TestCase):
    """PAPER.md section 6: the same pass, a different row price."""

    @classmethod
    def setUpClass(cls):
        cls.records = multi_tenant_fit.read_benchmark_records(
            multi_tenant_fit.DEFAULT_DIRECTORY)
        cls.law, cls.table, cls.means = \
            multi_tenant_fit.fit_multi_tenant_law(cls.records)

    def test_fit_ignores_the_non_monotone_run(self):
        self.assertEqual(sorted(multi_tenant_fit.EXCLUDED_ROW_COUNTS), [3])
        self.assertGreater(self.means[3], self.means[4])

    def test_fixed_cost_matches_the_other_binary(self):
        self.assertAlmostEqual(self.law.fixed_cost_ms, 25.51, delta=0.05)
        single = multi_tenant_fit.SINGLE_SEQUENCE_LAW.fixed_cost_ms
        gap = abs(self.law.fixed_cost_ms - single) / single
        # The two binaries agree on the fixed pass within 4.0 %, not 0.2 %:
        # the abstract printed 0.2 % for two months while `feedrate multi`
        # printed 4.0 % three hundred lines later.
        self.assertAlmostEqual(gap * 100.0, 4.0, delta=0.3)
        self.assertGreater(gap, 0.02)

    def test_boundary_falls_to_21_9(self):
        self.assertAlmostEqual(self.law.phase_boundary_rows(), 21.90,
                               delta=0.05)

    def test_single_law_error_grows_with_foreign_rows(self):
        by_rows = {row["rows"]: row for row in self.table}
        self.assertAlmostEqual(by_rows[8]["single_sequence_error_percent"],
                               -18.7, delta=0.5)
        self.assertAlmostEqual(by_rows[16]["single_sequence_error_percent"],
                               -35.5, delta=0.5)
        self.assertAlmostEqual(by_rows[32]["single_sequence_error_percent"],
                               -46.2, delta=0.5)

    def test_fitted_law_reproduces_every_fit_point(self):
        for row in self.table:
            if row["used_in_fit"]:
                self.assertLess(abs(row["multi_tenant_error_percent"]), 6.5,
                                row)


class WeightlessContract(unittest.TestCase):
    """PAPER.md section 8: kerv, the same law with the fixed term deleted."""

    @classmethod
    def setUpClass(cls):
        cls.summary = weightless_limit.summarise()

    def test_decide_z_rate_and_feed(self):
        rate = self.summary["sustained_rates"][0]
        self.assertAlmostEqual(rate["rows_per_second"] / 7.649e11, 1.0,
                               delta=0.01)
        self.assertAlmostEqual(rate["gigabytes_per_second"], 956.1, delta=2.0)
        self.assertAlmostEqual(rate["fraction_of_read_ceiling"], 64.5,
                               delta=1.0)

    def test_two_bit_and_multi_threshold(self):
        self.assertAlmostEqual(
            self.summary["two_bit"]["rows_per_second"] / 2.873e11, 1.0,
            delta=0.01)
        self.assertAlmostEqual(
            self.summary["multi_threshold"]["answers_per_second"] / 2.344e12,
            1.0, delta=0.01)

    def test_one_timed_call_understates_by_eleven_microseconds(self):
        overhead = self.summary["launch_overhead"]
        self.assertAlmostEqual(overhead["overhead_microseconds"], 11.83,
                               delta=0.2)
        self.assertAlmostEqual(overhead["single_call_slower_percent"], 54.0,
                               delta=1.0)

    def test_claim_costs_ten_and_a_half_cards(self):
        self.assertAlmostEqual(
            self.summary["cards"]["as z-space rows, L2 resident"], 10.46,
            delta=0.05)
        self.assertAlmostEqual(
            self.summary["cards"]["as M=16 threshold answers"], 3.41,
            delta=0.05)

    def test_feed_and_per_day_readings(self):
        self.assertAlmostEqual(self.summary["feed_terabytes_per_second"], 10.0,
                               delta=0.01)
        self.assertAlmostEqual(self.summary["seconds_for_one_card"], 10.46,
                               delta=0.05)

    def test_pass_law_bridge_closes(self):
        self.assertAlmostEqual(
            self.summary["decisions_per_fixed_cost"] / 2.033e10, 1.0,
            delta=0.01)
        self.assertAlmostEqual(
            self.summary["pass_equivalents_per_second"], 393.5, delta=2.0)
        self.assertAlmostEqual(
            self.summary["pass_equivalents_per_second"],
            self.summary["cross_check_pass_equivalents_per_second"],
            delta=1.0)


class ToolPricingContract(unittest.TestCase):
    """PAPER.md section 9: generation, decision and transport."""

    def setUp(self):
        self.batched = tool_pricing.price_workload()
        self.in_process = tool_pricing.price_workload(
            transport=tool_pricing.TRANSPORT_IN_PROCESS)

    def test_generation_is_the_whole_workload(self):
        self.assertGreater(self.batched["totals"]["generation_share_pct"], 80.0)
        self.assertGreater(
            self.in_process["totals"]["generation_share_pct"], 99.9)

    def test_decision_is_ten_thousand_times_cheaper(self):
        # one row per call at 764.9e9 rows/s
        self.assertLess(self.batched["totals"]["decision_share_pct"], 0.01)
        self.assertLess(self.batched["decision"]["ms"], 1e-6)

    def test_crossings_cost_the_batching_gain(self):
        alone = self.batched["generation"]["batched_gain_over_serial"]
        with_hooks = self.batched["totals"]["gain"]
        self.assertGreater(alone, with_hooks)
        self.assertGreater(with_hooks, 4.0)

    def test_in_process_transport_does_not_touch_generation(self):
        self.assertAlmostEqual(
            self.in_process["generation"]["batched_ms"],
            self.batched["generation"]["batched_ms"], places=9)
        self.assertLess(self.in_process["transport"]["total_ms"],
                        self.batched["transport"]["total_ms"])

    def test_historic_hook_multiplier_is_retracted(self):
        # the note printed ~50 ms before, 5.3 us after, and ~83,000x
        self.assertAlmostEqual(50.0 / 0.0053, 9433.96, places=1)
        # 83,018.9 is 440 ms over the same 5.3 us
        self.assertAlmostEqual(440.0 / 0.0053, 83018.87, places=1)
        self.assertAlmostEqual(440.0 / 50.0, 8.8, places=2)

    def test_transport_artifact_agrees_with_itself(self):
        with open(tool_pricing.TRANSPORT_PATH, encoding="utf-8") as handle:
            measured = json.load(handle)
        ratio = (measured["subprocess"]["median_ms"] * 1e6
                 / measured["in_process"]["median_ns"])
        self.assertAlmostEqual(ratio, measured["ratio_subprocess_over_in_process"],
                               delta=1.0)

    def test_self_test_passes(self):
        completed = run_module("tool_pricing.py", "--self-test")
        self.assertEqual(completed.returncode, 0, completed.stdout)


class PrefixReuseContract(unittest.TestCase):
    """PAPER.md section 7: an agent turn pays only its delta."""

    def test_cache_turns_a_3970_token_prefix_into_four_tokens(self):
        path = os.path.join(DATA_DIRECTORY, "raw", "prefix", "probe.log")
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        cases = [json.loads(line) for line in text.splitlines()
                 if line.startswith('{"case"')]
        # The trailing summary is pretty-printed, so it is read as a field.
        speedup = float(re.search(r'"speedup_warm_vs_cold":\s*([0-9.]+)',
                                  text).group(1))
        self.assertEqual(speedup, 12.81)
        cold = cases[0]
        warm = cases[1]
        self.assertEqual(cold["prompt_n"], 3970)
        self.assertEqual(warm["prompt_n"], 4)
        self.assertGreater(cold["wall_s"] / warm["wall_s"], 12.0)


class SkillConstantsContract(unittest.TestCase):
    """The skill's constants table, recomputed from the bundled artifacts.

    The skill is the file an agent reads, and it is a copy of numbers that live
    in `tables/`.  Copying is where a number drifts: the first published skill
    said the decision term was 1.6e-7 % of a tool call when the artifact says
    1.6e-9 %, a hundredfold error in the one file the model reads.  Parsing the
    table and recomputing every cell is the only version of this that cannot
    go stale.
    """

    SKILL_PATH = os.path.join(PROJECT_ROOT, "skill", "feedrate", "SKILL.md")

    @classmethod
    def setUpClass(cls):
        def load(*parts):
            with open(os.path.join(PROJECT_ROOT, *parts), encoding="utf-8") as handle:
                return json.load(handle)

        cls.law = load("tables", "law.json")
        cls.hetero = load("tables", "hetero.json")
        cls.kerv = load("tables", "kerv.json")
        cls.pricing = load("tables", "tool_pricing.json")
        cls.transport = load("data", "raw", "dispatch", "transport.json")
        cls.cells = cls.read_table()

    @classmethod
    def read_table(cls):
        with open(cls.SKILL_PATH, encoding="utf-8") as handle:
            text = handle.read()
        cells = {}
        for line in text.splitlines():
            if not line.startswith("| "):
                continue
            parts = [part.strip() for part in line.strip().strip("|").split("|")]
            if len(parts) != 3:
                continue
            quantity, value = parts[0], parts[1]
            quantity = quantity.replace("`", "")
            if value.startswith("---"):
                continue
            cells[quantity] = value
        return cells

    def expected(self, quantity):
        return self.cells.get(quantity)

    def assert_cell(self, quantity, expected):
        got = self.expected(quantity)
        self.assertIsNotNone(got, "skill lost the row %r" % quantity)
        self.assertEqual(got, expected, "skill row %r drifted" % quantity)

    def test_fixed_pass_is_the_weight_read(self):
        law = self.law["law"]
        self.assert_cell("fixed pass W", "%.4f ms" % law["fixed_cost_ms"])
        # tables/kerv.json carries the same fixed cost rounded to four places;
        # assert the agreement at the precision it is stored with.
        self.assertAlmostEqual(law["fixed_cost_ms"],
                               self.kerv["lane_fixed_cost_ms"], places=3)

    def test_linear_and_quadratic_terms(self):
        law = self.law["law"]
        self.assert_cell("row price a",
                         "%.6f ms/row" % law["linear_coefficient_ms_per_row"])
        self.assert_cell("attention b",
                         "%.7f ms/row²" % law["quadratic_coefficient_ms_per_row_squared"])

    def test_boundary_and_marginal_row(self):
        law = self.law["law"]
        self.assert_cell("boundary M*",
                         "%.2f rows" % law["phase_boundary_rows"])
        self.assert_cell("marginal row at 9",
                         "%.3f ms" % self.law["marginal_ms_per_row"]["9"])

    def test_multi_tenant_constants(self):
        law = self.hetero["law"]
        self.assert_cell("multi-tenant W", "%.4f ms" % law["fixed_cost_ms"])
        self.assert_cell("multi-tenant a", "%.5f ms/row" % law["linear_coefficient_ms_per_row"])
        self.assert_cell("multi-tenant M*", "%.2f rows" % law["phase_boundary_rows"])

    def test_bandwidth_rows(self):
        self.assert_cell("read ceiling",
                         "%d GB/s" % self.kerv["read_ceiling_gigabytes_per_second"])
        self.assert_cell("lane feed",
                         "%d GB/s" % round(self.law["law"]["achieved_bandwidth_bytes_per_second"] / 1e9))

    def test_kerv_rows(self):
        top = self.kerv["sustained_rates"][0]
        self.assert_cell("kerv decide_z",
                         "%.1fe9 rows/s = %.1f GB/s" % (
                             top["rows_per_second"] / 1e9, top["gigabytes_per_second"]))
        self.assert_cell("kerv launch overhead",
                         "%.1f µs" % self.kerv["launch_overhead"]["overhead_microseconds"])
        self.assert_cell("8e12 decisions/s",
                         "%.1f cards" % self.kerv["cards"]["as z-space rows, L2 resident"])

    def test_tool_call_rows(self):
        totals = self.pricing["totals"]
        share = "%.1e" % totals["decision_share_pct"]
        share = share.replace("e-0", "e-").replace("e+0", "e+")
        self.assert_cell("eight tool calls, batched", "%.1f ms" % totals["batched_ms"])
        self.assert_cell("generation share", "%.1f %%" % totals["generation_share_pct"])
        self.assert_cell("decision share", share + " %")
        self.assert_cell("interpreter spawn",
                         "%.3f ms/spawn" % self.pricing["transport"]["per_call_ms"])
        self.assert_cell("in-process dispatch",
                         "%.1f ns/call" % self.transport["in_process"]["median_ns"])

    def test_decision_share_is_not_a_hundredfold_off(self):
        # The published error this test class exists for.
        self.assertLess(self.pricing["totals"]["decision_share_pct"], 1e-6)
        self.assertNotIn("1.6e-7 %", self.expected("decision share"))

    def test_no_document_claims_the_binaries_agree_to_0_2_percent(self):
        # PAPER.md's abstract said 0.2 % while section 6 and the CLI said 4.0 %.
        for name in ("PAPER.md", "README.md"):
            with open(os.path.join(PROJECT_ROOT, name), encoding="utf-8") as handle:
                text = handle.read()
            self.assertNotIn("fixed term to 0.2", text, name)
            self.assertNotIn("fixed cost to 0.2", text, name)


class RepositoryHygiene(unittest.TestCase):
    """The claims in SECURITY.md and PRIVACY.md, tested rather than promised."""

    FORBIDDEN_IMPORTS = re.compile(
        r"^\s*(?:import|from)\s+(socket|ssl|http|urllib|requests|ftplib|"
        r"telnetlib|smtplib|subprocess)\b", re.MULTILINE)
    SECRET_PATTERNS = (
        re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
        re.compile(r"sk-[A-Za-z0-9]{20,}"),
        re.compile(r"AKIA[0-9A-Z]{16}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{20,}"),
    )

    def source_files(self):
        for directory, _dirs, files in os.walk(SOURCE_DIRECTORY):
            for name in files:
                if name.endswith(".py"):
                    yield os.path.join(directory, name)

    def test_no_network_or_process_imports_in_the_library(self):
        # reproduce.py runs the other modules as children, and bench_transport.py
        # times a child process deliberately.  Both are harness code, not
        # library code, and both are named in the paper's artifact table.
        harness_scripts = {"reproduce.py", "bench_transport.py"}
        for path in self.source_files():
            if os.path.basename(path) in harness_scripts:
                continue
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
            match = self.FORBIDDEN_IMPORTS.search(text)
            self.assertIsNone(match, "%s imports %r" % (path, match))

    def test_no_credentials_anywhere_in_the_tree(self):
        for directory, dirs, files in os.walk(PROJECT_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for name in files:
                path = os.path.join(directory, name)
                try:
                    with open(path, encoding="utf-8") as handle:
                        text = handle.read()
                except (UnicodeDecodeError, OSError):
                    continue
                for pattern in self.SECRET_PATTERNS:
                    match = pattern.search(text)
                    self.assertIsNone(
                        match, "%s matches a credential pattern" % path)

    def test_bundled_data_matches_its_checksums(self):
        manifest = os.path.join(DATA_DIRECTORY, "SHA256SUMS")
        with open(manifest, encoding="utf-8") as handle:
            lines = [line.split() for line in handle if line.strip()]
        self.assertGreater(len(lines), 20)
        for digest, relative in lines:
            path = os.path.join(PROJECT_ROOT, relative)
            with open(path, "rb") as handle:
                actual = hashlib.sha256(handle.read()).hexdigest()
            self.assertEqual(actual, digest, relative)


if __name__ == "__main__":
    unittest.main(verbosity=2)
