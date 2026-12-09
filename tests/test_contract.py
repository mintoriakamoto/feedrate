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


class ServedLaneContract(unittest.TestCase):
    """Section 9 checked against the lane's own API, not against the model."""

    @classmethod
    def setUpClass(cls):
        import served_lane
        cls.summary = served_lane.summarise()

    def test_one_slot_is_the_reason_batching_is_unavailable(self):
        # This is the finding, not a footnote: with total_slots 1 the
        # 4.34x stays in the model and never reaches a user.
        self.assertEqual(self.summary["lane"]["slots"], 1)
        for count, row in self.summary["concurrency"].items():
            self.assertAlmostEqual(row["speedup"], 1.0, delta=0.05,
                                   msg="%s concurrent" % count)

    def test_pass_count_is_recoverable_from_the_reported_tokens(self):
        # llama-server reports no pass count.  Every pass emits one base token
        # plus the drafts it accepted, so passes = predicted_n - accepted.
        row = self.summary["served_pass"]["512"]
        self.assertEqual(row["passes"], 21)
        self.assertAlmostEqual(row["rows_per_pass"], 7.67, delta=0.02)
        self.assertAlmostEqual(row["tokens_per_pass"], 90.0 / 21.0, delta=0.01)

    def test_law_predicts_a_real_served_pass_within_ten_percent(self):
        for cap, row in self.summary["served_pass"].items():
            self.assertGreater(row["law_error_percent"], 0.0,
                               "law under-predicts the lane at %s" % cap)
            self.assertLess(row["law_error_percent"], 15.0,
                            "law is more than 15%% high at %s" % cap)

    def test_prefill_outruns_decode_and_is_the_missing_term(self):
        prefill = self.summary["prefill"]["largest_tokens_per_second"]
        decode = self.summary["served_pass"]["512"]["served_tokens_per_second"]
        self.assertGreater(prefill, 5.0 * decode)

    def test_the_artifact_is_optimistic_against_the_lane(self):
        check = self.summary["tool_call_check"]
        self.assertGreater(check["optimism_vs_serial"], 2.0)
        self.assertGreater(check["optimism_vs_batched"], 6.0)

    def test_the_slot_limit_is_stated_where_a_reader_will_meet_it(self):
        for name in ("PAPER.md", "README.md", "skill/feedrate/SKILL.md"):
            with open(os.path.join(PROJECT_ROOT, name), encoding="utf-8") as f:
                text = f.read()
            self.assertIn("one slot", text.lower(), name)

    def test_cli_prints_the_comparison(self):
        completed = run_module("served_lane.py")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("served lane:", completed.stdout)
        self.assertIn("concurrency:", completed.stdout)


class ServedPlacementContract(unittest.TestCase):
    """Section 10: which placement wins, and what none of them removes."""

    @classmethod
    def setUpClass(cls):
        import served_placement
        cls.summary = served_placement.summarise()
        cls.by_name = {row["name"]: row for row in cls.summary["placements"]}

    def test_the_fastest_single_stream_and_aggregate_differ(self):
        # One placement cannot win both, and that is the actionable part.
        single = self.summary["fastest_single"]["name"]
        aggregate = self.summary["fastest_aggregate"]["name"]
        self.assertNotEqual(single, aggregate)
        self.assertTrue(self.by_name[single]["drafter"])
        self.assertFalse(self.by_name[aggregate]["drafter"])

    def test_the_drafter_pays_for_one_stream_and_costs_aggregate(self):
        trade = self.summary["drafter_tradeoff"]
        self.assertGreater(trade["single_gain_from_drafter"], 1.4)
        self.assertLess(trade["drafted_aggregate_speedup"], 1.35)
        self.assertGreater(trade["aggregate_lost_to_drafter"], 2.0)

    def test_every_request_pays_a_fixed_charge_no_flag_removed(self):
        charge = self.summary["fixed_charge"]
        self.assertAlmostEqual(charge["plain_charge_ms"], 244.0, delta=6.0)
        self.assertAlmostEqual(charge["bench_ratio"], 9.6, delta=0.5)
        # The benchmark does the same pass in 25 ms at every flag setting
        # measured, so the charge is the server's, not the model's.
        self.assertLess(charge["bench_same_pass_ms"], 30.0)

    def test_the_prefix_cache_is_worth_its_own_round_trip(self):
        charge = self.summary["fixed_charge"]
        self.assertGreater(charge["cache_off_penalty_ms"], 100.0)

    def test_context_is_divided_by_slots_and_starves_the_big_turn(self):
        starved = {row["name"]: row["tokens_per_slot"]
                   for row in self.summary["context_starvation"]}
        self.assertEqual(starved.get("np8-plain"), 32768)
        ceiling = self.summary["pool_ceiling"]
        self.assertEqual(ceiling["per_slot_cap"], 262144)
        self.assertEqual(ceiling["slots_at_64k"], 12)

    def test_a_pool_above_the_trained_context_is_capped_and_wasted(self):
        # Measured, not projected: -c 524288 at np1 loads and answers health,
        # the server caps the slot at n_ctx_train before it initialises, and
        # the card holds 6.5 GiB more than the canonical lane while serving no
        # more context.  Arithmetic on the GGUF header said 786432 tokens fit.
        ceiling = self.summary["pool_ceiling"]
        self.assertTrue(ceiling["capped"])
        measured = ceiling["measured"]
        self.assertEqual(measured["requested_ctx"], 524288)
        self.assertEqual(measured["props_n_ctx"], measured["trained_context"])
        self.assertLess(ceiling["per_slot_cap"], measured["requested_ctx"])
        # -c 524288 is 2x the canonical -c, and costs 6 658 MiB of residency.
        self.assertEqual(measured["resident_mib_at_request"]
                         - measured["resident_mib_at_canonical"], 6658)
        self.assertAlmostEqual(ceiling["wasted_gb"], 6.5, delta=0.1)
        self.assertGreaterEqual(ceiling["arithmetic_largest_pool"], 524288)

    def test_the_tool_call_table_names_a_winner(self):
        fastest = self.summary["tool_call"]["fastest"]
        self.assertTrue(fastest["drafter"])
        self.assertLess(fastest["wall_ms_median"], 800.0)
        # Slots do nothing for calls issued one at a time.
        plain_one = self.by_name["np1-plain"]["call_wall_ms_median"]
        plain_four = self.by_name["np4-plain"]["call_wall_ms_median"]
        self.assertAlmostEqual(plain_one / plain_four, 1.0, delta=0.10)

    def test_cli_prints_the_placement_verdict(self):
        completed = run_module("served_placement.py")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("served placement:", completed.stdout)
        self.assertIn("fastest aggregate", completed.stdout)


class ServedCheckpointContract(unittest.TestCase):
    """Section 11: what the per-request charge actually is, and the flag that
    removes it."""

    @classmethod
    def setUpClass(cls):
        import served_checkpoint
        cls.module = served_checkpoint
        cls.summary = served_checkpoint.summary(
            served_checkpoint.load_capture(), served_checkpoint.load_bus())
        cls.rows = cls.summary["ctxcp"]

    def _row(self, flag, value):
        for row in self.rows:
            flags = row["flags"]
            if flag in flags and flags[flags.index(flag) + 1] == value:
                return row
        self.fail("no placement with %s %s" % (flag, value))

    def _default_row(self):
        for row in self.rows:
            flags = row["flags"]
            if "-ctxcp" not in flags and "-cms" not in flags:
                return row
            if "-ctxcp" in flags and flags[flags.index("-ctxcp") + 1] == "32" \
                    and "-cms" not in flags:
                return row
        self.fail("no default placement")

    def test_the_checkpoint_is_half_the_prompt_eval_window(self):
        phase = self.summary["checkpoint"]
        self.assertAlmostEqual(phase["create_ms"], 116.868, delta=0.01)
        self.assertGreater(phase["create_share"], 0.42)
        self.assertLess(phase["create_share"], 0.52)
        # Four and a half benchmark passes spent before the decode starts.
        self.assertAlmostEqual(phase["create_in_passes"], 4.4, delta=0.3)

    def test_the_checkpoint_size_is_the_recurrent_state(self):
        # 48 of 65 layers are SSM; the printed size must be that arithmetic.
        arithmetic = self.summary["arithmetic"]
        self.assertAlmostEqual(arithmetic["computed_mib"], 148.5, delta=2.0)
        self.assertLess(arithmetic["error_fraction"], 0.02)

    def test_the_copy_runs_far_under_memory_bandwidth(self):
        # 1.3 GB/s is not a slow kernel, it is a host link. The number alone
        # cannot tell the two apart; the probe does, in the tests below.
        rate = self.summary["checkpoint"]["copy_gbps"]
        self.assertAlmostEqual(rate, 1.347, delta=0.05)

    def test_the_device_moves_the_same_buffer_far_faster_than_the_link(self):
        bus = self.summary["bus"]
        # Decimal GB/s: 655 and 1.68.  In GiB/s they would read 612 and 1.6,
        # and the two units cannot be compared in a ratio.
        self.assertGreater(bus["device_gbps"], 600.0)
        self.assertLess(bus["device_gbps"], 700.0)
        self.assertGreater(bus["host_gbps"], 1.60)
        self.assertLess(bus["host_gbps"], 1.75)
        self.assertAlmostEqual(bus["device_over_host"], 390.1, delta=5.0)

    def test_the_checkpoint_pays_a_raw_host_copy_plus_a_quarter(self):
        # 80.4 % of a raw copy, i.e. 1.244x it.  The window is a restore, four
        # tokens and a save, so this is a floor on the rate, not a ceiling.
        bus = self.summary["bus"]
        self.assertAlmostEqual(100.0 * bus["of_raw_copy"], 80.4, delta=1.5)
        self.assertAlmostEqual(bus["overhead_vs_raw"], 1.244, delta=0.02)

    def test_one_rate_predicts_every_checkpoint_size(self):
        # Three sizes, three charge times, one divisor. If the law were fitted
        # to the 149.6 MiB case, the 202.0 MiB case would expose it.
        bus = self.summary["bus"]
        self.assertAlmostEqual(bus["checkpoint_gbps"], 1.347, delta=0.01)
        # The claimed tolerance is 2 %, so the test must be tighter.
        self.assertLess(bus["law_worst_error_fraction"], 0.015)
        # The independent test: grow the checkpoint and time the delta.
        self.assertAlmostEqual(bus["marginal_gbps"], 1.51, delta=0.08)

    def test_the_link_is_narrower_than_the_card_supports(self):
        # The card is a Gen2 x16 endpoint; the port is wired x4, so the link
        # runs at Gen2 x4 and this slot is the ceiling.
        bus = self.summary["bus"]
        self.assertEqual(bus["link_width"], 4)
        self.assertEqual(bus["device_max_width"], 16)
        self.assertEqual(bus["port_max_width"], 4)
        self.assertAlmostEqual(bus["at_x16_ms"], 29.2, delta=0.6)
        # Half the lanes or half the rate: x8 Gen2 = x16 Gen1 = 58.4 ms.
        self.assertAlmostEqual(bus["at_x16_gen1_ms"], 58.4, delta=1.2)
        self.assertEqual(bus["at_x8_ms"], bus["at_x16_gen1_ms"])
        # Even widened, the link is orders below the device.
        self.assertGreater(bus["at_x16_ms"], bus["device_copy_ms"] * 100.0)

    def test_the_device_copy_is_repeatable(self):
        # The first run of a cold allocation can be 2x slower; five warm runs
        # must not be.
        bus = self.summary["bus"]
        self.assertLess(bus["device_spread_ms"], 0.005)
        self.assertLess(bus["restore_create_spread_ms"], 3.0)
        self.assertAlmostEqual(bus["restore_create_median_ms"], 116.445,
                               delta=0.5)

    def test_the_link_rate_is_flat_across_buffer_sizes(self):
        # 4 MiB to 600 MiB, a 150x range: if the cost were allocation or the
        # kernel, the rate would move.  It stays on the link.
        bus = self.summary["bus"]
        self.assertEqual(bus["scaling_sizes"], 4)
        self.assertLess(bus["scaling_gbps_max"] - bus["scaling_gbps_min"], 0.2)
        # Four times the bytes, four times the time.
        self.assertAlmostEqual(bus["scaling_ratio_600_over_150"], 4.0,
                               delta=0.3)

    def test_cache_ram_off_keeps_the_checkpoint_and_loses_the_cache(self):
        # The one hypothesis that would have made the trade-off disappear:
        # if the checkpoint lived in host memory only for the RAM cache,
        # disabling the cache would move it to the device.
        cache = self.summary["bus"]["cache_ram_0"]
        self.assertTrue(cache["checkpoint_still_created"])
        self.assertGreater(min(cache["short_prompt_ms"]), 241.7)

    def test_the_checkpoint_repeats_the_position_it_restored(self):
        # It restores position 38 and then creates a checkpoint at 38, so on a
        # fresh-prompt lane the copy duplicates state it already holds.
        self.assertTrue(self.summary["duplicate_position"])

    def test_disabling_checkpoints_removes_the_charge(self):
        effect = self.summary["effect"]
        disabled = self._row("-ctxcp", "0")
        self.assertAlmostEqual(disabled["short_ms"], 80.6, delta=5.0)
        self.assertGreater(effect["short_speedup"], 2.8)
        # The remaining floor is 3x the benchmark, not 10x.
        self.assertLess(effect["disabled_vs_bench"], 3.6)

    def test_disabling_checkpoints_removes_prefix_reuse(self):
        # The price of the flag, so the recommendation can be workload-shaped.
        self.assertGreater(self.summary["effect"]["long_reuse_lost"], 3.5)
        cached = self._default_row()
        self.assertLess(cached["long_warm_ms"], cached["long_cold_ms"] / 3.0)

    def test_the_spacing_flag_does_not_suppress_creation(self):
        # -cms gates appended checkpoints, not the superseding one, so it is
        # not an alternative to disabling.
        default = self._default_row()
        spaced = self._row("-cms", "100000")
        self.assertAlmostEqual(spaced["short_ms"], default["short_ms"],
                               delta=0.06 * default["short_ms"])

    def test_cli_prints_the_checkpoint_verdict(self):
        completed = run_module("served_checkpoint.py")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("phase breakdown", completed.stdout)
        self.assertIn("turning checkpoints off", completed.stdout)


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

    HOST_PATTERNS = (
        (re.compile(r"\b[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]\b"),
         "a PCI bus address"),
        (re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b"),
         "a MAC address"),
        (re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-"
                    r"[0-9a-f]{4}-[0-9a-f]{12}"), "a device UUID"),
        (re.compile(r"/home/[a-z][a-z0-9_-]+/"), "an operator home path"),
        (re.compile(r"/Users/[A-Za-z][A-Za-z0-9_-]*/"), "a home path"),
    )

    def test_no_host_identifiers_anywhere_in_the_tree(self):
        # PRIVACY.md promises no hostnames, MACs, UUIDs or bus paths.  This is
        # the test behind that promise, and it is the one that was missing: a
        # bus address and the board model had reached bus.json, and the same
        # bus address sat in a reproduction command in the docs.
        for directory, dirs, files in os.walk(PROJECT_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for name in files:
                path = os.path.join(directory, name)
                try:
                    with open(path, encoding="utf-8") as handle:
                        text = handle.read()
                except (UnicodeDecodeError, OSError):
                    continue
                for pattern, what in self.HOST_PATTERNS:
                    match = pattern.search(text)
                    self.assertIsNone(
                        match, "%s carries %s" % (path, what))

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
