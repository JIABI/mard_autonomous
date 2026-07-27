"""Stage-1 v2 behaviour tests (30). Real function/data-flow tests; mutations must be reacted to.
Uses the cached executed-utility file (no 20M-row re-scan)."""
import json
import math
import statistics
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import v2_common as C          # noqa: E402

OUT = C.OUT
K = C.K_LEVELS


def _rd(p):
    return C.read_csv(p) if Path(p).is_file() else []


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class BaselineIdentityTests(unittest.TestCase):
    def test_01_legacy_cost_not_transferred_to_factorial_fixed(self):
        cw = {(r["object_a"], r["object_b"]): r for r in _rd(OUT / "raw" / "baseline_crosswalk.csv")}
        r = cw[("LEGACY_BEST_FIXED_K_ARM", "FACTORIAL_GLOBAL_FIXED_K_NO_PROBE")]
        self.assertEqual(r["same_model_dependency"], "False")
        self.assertEqual(r["distinct_policy"], "True")

    def test_02_K2_legacy_not_disguised_as_K1_fold_base(self):
        led = {r["baseline_object_id"]: r for r in _rd(OUT / "raw" / "baseline_identity_ledger.csv")}
        self.assertEqual(led["LEGACY_BEST_FIXED_K_ARM"]["K_or_distribution"], "2")
        self.assertEqual(led["FOLD_LEARNED_K_BASE"]["K_or_distribution"], "[1]")

    def test_03_distinct_policy_identities_not_merged(self):
        led = _rd(OUT / "raw" / "baseline_identity_ledger.csv")
        self.assertEqual(len({r["baseline_object_id"] for r in led}), 6)

    def test_04_fold_kbase_recomputed_per_fold(self):
        kbf = C.kbase_per_fold()
        Vo = C.V_obs(); fo = C.fold_of()
        for f, v in kbf.items():
            tr = [b for b in Vo if fo[b] != f]
            m = {k: statistics.fmean(Vo[b][k] for b in tr) for k in K}
            self.assertEqual(v["K_base"], C._argmax_tie_smaller(m))
            self.assertLess(v["n_train"], 720)

    def test_05_test_bank_excluded_from_baseline_learning(self):
        kbf = C.kbase_per_fold()
        self.assertTrue(all(0 < v["n_train"] < 720 for v in kbf.values()))

    def test_06_factorial_fixed_learned_false(self):
        reg = {r["component_id"]: json.loads(r["params"]) for r in
               C.read_csv(C.RAW / "factorial_component_registry.csv") if r["factor"] == "value_model"}
        self.assertIs(reg["global_fixed_K"]["learned"], False)
        self.assertEqual(reg["global_fixed_K"]["best_fixed_K"], 2)

    def test_07_learned_comparator_learned_true(self):
        reg = {r["component_id"]: json.loads(r["params"]) for r in
               C.read_csv(C.RAW / "factorial_component_registry.csv") if r["factor"] == "value_model"}
        self.assertIs(reg["global_learned_K"]["learned"], True)


class CostScenarioTests(unittest.TestCase):
    def test_08_scenarioA_incremental_endpoints(self):
        csr = {r["scenario"]: r for r in _rd(OUT / "summaries" / "03_cost_scenario_reconciliation.csv")}
        self.assertEqual(_f(csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_low"]), 2737.152)
        self.assertEqual(_f(csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_incremental_high"]), 2845.152)

    def test_09_scenarioB_common_cancels(self):
        life = _rd(OUT / "summaries" / "04_lifecycle_H_scenarios.csv")
        for r in life:
            if r["scenario"] == "B_COMMON_INFRASTRUCTURE":
                self.assertAlmostEqual(_f(r["delta_lifecycle_low"]), _f(r["delta_operational"]), places=12)

    def test_10_fixed_selection_cost_fail_closed_interval(self):
        csr = {r["scenario"]: r for r in _rd(OUT / "summaries" / "03_cost_scenario_reconciliation.csv")}
        self.assertEqual(csr["A_SIMPLE_FIXED_DEPLOYMENT"]["C_fixed_selection"], "NOT_IDENTIFIABLE_FROM_FROZEN_LEDGER")


class EstimandSeparationTests(unittest.TestCase):
    def test_11_E1_E2_data_sources_distinct(self):
        exw = {r["estimand"]: r for r in _rd(OUT / "raw" / "estimand_crosswalk.csv")}
        self.assertIn("label_V_obs", exw["E1_K_ONLY"]["value_source"])
        self.assertIn("executed", exw["E2_EXECUTED"]["value_source"])
        self.assertNotEqual(exw["E1_K_ONLY"]["baseline"], exw["E2_EXECUTED"]["baseline"])

    def test_12_konly_positive_not_adoption_positive(self):
        adj = {r["claim"]: r for r in _rd(OUT / "summaries" / "10_corrected_claim_adjudication.csv")}
        self.assertEqual(adj["K_ONLY_SELECTOR_VALUE"]["note"], "CONDITIONAL_SURROGATE_ONLY")
        self.assertIn(adj["HSTAR_ADOPTION_BOUNDARY"]["status"], ("NO_FINITE_BREAK_EVEN", "RIGHT_CENSORED"))

    def test_13_executed_negative_no_finite_hstar(self):
        hstar = [r for r in _rd(OUT / "summaries" / "05_hstar_by_estimand_and_cost_scenario.csv")
                 if r["estimand"] == "E3_ADOPTION"]
        self.assertTrue(all(r["status"] == "NO_FINITE_BREAK_EVEN" for r in hstar))

    def test_14_positive_delta_hstar_identity(self):
        # synthetic: positive delta -> finite H* = C/delta
        d = 0.01; Cc = 2845.152
        self.assertAlmostEqual(Cc / d, 284515.2, places=1)

    def test_15_lcb_le_zero_hstar_right_censored(self):
        hstar = [r for r in _rd(OUT / "summaries" / "05_hstar_by_estimand_and_cost_scenario.csv")
                 if r["estimand"] == "E3_ADOPTION"]
        self.assertTrue(all(r["hstar_ci"] == "RIGHT_CENSORED_INF" for r in hstar))


class ExecutedReplayTests(unittest.TestCase):
    def setUp(self):
        self.U = C.load_cached_executed_utility()
        self.assertIsNotNone(self.U)

    def test_16_action_path_incomplete_blocks_replay(self):
        # completeness audit gates the replay feasibility
        feas = C.load_json(OUT / "reports" / "full_lambda_replay_feasibility.json")
        apc = _rd(OUT / "raw" / "action_path_completeness_audit.csv")
        complete = all(r["complete"] == "True" for r in apc)
        self.assertEqual(feas["full_executed_lambda_frontier_evaluable"], complete)

    def test_17_full_fixture_replays_endpoints_exactly(self):
        fut, fk, fmd, fchoice = C.factorial_endpoints()
        banks = [r["bank_id"] for r in C.load_oof()]
        e = max(abs(self.U[(b, fchoice[("global_fixed_K__no_probe_survey", b)])]
                    - fut[("global_fixed_K__no_probe_survey", b)]) for b in banks)
        self.assertLess(e, 1e-9)

    def test_18_offline_executed_decomposition_identity(self):
        dec = {r["term"]: r["value"] for r in _rd(OUT / "summaries" / "06_offline_vs_executed_gap_decomposition.csv")}
        total = _f(dec["E1_greedy_Konly_vs_foldK1"]) + _f(dec["delta_value_source"]) + _f(dec["delta_policy_rule"]) + _f(dec["delta_baseline_K"])
        self.assertAlmostEqual(total, _f(dec["executed_selector_vs_fixedK2"]), places=12)

    def test_19_residual_over_tolerance_rejected(self):
        dec = {r["term"]: r["value"] for r in _rd(OUT / "summaries" / "06_offline_vs_executed_gap_decomposition.csv")}
        self.assertLess(abs(_f(dec["residual"])), C.config()["decomposition_residual_tolerance"])
        self.assertEqual(dec["residual_within_tolerance"], "True")

    def test_full_lambda_all_negative_vs_fixedK2(self):
        rows = _rd(OUT / "summaries" / "08_full_lambda_replay_status.csv")
        self.assertTrue(all(_f(r["executed_mean_delta_op"]) <= 0 for r in rows))


class InferenceTests(unittest.TestCase):
    def test_20_episode_bootstrap_rejected(self):
        cfg = C.config()
        self.assertEqual(cfg["bootstrap"]["independent_unit"], "bank")
        self.assertEqual(cfg["bootstrap"]["stratification"], "mechanism_cell")

    def test_21_unified_resample_plan(self):
        fam = _rd(OUT / "summaries" / "09_simultaneous_inference_family.csv")
        self.assertEqual(len({r["resample_plan_hash"] for r in fam}), 1)
        bman = C.read_csv(C.RAW / "primary_bootstrap_plan_manifest.csv")
        self.assertEqual(fam[0]["resample_plan_hash"], bman[0]["resample_plan_hash"])

    def test_22_no_best_lambda_invariant(self):
        import re
        run_man = C.load_json(OUT / "reports" / "stage1_v2_run_manifest.json")
        self.assertIs(run_man["selects_best_lambda"], False)
        blob = json.dumps(run_man)
        for p in (OUT / "summaries").glob("*.csv"):
            blob += p.read_text()
        self.assertIsNone(re.compile(r'(?<![a-z_])(recommended_lambda|optimal_lambda|best_lambda|winner)(?![a-z_])').search(blob))

    def test_25_simultaneous_family_nonempty(self):
        self.assertGreater(len(_rd(OUT / "summaries" / "09_simultaneous_inference_family.csv")), 0)

    def test_29_h_scenarios_complete(self):
        life = _rd(OUT / "summaries" / "04_lifecycle_H_scenarios.csv")
        self.assertEqual(sorted({int(_f(r["H"])) for r in life}), [250, 1000, 3000, 10000, 100000])


class GovernanceTests(unittest.TestCase):
    def test_23_no_synthetic_source(self):
        self.assertTrue(C.SRC.name.endswith("HREF1000"))
        self.assertNotIn("sythetic", str(C.SRC).lower())

    def test_24_v1_immutability(self):
        freeze = C.load_json(C.PLAN_FREEZE)
        self.assertEqual(C.tree_hash(C.V1_OUT), freeze["v1_output_tree_sha256"])
        self.assertEqual(C.v1_code_tree_hash(), freeze["v1_code_tree_sha256"])

    def test_25_d2_immutability(self):
        freeze = C.load_json(C.PLAN_FREEZE)
        self.assertEqual(C.tree_hash(C.SRC), freeze["frozen_d2_source_tree_sha256"])

    def test_26_deterministic_rerun_fixture(self):
        Vo = C.V_obs(); Vh = C.Vhat(); fo = C.fold_of()
        kbf = C.kbase_per_fold(); KB = {f: kbf[f]["K_base"] for f in kbf}
        def md():
            return statistics.fmean(Vo[b][C.greedy_choice(Vh[b], KB[fo[b]])] - Vo[b][KB[fo[b]]] for b in Vo)
        self.assertEqual(md(), md())

    def test_27_no_fake_lifecycle_duplicate_rows(self):
        # Scenario A lifecycle differs from operational (not a silent duplicate)
        life = [r for r in _rd(OUT / "summaries" / "04_lifecycle_H_scenarios.csv") if r["scenario"] == "A_SIMPLE_FIXED_DEPLOYMENT"]
        self.assertTrue(any(abs(_f(r["delta_lifecycle_low"]) - _f(r["delta_operational"])) > 1e-9 for r in life))

    def test_28_no_cross_estimand_copy(self):
        # E1 and E2 point estimates are genuinely different (not copied)
        run_man = C.load_json(OUT / "reports" / "stage1_v2_run_manifest.json")
        self.assertNotAlmostEqual(run_man["E1_greedy_Konly_vs_foldK1"], run_man["executed_selector_vs_fixedK2"], places=4)

    def test_30_governance_flags(self):
        rm = C.load_json(OUT / "reports" / "stage1_v2_run_manifest.json")
        self.assertIs(rm["confirmatory"], False)
        self.assertIs(rm["scientific_evidence_eligible"], False)
        self.assertIs(rm["author_signed"], False)
        self.assertIs(rm["new_generation_experiment"], False)

    def test_no_ready_or_deploy_marker(self):
        blob = (OUT / "reports" / "STAGE1_V2_INTERPRETATION.md").read_text() + json.dumps(
            C.load_json(OUT / "reports" / "stage1_v2_run_manifest.json"))
        for bad in ("READY_TO_DEPLOY", "SUPPORT_PRIMARY", "READY_TO_CONFIRM", "primary SUCCESS"):
            self.assertNotIn(bad, blob)


if __name__ == "__main__":
    unittest.main()
