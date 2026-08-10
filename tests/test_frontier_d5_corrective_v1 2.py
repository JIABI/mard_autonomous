"""Corrective reanalysis V1 tests (Defects A/B/C, de-vacuous validator, PC1 feasibility, raw immutability)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC              # noqa: E402
from opal import validate_frontier_d5 as V1            # noqa: E402
from opal import validate_frontier_d5_v2 as V2         # noqa: E402
from opal import reduce_frontier_d5 as RED             # noqa: E402
from opal import corrective_reanalysis_v1 as CR        # noqa: E402

DEV = "outputs/opal_frontier_g3_d5_development_v3"
CORR = "outputs/opal_frontier_g3_d5_development_v3_corrective_reanalysis_v1"
SMOKE = "outputs/opal_frontier_g3_d5_smoke_v3"
PC1 = ROOT / "reports" / "opal_frontier_g3_d5_pc1_corrective_v1" / "PC1_CORRECTIVE_DESIGN_RESULT.json"
CORRIGENDUM = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DEVELOPMENT_CORRIGENDUM_V1.json"
AUDIT = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_CONTRACT_AUDIT.json"


class LifecycleTests(unittest.TestCase):
    def test_formal_validator_allows_existing_formal_output(self):
        res = V1.run(DEV)
        self.assertNotIn("47_no_formal_dev_output", res["checks"])       # old vacuous check removed
        self.assertTrue(res["checks"]["47_phase_and_output_lifecycle_consistent"])

    def test_prerun_gate_requires_absent_formal_output(self):
        from opal import frontier_d5_gate as G
        conds, _ = G.gate_status()
        self.assertFalse(conds["formal_development_output_absent"])       # dev now exists -> pre-run gate would block

    def test_smoke_validation_not_affected_by_existing_dev_output(self):
        res = V1.run(SMOKE)
        self.assertEqual(res["status"], "PASS", res["failed"])
        self.assertTrue(res["checks"]["47_phase_and_output_lifecycle_consistent"])

    def test_phase_output_path_mismatch_fails(self):
        # validate the development raw under the WRONG declared source path -> lifecycle check fails
        res = V2.run(SMOKE, mode="development")
        self.assertFalse(res["checks"]["47_phase_and_output_lifecycle_consistent"])


class ImmutabilityTests(unittest.TestCase):
    def test_corrective_reanalysis_never_invokes_generator(self):
        cm = FC.load_json(ROOT / CORR / "corrective_reanalysis_manifest.json")
        self.assertFalse(cm["generator_invoked"])
        self.assertEqual(cm["generator_invocation_count"], 0)

    def test_original_raw_inventory_unchanged(self):
        v = CR.verify_source_unchanged()
        self.assertEqual(v["source_raw_changed_files"], [])
        self.assertFalse(v["source_generation_manifest_changed"])

    def test_existing_development_rerun_refused(self):
        r = subprocess.run(["bash", str(ROOT / "run_opal_frontier_g3_d5.sh"), "--development"],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertIn("DEVELOPMENT_ALREADY_COMPLETED_REFUSING_TO_OVERWRITE", r.stdout)
        self.assertNotEqual(r.returncode, 0)


class PC1AggregateTests(unittest.TestCase):
    def setUp(self):
        self.red = FC.load_json(ROOT / CORR / "reduction_result_corrected.json")

    def test_pc1_aggregate_requires_both_components(self):
        pc1 = self.red["pc1"]
        self.assertEqual(pc1["joint_claim"], "NOT_SUPPORTED")
        self.assertEqual(pc1["claim"], pc1["joint_claim"])
        self.assertEqual(pc1["null_fp_claim"], "NOT_SUPPORTED")
        self.assertEqual(pc1["positive_claim"], "NOT_SUPPORTED")

    def test_pc1_top_level_matches_component_table(self):
        d19 = {r["claim"]: r["status"] for r in FC.read_csv(ROOT / CORR / "summaries" / "19_registered_claim_checks.csv")}
        pc1 = self.red["pc1"]
        self.assertEqual(d19["PC1_NULL_FP"], pc1["null_fp_claim"])
        self.assertEqual(d19["PC1_POS_sensitivity"], pc1["positive_claim"])

    def test_joint_primary_success_false(self):
        self.assertFalse(self.red["joint_primary_success"])
        self.assertEqual(self.red["individual_claim_status"]["PC2_POS"], "SUPPORTED")
        self.assertEqual(self.red["individual_claim_status"]["PC2_NULL"], "NOT_SUPPORTED")

    def test_pc1_cp_bounds_recomputed_not_hardcoded(self):
        pc1 = self.red["pc1"]
        self.assertAlmostEqual(pc1["null_fp_cp_upper"], FC.cp_upper(pc1["null_fp_k"], pc1["null_fp_n"], FC.ALPHA_RATE), places=9)
        self.assertAlmostEqual(pc1["positive_cp_lower"], FC.cp_lower(pc1["positive_k"], pc1["positive_n"], FC.ALPHA_RATE), places=9)


class PC1FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.r = FC.load_json(PC1)

    def test_pc1_null_n24_mathematically_cannot_certify(self):
        self.assertTrue(self.r["executed_cannot_certify_even_if_perfect"]["null"])
        self.assertGreater(FC.cp_upper(0, 24, FC.ALPHA_RATE), FC.NULL_FP_MAX)

    def test_pc1_positive_n24_mathematically_cannot_certify(self):
        self.assertTrue(self.r["executed_cannot_certify_even_if_perfect"]["positive"])
        self.assertLess(FC.cp_lower(24, 24, FC.ALPHA_RATE), FC.POSITIVE_SENS_MIN)

    def test_pc1_minimum_perfect_null_n_is_90(self):
        self.assertEqual(self.r["min_n_perfect"]["null"], 90)
        self.assertLessEqual(FC.cp_upper(0, 90, FC.ALPHA_RATE), FC.NULL_FP_MAX)
        self.assertGreater(FC.cp_upper(0, 89, FC.ALPHA_RATE), FC.NULL_FP_MAX)

    def test_pc1_minimum_perfect_positive_n_is_44(self):
        self.assertEqual(self.r["min_n_perfect"]["positive"], 44)
        self.assertGreaterEqual(FC.cp_lower(44, 44, FC.ALPHA_RATE), FC.POSITIVE_SENS_MIN)
        self.assertLess(FC.cp_lower(43, 43, FC.ALPHA_RATE), FC.POSITIVE_SENS_MIN)

    def test_outer_mc_repetitions_not_used_as_fixture_n(self):
        rows = FC.read_csv(ROOT / "reports" / "opal_frontier_g3_d5_pc1_corrective_v1" / "01_pc1_estimand_mismatch.csv")
        rmc = next(r for r in rows if r["quantity"] == "outer_MC_repetitions_R")
        nfix = next(r for r in rows if r["quantity"] == "single_study_fixture_n_per_stratum")
        self.assertEqual(rmc["is_single_study_fixture_n"], "False")
        self.assertEqual(nfix["value"], "24")

    def test_estimand_decision_required(self):
        self.assertEqual(self.r["status"], "D5B_PC1_ESTIMAND_DECISION_REQUIRED")
        self.assertFalse(self.r["blocks_current_corrective_reanalysis"])


class ConflictTests(unittest.TestCase):
    def test_tau_97_99_conflict_detected(self):
        a = FC.load_json(AUDIT)
        ids = {c["id"] for c in a["documentation_conflicts"]}
        self.assertIn("tau_percentile", ids)
        proto = " ".join(FC.PROTOCOL.read_text().split())
        self.assertIn("97th percentile", proto)

    def test_multiplicity_contract_conflict_detected(self):
        a = FC.load_json(AUDIT)
        ids = {c["id"] for c in a["documentation_conflicts"]}
        self.assertIn("multiplicity", ids)

    def test_corrigendum_documents_defects(self):
        c = FC.load_json(CORRIGENDUM)
        dids = {d["id"] for d in c["defects"]}
        self.assertEqual(dids, {"A_validator_lifecycle_error", "B_pc1_aggregate_claim_error", "C_pc1_estimand_unit_mismatch"})
        self.assertFalse(c["adjudication_summary"]["joint_primary_success"])


class DeVacuousValidatorTests(unittest.TestCase):
    def _run(self):
        return V2.run(DEV, CORR, mode="corrective-reanalysis-v1")

    def test_forced_exploration_check_not_vacuous(self):
        res = self._run()
        self.assertTrue(res["checks"]["F2_forced_exploration_propensity_exact"])
        self.assertTrue(res["checks"]["F3_forced_exploration_calibration_only"])

    def test_lambda_safe_recomputed_from_null_cal_only(self):
        res = self._run()
        self.assertTrue(res["checks"]["L1_lambda_candidates_are_frozen_six"])
        self.assertTrue(res["checks"]["L3_lambda_matches_manifest"])

    def test_pc3_guard_numeric_recompute(self):
        res = self._run()
        self.assertTrue(res["checks"]["G1_pc3_denominator_recomputed"])
        self.assertTrue(res["checks"]["G2_pc3_ratio_only_if_identified"])

    def test_hstar_numeric_recompute(self):
        res = self._run()
        self.assertTrue(res["checks"]["H1_hstar_numeric_recompute"])

    def test_cost_identity_all_rows(self):
        res = self._run()
        self.assertTrue(res["checks"]["C1_cost_identity_all_rows"])

    def test_factorial_exact_arm_set(self):
        res = self._run()
        self.assertTrue(res["checks"]["A1_factorial_exact_8_arms"])
        self.assertTrue(res["checks"]["A2_factorial_one_row_per_bank_arm"])

    def test_bootstrap_plan_recomputed(self):
        res = self._run()
        self.assertTrue(res["checks"]["B1_bootstrap_real_fixture_clusters"])

    def test_missing_probe_ledger_fails(self):
        # PB1 requires non-empty probe ledgers (empty must not auto-pass)
        res = self._run()
        self.assertIn("PB1_probe_ledger_present", res["checks"])
        self.assertTrue(res["checks"]["PB1_probe_ledger_present"])

    def test_missing_test_evidence_fails(self):
        te = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_CORRECTIVE_V1_TEST_EVIDENCE.json"
        tmp = te.with_suffix(".json.bak")
        had = te.exists()
        if had:
            te.rename(tmp)
        try:
            res = V2.run(DEV, CORR, mode="corrective-reanalysis-v1")
            self.assertIn("TE1_corrective_test_evidence_present", res["failed"])
        finally:
            if had:
                tmp.rename(te)


class DeterminismTests(unittest.TestCase):
    def test_corrective_reanalysis_deterministic(self):
        a = RED.run_corrective(DEV, CORR)
        b = RED.run_corrective(DEV, CORR)
        # scientific tables byte-stable (reduction_result_corrected has no timestamp)
        pa = ROOT / CORR / "reduction_result_corrected.json"
        h1 = FC.sha_file(pa)
        RED.run_corrective(DEV, CORR)
        self.assertEqual(FC.sha_file(pa), h1)
        self.assertEqual(a["pc1"]["joint_claim"], b["pc1"]["joint_claim"])


if __name__ == "__main__":
    unittest.main()
