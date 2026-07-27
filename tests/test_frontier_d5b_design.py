"""D5B finite-grid design tests: estimand, campaign randomness, fixture/seed exclusion, model parity, PC1
boundary infeasibility, n=24 impossibility regression, alpha split, frozen margins, determinism, source
immutability, and that no independent validation is run."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "design" / "frontier_d5b"))
import d5b_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

RES = FC.load_json(D.REPORTS / "D5B_DESIGN_RESULT.json") if (D.REPORTS / "D5B_DESIGN_RESULT.json").is_file() else {}
MF = FC.load_json(D.MODEL_FREEZE) if D.MODEL_FREEZE.is_file() else {}
POOL = FC.load_json(D.UNUSED_POOL) if D.UNUSED_POOL.is_file() else {}
ADJ = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION.json") if (ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION.json").is_file() else {}


class EstimandTests(unittest.TestCase):
    def test_finite_grid_estimand_declared(self):
        self.assertEqual(RES["estimand"], "FINITE_REGISTERED_MECHANISM_GRID_WITH_FRESH_CAMPAIGN_RANDOMNESS")

    def test_campaign_randomness_fresh(self):
        b = D.load_bundle(); c = D.unused_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")[0]
        d1 = D.campaign_greedy_delta(c, b, ("t", c["fixture_id"], 0))
        d2 = D.campaign_greedy_delta(c, b, ("t", c["fixture_id"], 1))
        self.assertNotEqual(d1, d2)           # different campaigns => different outcomes

    def test_deterministic_replay(self):
        b = D.load_bundle(); c = D.unused_pool("NULL_OPPORTUNITY")[0]
        self.assertEqual(D.campaign_greedy_delta(c, b, ("t", c["fixture_id"], 5)),
                         D.campaign_greedy_delta(c, b, ("t", c["fixture_id"], 5)))


class ExclusionTests(unittest.TestCase):
    def test_fixture_exclusion_from_D5(self):
        self.assertEqual(POOL["overlap_with_D5_calibration"], 0)
        self.assertEqual(POOL["overlap_with_D5_validation"], 0)
        self.assertEqual(POOL["overlap_with_D5_smoke"], 0)

    def test_pool_sizes(self):
        self.assertEqual(POOL["null_unused"], 124)
        self.assertEqual(POOL["pos_unused"], 1120)

    def test_unused_disjoint_from_used(self):
        used = D.used_fixture_ids()
        unused = set(POOL["null_unused_ids"] + POOL["pos_unused_ids"])
        self.assertFalse(unused & used)


class ModelFreezeTests(unittest.TestCase):
    def test_model_freeze_pass(self):
        self.assertEqual(MF["status"], "D5B_MODEL_FREEZE_PASS")

    def test_model_parity_exact(self):
        self.assertTrue(MF["parity"]["decision_exact_match"])
        self.assertGreater(MF["parity"]["decisions_checked"], 0)

    def test_no_training_validation_outcomes_not_used(self):
        self.assertFalse(MF["validation_outcomes_used_for_fit"])

    def test_frozen_inputs_unchanged(self):
        b = D.load_bundle()
        self.assertEqual(b["K0"], 1)
        self.assertAlmostEqual(b["tau"], 0.004514, places=12)
        self.assertAlmostEqual(b["lambda_safe"][0], 0.8416212335729143, places=12)


class FeasibilityTests(unittest.TestCase):
    def test_design_not_feasible(self):
        self.assertEqual(RES["status"], "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE")
        self.assertFalse(RES["independent_validation_permitted"])

    def test_pc1_pos_at_boundary(self):
        self.assertTrue(0.895 <= RES["finite_grid_truth"]["pos_mean_flag_prob"] <= 0.910)
        self.assertLessEqual(RES["finite_grid_truth"]["pos_margin_above_target"], 0.01)

    def test_pc1_null_feasible(self):
        self.assertLessEqual(RES["finite_grid_truth"]["null_mean_flag_prob"], 0.05)

    def test_max_pc1_joint_power_below_target(self):
        self.assertLess(RES["max_pc1_joint_power_over_coverage_valid_grid"], 0.80)

    def test_min_M_exceeds_registered_cap(self):
        m = RES["min_M_census_for_pc1_pos_point_power_0p90"]
        self.assertTrue(m == ">500" or m > max(D.M_GRID))

    def test_n24_impossibility_regression(self):
        # the D5 corrective PC1 feasibility (n=24 cannot certify at alpha_rate=0.01) still holds
        self.assertGreater(FC.cp_upper(0, 24, 0.01), FC.NULL_FP_MAX)
        self.assertLess(FC.cp_lower(24, 24, 0.01), FC.POSITIVE_SENS_MIN)


class ContractTests(unittest.TestCase):
    def test_alpha_split_and_total(self):
        self.assertAlmostEqual(D.ALPHA_PC1_NULL + D.ALPHA_PC1_POS, 0.01, places=12)
        self.assertEqual(D.ALPHA_PC1_NULL, 0.005)
        self.assertAlmostEqual(D.ALPHA_TOTAL, 0.05, places=12)

    def test_margins_unchanged(self):
        self.assertAlmostEqual(D.EPSILON, 0.0133, places=6)
        self.assertEqual((D.RHO_MIN, D.DELTA_F, D.NULL_FP_MAX, D.POS_SENS_MIN), (0.25, 0.01, 0.05, 0.90))

    def test_tau_percentile_99_no_97(self):
        self.assertEqual(D.TAU_PERCENTILE, 0.99)
        self.assertIn("97th percentile", " ".join(FC.PROTOCOL.read_text().split()))   # D5 doc conflict (line-wrapped)
        prereg = (ROOT / "protocol" / "OPAL_FRONTIER_G3_D5B_PREREGISTRATION.md").read_text()
        self.assertIn("tau_percentile=0.99", prereg)

    def test_banks_per_campaign_200(self):
        self.assertEqual(D.BANKS_PER_CAMPAIGN, 200)


class GovernanceTests(unittest.TestCase):
    def test_no_independent_validation_output(self):
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d5b_independent_validation").exists())

    def test_no_frozen_config(self):
        self.assertFalse((ROOT / "config" / "opal_frontier_g3_d5b_frozen.json").exists())

    def test_final_adjudication(self):
        self.assertEqual(ADJ["status"], "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE")
        self.assertFalse(ADJ["joint_primary_success"])
        self.assertFalse(ADJ["rerun_permitted"])
        self.assertFalse(ADJ["independent_validation_run"])
        self.assertTrue(ADJ["d5_results_unchanged"])

    def test_d5_not_overturned(self):
        d5 = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DEVELOPMENT_CORRECTIVE_ADJUDICATION_V1.json")
        self.assertFalse(d5["joint_primary_success"])
        self.assertEqual(d5["status"], "OPAL_FRONTIER_G3_D5_CORRECTIVE_REANALYSIS_V1_PASS")

    def test_independent_validation_runner_blocked(self):
        r = subprocess.run(["bash", str(ROOT / "run_opal_frontier_g3_d5b.sh"), "--independent-validation"],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        self.assertIn("BLOCKED_DESIGN_NOT_FEASIBLE", r.stdout)
        self.assertNotEqual(r.returncode, 0)

    def test_d5_dev_raw_unchanged(self):
        # the 28,800-bank D5 development raw is untouched
        from opal import corrective_reanalysis_v1 as CR
        v = CR.verify_source_unchanged()
        self.assertEqual(v["source_raw_changed_files"], [])


if __name__ == "__main__":
    unittest.main()
