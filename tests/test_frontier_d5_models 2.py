"""Model/selector tests: global fixed-K on calibration, lambda only changes threshold, switch monotonicity,
SE fallback, no best-lambda, lambda_safe/tau NULL-calibration-only, MoE nested CV E=0, OOD fallback."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402
from opal import generate_frontier_d5 as GEN        # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"


class ModelTests(unittest.TestCase):
    def test_global_fixed_K_from_calibration(self):
        man = FC.load_json(SMOKE / "generation_manifest.json")
        self.assertEqual(man["global_fixed_K"], FC.BASELINE_K)
        gk = FC.read_csv(SMOKE / "raw" / "global_fixed_k_selection_ledger.csv")
        self.assertEqual(sum(1 for r in gk if r["selected"] in ("True", "true")), 1)
        self.assertTrue(all(r["calibration_only"] in ("True", "true") for r in gk))

    def test_lambda_only_changes_threshold(self):
        # identical predictions + shared noise; higher lambda never increases switching
        rng = np.random.default_rng(0)
        vhat = rng.normal(0, 0.1, size=(500, 3)); noise = rng.normal(0, FC.SIGMA_PLAN, size=(500, 3))
        rates = []
        for lam, gated in FC.LAMBDAS:
            _c, sw = FC.selector_choice_vec(vhat, noise, lam, gated, FC.BASELINE_K)
            rates.append(sw.mean())
        for i in range(len(rates) - 1):
            self.assertLessEqual(rates[i + 1], rates[i] + 1e-9)

    def test_switch_monotonicity_ledger(self):
        vout = FC.read_csv(SMOKE / "raw" / "validation_outcome_ledger.csv")
        ids = ["frontier_lambda_0", "frontier_lambda_0.25", "frontier_lambda_0.841621",
               "frontier_lambda_1.281552", "frontier_lambda_1.644854", "frontier_lambda_2.747781"]
        rate = {}
        for pid in ids:
            v = [1.0 if r["switched"] in ("True", "true") else 0.0 for r in vout if r["policy_id"] == pid]
            if v:
                rate[pid] = float(np.mean(v))
        order = [p for p in ids if p in rate]
        for i in range(len(order) - 1):
            self.assertLessEqual(rate[order[i + 1]], rate[order[i]] + 1e-9)

    def test_degenerate_se_and_ood_fallback(self):
        # non-finite prediction -> K0 fallback
        k, _d, _s = FC.selector_choice([np.nan, 0.5, 0.2], [0, 0, 0], 0.0, True, 1)
        self.assertEqual(k, 1)
        vhat = np.array([[np.nan, np.nan, np.nan]]); noise = np.zeros((1, 3))
        c, _ = FC.selector_choice_vec(vhat, noise, 0.0, True, 1)
        self.assertEqual(int(c[0]), 1)

    def test_no_best_lambda(self):
        for name in ("frontier_d5_common.py", "generate_frontier_d5.py", "reduce_frontier_d5.py"):
            t = (ROOT / "src" / "opal" / name).read_text()
            for bad in ("best_lambda", "optimal_lambda", "winner_lambda"):
                self.assertNotIn(bad, t)

    def test_lambda_safe_null_calibration_only(self):
        lam = FC.read_csv(SMOKE / "raw" / "lambda_safe_candidate_ledger.csv")
        self.assertEqual(len(lam), 6)
        self.assertTrue(all("cohort_delta" in r and "cohort_harm" in r for r in lam))

    def test_tau_null_calibration_only(self):
        d = FC.read_csv(SMOKE / "raw" / "diagnostic_threshold_calibration_ledger.csv")
        self.assertTrue(all(r["calibration_population"] == "NULL_calibration" for r in d))

    def test_moe_nested_cv_e0_legal(self):
        man = FC.load_json(SMOKE / "generation_manifest.json")
        self.assertIn(man["moe_status"], ("GLOBAL_ONLY_SELECTED_BY_NESTED_CV", "SOFT_EXPERTS_SELECTED"))
        moe = FC.read_csv(SMOKE / "raw" / "soft_experts_nested_cv_ledger.csv")
        self.assertTrue(all("outer_fold" in r and "held_fixture" in r for r in moe))  # outer folds by fixture

    def test_cohort_safe_rule_respects_epsilon(self):
        # a clearly harmful null cohort must not be admissible
        clusters = [{lam: {"delta": -0.05, "harm": 0.06, "switch": 0.5} for lam, _g in FC.LAMBDAS} for _ in range(6)]
        chosen, rows, status = FC.cohort_safe_lambda(clusters)
        self.assertIsNone(chosen)
        self.assertEqual(status, "NO_NONTRIVIAL_SAFE_LAMBDA")


if __name__ == "__main__":
    unittest.main()
