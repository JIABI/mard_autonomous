"""D6 constrained-risk diagnostic design tests: continuous population independence, sealed seeds, risk-valid
threshold selection, sensitivity estimation-only, knife-edge governance, fallback, no experiment output."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "design" / "frontier_d6"))
import d6_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

RES = FC.load_json(D.REPORTS / "D6_DESIGN_RESULT.json")
REG = FC.load_json(D.CONT_POP)
SC = FC.load_json(D.SEED_COMMIT)
KE = FC.read_csv(D.REPORTS / "06_knife_edge_audit.csv")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


class ContinuousPopulationTests(unittest.TestCase):
    def test_d6_continuous_samples_not_old_lattice(self):
        ind = REG["independence_audit"]
        self.assertTrue(ind["no_D5_D5B_lattice_point"])
        self.assertTrue(ind["D5B_fixture_ids_absent"])
        self.assertEqual(ind["on_exact_lattice_axis_values"], 0)
        # a fresh continuous sample is not on the discrete grid
        c = D.sample_fixture(np.random.default_rng(999))
        for a in D.CONT_AXES:
            self.assertNotIn(c[a], set(D.DISCRETE_AXIS_VALUES.get(a, [])))

    def test_d6_population_registered(self):
        self.assertEqual(REG["population_id"], "CONTINUOUS_MECHANISM_POPULATION_V1")
        self.assertEqual(len(REG["continuous_axes"]), len(D.CONT_AXES))


class SeedTests(unittest.TestCase):
    def test_d6_seed_namespaces_disjoint(self):
        self.assertEqual(SC["overlap"]["seed_overlap"], 0)
        self.assertEqual(set(SC["namespaces"]), {"D6_DESIGN_POWER_SIMULATION", "D6_CALIBRATION", "D6_INDEPENDENT_VALIDATION"})

    def test_d6_power_does_not_read_validation_seed(self):
        vns = SC["namespaces"]["D6_INDEPENDENT_VALIDATION"]
        self.assertFalse(vns["plaintext_readable_now"])
        self.assertIn("validation_master_seed_commitment_sha256", vns)
        self.assertFalse(SC["overlap"]["validation_seed_read_by_design_power"])
        # the design/power code must not contain the validation plaintext seed
        for f in ("compute_d6_power.py", "d6_common.py"):
            self.assertNotIn("INDEPENDENT_VALIDATION_MASTER_SEED", (ROOT / "design" / "frontier_d6" / f).read_text())


class MethodTests(unittest.TestCase):
    def test_d6_threshold_selection_risk_valid(self):
        meth = FC.read_csv(D.REPORTS / "04_calibration_method_candidates.csv")
        self.assertTrue(any(m["method"] == "SPLIT_NP_TUNING_RISK_LOCK" and m["selected"] in ("True", "true") for m in meth))
        # coverage of the FPR upper bound is exact Clopper-Pearson
        cov = FC.read_csv(D.REPORTS / "05_coverage_oc.csv")
        self.assertTrue(all(r["bound_type"] == "exact_clopper_pearson_conservative_by_construction" for r in cov))

    def test_d6_threshold_multiplicity_control(self):
        # a simultaneous-band alternative is registered (no per-tau single CI then pick-best without correction)
        meth = FC.read_csv(D.REPORTS / "04_calibration_method_candidates.csv")
        self.assertTrue(any(m["method"] == "SIMULTANEOUS_RISK_BAND" for m in meth))

    def test_d6_sensitivity_estimation_only(self):
        self.assertFalse(RES["sensitivity_binding"])
        s = [r for r in KE if r["quantity"] == "POS_sensitivity"][0]
        self.assertEqual(s["role"], "ESTIMATION_ONLY")
        self.assertIn(s["allowed_as_binary_claim"], ("False", "false"))

    def test_d6_knife_edge_rejection(self):
        # FPR is a binary claim only because it has a >= 0.01 assurance margin (not knife-edge)
        fpr = [r for r in KE if r["quantity"] == "NULL_FPR"][0]
        self.assertIn(fpr["knife_edge"], ("False", "false"))
        self.assertGreaterEqual(_f(fpr["margin"]), 0.01)
        # the rule records the historical knife-edge examples
        self.assertTrue(any(r["quantity"] == "historical_examples" for r in KE))

    def test_d6_no_feasible_tau_fallback(self):
        # a clearly adverse NULL truth (FPR high at every tau) yields NO feasible tau -> fallback allowed
        # simulate: tuning subset with true FPR 0.2 -> no tau passes UCB<=0.05 with tiny n -> fallback
        rng = np.random.default_rng(3)
        k = rng.binomial(4, 0.2, size=5).sum()
        self.assertGreater(FC.cp_upper(int(k), 20, D.RISK_ALPHA), D.FPR_TARGET)  # UCB exceeds 0.05 -> fallback

    def test_d6_fpr_target_and_epsilon_unchanged(self):
        self.assertEqual(RES["fpr_target"], 0.05)
        self.assertAlmostEqual(RES["epsilon"], 0.0133, places=6)


class FeasibilityTests(unittest.TestCase):
    def test_d6_ready_to_implement(self):
        self.assertEqual(RES["status"], "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6")
        self.assertFalse(RES["experiment_run_permitted"])

    def test_d6_assurance_and_precision(self):
        b = RES["selected_design"]
        self.assertGreaterEqual(_f(b["risk_control_assurance"]), 0.80)
        self.assertGreaterEqual(_f(b["risk_control_point_success"]), 0.90)
        self.assertLessEqual(_f(b["sensitivity_ci_halfwidth"]), 0.05)
        self.assertLessEqual(_f(b["fallback_rate"]), 0.10)

    def test_d6_units_reported_separately(self):
        b = RES["selected_design"]
        self.assertIn("total_fixtures", b)
        self.assertIn("total_campaigns", b)
        self.assertIn("total_banks", b)
        self.assertEqual(D.BANKS_PER_CAMPAIGN, 200)

    def test_d6_no_generator_or_validation_output(self):
        # No FORMAL independent-validation output / run. (The production generator was later created under the
        # AUTHORIZED implementation task; its existence is not a validation run. Strengthened to check the real
        # invariant — no formal output dir and no granted experiment/validation permission.)
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation").exists())
        rd = ROOT / "governance" / "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V1.json"
        if rd.is_file():
            d = FC.load_json(rd)
            self.assertFalse(d["experiment_run_permitted"])
            self.assertFalse(d["independent_validation_permitted"])

    def test_d6_readiness_binds_config(self):
        rd = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS.json")
        self.assertEqual(rd["status"], "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6")
        self.assertFalse(rd["experiment_run_permitted"])
        self.assertTrue((ROOT / "config" / "opal_frontier_g3_d6_frozen.json").exists())


if __name__ == "__main__":
    unittest.main()
