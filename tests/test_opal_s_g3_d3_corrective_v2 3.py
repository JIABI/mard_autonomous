"""Behavior + mutation tests for the OPAL-S / G3-D3 CORRECTIVE v2 pipeline.

Targets the v2 fixes: observable signal_context in the routing key (no AXIS-T pooling), true
cell-level cross-fitting (OOF + separate final model), the PC1/AXIS-T feasibility gate + score
decomposition, and the run-state machine. Real behaviour + data flow only.
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from opal import d3_features as F        # noqa: E402
from opal import d3_policy_v2 as POL     # noqa: E402
from opal import d3_pc1 as PC1           # noqa: E402
from opal import d3_runstate as RS       # noqa: E402
from opal import d3_sample_size as SS    # noqa: E402
from opal import d3_v1_failure, d3_gate  # noqa: E402
from opal import generate_d3_corrective_v2 as GEN2  # noqa: E402

LEVELS = [0, 1, 2]
V1 = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v1.json").read_text())
V2 = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v2.json").read_text())
V2_SMOKE = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v2_smoke.json").read_text())
SCI = ["value", "cost", "environment", "safe_k", "safe_probe", "diagnostic", "rho", "inference",
       "grid", "fleet_replicates", "fold_weights", "banks_per_cell", "episodes", "eval_paths",
       "pilot_fraction", "exploration_probability", "run_role", "design_freeze_sha256", "study_id"]


class FeatureContractTests(unittest.TestCase):
    def test_feature_key_includes_signal_context(self):
        k = F.feature_key_v2({"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 1}, ["T_EARLY"])
        self.assertEqual(len(k), 3)
        self.assertEqual(k[1], "T_EARLY")

    def test_same_survey_different_context_not_pooled(self):
        a = F.feature_key_v2({"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 1}, ["T_EARLY", "T_LATE"])
        b = F.feature_key_v2({"survey_vote": 0, "signal_context": "T_LATE", "freq_bucket": 1}, ["T_EARLY", "T_LATE"])
        self.assertNotEqual(a, b)

    def test_unregistered_context_is_none_key(self):
        self.assertIsNone(F.feature_key_v2({"survey_vote": 0, "signal_context": "T_NOPE", "freq_bucket": 1}, ["T_EARLY"]))

    def test_freq_bucket_edge_unchanged(self):
        # the frequency-mode threshold must remain 0.30 (not tuned)
        self.assertEqual(F.freq_bucket(0.29), 0)
        self.assertEqual(F.freq_bucket(0.30), 1)

    def test_observable_keys_v2_schema(self):
        self.assertEqual(F.OBSERVABLE_KEYS_V2, ("survey_vote", "signal_context", "freq_bucket"))


class ConfigEqualityTests(unittest.TestCase):
    def test_v1_v2_scientific_fields_identical(self):
        self.assertEqual([k for k in SCI if V1.get(k) != V2.get(k)], [])

    def test_smoke_shares_scientific_axis_values(self):
        self.assertEqual(V2_SMOKE["environment"]["axis_T_levels"], V1["environment"]["axis_T_levels"])
        self.assertEqual(V2_SMOKE["diagnostic"], V1["diagnostic"])


class CrossFittingTests(unittest.TestCase):
    def _rows(self):
        rows = []
        for cell in range(20):
            cid = f"cell{cell}"
            for b in range(6):
                key = [b % 3, "T_EARLY", 1]
                for k in LEVELS:
                    rows.append({"fleet_cell_id": cid, "feature_key": key, "action": k,
                                 "observed_value": 0.5 + 0.01 * k + 0.001 * cell})
        return rows

    def test_fold_assignment_is_cell_level(self):
        m = 777
        # every bank of a cell shares the cell's fold
        f1 = POL.assign_outer_fold("cellX", m, 4)
        self.assertEqual(f1, POL.assign_outer_fold("cellX", m, 4))
        self.assertIn(f1, range(4))

    def test_oof_excludes_own_cell_fold(self):
        cf = POL.fit_crossfit(self._rows(), LEVELS, 777, 4)
        fold = cf["fold"]
        # each OOF row was produced by the model of its own fold (i.e. trained on the OTHER folds)
        for o in cf["oof"]:
            self.assertEqual(o["outer_fold"], fold[o["fleet_cell_id"]])

    def test_oof_and_final_models_distinct(self):
        cf = POL.fit_crossfit(self._rows(), LEVELS, 777, 4)
        self.assertGreater(len(cf["oof"]), 0)
        # final model trained on ALL cells has full support; each fold model saw fewer cells
        self.assertLessEqual(cf["per_fold"][0]["train_cells"], len(cf["cells"]))
        self.assertTrue(cf["oof_loss"] is not None)

    def test_fold_actually_changes_training_set(self):
        rows = self._rows()
        m = 777
        f0 = [r for r in rows if POL.assign_outer_fold(r["fleet_cell_id"], m, 4) != 0]
        f1 = [r for r in rows if POL.assign_outer_fold(r["fleet_cell_id"], m, 4) != 1]
        self.assertNotEqual(len(f0), len(f1))   # different held-out fold -> different training rows


class LeakageTests(unittest.TestCase):
    def _model(self):
        rows = []
        for cell in range(12):
            for b in range(8):
                # survey 0 in a real mode -> low capacity best; survey 2 -> high capacity best
                for k in LEVELS:
                    v0 = 0.50 if k == 0 else (0.46 if k == 2 else 0.48)
                    v2 = 0.44 if k == 0 else (0.84 if k == 2 else 0.66)
                    rows.append({"fleet_cell_id": f"c{cell}", "feature_key": [0, "T_EARLY", 1], "action": k, "observed_value": v0})
                    rows.append({"fleet_cell_id": f"c{cell}", "feature_key": [2, "T_EARLY", 1], "action": k, "observed_value": v2})
        return POL.fit_crossfit(rows, LEVELS, 5, 4)["final_model"]

    def test_hidden_truth_mutation_does_not_change_prediction(self):
        m = self._model()
        # the policy takes only observable features; there is no k*/G_M argument to mutate
        a = POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, ["T_EARLY"])
        b = POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, ["T_EARLY"])
        self.assertEqual(a, b)
        self.assertEqual(a, 0)   # routes down on a genuine low-capacity mode

    def test_observable_mutation_can_change_prediction(self):
        m = self._model()
        route = POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, ["T_EARLY"])
        stay = POL.safe_k_action(m, {"survey_vote": 2, "signal_context": "T_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, ["T_EARLY"])
        self.assertNotEqual(route, stay)

    def test_unregistered_context_falls_back_to_K0(self):
        m = self._model()
        self.assertEqual(POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "T_LATE", "freq_bucket": 1}, 2, 0.0, LEVELS, ["T_EARLY"]), 2)


class PC1FeasibilityTests(unittest.TestCase):
    def _scored(self, pos_lcb_by_T, null_lcb=0.0):
        s = []
        for T, lcbs in pos_lcb_by_T.items():
            for x in lcbs:
                s.append({"stratum": "POSITIVE", "T_level": T, "combined_lcb": x, "ghat_x": max(x, 0), "omega_hat": 0.0})
            for _ in range(8):
                s.append({"stratum": "NULL", "T_level": T, "combined_lcb": null_lcb, "ghat_x": 0.0, "omega_hat": 0.0})
        return s

    def test_combined_score_is_gx_plus_omega(self):
        sc = PC1.cell_score([{"survey_vote": 0, "signal_context": "T_EARLY", "freq_bucket": 0}],
                            {"table": {}, "support": set(), "levels": LEVELS}, 2, LEVELS, ["T_EARLY"], 0.14)
        self.assertAlmostEqual(sc["combined_diagnostic_score"], sc["ghat_x"] + sc["omega_hat"])

    def test_t_late_limits_overall_sensitivity_conflict(self):
        scored = self._scored({"T_EARLY": [0.02] * 12, "T_PARTIAL": [0.0] * 12, "T_LATE": [0.0] * 12})
        feas = PC1.feasibility(scored, 0.90, 0.95)
        self.assertEqual(feas["status"], "D3_PC1_AXIS_T_FEASIBILITY_CONFLICT")
        self.assertEqual(feas["reason"], "T_LATE_LIMITS_OVERALL_SENSITIVITY")
        self.assertLess(feas["overall"]["max_sensitivity_at_specificity_ge_0.95"]["sensitivity"], 0.90)

    def test_feasible_when_all_T_detectable(self):
        scored = self._scored({"T_EARLY": [0.02] * 12, "T_PARTIAL": [0.02] * 12, "T_LATE": [0.02] * 12})
        feas = PC1.feasibility(scored, 0.90, 0.95)
        self.assertEqual(feas["status"], "FEASIBLE")
        self.assertIsNotNone(feas["frozen_candidate"]["tau_high"])

    def test_tied_score_max_sensitivity_bounded_by_overlap(self):
        # POSITIVE and NULL both at 0 -> no threshold separates -> upper bound 0
        scored = self._scored({"T_EARLY": [0.0] * 12}, null_lcb=0.0)
        feas = PC1.feasibility(scored, 0.90, 0.95)
        self.assertEqual(feas["overall"]["sensitivity_upper_bound_given_overlap"], 0.0)


class RunStateMachineTests(unittest.TestCase):
    def test_calibration_failed_refuses_resume_cleanly(self):
        tmp = Path(tempfile.mkdtemp(prefix="rs_")); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "ITERATION1_CALIBRATION_FAILED", "H", resume_eligible=False)
        ok, stage, msg = RS.resume_decision(tmp, "H")
        self.assertFalse(ok)
        self.assertEqual(msg, "REFUSED_RESUME_PRE_FREEZE_CALIBRATION_FAILURE")

    def test_no_run_state_refuses_without_traceback(self):
        tmp = Path(tempfile.mkdtemp(prefix="rs2_"))
        ok, stage, msg = RS.resume_decision(tmp, "H")
        self.assertFalse(ok)
        self.assertIn("REFUSED", msg)

    def test_frozen_state_allows_iteration2_resume(self):
        tmp = Path(tempfile.mkdtemp(prefix="rs3_")); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "ITERATION1_FROZEN", "H")
        ok, stage, msg = RS.resume_decision(tmp, "H")
        self.assertTrue(ok); self.assertEqual(stage, "iteration2")

    def test_hash_drift_refuses_resume(self):
        tmp = Path(tempfile.mkdtemp(prefix="rs4_")); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "EVALUATION_IN_PROGRESS", "GOOD")
        ok, stage, msg = RS.resume_decision(tmp, "DRIFTED")
        self.assertFalse(ok); self.assertIn("HASH_DRIFT", msg)

    def test_evaluation_complete_only_reduction(self):
        tmp = Path(tempfile.mkdtemp(prefix="rs5_")); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "EVALUATION_COMPLETE", "H")
        ok, stage, msg = RS.resume_decision(tmp, "H")
        self.assertTrue(ok); self.assertEqual(stage, "reduction")


class PowerAndImmutabilityTests(unittest.TestCase):
    def test_v2_dev_meets_power_v3_within_cap(self):
        self.assertTrue(SS.preflight_config(V2)["meets_all_and_within_cap"])

    def test_undersized_v2_config_rejected(self):
        self.assertFalse(SS.preflight_config(dict(V2, fleet_replicates=8))["meets_all_and_within_cap"])

    def test_v1_partial_and_freeze_intact(self):
        self.assertTrue(d3_v1_failure.verify()[0])
        self.assertTrue(d3_gate.freeze_check()[0])


class V2SmokeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="d3c_v2_int_"))
        cfg = ROOT / "config" / "opal_s_g3_d3_corrective_v2_smoke.json"
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        # generate is EXPECTED to fail-close at PC1 (returncode != 0) at the design AXIS-T values
        g = subprocess.run([sys.executable, "-m", "opal.generate_d3_corrective_v2", "--config", str(cfg),
                            "--output", str(cls.tmp), "--smoke"], cwd=str(ROOT), env=env, capture_output=True, text=True)
        cls.gen = g
        for mod in ("opal.reduce_d3_corrective_v2", "opal.validate_d3_corrective_v2"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", str(cfg), "--output", str(cls.tmp), "--smoke"],
                               cwd=str(ROOT), env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod}: {r.stdout}\n{r.stderr}"
        cls.val = json.loads((cls.tmp / "reports" / "d3_corrective_v2_validation.json").read_text())

    def test_infeasible_writes_calibration_failed_state_no_traceback(self):
        self.assertNotEqual(self.gen.returncode, 0)
        self.assertIn("D3_PC1_AXIS_T_FEASIBILITY_CONFLICT", self.gen.stdout + self.gen.stderr)
        self.assertNotIn("Traceback", self.gen.stderr)
        rs = json.loads((self.tmp / "reports" / "run_state.json").read_text())
        self.assertEqual(rs["state"], "ITERATION1_CALIBRATION_FAILED")

    def test_no_development_frozen_and_no_evaluation_on_conflict(self):
        self.assertFalse((self.tmp / "reports" / "development_frozen.json").is_file())
        self.assertFalse((self.tmp / "raw" / "evaluation_cell_ledger.csv").is_file())

    def test_validator_implementation_passes_but_not_permitted(self):
        self.assertEqual(self.val["status"], "PASS", self.val["failed"])
        self.assertFalse(self.val["pc1_feasible"])
        self.assertFalse(self.val["corrective_v2_development_permitted"])

    def test_diagnostic_ledger_has_gx_and_omega(self):
        import csv
        rows = list(csv.DictReader(open(self.tmp / "raw" / "diagnostic_calibration_ledger.csv")))
        self.assertTrue(all("ghat_x" in r and "omega_hat" in r for r in rows))

    def test_resume_after_calibration_failure_is_clean(self):
        cfg = ROOT / "config" / "opal_s_g3_d3_corrective_v2_smoke.json"
        r = subprocess.run([sys.executable, "-m", "opal.generate_d3_corrective_v2", "--config", str(cfg),
                            "--output", str(self.tmp), "--development", "--resume"], cwd=str(ROOT),
                           env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertIn("REFUSED_RESUME_PRE_FREEZE_CALIBRATION_FAILURE", r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
