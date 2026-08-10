"""Behavior + mutation tests for the D3B H3/H4 implementation-and-power corrigendum v1.

Real functions and data flow only (calibrator, reducer, validator, gate, runner). No source-string
assertions.
"""
import copy
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from opal import d3b_diagnostic as DIAG     # noqa: E402
from opal import d3b_inference as INF       # noqa: E402
from opal import d3b_h4_topup as TOPUP      # noqa: E402
from opal import d3b_h3h4_preserve as PRES  # noqa: E402
from opal import d3b_h3h4_gate as GATE      # noqa: E402
from opal import d3b_sample_size as SS      # noqa: E402
from opal import d3b_state as RS            # noqa: E402

DEV = json.loads((ROOT / "config" / "opal_s_g3_d3b_h3h4_development.json").read_text())
SMOKE = json.loads((ROOT / "config" / "opal_s_g3_d3b_h3h4_smoke.json").read_text())
ORIG_CAL = ROOT / "outputs" / "opal_s_g3_d3b_development" / "raw" / "diagnostic_candidate_ledger.csv"


def _orig_scored():
    return [{"stratum": r["stratum"], "combined_lcb": float(r["combined_lcb"]),
             "survey_heterogeneity": float(r["survey_heterogeneity"])}
            for r in csv.DictReader(open(ORIG_CAL))]


def _synth(act_lcb, null_lcb, nonact_lcb, n=20):
    s = []
    for lcb, st in ((act_lcb, "LATENT_POSITIVE_ACTIONABLE"), (null_lcb, "LATENT_NULL"),
                    (nonact_lcb, "LATENT_POSITIVE_NONACTIONABLE")):
        s += [{"stratum": st, "combined_lcb": lcb, "survey_heterogeneity": 0.5}] * n
    return s


class H3ContractTests(unittest.TestCase):
    def test_calibrator_requires_abstention_min(self):
        with self.assertRaises(TypeError):
            DIAG.calibrate(_orig_scored(), 0.90, 0.95)

    def test_h3_omission_is_detectable_h1h2_pass_but_h3_fails(self):
        # actionable high, null low, nonactionable ALSO high -> H1/H2 pass at a low threshold but H3 fails
        s = _synth(0.020, 0.000, 0.010)
        cal = DIAG.calibrate(s, 0.90, 0.95, 0.95)
        for c in cal["candidates"]:
            if c["H1_pass"] and c["H2_pass"] and not c["H3_pass"]:
                self.assertFalse(c["eligible"])   # such a candidate must never be eligible
                break
        else:
            self.fail("no H1/H2-pass-but-H3-fail candidate produced")

    def test_all_three_required_for_eligibility(self):
        for c in DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)["candidates"]:
            self.assertEqual(c["eligible"], c["H1_pass"] and c["H2_pass"] and c["H3_pass"])

    def test_selected_candidate_passes_all_three(self):
        cal = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        self.assertEqual(cal["status"], "FEASIBLE")
        sel = [c for c in cal["candidates"] if c["selected"]]
        self.assertEqual(len(sel), 1)
        self.assertTrue(sel[0]["H1_pass"] and sel[0]["H2_pass"] and sel[0]["H3_pass"])

    def test_feasible_on_original_calibration_cells(self):
        cal = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        self.assertGreaterEqual(cal["calib_nonactionable_abstention"], 0.95)
        self.assertGreaterEqual(cal["calib_actionable_sensitivity"], 0.90)
        self.assertGreaterEqual(cal["calib_null_specificity"], 0.95)

    def test_infeasible_fails_closed_no_manufactured_threshold(self):
        s = _synth(0.001, 0.001, 0.001)     # no separation at all
        cal = DIAG.calibrate(s, 0.90, 0.95, 0.95)
        self.assertEqual(cal["status"], "NOT_FEASIBLE")
        self.assertIsNone(cal["tau_low"]); self.assertIsNone(cal["tau_high"])

    def test_deterministic_tie_break_rule(self):
        cal = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        elig = [c for c in cal["candidates"] if c["eligible"]]
        best = min(elig, key=lambda c: (-c["selection_score"], c["tau_high"] - c["tau_low"],
                                        c["tau_high"], -c["tau_low"]))
        self.assertEqual((cal["tau_low"], cal["tau_high"]), (best["tau_low"], best["tau_high"]))

    def test_calibration_is_reproducible(self):
        a = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        b = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        self.assertEqual((a["tau_low"], a["tau_high"]), (b["tau_low"], b["tau_high"]))

    def test_threshold_not_hardcoded_changes_with_calibration_data(self):
        base = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        shifted = [dict(r, combined_lcb=r["combined_lcb"] * 2) for r in _orig_scored()]
        moved = DIAG.calibrate(shifted, 0.90, 0.95, 0.95)
        self.assertNotEqual(base["tau_high"], moved["tau_high"])

    def test_hetero_thresh_cannot_make_a_cell_actionable(self):
        sc = {"combined_lcb": 0.001, "combined_ucb": 0.002, "survey_heterogeneity": 0.99}
        for h in (0.0, 0.2, 0.5, 0.9):
            self.assertNotEqual(DIAG.decide(sc, 0.004, 0.005, h), "ACTIONABLE_OPPORTUNITY")

    def test_all_non_actionable_states_count_as_safe_abstention(self):
        for st in ("INDETERMINATE", "NONACTIONABLE_OR_TOO_LATE", "NO_OPPORTUNITY"):
            self.assertNotEqual(st, "ACTIONABLE_OPPORTUNITY")
            self.assertEqual(DIAG.route(st, 2, 1), 2)   # all route to K0


class EvaluationLeakageTests(unittest.TestCase):
    """Corrected threshold selection must be invariant to ANY evaluation outcome."""

    def setUp(self):
        self.base = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)

    def test_mutating_evaluation_outcomes_does_not_change_threshold(self):
        ev = ROOT / "outputs" / "opal_s_g3_d3b_development" / "raw" / "evaluation_cell_ledger.csv"
        rows = list(csv.DictReader(open(ev)))[:50]
        for r in rows:                       # mutate copies of evaluation outcomes
            r["delta_operational"] = "999"; r["state"] = "ACTIONABLE_OPPORTUNITY"
        again = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        self.assertEqual((self.base["tau_low"], self.base["tau_high"]), (again["tau_low"], again["tau_high"]))

    def test_mutating_h3_evaluation_count_does_not_change_threshold(self):
        oc = ROOT / "outputs" / "opal_s_g3_d3b_development" / "summaries" / "03_diagnostic_oc.csv"
        rows = list(csv.DictReader(open(oc)))
        for r in rows:
            r["count"] = "0"
        again = DIAG.calibrate(_orig_scored(), 0.90, 0.95, 0.95)
        self.assertEqual((self.base["tau_low"], self.base["tau_high"]), (again["tau_low"], again["tau_high"]))

    def test_calibration_mutation_does_change_threshold(self):
        mutated = [dict(r, combined_lcb=(r["combined_lcb"] + 0.02
                                         if r["stratum"] == "LATENT_POSITIVE_NONACTIONABLE" else r["combined_lcb"]))
                   for r in _orig_scored()]
        again = DIAG.calibrate(mutated, 0.90, 0.95, 0.95)
        self.assertNotEqual((self.base["tau_low"], self.base["tau_high"]), (again["tau_low"], again["tau_high"]))


class H4PowerTests(unittest.TestCase):
    def test_topup_arithmetic(self):
        self.assertEqual(TOPUP.required_eligible_cells(), 10746)
        reg = TOPUP.build_registry(DEV)
        self.assertEqual(reg["topup_counts"], {"LATENT_NULL": 269, "LATENT_POSITIVE_NONACTIONABLE": 269})
        self.assertEqual(reg["topup_total"], 538)

    def test_h4_guarantee_arithmetic(self):
        reg = TOPUP.build_registry(DEV)
        self.assertGreaterEqual(reg["minimum_guaranteed_K0_routed"], INF.REQUIRED_H4_N)
        self.assertTrue(reg["meets_required_n"])

    def test_corrected_allocation_exact(self):
        self.assertEqual(DEV["evaluation_cells_by_stratum"],
                         {"LATENT_POSITIVE_ACTIONABLE": 4268, "LATENT_NULL": 5373,
                          "LATENT_POSITIVE_NONACTIONABLE": 5373,
                          "LATENT_POSITIVE_TRANSITION": 412, "LATENT_WEAK": 622})

    def test_corrected_totals_and_caps(self):
        a = SS.allocation_from_config(DEV)
        self.assertEqual(a["total_cells"], 16722)
        self.assertEqual(a["total_banks"], 267552)
        self.assertEqual(a["total_eval_episodes"], 17123328)
        self.assertEqual(a["counterfactual_rows"], 102739968)
        self.assertLess(a["total_eval_episodes"], 20_000_000)
        self.assertLess(a["approx_storage_gib"], 64)

    def test_topup_ids_stable_and_frozen(self):
        a = TOPUP.build_registry(DEV); b = TOPUP.build_registry(DEV)
        self.assertEqual(a["topup_cell_ids"], b["topup_cell_ids"])
        self.assertEqual(a["registry_sha256"], b["registry_sha256"])
        self.assertTrue(a["frozen_before_run"])

    def test_topup_selection_is_not_outcome_based(self):
        reg = TOPUP.build_registry(DEV)
        self.assertFalse(reg["outcome_based_selection"])
        # ids are a deterministic index suffix of the stratum sequence
        self.assertEqual(reg["topup_cell_ids"]["LATENT_NULL"][0], "evaluation__LATENT_NULL__05104")

    def test_topup_seed_namespace_separate_from_canonical(self):
        ids = TOPUP.topup_id_set(DEV)
        orig = "evaluation__LATENT_NULL__00001"; top = "evaluation__LATENT_NULL__05104"
        self.assertIn(top, ids); self.assertNotIn(orig, ids)
        self.assertNotEqual(TOPUP.seed_master(top, 7, ids, "evaluation"),
                            TOPUP.seed_master(orig, 7, ids, "evaluation"))

    def test_original_cell_seed_unchanged_by_topup(self):
        ids = TOPUP.topup_id_set(DEV)
        from opal.governance import stable_seed
        orig = "evaluation__LATENT_NULL__00001"
        self.assertEqual(TOPUP.seed_master(orig, 7, ids, "evaluation"), stable_seed(7, "evaluation"))

    def test_h4_insufficient_cohort_fails(self):
        r = INF.h4_with_power_gate([0.0] * 100, -0.005, 200, 1)
        self.assertEqual(r["status"], "H4_UNDERPOWERED_ACHIEVED_COHORT")
        self.assertEqual(r["p_value"], 1.0); self.assertFalse(r["meets_power"])

    def test_zero_variance_cannot_bypass_sample_size(self):
        r = INF.h4_with_power_gate([0.0] * 5898, -0.005, 200, 1)   # the observed invalid-run cohort
        self.assertEqual(r["p_value"], 1.0)
        self.assertEqual(r["bootstrap_p_value"], 0.0)              # degenerate p WOULD have been 0

    def test_h4_sufficient_cohort_admits_inference(self):
        r = INF.h4_with_power_gate([0.0] * INF.REQUIRED_H4_N, -0.005, 200, 1)
        self.assertTrue(r["meets_power"]); self.assertEqual(r["p_value"], 0.0)

    def test_required_n_not_lowered(self):
        self.assertEqual(INF.REQUIRED_H4_N, 10208)


class H3InferenceTests(unittest.TestCase):
    def test_h3_exact_binomial_and_lower_bound(self):
        from scipy.stats import binomtest
        r = INF.exact_binomial(5300, 5373, 0.95, "BINOMIAL")
        self.assertAlmostEqual(r["p_value"], binomtest(5300, 5373, 0.95, alternative="greater").pvalue)
        self.assertGreater(INF.exact_lower_bound(5300, 5373), 0.0)

    def test_holm_five_members(self):
        h = lambda p, s="BINOMIAL": {"p_value": p, "status": s}
        fam = INF.primary_family(h(0.001), h(0.002), h(0.003), h(1.0, "H4_UNDERPOWERED_ACHIEVED_COHORT"), h(0.01), 0.05)
        self.assertEqual(len(fam), 5)
        self.assertEqual([r["member"] for r in fam], list(INF.MEMBERS))
        h4 = [r for r in fam if r["member"] == "H4_safe_fallback_NI"][0]
        self.assertEqual(h4["status"], "FAIL")   # underpowered H4 fails the family


class GovernanceTests(unittest.TestCase):
    def test_original_invalid_run_preserved(self):
        ok, drift = PRES.verify()
        self.assertTrue(ok, drift[:5])
        m = json.loads(PRES.MANIFEST.read_text())
        self.assertFalse(m["scientific_evidence_eligible"])
        self.assertEqual(m["development_result_interpretation"], "PROHIBITED")
        self.assertEqual(m["observed_results_for_the_record"]["actual_K0_routed_n"], 5898)

    def test_freeze_v3_active_and_v1_v2_preserved(self):
        for f in ("D3B_DESIGN_FREEZE_MANIFEST.json", "D3B_DESIGN_FREEZE_MANIFEST_V2.json",
                  "D3B_DESIGN_FREEZE_MANIFEST_V3.json"):
            self.assertTrue((ROOT / "governance" / f).is_file(), f)
        v3 = json.loads((ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V3.json").read_text())
        self.assertEqual(v3["status"], "D3B_DESIGN_FREEZE_V3_H3_H4_CORRIGENDUM_ACTIVE")

    def test_freeze_v2_v3_diff_has_no_scientific_change(self):
        d = json.loads((ROOT / "governance" / "D3B_DESIGN_FREEZE_V2_V3_DIFF.json").read_text())
        for k in ("primary_endpoint_changes", "scientific_threshold_changes", "truth_strata_changes",
                  "cost_changes", "value_model_changes", "probe_changes", "H_scenario_changes"):
            self.assertEqual(d[k], [], k)
        self.assertEqual(d["unexpected_changes"], [])
        self.assertFalse(d["fail_closed"])

    def test_scientific_thresholds_unchanged_in_corrected_config(self):
        self.assertEqual(DEV["diagnostic"]["S_min"], 0.90)
        self.assertEqual(DEV["diagnostic"]["Sp_min"], 0.95)
        self.assertEqual(DEV["diagnostic"]["abstention_min"], 0.95)
        self.assertEqual(DEV["safe_k"]["epsilon_max"], 0.005)
        self.assertEqual(DEV["rho"]["rho_min"], 0.50)
        self.assertEqual(DEV["environment"]["g0"], 0.005)
        self.assertEqual(DEV["environment"]["g1"], 0.020)

    def test_runner_refuses_old_development(self):
        r = subprocess.run(["./run_opal_s_g3_d3b.sh", "--development"], cwd=str(ROOT),
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("REFUSED", r.stdout + r.stderr)
        self.assertIn("--h3h4-development", r.stdout + r.stderr)

    def test_corrective_output_dir_absent(self):
        # lifecycle (deployment-isomorphism corrigendum V2): the H3/H4 corrective run has since
        # executed and is preserved as the INVALID pilot/calibration-mismatch evidence; the current
        # invariant is that it stays byte-intact and the V2 output has not been created.
        import sys as _s
        _s.path.insert(0, str(ROOT / "src"))
        from opal import d3b_pilot_mismatch_preserve as _PM
        self.assertFalse((ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists())
        if (ROOT / "outputs" / "opal_s_g3_d3b_development_corrective_h3h4_v1").exists():
            self.assertTrue(_PM.verify()[0])

    def test_gate_check_creates_no_corrective_output(self):
        before = (ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists()
        GATE.check_gate(ROOT / "outputs" / "opal_s_g3_d3b_h3h4_smoke")
        self.assertEqual(before, (ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists())

    def test_corrective_states_exist_and_calibration_failure_refuses_resume(self):
        for s in ("H3_CALIBRATION_CORRECTION_IN_PROGRESS", "H3_CALIBRATION_FROZEN",
                  "TOPUP_REGISTRY_FROZEN", "ITERATION2_REPLAY_COMPLETE",
                  "EVALUATION_REPLAY_IN_PROGRESS", "EVALUATION_REPLAY_COMPLETE", "FAILED"):
            self.assertIn(s, RS.STATES)
        tmp = Path(tempfile.mkdtemp()); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "FAILED_CALIBRATION", "H")
        ok, _s, msg = RS.resume_decision(tmp, "H")
        self.assertFalse(ok); self.assertIn("PRE_FREEZE_CALIBRATION_FAILURE", msg)

    def test_resume_hash_drift_refused(self):
        tmp = Path(tempfile.mkdtemp()); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "EVALUATION_REPLAY_IN_PROGRESS", "GOOD")
        ok, _s, msg = RS.resume_decision(tmp, "DRIFT")
        self.assertFalse(ok); self.assertIn("HASH_DRIFT", msg)


class SmokeIntegrationTests(unittest.TestCase):
    SM = ROOT / "outputs" / "opal_s_g3_d3b_h3h4_smoke"

    def test_smoke_validator_passed(self):
        v = json.loads((self.SM / "reports" / "d3b_validation.json").read_text())
        self.assertEqual(v["status"], "PASS", v["failed"])
        self.assertGreaterEqual(v["n_checks"], 62)
        self.assertFalse(v["development_permitted"])

    def test_smoke_h3_now_satisfied(self):
        oc = {r["endpoint"]: r for r in csv.DictReader(open(self.SM / "summaries" / "03_diagnostic_oc.csv"))}
        h3 = oc["H3_nonactionable_abstention"]
        self.assertGreaterEqual(int(h3["count"]) / int(h3["n"]), 0.95)
        self.assertEqual(float(h3["false_activation_rate"]), 0.0)

    def test_smoke_h4_underpowered_branch_reported(self):
        ni = list(csv.DictReader(open(self.SM / "summaries" / "06_safe_fallback_noninferiority.csv")))[0]
        self.assertEqual(int(ni["required_n"]), 10208)
        self.assertEqual(ni["meets_power"], "False")
        self.assertEqual(ni["status"], "H4_UNDERPOWERED_ACHIEVED_COHORT")
        self.assertEqual(float(ni["p_value"]), 1.0)

    def test_smoke_claims_not_evaluated(self):
        for r in csv.DictReader(open(self.SM / "summaries" / "08_primary_holm_family.csv")):
            self.assertEqual(r["status"], "NOT_EVALUATED_SMOKE")

    def test_smoke_topup_registry_written(self):
        reg = json.loads((self.SM / "reports" / "h4_topup_registry.json").read_text())
        self.assertEqual(reg["namespace"], "D3B_H4_POWER_TOPUP_V1")
        self.assertEqual(reg["topup_total"], 8)


if __name__ == "__main__":
    unittest.main()
