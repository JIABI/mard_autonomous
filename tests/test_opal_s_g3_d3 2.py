"""Behavior tests for the OPAL-S / G3-D3 development pipeline.

These exercise REAL behavior: they call the actual value/environment/diagnostic/Safe-K/Safe-Probe
functions and run the generate -> reduce -> validate pipeline on temp dirs, asserting on computed
outputs. No test inspects source text (no inspect.getsource, no string-in-source assertions).
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from opal import d3_cost as C            # noqa: E402
from opal import d3_environment as ENV   # noqa: E402
from opal import d3_diagnostic as DIAG   # noqa: E402
from opal import d3_safe_k as SK         # noqa: E402
from opal import d3_safe_probe as SP     # noqa: E402
from opal import generate_d3, reduce_d3, validate_d3, d3_gate  # noqa: E402
from opal.governance import stable_seed  # noqa: E402

VC = {"success_value": 1.0, "c_reserve": 0.02, "c_setup": 0.01, "c_decision": 0.005,
      "c_probe": 0.12, "c_latency": 0.02, "K_levels": [0, 1, 2]}
LEVELS = [0, 1, 2]
SMOKE_CFG = json.loads((ROOT / "config" / "opal_s_g3_d3_smoke.json").read_text())


def _rows(p):
    import csv
    return list(csv.DictReader(open(p)))


class ValueModelTests(unittest.TestCase):
    def test_success_prob_formula_and_cap(self):
        self.assertAlmostEqual(C.success_prob(0, 2), 0.5)
        self.assertAlmostEqual(C.success_prob(1, 2), 0.7)
        self.assertAlmostEqual(C.success_prob(2, 2), 0.9)
        self.assertAlmostEqual(C.success_prob(2, 1), 0.7)   # min(k,k*) caps benefit
        self.assertLessEqual(C.success_prob(2, 2), 1.0)

    def test_oracle_k_matches_argmax_value(self):
        for kstar in (0, 1, 2):
            ok = C.oracle_k(kstar, VC, LEVELS)
            best = max(LEVELS, key=lambda k: C.value(k, kstar, VC))
            self.assertEqual(C.value(ok, kstar, VC), C.value(best, kstar, VC))
        self.assertEqual(C.oracle_k(0, VC, LEVELS), 0)   # over-reserving only costs
        self.assertEqual(C.oracle_k(2, VC, LEVELS), 2)

    def test_over_reserving_reduces_value(self):
        # beyond k* extra capacity strictly lowers operational utility
        self.assertLess(C.value(2, 0, VC), C.value(0, 0, VC))

    def test_best_fixed_k_is_argmax_mean(self):
        self.assertEqual(C.best_fixed_k([2, 2, 2, 2], VC, LEVELS), 2)
        self.assertEqual(C.best_fixed_k([0, 0, 0, 0], VC, LEVELS), 0)

    def test_episode_utility_consistency(self):
        # mean realised episode utility of always-success equals value at p=1 minus cost gap
        self.assertAlmostEqual(C.episode_utility(1, 2, VC), VC["success_value"] - C.op_cost(2, VC))
        self.assertAlmostEqual(C.episode_utility(0, 2, VC), -C.op_cost(2, VC))


class HStarTests(unittest.TestCase):
    def test_hstar_finite_positive_benefit(self):
        r = C.h_star(100.0, 10.0, 0.5)
        self.assertEqual(r["status"], "FINITE")
        self.assertAlmostEqual(r["h_star"], 110.0 / 0.5)

    def test_hstar_nonpositive_benefit_censored(self):
        self.assertEqual(C.h_star(100.0, 10.0, 0.0)["status"], "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT")
        self.assertEqual(C.h_star(100.0, 10.0, -0.3)["status"], "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT")

    def test_hstar_right_censored_when_ci_straddles_zero(self):
        r = C.h_star(100.0, 10.0, 0.4, lo=-0.1, hi=0.9)
        self.assertEqual(r["status"], "RIGHT_CENSORED")

    def test_lifecycle_subtracts_amortised_cost(self):
        self.assertAlmostEqual(C.lifecycle_utility(1.0, 500.0, 500.0, 1000), 1.0 - 1.0)


class EnvironmentStrataTests(unittest.TestCase):
    def _cfg_with_grid(self, r_levels, t_levels):
        cfg = copy.deepcopy(SMOKE_CFG)
        cfg["grid"] = {"R_levels": r_levels, "T_levels": t_levels}
        return cfg

    def test_strata_gm_bands_null_weak_positive(self):
        cfg = self._cfg_with_grid(["R_NULL", "R_WEAK", "R_POSITIVE"], ["T_PARTIAL"])
        reg = ENV.build_environment(cfg, stable_seed(123, "env"))
        by = {c["R_level"]: c for c in reg["cells"]}
        g0, g1 = cfg["environment"]["g0"], cfg["environment"]["g1"]
        self.assertLess(by["R_NULL"]["G_M"], g0)
        self.assertTrue(g0 <= by["R_WEAK"]["G_M"] < g1)
        self.assertGreaterEqual(by["R_POSITIVE"]["G_M"], g1)
        self.assertEqual(by["R_NULL"]["stratum"], "NULL")
        self.assertEqual(by["R_WEAK"]["stratum"], "WEAK")
        self.assertEqual(by["R_POSITIVE"]["stratum"], "POSITIVE")

    def test_gm_ordering_strict(self):
        cfg = self._cfg_with_grid(["R_NULL", "R_WEAK", "R_POSITIVE"], ["T_PARTIAL"])
        reg = ENV.build_environment(cfg, stable_seed(7, "env"))
        by = {c["R_level"]: c["G_M"] for c in reg["cells"]}
        self.assertLess(by["R_NULL"], by["R_WEAK"])
        self.assertLess(by["R_WEAK"], by["R_POSITIVE"])

    def test_gx_nonnegative_and_scales_with_signal(self):
        # AXIS-T: higher signal_p reveals k* more often -> larger observable routing gain G_X
        cfg = self._cfg_with_grid(["R_POSITIVE"], ["T_LATE", "T_EARLY"])
        reg = ENV.build_environment(cfg, stable_seed(11, "env"))
        by = {c["T_level"]: c for c in reg["cells"]}
        self.assertGreaterEqual(by["T_LATE"]["G_X"], -1e-9)
        self.assertGreaterEqual(by["T_EARLY"]["G_X"], by["T_LATE"]["G_X"] - 1e-9)

    def test_environment_deterministic_same_seed(self):
        cfg = self._cfg_with_grid(["R_POSITIVE"], ["T_PARTIAL"])
        a = ENV.build_environment(cfg, stable_seed(5, "env"))["cells"][0]
        b = ENV.build_environment(cfg, stable_seed(5, "env"))["cells"][0]
        self.assertEqual(a["G_M"], b["G_M"]); self.assertEqual(a["kstars"], b["kstars"])

    def test_truth_has_no_policy_fields(self):
        cfg = self._cfg_with_grid(["R_NULL"], ["T_PARTIAL"])
        cell = ENV.build_environment(cfg, stable_seed(1, "env"))["cells"][0]
        self.assertFalse(any("opal" in k.lower() or "policy" in k.lower() for k in cell))


class DiagnosticTests(unittest.TestCase):
    def test_estimate_gx_mean_and_band(self):
        est = DIAG.estimate_gx([0.1, 0.1, 0.1])
        self.assertAlmostEqual(est["ghat_x"], 0.1)
        self.assertLessEqual(est["lcb"], est["ghat_x"])
        self.assertGreaterEqual(est["ucb"], est["ghat_x"])

    def test_decide_three_regimes(self):
        self.assertEqual(DIAG.decide({"lcb": 0.5, "ucb": 0.6}, 0.1, 0.2), "POSITIVE_OPPORTUNITY")
        self.assertEqual(DIAG.decide({"lcb": -0.1, "ucb": 0.05}, 0.1, 0.2), "NO_OPPORTUNITY")
        self.assertEqual(DIAG.decide({"lcb": 0.05, "ucb": 0.25}, 0.1, 0.2), "INDETERMINATE")

    def test_indeterminate_and_no_opportunity_route_to_K0(self):
        self.assertEqual(DIAG.route("INDETERMINATE", 1, 2), 1)
        self.assertEqual(DIAG.route("NO_OPPORTUNITY", 1, 2), 1)
        self.assertEqual(DIAG.route("POSITIVE_OPPORTUNITY", 1, 2), 2)

    def test_calibrate_thresholds_orders_band_between_strata(self):
        thr = DIAG.calibrate_thresholds(null_gx=[0.0, 0.01], positive_gx=[0.20, 0.25])
        self.assertLess(thr["tau_low"], thr["tau_high"])
        self.assertGreaterEqual(thr["tau_low"], thr["calibration_null_max_gx"])
        self.assertLessEqual(thr["tau_high"], thr["calibration_positive_min_gx"])

    def test_diagnostic_does_not_use_oracle_margin(self):
        # decide depends only on the observable estimate, never on a hidden G_M argument
        est = DIAG.estimate_gx([0.3, 0.3, 0.3])
        self.assertEqual(DIAG.decide(est, 0.1, 0.2), "POSITIVE_OPPORTUNITY")


class SafeKTests(unittest.TestCase):
    def _per_bank(self, gains):
        return [{"tau_gain": g, "tau_gain_lcb": g - 0.001} for g in gains]

    def test_epsilon_registry_identity(self):
        res = SK.evaluate_candidates(self._per_bank([-0.05, 0.2, 0.2, 0.2]),
                                     SMOKE_CFG["safe_k"]["tau_grid"], 0.005, 0.2, 0.05, 5)
        for r in res["rows"]:
            self.assertAlmostEqual(r["epsilon_registry"], 0.2 * r["conditional_delta_harm"])

    def test_simultaneous_band_widens_with_policy_class(self):
        wide = SK.evaluate_candidates(self._per_bank([0.1, 0.1, 0.1]), [0.0], 0.005, 0.2, 0.05, 16)
        narrow = SK.evaluate_candidates(self._per_bank([0.1, 0.1, 0.1]), [0.0], 0.005, 0.2, 0.05, 1)
        self.assertGreater(wide["simultaneity_factor"], narrow["simultaneity_factor"])
        # a wider simultaneity factor produces a lower (more conservative) cohort LCB
        self.assertLessEqual(wide["rows"][0]["cohort_value_lcb"], narrow["rows"][0]["cohort_value_lcb"] + 1e-12)

    def test_no_eligible_falls_back_to_no_switch(self):
        # large gains -> every tau switches the whole cohort -> switch-rate UCB (=1.0) exceeds
        # r_max=0.2 at every candidate -> no eligible candidate -> no-switch K0 fallback
        res = SK.evaluate_candidates(self._per_bank([0.5, 0.5, 0.5, 0.5]),
                                     SMOKE_CFG["safe_k"]["tau_grid"], 0.005, 0.2, 0.05, 5)
        self.assertFalse(any(r["eligible"] for r in res["rows"]))
        self.assertTrue(res["no_switch_fallback"])
        self.assertIsNone(res["selected_tau"])

    def test_switch_rate_ucb_never_exceeds_r_max_for_selection(self):
        res = SK.evaluate_candidates(self._per_bank([0.001] * 20), SMOKE_CFG["safe_k"]["tau_grid"],
                                     0.005, 0.2, 0.05, 5)
        for r in res["rows"]:
            if r["selected"]:
                self.assertLessEqual(r["switch_rate_ucb"], 0.2 + 1e-9)

    def test_tie_break_prefers_larger_tau(self):
        # identical cohort LCB across taus -> selection must be the largest tau
        res = SK.evaluate_candidates(self._per_bank([0.0, 0.0, 0.0]), [0.0, 0.001, 0.002],
                                     0.005, 0.2, 0.05, 3)
        if not res["no_switch_fallback"]:
            selected = [r["tau"] for r in res["rows"] if r["selected"]][0]
            eligible_taus = [r["tau"] for r in res["rows"] if r["eligible"]]
            best_lcb = max(r["cohort_value_lcb"] for r in res["rows"] if r["eligible"])
            tied = [r["tau"] for r in res["rows"] if r["eligible"] and abs(r["cohort_value_lcb"] - best_lcb) < 1e-12]
            self.assertEqual(selected, max(tied))
            self.assertIn(selected, eligible_taus)


class SafeProbeTests(unittest.TestCase):
    def test_exploration_assignment_deterministic_and_replays(self):
        a = SP.exploration_assignment("bankA", 0.5, 999, "iter2")
        b = SP.exploration_assignment("bankA", 0.5, 999, "iter2")
        self.assertEqual(a, b)

    def test_propensity_is_recorded_value(self):
        _, p = SP.exploration_assignment("bankX", 0.2, 3, "iter2")
        self.assertEqual(p, 0.2)
        self.assertGreater(p, 0.0)

    def test_probe_candidate_net_evoi_identity(self):
        cand = SP.probe_candidate(None, 1, 2, VC, LEVELS, VC["c_probe"], VC["c_latency"])
        self.assertAlmostEqual(cand["net"], cand["gross"] - cand["resource_cost"] - cand["latency_cost"])
        self.assertEqual(cand["action_after"], C.oracle_k(2, VC, LEVELS))

    def test_gate_requires_both_action_change_and_positive_lcb(self):
        buy = SP.gate_decision({"p_action_change": 0.9, "net_lcb": 0.05}, 0.1)
        no1 = SP.gate_decision({"p_action_change": 0.0, "net_lcb": 0.05}, 0.1)
        no2 = SP.gate_decision({"p_action_change": 0.9, "net_lcb": -0.01}, 0.1)
        self.assertTrue(buy["buy_probe"])
        self.assertFalse(no1["buy_probe"])
        self.assertFalse(no2["buy_probe"])


class PipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the SAME entry path the runner uses (module CLIs), so the manifest records
        # config_sha256 exactly as in production.
        import subprocess
        cls.tmp = tempfile.mkdtemp(prefix="d3_test_")
        cls.out = Path(cls.tmp)
        cfg = str(ROOT / "config" / "opal_s_g3_d3_smoke.json")
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        for mod in ("opal.generate_d3", "opal.reduce_d3", "opal.validate_d3"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", cfg, "--output", str(cls.out), "--smoke"],
                               cwd=str(ROOT), env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod} failed: {r.stdout}\n{r.stderr}"
        cls.val = json.loads((cls.out / "reports" / "d3_validation.json").read_text())

    def test_validator_all_checks_pass_in_smoke(self):
        self.assertEqual(self.val["status"], "PASS", self.val["failed"])
        self.assertEqual(self.val["n_failed"], 0)

    def test_smoke_permits_no_development(self):
        self.assertFalse(self.val["development_permitted"])
        man = json.loads((self.out / "reports" / "generation_manifest.json").read_text())
        self.assertFalse(man["scientific_claims_evaluated"])
        self.assertFalse(man["development_iteration_consumed"])

    def test_exactly_two_development_iterations(self):
        dil = _rows(self.out / "raw" / "development_iteration_ledger.csv")
        self.assertEqual({r["iteration"] for r in dil}, {"1", "2"})

    def test_fold_isolation_exploration_disjoint_from_evaluation(self):
        expl = {r["bank_id"] for r in _rows(self.out / "raw" / "probe_exploration_assignment.csv")}
        ev = {r["bank_id"] for r in _rows(self.out / "raw" / "evaluation_episode_ledger.csv")}
        self.assertTrue(expl.isdisjoint(ev))

    def test_probe_count_within_cap(self):
        it2 = json.loads((self.out / "reports" / "iteration2_manifest.json").read_text())
        self.assertLessEqual(it2["probe_count"], SMOKE_CFG["safe_probe"]["probe_count_cap"])

    def test_propensity_positive_and_geq_floor(self):
        floor = SMOKE_CFG["safe_probe"]["propensity_floor"]
        for r in _rows(self.out / "raw" / "probe_propensity_ledger.csv"):
            self.assertGreaterEqual(float(r["propensity"]), floor)
            self.assertGreater(float(r["propensity"]), 0.0)

    def test_smoke_conclusions_not_evaluated(self):
        holm = _rows(self.out / "summaries" / "09_primary_holm_family.csv")
        self.assertEqual({r["member"] for r in holm},
                         {"H1_sensitivity", "H2_safe_specificity", "H3_safe_fallback_NI", "H4_recovery_rho"})
        self.assertTrue(all(r["status"] == "NOT_EVALUATED_SMOKE" for r in holm))
        hs = _rows(self.out / "summaries" / "05_cost_aware_hstar.csv")
        self.assertTrue(all(r["status"] == "NOT_EVALUATED_SMOKE" for r in hs))

    def test_oc_binding_only_on_null_and_positive(self):
        oc = _rows(self.out / "summaries" / "02_diagnostic_operating_characteristics.csv")
        binding = {r["endpoint"]: r["stratum"] for r in oc if r["status"] == "NOT_EVALUATED_SMOKE"}
        self.assertEqual(binding.get("sensitivity"), "POSITIVE")
        self.assertEqual(binding.get("safe_routing_specificity"), "NULL")

    def test_rho_domain_gate_marks_low_margin(self):
        rho = _rows(self.out / "summaries" / "04_opportunity_recovery_rho.csv")
        g0 = SMOKE_CFG["environment"]["g0"]
        for r in rho:
            if r.get("G_M") not in ("", None) and float(r["G_M"]) <= g0:
                self.assertEqual(r["status"], "NOT_DEFINED_LOW_ORACLE_MARGIN")

    def test_integrity_identities_hold(self):
        integ = _rows(self.out / "summaries" / "11_integrity_checks.csv")
        for r in integ:
            self.assertEqual(r["ok"], "True", r["check"])

    def test_generate_refuses_smoke_flag_with_dev_config(self):
        # the CLI must refuse --smoke against a non-smoke config (guards evidentiary confusion)
        import subprocess
        dev_cfg = ROOT / "config" / "opal_s_g3_d3_development.json"
        r = subprocess.run([sys.executable, "-m", "opal.generate_d3", "--config", str(dev_cfg),
                            "--output", str(self.out / "should_not_exist"), "--smoke"],
                           cwd=str(ROOT), env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)


class GateAndFreezeTests(unittest.TestCase):
    def test_freeze_check_passes_on_frozen_files(self):
        ok, drift = d3_gate.freeze_check()
        self.assertTrue(ok, drift)

    def test_freeze_drift_detected_on_tamper(self):
        # temporarily corrupt a frozen file's mirror expectation by pointing at a wrong file hash
        orig = d3_gate.FROZEN
        try:
            d3_gate.FROZEN = dict(orig)
            d3_gate.FROZEN["governance/D3_DESIGN_FREEZE_MANIFEST.json::prereg_md"] = (
                "requirements.txt", "hashes", "prereg_md")   # wrong file -> hash mismatch
            ok, drift = d3_gate.freeze_check()
            self.assertFalse(ok)
            self.assertTrue(drift)
        finally:
            d3_gate.FROZEN = orig

    def test_write_readiness_refuses_when_smoke_not_pass(self):
        # a tampered validation report must not yield a readiness file
        tmp = Path(tempfile.mkdtemp(prefix="d3_gate_")); (tmp / "reports").mkdir()
        (tmp / "reports" / "d3_validation.json").write_text(json.dumps({"status": "FAIL", "smoke": True}))
        with self.assertRaises(SystemExit):
            d3_gate.write_readiness(tmp)


if __name__ == "__main__":
    unittest.main()
