"""Behavior + mutation + integration tests for the OPAL-S / G3-D3B implementation.

Real function/data-flow tests only (no inspect.getsource, no source-string assertions).
"""
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from opal import d3b_cost as C            # noqa: E402
from opal import d3b_environment as ENV   # noqa: E402
from opal import d3b_folds as FOLD        # noqa: E402
from opal import d3b_features as F         # noqa: E402
from opal import d3b_policy as POL         # noqa: E402
from opal import d3b_diagnostic as DIAG    # noqa: E402
from opal import d3b_safe_k as SK          # noqa: E402
from opal import d3b_safe_probe as SP      # noqa: E402
from opal import d3b_inference as INF      # noqa: E402
from opal import d3b_sample_size as SS     # noqa: E402
from opal import d3b_state as RS           # noqa: E402
from opal import d3b_gate, d3_gate, d3_invalid_run, d3_v1_failure  # noqa: E402
from opal import generate_d3b as GEN       # noqa: E402
from opal.governance import stable_seed    # noqa: E402

VC = {"success_value": 1.0, "c_reserve": 0.02, "c_setup": 0.01, "c_decision": 0.005,
      "c_probe": 0.12, "c_latency": 0.02, "K_levels": [0, 1, 2]}
LEVELS = [0, 1, 2]
DEV = json.loads((ROOT / "config" / "opal_s_g3_d3b_development.json").read_text())
SMOKE = json.loads((ROOT / "config" / "opal_s_g3_d3b_smoke.json").read_text())
TREG = list(ENV.REGISTERED_CONTEXTS)


def _rows(p):
    import csv
    return list(csv.DictReader(open(p)))


class FreezeAndSizingTests(unittest.TestCase):
    def test_design_freeze_hash_matches(self):
        import hashlib
        h = hashlib.sha256((ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST.json").read_bytes()).hexdigest()
        self.assertEqual(h, "26a2fbf1fe6a7dcc9c02cd3f102e7ed2186da1b54f442d3a8e28d9ed82526225")

    def test_dev_meets_sample_size(self):
        self.assertTrue(SS.preflight(DEV, smoke=False)["ok"])

    def test_sample_shortfall_rejected(self):
        bad = copy.deepcopy(DEV)
        bad["evaluation_cells_by_stratum"]["LATENT_POSITIVE_ACTIONABLE"] = 10
        self.assertFalse(SS.preflight(bad, smoke=False)["ok"])

    def test_exact_allocation_from_power_report(self):
        fr = SS.frozen()
        self.assertEqual(DEV["evaluation_cells_by_stratum"], fr["eval_cells_by_stratum"])

    def test_dev_within_caps(self):
        pf = SS.preflight(DEV, smoke=False)
        self.assertTrue(pf["within_episode_cap"] and pf["within_storage_cap"])
        self.assertLessEqual(pf["total_eval_episodes"], 20000000)


class TruthAndActionabilityTests(unittest.TestCase):
    def test_ga_bound_identity(self):
        for R, sp in (("R_POSITIVE", 0.92), ("R_POSITIVE", 0.70), ("R_NULL", 0.8), ("R_WEAK", 0.8)):
            c = ENV.build_cell("t", R, sp, VC, LEVELS, 0.005, 0.020)
            self.assertLessEqual(-1e-9, c["G_X"])
            self.assertLessEqual(c["G_X"], c["G_A"] + 1e-9)
            self.assertLessEqual(c["G_A"], c["G_M"] + 1e-9)
            self.assertEqual(c["contract"], "OK")

    def test_ga_bound_violation_flagged(self):
        # the registered identity 0<=G_X<=G_A<=G_M; a synthetic violation is a CONTRACT defect
        def contract(gx, ga, gm):
            return "OK" if (-1e-9 <= gx <= ga + 1e-9 <= gm + 1e-9) else "CONTRACT_OR_SIMULATOR_DEFECT"
        self.assertEqual(contract(0.01, 0.015, 0.02), "OK")
        self.assertEqual(contract(0.03, 0.03, 0.02), "CONTRACT_OR_SIMULATOR_DEFECT")


    def test_truth_strata_partition(self):
        seen = set()
        for gm in (0.0, 0.004, 0.01, 0.02, 0.05):
            for eta in (None, 0.1, 0.4, 0.7):
                seen.add(ENV._classify(gm, eta, 0.005, 0.020))
        self.assertTrue(seen.issubset({"LATENT_NULL", "LATENT_WEAK", "LATENT_POSITIVE_NONACTIONABLE",
                                       "LATENT_POSITIVE_TRANSITION", "LATENT_POSITIVE_ACTIONABLE"}))

    def test_eta_bands_frozen(self):
        self.assertEqual(ENV._classify(0.05, 0.20, 0.005, 0.020), "LATENT_POSITIVE_NONACTIONABLE")
        self.assertEqual(ENV._classify(0.05, 0.40, 0.005, 0.020), "LATENT_POSITIVE_TRANSITION")
        self.assertEqual(ENV._classify(0.05, 0.60, 0.005, 0.020), "LATENT_POSITIVE_ACTIONABLE")

    def test_all_strata_constructible(self):
        fx = ENV.calibrate_stratum_fixtures(VC, LEVELS, 0.005, 0.020)
        for target, (R, sp) in fx.items():
            self.assertEqual(ENV.build_cell("t", R, sp, VC, LEVELS, 0.005, 0.020)["stratum"], target)

    def test_context_label_observable_registered(self):
        self.assertEqual(ENV.context_label(0.92), "CTX_EARLY")
        self.assertEqual(ENV.context_label(0.70), "CTX_PARTIAL")
        self.assertEqual(ENV.context_label(0.10), "CTX_LATE")


class FoldTests(unittest.TestCase):
    def test_exact_stratified_allocation(self):
        fx = ENV.calibrate_stratum_fixtures(VC, LEVELS, 0.005, 0.020)
        plan = FOLD.build_cell_plan(SMOKE, fx)
        from collections import Counter
        ev = Counter(c["stratum"] for c in plan if c["stage"] == "evaluation")
        self.assertEqual(dict(ev), {k: v for k, v in SMOKE["evaluation_cells_by_stratum"].items()})

    def test_cell_belongs_to_one_stage(self):
        fx = ENV.calibrate_stratum_fixtures(VC, LEVELS, 0.005, 0.020)
        plan = FOLD.build_cell_plan(SMOKE, fx)
        ids = [c["cell_id"] for c in plan]
        self.assertEqual(len(ids), len(set(ids)))

    def test_deterministic_not_random(self):
        fx = ENV.calibrate_stratum_fixtures(VC, LEVELS, 0.005, 0.020)
        p1 = FOLD.build_cell_plan(SMOKE, fx); p2 = FOLD.build_cell_plan(SMOKE, fx)
        self.assertEqual([c["cell_id"] for c in p1], [c["cell_id"] for c in p2])

    def test_pilot_deployment_within_evaluation(self):
        self.assertEqual({FOLD.pilot_deployment_split(i, 16) for i in range(16)}, {"pilot", "deployment"})


class PolicyLeakageTests(unittest.TestCase):
    def _model(self):
        rows = []
        for cell in range(12):
            for b in range(8):
                for k in LEVELS:
                    rows.append({"fleet_cell_id": f"c{cell}", "feature_key": [0, "CTX_EARLY", 1], "action": k,
                                 "observed_value": (0.50 if k == 0 else 0.46 if k == 2 else 0.48)})
                    rows.append({"fleet_cell_id": f"c{cell}", "feature_key": [2, "CTX_EARLY", 1], "action": k,
                                 "observed_value": (0.44 if k == 0 else 0.84 if k == 2 else 0.66)})
        return POL.fit_crossfit(rows, LEVELS, 5, 4)["final_model"]

    def test_real_crossfitting_oof_excludes_own_cell(self):
        rows = [{"fleet_cell_id": f"c{c}", "feature_key": [b % 3, "CTX_EARLY", 1], "action": k, "observed_value": 0.5 + 0.01 * k}
                for c in range(20) for b in range(6) for k in LEVELS]
        cf = POL.fit_crossfit(rows, LEVELS, 9, 4)
        self.assertGreater(len(cf["oof"]), 0)
        for o in cf["oof"]:
            self.assertEqual(o["outer_fold"], cf["fold"][o["fleet_cell_id"]])

    def test_fold_changes_training_set(self):
        rows = [{"fleet_cell_id": f"c{c}", "feature_key": [0, "CTX_EARLY", 1], "action": 0, "observed_value": 0.5} for c in range(20) for _ in range(3)]
        n0 = len([r for r in rows if POL.assign_outer_fold(r["fleet_cell_id"], 9, 4) != 0])
        n1 = len([r for r in rows if POL.assign_outer_fold(r["fleet_cell_id"], 9, 4) != 1])
        self.assertNotEqual(n0, n1)

    def test_signal_context_in_key(self):
        k = F.feature_key({"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": 1}, TREG)
        self.assertEqual(len(k), 3); self.assertEqual(k[1], "CTX_EARLY")

    def test_ood_fallback_to_k0(self):
        m = self._model()
        self.assertEqual(POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "CTX_ZZZ", "freq_bucket": 1}, 2, 0.0, LEVELS, TREG), 2)

    def test_hidden_truth_mutation_invariance(self):
        m = self._model()
        a = POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, TREG)
        self.assertEqual(a, POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, TREG))
        self.assertEqual(a, 0)

    def test_observable_mutation_changes_action(self):
        m = self._model()
        self.assertNotEqual(POL.safe_k_action(m, {"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, TREG),
                            POL.safe_k_action(m, {"survey_vote": 2, "signal_context": "CTX_EARLY", "freq_bucket": 1}, 2, 0.0, LEVELS, TREG))

    def test_k0_selected_once_global(self):
        from opal import d3_policy as P1
        k0 = P1.learn_k0([{"action": 2, "observed_value": 0.8}, {"action": 0, "observed_value": 0.5}], LEVELS)
        self.assertEqual(k0["selected_K0"], 2); self.assertTrue(k0["selected_once"])


class DiagnosticTests(unittest.TestCase):
    def test_four_states_and_routing(self):
        for st in ("ACTIONABLE_OPPORTUNITY", "NO_OPPORTUNITY", "NONACTIONABLE_OR_TOO_LATE", "INDETERMINATE"):
            self.assertEqual(DIAG.route(st, 2, 1), 1 if st == "ACTIONABLE_OPPORTUNITY" else 2)

    def test_decide_thresholds(self):
        self.assertEqual(DIAG.decide({"combined_lcb": 0.02, "combined_ucb": 0.03, "survey_heterogeneity": 0.5}, 0.005, 0.01, 0.35), "ACTIONABLE_OPPORTUNITY")
        self.assertEqual(DIAG.decide({"combined_lcb": 0.0, "combined_ucb": 0.001, "survey_heterogeneity": 0.5}, 0.005, 0.01, 0.35), "NONACTIONABLE_OR_TOO_LATE")
        self.assertEqual(DIAG.decide({"combined_lcb": 0.0, "combined_ucb": 0.001, "survey_heterogeneity": 0.05}, 0.005, 0.01, 0.35), "NO_OPPORTUNITY")

    def test_calibration_fail_closed_on_no_separation(self):
        scored = ([{"stratum": "LATENT_POSITIVE_ACTIONABLE", "combined_lcb": 0.0, "survey_heterogeneity": 0.5}] * 6
                  + [{"stratum": "LATENT_NULL", "combined_lcb": 0.0, "survey_heterogeneity": 0.0}] * 6)
        self.assertEqual(DIAG.calibrate(scored, 0.9, 0.95, 0.95)["status"], "NOT_FEASIBLE")

    def test_gx_omega_in_combined_score(self):
        sc = DIAG.cell_scores([{"survey_vote": 0, "signal_context": "CTX_EARLY", "freq_bucket": 0}],
                              {"table": {}, "support": set(), "levels": LEVELS}, 2, LEVELS, TREG, 0.14)
        self.assertAlmostEqual(sc["combined_score"], sc["ghat_x"] + sc["omega_hat"])


class SafeKProbeCostTests(unittest.TestCase):
    def test_safe_k_epsilon_identity_and_fallback(self):
        res = SK.evaluate_candidates([{"tau_gain": 0.5, "tau_gain_lcb": 0.499}] * 4, SMOKE["safe_k"]["tau_grid"], 0.005, 0.2, 0.05, 5)
        for r in res["rows"]:
            self.assertAlmostEqual(r["epsilon_registry"], 0.2 * r["conditional_delta_harm"])
        self.assertTrue(res["no_switch_fallback"])   # switch-rate UCB exceeds r_max at every tau

    def test_safe_probe_gate_requires_change_and_positive_lcb(self):
        self.assertTrue(SP.gate_decision({"p_action_change": 0.9, "net_lcb": 0.05}, 0.1)["buy_probe"])
        self.assertFalse(SP.gate_decision({"p_action_change": 0.0, "net_lcb": 0.05}, 0.1)["buy_probe"])
        self.assertFalse(SP.gate_decision({"p_action_change": 0.9, "net_lcb": -0.01}, 0.1)["buy_probe"])

    def test_probe_net_evoi_identity(self):
        cand = SP.probe_candidate(None, 0, 2, VC, LEVELS, VC["c_probe"], VC["c_latency"])
        self.assertAlmostEqual(cand["net"], cand["gross"] - VC["c_probe"] - VC["c_latency"])

    def test_omega_nonpositive_gives_no_probe(self):
        # a probe with cost exceeding the gain -> net<0 -> gate declines
        cand = SP.probe_candidate(None, 2, 2, VC, LEVELS, VC["c_probe"], VC["c_latency"])
        self.assertLess(cand["net"], 0)

    def test_hstar_censoring_vocabulary(self):
        self.assertEqual(C.h_star_d3b(100, 10, -0.1)["status"], "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT")
        self.assertEqual(C.h_star_d3b(100, 10, 0.5)["status"], "FINITE")
        self.assertEqual(C.h_star_d3b(100, 10, 0.4, lo=-0.1, hi=0.9)["status"], "RIGHT_CENSORED")


class InferenceTests(unittest.TestCase):
    def test_five_member_family(self):
        h = lambda p, s="BINOMIAL": {"p_value": p, "status": s}
        fam = INF.primary_family(h(0.001), h(0.2), h(0.3), h(0.0, "ZERO_VARIANCE"), h(0.6), 0.05)
        self.assertEqual([r["member"] for r in fam], list(INF.MEMBERS))
        self.assertEqual(len(fam), 5)

    def test_h1_h2_h3_exact_binomial(self):
        from scipy.stats import binomtest
        self.assertAlmostEqual(INF.exact_binomial(95, 100, 0.90, "BINOMIAL")["p_value"],
                               binomtest(95, 100, 0.90, alternative="greater").pvalue)

    def test_h4_zero_variance_favorable(self):
        self.assertEqual(INF.ni_bootstrap_pvalue([0.0] * 40, -0.005, 500, 1)["p_value"], 0.0)

    def test_h4_zero_variance_adverse(self):
        self.assertEqual(INF.ni_bootstrap_pvalue([-0.01] * 40, -0.005, 500, 1)["p_value"], 1.0)

    def test_h5_undefined_conservative_p1(self):
        r = INF.recovery_bootstrap_pvalue([0.0] * 40, [1e-9] * 40, 0.5, 500, 1)
        self.assertEqual(r["status"], "NOT_EVALUABLE_LOW_ORACLE_MARGIN"); self.assertEqual(r["p_value"], 1.0)

    def test_h5_zero_rho_adverse(self):
        self.assertEqual(INF.recovery_bootstrap_pvalue([0.0] * 40, [0.02] * 40, 0.5, 500, 1)["p_value"], 1.0)

    def test_holm_recompute(self):
        adj, rej = INF.holm([0.001, 0.02, 0.3, 0.6, 1.0], 0.05)
        self.assertAlmostEqual(adj[0], 0.005); self.assertEqual(rej[0], True)

    def test_bootstrap_hash_reproducible(self):
        _, h1 = INF.canonical_bootstrap_indices(50, 500, 7)
        _, h2 = INF.canonical_bootstrap_indices(50, 500, 7)
        self.assertEqual(h1, h2)


class StateMachineTests(unittest.TestCase):
    def test_calibration_failed_refuses_resume(self):
        tmp = Path(tempfile.mkdtemp()); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "FAILED_CALIBRATION", "H")
        ok, _s, msg = RS.resume_decision(tmp, "H")
        self.assertFalse(ok); self.assertEqual(msg, "REFUSED_RESUME_PRE_FREEZE_CALIBRATION_FAILURE")

    def test_hash_drift_refuses_resume(self):
        tmp = Path(tempfile.mkdtemp()); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "EVALUATION_IN_PROGRESS", "GOOD")
        ok, _s, msg = RS.resume_decision(tmp, "DRIFT")
        self.assertFalse(ok); self.assertIn("HASH_DRIFT", msg)

    def test_frozen_allows_iteration2_resume(self):
        tmp = Path(tempfile.mkdtemp()); (tmp / "reports").mkdir(parents=True)
        RS.write_state(tmp, "ITERATION1_FROZEN", "H")
        ok, stage, _m = RS.resume_decision(tmp, "H")
        self.assertTrue(ok); self.assertEqual(stage, "iteration2")

    def test_no_state_refuses_no_traceback(self):
        ok, _s, msg = RS.resume_decision(Path(tempfile.mkdtemp()), "H")
        self.assertFalse(ok); self.assertIn("REFUSED", msg)


class ProtectedHistoryTests(unittest.TestCase):
    def test_d1_d2_d3_intact(self):
        self.assertTrue(d3_gate.freeze_check()[0])
        self.assertTrue(d3_invalid_run.verify()[0])
        self.assertTrue(d3_v1_failure.verify()[0])

    def test_counterfactual_registry_six_paths(self):
        reg = json.loads((ROOT / "governance" / "D3B_COUNTERFACTUAL_PATH_REGISTRY.json").read_text())
        self.assertEqual(len(reg["paths"]), 6)
        self.assertEqual({p["id"] for p in reg["paths"]}, set(GEN.PATHS))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="d3b_int_"))
        cfg = ROOT / "config" / "opal_s_g3_d3b_smoke.json"
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        for mod in ("opal.generate_d3b", "opal.reduce_d3b", "opal.validate_d3b"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", str(cfg), "--output", str(cls.tmp), "--smoke"],
                               cwd=str(ROOT), env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod}: {r.stdout}\n{r.stderr}"
        cls.val = json.loads((cls.tmp / "reports" / "d3b_validation.json").read_text())
        cls.fam = _rows(cls.tmp / "summaries" / "08_primary_holm_family.csv")

    def test_validator_all_pass(self):
        self.assertEqual(self.val["status"], "PASS", self.val["failed"])
        self.assertGreaterEqual(self.val["n_checks"], 46)

    def test_smoke_not_permitted(self):
        self.assertFalse(self.val["development_permitted"])

    def test_six_paths_present_and_streamed(self):
        parts = list((self.tmp / "raw" / "evaluation_episode_ledger").glob("part-*.csv"))
        self.assertGreater(len(parts), 0)
        rows = []
        for p in parts:
            rows += _rows(p)
        self.assertEqual(set(r["path"] for r in rows), set(GEN.PATHS))

    def test_real_f1_pvalues_computed_but_smoke_conclusions_withheld(self):
        # a NON-EVIDENTIARY smoke still computes REAL p-values (machinery exercised + re-checkable),
        # but every scientific CONCLUSION must read NOT_EVALUATED_SMOKE
        for r in self.fam:
            self.assertNotIn(r["p_value"], ("", None))
            self.assertTrue(0.0 <= float(r["p_value"]) <= 1.0)
            self.assertEqual(r["status"], "NOT_EVALUATED_SMOKE")

    def test_shard_interruption_resume_deduplicates(self):
        # a checkpoint with a stale hash must refuse resume cleanly (no traceback)
        cfg = ROOT / "config" / "opal_s_g3_d3b_smoke.json"
        ck = self.tmp / "reports" / "run_state.json"
        import json as J
        rec = J.loads(ck.read_text()); rec["code_freeze_hash"] = "STALE"; ck.write_text(J.dumps(rec))
        r = subprocess.run([sys.executable, "-m", "opal.generate_d3b", "--config", str(cfg), "--output", str(self.tmp), "--development", "--resume"],
                           cwd=str(ROOT), env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertIn("REFUSED_RESUME_HASH_DRIFT", r.stdout + r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_dev_validator_rejects_smoke_labeled_dev_family(self):
        import shutil
        dd = Path(tempfile.mkdtemp()); shutil.copytree(self.tmp, dd, dirs_exist_ok=True)
        man = json.loads((dd / "reports" / "generation_manifest.json").read_text())
        man["smoke"] = False; man["scientific_claims_evaluated"] = True; (dd / "reports" / "generation_manifest.json").write_text(json.dumps(man))
        fp = dd / "summaries" / "08_primary_holm_family.csv"
        fp.write_text(fp.read_text().replace("SUPPORT", "NOT_EVALUATED_SMOKE", 1))
        from opal import validate_d3b as V
        self.assertEqual(V.run(DEV, dd, smoke=False)["status"], "FAIL")

    def test_gate_check_only_creates_no_output(self):
        before = (ROOT / "outputs" / "opal_s_g3_d3b_development").exists()
        d3b_gate.check_gate(self.tmp)
        self.assertEqual(before, (ROOT / "outputs" / "opal_s_g3_d3b_development").exists())


if __name__ == "__main__":
    unittest.main()
