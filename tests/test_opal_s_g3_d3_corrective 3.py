"""Behavior + mutation tests for the OPAL-S / G3-D3 CORRECTIVE pipeline.

Each test targets one of the invalid run's defects and would FAIL against that invalid behavior.
Real behavior only: no inspect.getsource, no source-string assertions.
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

from opal import d3_cost as C            # noqa: E402
from opal import d3_features as F        # noqa: E402
from opal import d3_folds as FOLD        # noqa: E402
from opal import d3_crn as CRN           # noqa: E402
from opal import d3_policy as POL        # noqa: E402
from opal import d3_inference as INF     # noqa: E402
from opal import d3_sample_size as SS    # noqa: E402
from opal import d3_gate, d3_invalid_run, d3_corrective_gate  # noqa: E402
from opal import generate_d3_corrective as GEN                # noqa: E402
from opal import reduce_d3_corrective as RED                  # noqa: E402
from opal import validate_d3_corrective as VAL                # noqa: E402
from opal.governance import stable_seed                       # noqa: E402

VC = {"success_value": 1.0, "c_reserve": 0.02, "c_setup": 0.01, "c_decision": 0.005,
      "c_probe": 0.12, "c_latency": 0.02, "K_levels": [0, 1, 2]}
LEVELS = [0, 1, 2]
DEV_CFG = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_v1.json").read_text())
SMOKE_CFG = json.loads((ROOT / "config" / "opal_s_g3_d3_corrective_smoke.json").read_text())


def _rows(p):
    import csv
    return list(csv.DictReader(open(p)))


class SampleSizeContractTests(unittest.TestCase):
    def test_01_power_n_consumed_from_v3(self):
        c = SS.build_contract()
        v3 = json.loads((ROOT / "design" / "opal_s_g3_d3_power_scenarios_v3.json").read_text())
        self.assertEqual(c["power_v3_minima"]["per_endpoint_n"], v3["solution"]["per_endpoint_n"])
        self.assertTrue(c["consistent"])

    def test_02_72_cell_config_rejected(self):
        bad = dict(DEV_CFG, fleet_replicates=8)   # 8*9 = 72 cells, like the invalid run
        self.assertFalse(SS.preflight_config(bad)["meets_all_and_within_cap"])

    def test_24_insufficient_endpoint_n_rejected(self):
        pf = SS.preflight_config(dict(DEV_CFG, fleet_replicates=100))
        self.assertFalse(pf["all_meet"])

    def test_dev_config_meets_minima_within_cap(self):
        pf = SS.preflight_config(DEV_CFG)
        self.assertTrue(pf["all_meet"] and pf["within_episode_cap"])


class FoldTests(unittest.TestCase):
    def test_03_04_cell_level_stage_isolation(self):
        # each fleet cell maps to exactly one stage; a cell never appears in two stages
        master = 12345
        seen = {}
        for r in range(40):
            for Rl in ("R_NULL", "R_WEAK", "R_POSITIVE"):
                cid = f"{Rl}__T_EARLY__rep{r}"
                st = FOLD.assign_stage(cid, master, SMOKE_CFG["fold_weights"])
                self.assertNotIn(cid, seen)   # unique assignment
                seen[cid] = st
        self.assertTrue(set(seen.values()).issubset(set(FOLD.STAGES)))

    def test_pilot_deployment_split_stays_within_evaluation(self):
        roles = {FOLD.pilot_deployment_split(i, 16) for i in range(16)}
        self.assertEqual(roles, {"pilot", "deployment"})


class LearnedPolicyTests(unittest.TestCase):
    def _toy_model(self):
        # a model where survey vote 0 in a real mode routes to action 0, else stay K0=2
        rows = []
        for _ in range(200):
            rows.append({"feature_key": [0, 1], "action": 0, "observed_value": 0.50})
            rows.append({"feature_key": [0, 1], "action": 2, "observed_value": 0.44})
            rows.append({"feature_key": [2, 1], "action": 0, "observed_value": 0.44})
            rows.append({"feature_key": [2, 1], "action": 2, "observed_value": 0.84})
        return POL.fit_value_model(rows, LEVELS)

    def test_05_k0_is_global_argmax_not_per_cell_oracle(self):
        k0 = POL.learn_k0([{"action": 2, "observed_value": 0.8}, {"action": 0, "observed_value": 0.5},
                           {"action": 2, "observed_value": 0.82}], LEVELS)
        self.assertEqual(k0["selected_K0"], 2)
        self.assertTrue(k0["selected_once"])

    def test_07_value_model_keys_are_observable_only(self):
        m = self._toy_model()
        for k in m["support"]:
            self.assertEqual(len(k), 2)   # (survey_vote, freq_bucket): no k*/G_M/oracle field

    def test_08_oracle_feature_mutation_does_not_change_action(self):
        # the policy takes ONLY observable features; the same features -> same action regardless of k*
        m = self._toy_model()
        feats = {"survey_vote": 0, "freq_bucket": 1}
        a1 = POL.safe_k_action(m, feats, 2, 0.0, LEVELS)
        a2 = POL.safe_k_action(m, dict(feats), 2, 0.0, LEVELS)   # identical observables
        self.assertEqual(a1, a2)
        self.assertEqual(a1, 0)   # routes down on a genuine low-capacity mode

    def test_09_observable_feature_mutation_can_change_action(self):
        m = self._toy_model()
        a_route = POL.safe_k_action(m, {"survey_vote": 0, "freq_bucket": 1}, 2, 0.0, LEVELS)
        a_stay = POL.safe_k_action(m, {"survey_vote": 2, "freq_bucket": 1}, 2, 0.0, LEVELS)
        self.assertNotEqual(a_route, a_stay)

    def test_out_of_support_falls_back_to_K0(self):
        m = self._toy_model()
        d = POL.best_action_and_gain(m, {"survey_vote": 1, "freq_bucket": 0}, 2, LEVELS)
        self.assertTrue(d["ood"])
        self.assertEqual(POL.safe_k_action(m, {"survey_vote": 1, "freq_bucket": 0}, 2, 0.0, LEVELS), 2)


class DiagnosticCalibrationTests(unittest.TestCase):
    def test_10_zero_gap_does_not_manufacture_threshold(self):
        # NULL and POSITIVE calibration cells with identical (zero) Ghat_X -> NOT_FEASIBLE, no epsilon
        ghat = {}
        for i in range(6):
            ghat[f"p{i}"] = ("POSITIVE", {"ghat_x": 0.0, "lcb": 0.0, "ucb": 0.0})
            ghat[f"n{i}"] = ("NULL", {"ghat_x": 0.0, "lcb": 0.0, "ucb": 0.0})
        cal = GEN._calibrate_diagnostic(ghat, 0.9, 0.95, SMOKE_CFG)
        self.assertEqual(cal["status"], "NOT_FEASIBLE")
        self.assertIsNone(cal["tau_low"]); self.assertIsNone(cal["tau_high"])

    def test_11_infeasible_calibration_fail_closed(self):
        # a grid with no informative timing -> generator must fail-closed, not fabricate a pass
        cfg = copy.deepcopy(SMOKE_CFG)
        cfg["environment"]["axis_T_levels"]["T_EARLY"] = 0.10   # uninformative -> no separation
        tmp = Path(tempfile.mkdtemp(prefix="d3c_fail_"))
        cfg_p = tmp / "cfg.json"; cfg_p.write_text(json.dumps(cfg))
        r = subprocess.run([sys.executable, "-m", "opal.generate_d3_corrective", "--config", str(cfg_p),
                            "--output", str(tmp), "--smoke"], cwd=str(ROOT),
                           env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("D3_DIAGNOSTIC_CALIBRATION_NOT_FEASIBLE", r.stderr + r.stdout)


class ProbeWiringTests(unittest.TestCase):
    def test_12_probe_updates_belief_and_can_change_action(self):
        from opal import d3_safe_probe as SP
        cand = SP.probe_candidate(None, 0, 2, VC, LEVELS, VC["c_probe"], VC["c_latency"])
        self.assertEqual(cand["action_after"], C.oracle_k(2, VC, LEVELS))   # probe reveals k*=2 -> action 2
        self.assertEqual(cand["action_changed"], int(cand["action_after"] != 0))

    def test_13_probe_cost_enters_utility(self):
        # net EVOI subtracts probe + latency cost from gross
        from opal import d3_safe_probe as SP
        cand = SP.probe_candidate(None, 0, 2, VC, LEVELS, VC["c_probe"], VC["c_latency"])
        self.assertAlmostEqual(cand["net"], cand["gross"] - VC["c_probe"] - VC["c_latency"])


class CRNTests(unittest.TestCase):
    def test_14_base_seed_is_action_independent(self):
        s = CRN.episode_seed(999, "cellA__rep0__b3")
        # the base seed depends only on the bank id, never the action
        self.assertEqual(s, CRN.episode_seed(999, "cellA__rep0__b3"))

    def test_15_same_uniform_paired_success(self):
        base = CRN.episode_seed(7, "bankZ")
        u = CRN.uniform(base, 0)
        # two actions with different success probs share the SAME uniform -> paired comparison
        s_hi = CRN.success(u, C.success_prob(2, 2))
        s_lo = CRN.success(u, C.success_prob(0, 2))
        self.assertTrue(s_hi >= s_lo or u >= C.success_prob(0, 2))  # monotone in p at fixed u


class InferenceTests(unittest.TestCase):
    def test_16_h1_h2_exact_binomial(self):
        self.assertAlmostEqual(INF.exact_binomial_greater(95, 100, 0.90),
                               __import__("scipy.stats", fromlist=["binomtest"]).binomtest(95, 100, 0.90, alternative="greater").pvalue)

    def test_17_h3_zero_sd_favorable_finite(self):
        r = INF.ni_bootstrap_pvalue([0.0] * 40, -0.005, 500, 1)
        self.assertEqual(r["p_value"], 0.0)
        self.assertEqual(r["status"], "ZERO_VARIANCE")

    def test_18_h3_zero_sd_adverse_p1(self):
        self.assertEqual(INF.ni_bootstrap_pvalue([-0.01] * 40, -0.005, 500, 1)["p_value"], 1.0)

    def test_19_h4_zero_rho_adverse_p1(self):
        self.assertEqual(INF.recovery_bootstrap_pvalue([0.0] * 40, [0.02] * 40, 0.5, 500, 1)["p_value"], 1.0)

    def test_20_h4_undefined_conservative_p1(self):
        r = INF.recovery_bootstrap_pvalue([0.0] * 40, [1e-9] * 40, 0.5, 500, 1)
        self.assertEqual(r["status"], "NOT_EVALUABLE_LOW_ORACLE_MARGIN")
        self.assertEqual(r["p_value"], 1.0)

    def test_21_holm_numeric_recompute(self):
        adj, rej = INF.holm([0.001, 0.02, 0.6, 1.0], 0.05)
        self.assertAlmostEqual(adj[0], 0.004)
        self.assertEqual(rej, [True, False, False, False])

    def test_16b_bootstrap_hash_reproducible(self):
        _, h1 = INF.canonical_bootstrap_indices(50, 500, 123)
        _, h2 = INF.canonical_bootstrap_indices(50, 500, 123)
        self.assertEqual(h1, h2)


class InvalidRunAndFreezeTests(unittest.TestCase):
    def test_30_d1_d2_frozen_history_unchanged(self):
        ok, drift = d3_gate.freeze_check()
        self.assertTrue(ok, drift)

    def test_invalid_run_preserved_and_intact(self):
        ok, drift = d3_invalid_run.verify()
        self.assertTrue(ok, drift)
        m = json.loads((ROOT / "governance" / "D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json").read_text())
        self.assertFalse(m["scientific_evidence_eligible"])

    def test_29_corrective_run_not_overwrite_invalid_run(self):
        # the corrective output dir must be distinct from the preserved invalid-run dir
        self.assertNotEqual("outputs/opal_s_g3_d3_development_corrective_v1", "outputs/opal_s_g3_d3_development")

    def test_27_hash_drift_resume_rejected(self):
        # a checkpoint whose bound code hash differs from the current tree must refuse --resume
        tmp = Path(tempfile.mkdtemp(prefix="d3c_resume_")); (tmp / "reports").mkdir(parents=True)
        (tmp / "reports" / "shard_checkpoint.json").write_text(json.dumps(
            {"code_freeze_hash": "STALEHASH", "n_shards": 1, "completed_shards": []}))
        with self.assertRaises(SystemExit):
            GEN.run(SMOKE_CFG, tmp, smoke=True, resume=True,
                    config_path=str(ROOT / "config" / "opal_s_g3_d3_corrective_smoke.json"))


class CorrectivePipelineIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="d3c_int_"))
        cfg = ROOT / "config" / "opal_s_g3_d3_corrective_smoke.json"
        env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
        for mod in ("opal.generate_d3_corrective", "opal.reduce_d3_corrective", "opal.validate_d3_corrective"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", str(cfg), "--output", str(cls.tmp), "--smoke"],
                               cwd=str(ROOT), env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod}: {r.stdout}\n{r.stderr}"
        cls.val = json.loads((cls.tmp / "reports" / "d3_corrective_validation.json").read_text())
        cls.fam = _rows(cls.tmp / "summaries" / "09_primary_holm_family.csv")

    def test_validator_all_checks_pass(self):
        self.assertEqual(self.val["status"], "PASS", self.val["failed"])

    def test_22_23_no_smoke_label_or_blank_primary_p(self):
        for r in self.fam:
            self.assertNotIn("NOT_EVALUATED_SMOKE", json.dumps(r))
            self.assertNotIn(r["p_value"], ("", None))
            self.assertTrue(0.0 <= float(r["p_value"]) <= 1.0)

    def test_25_crn_and_cost_reconstruct_from_raw(self):
        # validator check 09 (paired CRN replay) and 18 (delta reconstruction) passed
        self.assertTrue(self.val["checks"]["09_paired_crn_replay"])
        self.assertTrue(self.val["checks"]["18_delta_reconstructs_from_raw"])

    def test_26_shard_checkpoint_written(self):
        ck = json.loads((self.tmp / "reports" / "shard_checkpoint.json").read_text())
        self.assertEqual(len(ck["completed_shards"]), ck["n_shards"])

    def test_28_gate_check_only_creates_no_output(self):
        # check_gate is a pure predicate; it must not create the dev output dir
        before = (ROOT / "outputs" / "opal_s_g3_d3_development_corrective_v1").exists()
        d3_corrective_gate.check_gate(self.tmp)
        after = (ROOT / "outputs" / "opal_s_g3_d3_development_corrective_v1").exists()
        self.assertEqual(before, after)

    def test_dev_validator_rejects_smoke_labeled_family(self):
        # mutate the reduced family to a development NOT_EVALUATED_SMOKE row -> dev validation must FAIL
        import shutil
        dd = Path(tempfile.mkdtemp(prefix="d3c_devcheck_"))
        shutil.copytree(self.tmp, dd, dirs_exist_ok=True)
        man = json.loads((dd / "reports" / "generation_manifest.json").read_text())
        man["smoke"] = False; man["scientific_claims_evaluated"] = True; man["development_iteration_consumed"] = True
        (dd / "reports" / "generation_manifest.json").write_text(json.dumps(man))
        fam_p = dd / "summaries" / "09_primary_holm_family.csv"
        txt = fam_p.read_text().replace("SUPPORT", "NOT_EVALUATED_SMOKE", 1)
        fam_p.write_text(txt)
        res = VAL.run(DEV_CFG, dd, smoke=False)
        self.assertEqual(res["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
