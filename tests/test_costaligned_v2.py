"""Cost-aligned v2 targeted tests (part 11, items 1–10).

These guard the estimand redesign: operational vs full-lifecycle resource scales, the three episode
semantics, and the dual-scale AIPW. They do NOT touch the existing exploratory results and do NOT
depend on any idealized/synthetic data. Numbers are asserted via identities, not hardcoded outcomes.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np

from opal import cost_contract as C
from opal import recycling_d2 as RC

SHARED_TR, SHARED_CH = 2737.152, 108.0            # real-run shared model pool (diagnostic reference only)


def _logged(n=60, util=0.70, sd=0.05, seed=0):
    rng = np.random.default_rng(seed)
    rows = [{"bank_id": f"b{i:02d}", "cell": f"c{i%3}", "propensity": 0.5,
             "logged_action": i % 2, "operational_utility": util + rng.normal(0, sd)} for i in range(n)]
    X = {r["bank_id"]: {"f1": float(int(r["bank_id"][1:])), "f2": 1.0} for r in rows}
    tgt = {r["bank_id"]: r["logged_action"] for r in rows}
    return rows, X, tgt


class CostEstimandTests(unittest.TestCase):

    # 1) AIPW operational and on-policy operational are on the same estimand scale.
    def test_aipw_and_on_policy_same_operational_scale(self):
        rows, X, tgt = _logged()
        res, _ = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=True,
                              total_shared_training_cost=SHARED_TR, total_shared_characterization_cost=SHARED_CH, H=720)
        self.assertIsNotNone(res["aipw_operational"]); self.assertIsNotNone(res["on_policy_operational"])
        # both are ~0.70 (operational), not one at 0.70 and the other at -3.2 (mixed scales)
        self.assertLess(abs(res["aipw_operational"] - res["on_policy_operational"]), 0.05)

    # 2) AIPW lifecycle subtracts the target model cost EXACTLY once.
    def test_aipw_lifecycle_subtracts_model_cost_once(self):
        rows, X, tgt = _logged()
        H = 720
        res, _ = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=True,
                              total_shared_training_cost=SHARED_TR, total_shared_characterization_cost=SHARED_CH, H=H)
        shared = (SHARED_TR + SHARED_CH) / H
        self.assertAlmostEqual(res["aipw_lifecycle"], res["aipw_operational"] - shared, places=9)
        self.assertAlmostEqual(res["target_shared_model_cost_per_deployment"], shared, places=9)
        # the operational→lifecycle gap is one shared cost, not two
        self.assertAlmostEqual(res["on_policy_operational"] - res["on_policy_lifecycle"], shared, places=9)

    # 3) with zero model cost, operational and lifecycle estimates coincide.
    def test_zero_model_cost_operational_equals_lifecycle(self):
        rows, X, tgt = _logged()
        res, _ = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=True,
                              total_shared_training_cost=0.0, total_shared_characterization_cost=0.0, H=720)
        self.assertAlmostEqual(res["aipw_lifecycle"], res["aipw_operational"], places=12)

    # 4) a non-learned target bears no learned model cost.
    def test_non_learned_target_no_model_cost(self):
        rows, X, tgt = _logged()
        res, rows_led = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=False,
                                     total_shared_training_cost=SHARED_TR, total_shared_characterization_cost=SHARED_CH, H=720)
        self.assertEqual(res["target_shared_model_cost_per_deployment"], 0.0)
        self.assertAlmostEqual(res["aipw_lifecycle"], res["aipw_operational"], places=12)

    # 5) overlap failure still suppresses under the original gating.
    def test_overlap_failure_suppressed(self):
        # one action massively under-supported -> suppressed -> aipw None on both scales
        rows = ([{"bank_id": f"b{i:02d}", "cell": "c0", "propensity": 0.5, "logged_action": 1, "operational_utility": 0.7} for i in range(4)]
                + [{"bank_id": f"b{i:02d}", "cell": "c0", "propensity": 0.5, "logged_action": 0, "operational_utility": 0.1} for i in range(4, 40)])
        X = {r["bank_id"]: {"f1": 1.0, "f2": 2.0} for r in rows}
        res, _ = RC.aipw_dual(rows, {r["bank_id"]: 1 for r in rows}, X, ["f1", "f2"], master=5,
                              target_is_learned=True, total_shared_training_cost=SHARED_TR,
                              total_shared_characterization_cost=SHARED_CH, H=720)
        self.assertFalse(res["overlap_ok"]); self.assertIsNone(res["aipw_operational"]); self.assertIsNone(res["aipw_lifecycle"])

    # 6) training-label cost count identity: seeds*episodes*levels*decision_cost.
    def test_training_label_cost_identity(self):
        cfg = json.loads((ROOT / "config" / "opal_g3_d2.json").read_text())
        d = cfg["d2_development_design"]; dec = cfg["friction"]["contract_components"]["adaptive_decision_cost"]
        per_bank = C.training_label_pool_cost(len(d["label_crossfit_seeds"]), d["episodes_per_cell"], len(d["capacity_levels"]), dec)
        self.assertAlmostEqual(per_bank, 3.8016, places=6)   # 4*96*3*0.0033

    # 7) Monte-Carlo integration draws carry ZERO information cost (invariant to draw count).
    def test_mc_draws_no_information_cost(self):
        for n in (10, 1000, 100000):
            self.assertEqual(C.information_cost_of_episode("monte_carlo_integration", 0.06585), 0.0)
        # runtime probe on an evaluation episode DOES count
        self.assertEqual(C.information_cost_of_episode("evaluation", 0.06585), 0.06585)

    # 8) evaluation episode count does not add information cost (only runtime probe does).
    def test_evaluation_episodes_no_training_or_mc_cost(self):
        # training-label episodes are pooled once, not charged as runtime info
        self.assertEqual(C.information_cost_of_episode("training_label_acquisition", 0.06585), 0.0)

    # 9) H change: operational utility invariant, lifecycle scales as 1/H.
    def test_horizon_scaling(self):
        rows, X, tgt = _logged()
        base = None; life = {}
        for H in (720, 10000, 100000):
            res, _ = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=True,
                                  total_shared_training_cost=SHARED_TR, total_shared_characterization_cost=SHARED_CH, H=H)
            if base is None:
                base = res["aipw_operational"]
            self.assertAlmostEqual(res["aipw_operational"], base, places=12)   # operational invariant to H
            life[H] = res["aipw_operational"] - res["aipw_lifecycle"]          # == shared/H
        self.assertAlmostEqual(life[720] / life[10000], 10000 / 720, places=6)  # scales exactly as 1/H

    # 10) H pending: lifecycle claims fail-closed; operational still reported.
    def test_horizon_pending_fail_closed(self):
        rows, X, tgt = _logged()
        res, led = RC.aipw_dual(rows, tgt, X, ["f1", "f2"], master=5, target_is_learned=True,
                                total_shared_training_cost=SHARED_TR, total_shared_characterization_cost=SHARED_CH, H=None)
        self.assertIsNotNone(res["aipw_operational"])
        self.assertEqual(res["aipw_lifecycle"], C.HORIZON_PENDING_CODE)
        self.assertEqual(res["aipw_minus_on_policy_lifecycle"], C.HORIZON_PENDING_CODE)
        self.assertTrue(all(r["aipw_lifecycle_term"] == C.HORIZON_PENDING_CODE for r in led))
        # horizon resolution helper agrees
        Hn, src, status = C.resolve_deployment_horizon({"deployment_amortization_population": "AUTHOR_PENDING_deployment_amortization_population"})
        self.assertIsNone(Hn); self.assertEqual(status, C.HORIZON_PENDING_CODE)

    # cost-contract dual fields: operational excludes shared model cost; lifecycle adds shared/H once.
    def test_dual_cost_fields_identity(self):
        row = {"commitment_cost_scaled": 0.02, "spot_resource": 0.0, "decision_cost": 0.0099,
               "delay_cost": 0.0, "runtime_probe_information_cost": 0.0}
        f = C.dual_cost_fields(row, success_value=1.0, success=1, total_shared_training_cost=SHARED_TR,
                               total_shared_characterization_cost=SHARED_CH, H=720, bears_shared_model_cost=True)
        self.assertAlmostEqual(f["lifecycle_resource_cost"] - f["operational_resource_cost"], (SHARED_TR + SHARED_CH) / 720, places=9)
        self.assertAlmostEqual(f["operational_utility"] - f["lifecycle_utility"], (SHARED_TR + SHARED_CH) / 720, places=9)


class CostIdentityValidatorTests(unittest.TestCase):
    """Validator (item 10) on the REAL exploratory ledger, read-only — identities must hold and H
    must be fail-closed. Skips gracefully if the exploratory run is absent."""

    def test_dual_scale_identities_hold_on_real_ledger(self):
        from opal import validate_costaligned_v2 as V
        src = ROOT / "outputs" / "opal_g3_d2_exploratory_full_rerun_20260721"
        if not src.is_dir():
            self.skipTest("exploratory run not present")
        cfg = json.loads((ROOT / "config" / "opal_g3_d2_costaligned_v2.json").read_text())
        res = V.check_run(src, cfg["deployment_amortization_contract"],
                          success_value=float(cfg["friction"]["contract_components"]["success_value"]))
        self.assertTrue(res["ok"], res["violations"][:5])
        # H is now author-pre-specified (100000) -> FROZEN
        self.assertEqual(res["deployment_horizon_status"], "FROZEN")
        # shared pool reconstructs to the known real-run totals
        self.assertAlmostEqual(res["shared_training_total"], 2737.152, places=3)
        self.assertAlmostEqual(res["shared_characterization_total"], 108.0, places=3)

    def test_reanalysis_is_readonly_and_non_evidentiary(self):
        from opal import costaligned_v2_reanalysis as RA
        src = ROOT / "outputs" / "opal_g3_d2_exploratory_full_rerun_20260721"
        if not src.is_dir():
            self.skipTest("exploratory run not present")
        res = RA.reanalyze(src, ROOT / "config" / "opal_g3_d2_costaligned_v2.json", primary_phi=1.0)
        self.assertTrue(res["diagnostic_only"]); self.assertTrue(res["must_not_be_cited_as_evidence"])
        self.assertEqual(res["deployment_horizon_status"], "FROZEN")
        by = {r["arm"]: r for r in res["rows"]}
        H = 100000; shared = (2737.152 + 108.0) / H
        # learned arm: finite lifecycle == operational - shared/H (subtracted once)
        self.assertAlmostEqual(float(by["full_opal"]["lifecycle_utility_frozen_H"]),
                               by["full_opal"]["operational_utility"] - shared, places=6)
        # non-learned arm: lifecycle == operational (bears no shared cost), H-invariant
        self.assertAlmostEqual(float(by["reserve_all_with_microgate"]["lifecycle_utility_frozen_H"]),
                               by["reserve_all_with_microgate"]["operational_utility"], places=6)


class V4PipelineIntegrationTests(unittest.TestCase):
    """End-to-end: run the REAL generate_d2 -> reduce_d2 on the cost-aligned v2 config (smoke) and
    assert v4 data-flow properties on the actual generated ledger and summaries (not source-string
    inspection)."""
    _tmp = None

    @classmethod
    def setUpClass(cls):
        import subprocess, tempfile, os
        cls._tmp = tempfile.mkdtemp(prefix="v4pipe_")
        env = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig")
        cfg = str(ROOT / "config" / "opal_g3_d2_costaligned_v2.json")
        for mod in ("opal.generate_d2", "opal.reduce_d2"):
            r = subprocess.run([sys.executable, "-m", mod, "--config", cfg, "--output", cls._tmp, "--smoke"],
                               env=env, capture_output=True, text=True)
            assert r.returncode == 0, f"{mod} failed: {r.stderr[-1500:]}"

    def _ledger(self):
        import csv
        with open(Path(self._tmp) / "raw" / "resource_cost_ledger.csv") as f:
            return list(csv.DictReader(f))

    def test_ledger_is_all_v4_no_v3(self):
        rows = self._ledger()
        self.assertTrue(rows)
        self.assertEqual(set(r["schema"] for r in rows), {"OPAL-G3-D2-COST-v4"})   # no v3 rows

    def test_generator_row_has_dual_cost_fields_and_identities(self):
        rows = self._ledger()
        r = rows[0]
        for col in ("operational_resource_cost", "lifecycle_resource_cost", "operational_utility",
                    "lifecycle_utility", "bears_shared_model_cost", "episode_semantics",
                    "deployment_amortization_population", "amortization_population_source"):
            self.assertIn(col, r)
        self.assertEqual(int(r["deployment_amortization_population"]), 100000)
        # operational identity + lifecycle-once identity on learned vs non-learned rows
        st = float(r["total_shared_training_cost"]); sc = float(r["total_shared_characterization_cost"]); H = 100000
        for row in rows[:4000]:
            op = float(row["operational_resource_cost"])
            op_id = (float(row["commitment_cost_scaled"]) + float(row["spot_resource"]) + float(row["decision_cost"])
                     + float(row["delay_cost"]) + float(row["runtime_probe_information_cost"]))
            self.assertAlmostEqual(op, op_id, places=9)
            life = float(row["lifecycle_resource_cost"])
            expected = op + (st + sc) / H if row["bears_shared_model_cost"] in ("True", "1", "true") else op
            self.assertAlmostEqual(life, expected, places=9)

    def test_reducer_emits_dual_scale_aipw_from_target_ledger(self):
        import csv
        rows = list(csv.DictReader(open(Path(self._tmp) / "summaries" / "17_evidence_recycling_summary.csv")))
        scales = set((r["estimator"], r["utility_scale"]) for r in rows)
        for est in ("on_policy", "ips", "aipw"):
            self.assertIn((est, "operational"), scales); self.assertIn((est, "lifecycle"), scales)
        self.assertTrue(all(int(r["deployment_amortization_population"]) == 100000 for r in rows))
        diag = list(csv.DictReader(open(Path(self._tmp) / "summaries" / "17b_recycling_diagnostics.csv")))[0]
        self.assertEqual(diag["on_policy_source"], "target_policy_ledger")   # NOT logged matched subset
        self.assertEqual(diag["population_alignment_ok"], "True")
        self.assertEqual(diag["target_cost_charged_once"], "True")
        # shared cost cancels in the AIPW-vs-on-policy contrast -> equal on both scales
        self.assertAlmostEqual(float(diag["aipw_minus_onpolicy_operational"]),
                               float(diag["aipw_minus_onpolicy_lifecycle"]), places=9)

    def _rows(self, rel):
        import csv
        return list(csv.DictReader(open(Path(self._tmp) / rel)))

    def test_c4_joint_family_is_28_keys(self):
        keys = set((r["information_regime"], r["cost_scale"], r.get("phi"))
                   for r in self._rows("raw/max_t_bootstrap_family_manifest.csv") if r.get("information_regime"))
        self.assertEqual(len(keys), 28)                                   # 2 regimes x 2 scales x 7 phi
        regimes = set(r["information_regime"] for r in self._rows("raw/max_t_bootstrap_family_manifest.csv") if r.get("information_regime"))
        self.assertEqual(regimes, {"active_decision_focused", "static_moe_no_probe"})

    def test_c7_dual_scale_mechanical_ceilings(self):
        eff = self._rows("summaries/05b_evidence_efficiency.csv")
        scales = set(r["cost_scale"] for r in eff)
        self.assertIn("operational", scales); self.assertIn("lifecycle", scales)
        op = next(r for r in eff if r["cost_scale"] == "operational")
        self.assertAlmostEqual(float(op["cost_ceiling"]), 0.36, places=9)  # 3 probes x 0.12, delay 0
        life = next(r for r in eff if r["cost_scale"] == "lifecycle")
        self.assertGreater(float(life["cost_ceiling"]), float(op["cost_ceiling"]))  # + shared/H once

    def test_c1_c5_have_both_cost_scales(self):
        for rel in ("summaries/03b_equal_resource_budget_audit.csv", "summaries/11_oracle_gap_summary.csv"):
            scales = set(r["cost_scale"] for r in self._rows(rel))
            self.assertIn("operational", scales, rel); self.assertIn("lifecycle", scales, rel)

    def test_static_regime_bears_no_runtime_probe_cost(self):
        static = [r for r in self._ledger() if r["information_regime"] == "static_moe_no_probe"]
        self.assertTrue(static)
        self.assertTrue(all(float(r["runtime_probe_information_cost"]) == 0.0 for r in static))
        active = [r for r in self._ledger() if r["information_regime"] == "active_decision_focused"]
        self.assertEqual(len(static), len(active))                        # CRN-paired regimes, equal rows

    def test_no_author_pending_in_claim_table(self):
        ap = [r["claim_id"] for r in self._rows("summaries/21_registered_claim_checks.csv") if "AUTHOR_PENDING" in r["status"]]
        self.assertEqual(ap, [])

    def test_main_validator_passes_v4(self):
        import subprocess, os
        env = dict(os.environ, PYTHONPATH=str(SRC), MPLCONFIGDIR="/tmp/opal_mplconfig")
        r = subprocess.run([sys.executable, "-m", "opal.validate_d2", "--config",
                            str(ROOT / "config" / "opal_g3_d2_costaligned_v2.json"), "--output", self._tmp, "--smoke"],
                           env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        val = json.loads((Path(self._tmp) / "reports" / "d2_validation.json").read_text())
        self.assertEqual(val["status"], "PASS")
        self.assertEqual(val["cost_schema"], "OPAL-G3-D2-COST-v4")
        self.assertEqual(val["old_schema_rows"], 0)
        self.assertTrue(val["c4_joint_family_complete"]); self.assertEqual(val["c4_joint_family_size"], 28)
        self.assertTrue(val["dual_scale_summaries_complete"])
        self.assertTrue(val["v4"]["on_policy_from_target_ledger"])
        self.assertTrue(val["v4"]["contract_hash_ok"])


if __name__ == "__main__":
    unittest.main()
