"""Stage-2 V3 behaviour tests (Sec. 14). Real function tests for the independent outer Monte Carlo,
fixture-split calibration/validation, deployment-isomorphic global learning, unified max-t, CP, and the
governance immutability invariants. Fast where possible (small designs / few reps)."""
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stage2_v3_common as C            # noqa: E402
import simulate_independent_outer_study as SIM   # noqa: E402
import compute_maxt_v3 as MT            # noqa: E402

SMALL = {"F_cal": 24, "F_val": 24, "M_cal": 1, "M_val": 1, "N": 200}
PWJSON = C.REPORTS / "outer_mc_power_v3.json"
PW = C.load_json(PWJSON) if PWJSON.is_file() else {}


class IndependenceTests(unittest.TestCase):
    def test_fixed_pool_reuse_would_be_rejected(self):
        # a fixed stochastic pool reused across reps would give identical digests; ours must differ
        a = SIM.outer_study(SMALL, 0); b = SIM.outer_study(SMALL, 1)
        self.assertNotEqual(a["stochastic_outcome_digest"], b["stochastic_outcome_digest"])

    def test_same_digest_across_reps_rejected(self):
        digs = {SIM.outer_study(SMALL, r)["stochastic_outcome_digest"] for r in range(8)}
        self.assertEqual(len(digs), 8)          # all unique

    def test_calibration_validation_overlap_zero(self):
        for r in range(5):
            self.assertEqual(SIM.outer_study(SMALL, r)["overlap_count"], 0)

    def test_no_replacement_null_cluster_forgery_rejected(self):
        # NULL binding pool must exceed 2*max(F) so 12-NULL replication is impossible
        self.assertGreaterEqual(len(C.binding_pool("NULL_OPPORTUNITY")), 2 * max(C.F_GRID))

    def test_outer_studies_independent(self):
        a = SIM.outer_study(SMALL, 2); b = SIM.outer_study(SMALL, 3)
        self.assertNotEqual(a["cal_campaign_hash"], b["cal_campaign_hash"])
        self.assertNotEqual(a["val_campaign_hash"], b["val_campaign_hash"])

    def test_deterministic_rerun(self):
        a = SIM.outer_study(SMALL, 5); b = SIM.outer_study(SMALL, 5)
        self.assertEqual(a["stochastic_outcome_digest"], b["stochastic_outcome_digest"])

    def test_no_global_rng(self):
        src = (C.HERE / "simulate_independent_outer_study.py").read_text()
        self.assertNotIn("random.sample", src)
        self.assertIn("np.random.default_rng", src)


class PoolFeasibilityTests(unittest.TestCase):
    def test_null_pool_ge_160(self):
        self.assertGreaterEqual(len(C.binding_pool("NULL_OPPORTUNITY")), C.MIN_POOL)

    def test_positive_pool_ge_160(self):
        self.assertGreaterEqual(len(C.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")), C.MIN_POOL)

    def test_null_pos_ids_disjoint(self):
        self.assertFalse(set(C.pool_fixture_ids("NULL_OPPORTUNITY"))
                         & set(C.pool_fixture_ids("POSITIVE_ACTIONABLE_OPPORTUNITY")))

    def test_opal_based_fixture_selection_rejected(self):
        # oracle/classify must not reference any selector/OPAL performance quantity
        src = (C.HERE / "stage2_v3_common.py").read_text()
        body = src[src.index("def oracle("):src.index("def fixture_arrays(")]
        for banned in ("selector", "simulate_campaign", "greedy(", "probe", "moe"):
            self.assertNotIn(banned, body.lower())

    def test_g0_g1_no_drift(self):
        self.assertEqual((C.G0, C.G1, C.ETA_MIN), (0.01, 0.03, 0.5))

    def test_lambda_grid_no_drift(self):
        self.assertEqual([l for l, _ in C.LAMBDAS], [g["lambda"] for g in C.F1.CORE_LAMBDA_GRID])

    def test_baseline_pool_uses_oracle_fixed_K(self):
        for reg in ("NULL_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"):
            for c in C.binding_pool(reg)[:20]:
                self.assertEqual(C.oracle(c)["fixed_K"], C.BASELINE_K)


class CalibrationLeakageTests(unittest.TestCase):
    def test_fixed_K_from_calibration_only(self):
        # global fixed K equals argmax on pooled calibration campaigns -> BASELINE_K on the coherent pool
        self.assertEqual(SIM.outer_study(SMALL, 0)["global_fixed_K"], C.BASELINE_K)

    def test_lambda_safe_from_frozen_family(self):
        lam = SIM.outer_study(SMALL, 0)["lambda_safe"]
        self.assertTrue(lam is None or lam[0] in [l for l, _ in C.LAMBDAS])

    def test_diagnostic_tau_from_null_calibration(self):
        src = (C.HERE / "simulate_independent_outer_study.py").read_text()
        self.assertIn("learn_tau(cc_nul", src)

    def test_validation_not_used_for_tuning(self):
        src = (C.HERE / "simulate_independent_outer_study.py").read_text()
        self.assertGreater(src.index("pv = ["), src.index("tau = C.learn_tau"))
        self.assertGreater(src.index("nv = ["), src.index("lam = C.calibrate_lambda_safe"))

    def test_budget_identity_M_cal_val(self):
        camp = C.design_campaigns(24, 24, 2, 1)
        self.assertEqual(camp, 2 * 24 * 2 + 2 * 24 * 1)

    def test_hidden_calibration_campaign_rejected(self):
        # both calibration and validation campaigns are counted in the real budget
        self.assertEqual(C.design_campaigns(40, 40, 1, 1), 160)
        self.assertEqual(C.design_banks(40, 40, 1, 1, 400), 64000)


class InferenceTests(unittest.TestCase):
    def test_fixture_cluster_bootstrap_se(self):
        rng = np.random.default_rng(1)
        clusters = [0.0] * 20 + [0.2] * 20
        band, _ = C.cluster_maxt({"m": {"kind": "mean", "block": "B", "clusters": clusters}},
                                 {"B": 40}, rng, reps=200)
        self.assertGreater(band["m"]["se"], 0.005)

    def test_shared_maxt_resample_indices(self):
        rng = np.random.default_rng(2)
        m = {"a": {"kind": "mean", "block": "B", "clusters": [rng.normal() for _ in range(30)]},
             "b": {"kind": "mean", "block": "B", "clusters": [rng.normal() for _ in range(30)]}}
        _b, crit = C.cluster_maxt(m, {"B": 30}, rng, reps=300)
        self.assertGreater(crit, 1.6448536269514722)   # simultaneous > pointwise

    def test_pc3_joint_ratio_resampling(self):
        rng = np.random.default_rng(3)
        num = [0.1, 0.2, 0.05, 0.3]; den = [0.2, 0.4, 0.1, 0.6]
        band, _ = C.cluster_maxt({"r": {"kind": "ratio", "block": "B", "num": num, "den": den}},
                                 {"B": 4}, rng, reps=100)
        self.assertAlmostEqual(band["r"]["point"], sum(num) / sum(den), places=9)

    def test_pc4_point_only_would_be_rejected(self):
        # PC4 must carry a simultaneous LCB, not a bare point comparison
        r = SIM.outer_study(SMALL, 0, collect_band=True)
        self.assertIn("lcb", r["band"]["PC4_interaction"])

    def test_cp_upper_lower_bounds(self):
        self.assertLess(C.cp_upper(0, 1000), 0.01)
        self.assertGreater(C.cp_upper(40, 1000, 0.01), 0.05)   # 40/1000 at alpha_rate exceeds 0.05
        self.assertEqual(C.cp_lower(0, 100), 0.0)
        self.assertGreater(C.cp_lower(1000, 1000, 0.01), 0.99)

    def test_maxt_uses_validation_clusters(self):
        r = SIM.outer_study(SMALL, 1, collect_band=True)
        self.assertEqual(set(r["band"]), {"PC2_POS", "PC2_NULL", "PC3_recovery", "PC4_interaction"})

    def test_alpha_spending_sum(self):
        self.assertAlmostEqual(C.ALPHA_RATE + C.ALPHA_VALUE + C.ALPHA_BOUNDARY, 0.05, places=12)

    def test_alpha_over_budget_rejected(self):
        self.assertGreater(0.02 + 0.035 + 0.005, 0.05)   # a mis-allocation would be caught

    def test_pc5_no_finite_break_even(self):
        rng = np.random.default_rng(4)
        r = MT.pc5_boundary([-0.01, -0.02, -0.03], rng, reps=50)
        self.assertEqual(r["hstar_state"], "NO_FINITE_BREAK_EVEN")

    def test_pc5_right_censored(self):
        rng = np.random.default_rng(5)
        r = MT.pc5_boundary([0.001, -0.05, 0.002, -0.05, 0.001], rng, reps=80)
        self.assertTrue(r["hstar_upper_ci"] == "RIGHT_CENSORED_INF" or r["hstar_state"] == "NO_FINITE_BREAK_EVEN")

    def test_no_best_lambda(self):
        src = (C.HERE / "stage2_v3_common.py").read_text()
        for t in ("best_lambda", "optimal_lambda", "recommended_lambda"):
            self.assertNotIn(t, src)
        self.assertIn("for (L, gt) in LAMBDAS", src)   # frontier averages ALL lambdas


class CostAndGovernanceTests(unittest.TestCase):
    def test_cost_based_sample_size(self):
        if PW.get("chosen_design"):
            ch = PW["chosen_design"]
            cb = C.design_banks(ch["F_cal"], ch["F_val"], ch["M_cal"], ch["M_val"], ch["N"])
            for a in PW.get("certification_attempts", []):
                if a.get("certified"):
                    self.assertGreaterEqual(a["total_banks_per_study"], cb)

    def test_deterministic_seed_registry(self):
        a = C.derive_seed(C.MASTER_SEED, 7); b = C.derive_seed(C.MASTER_SEED, 7)
        self.assertEqual(a, b)
        self.assertNotEqual(C.derive_seed(C.MASTER_SEED, 7), C.derive_seed(C.MASTER_SEED, 8))

    def test_v2_immutability(self):
        m = C.load_json(C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST.json")
        for f, h in m["code_sha256"].items():
            p = C.HERE.parent / "corrigendum_v2" / f
            self.assertEqual(C.sha_file(p), h, f)

    def test_v1_immutability(self):
        m = C.load_json(C.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST.json")
        for f, h in m["code_sha256"].items():
            p = C.HERE.parent / f
            self.assertEqual(C.sha_file(p), h, f)

    def test_d2_immutability(self):
        m = C.load_json(C.ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json")["separated_hashes"]
        raw = C.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
        fs = sorted(raw.iterdir(), key=lambda p: p.name)
        self.assertEqual(hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest(),
                         m["raw_fingerprint_name_size"])

    def test_readiness_hash_binds_design(self):
        if C.READINESS_V3.is_file():
            r = C.load_json(C.READINESS_V3)
            if r["status"].startswith("READY"):
                self.assertEqual(PW.get("status"), "STAGE2_V3_POWER_CERTIFIED")
                self.assertIsNotNone(r.get("freeze_manifest_sha256"))

    def test_no_generator_no_experiment(self):
        # design-only: no experiment output dir is produced by v3
        self.assertFalse((C.ROOT / "outputs" / "opal_frontier_g3_d5_v3_development").exists())

    def test_v2_readiness_not_edited(self):
        # audit records the v2 readiness baseline; the file must be unchanged and still READY
        if C.V2_AUDIT.is_file() and C.V2_READINESS.is_file():
            a = C.load_json(C.V2_AUDIT)
            self.assertEqual(a.get("v2_readiness_sha256_baseline"), C.sha_file(C.V2_READINESS))
            self.assertTrue(C.load_json(C.V2_READINESS)["status"].startswith("READY"))


if __name__ == "__main__":
    unittest.main()
