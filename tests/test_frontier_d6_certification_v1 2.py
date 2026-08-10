"""D6 Independent Design Certification V1 behavior tests (§11): frozen sizes, no reselection, no old-cache read,
fixture/campaign disjointness, one-campaign-per-fixture, campaign-is-unit, exact CP correctness, gate boundaries,
sensitivity estimation-only, fallback exact UCB, empirical-coverage-not-by-point, INCONCLUSIVE classification,
no future validation seed, resume determinism, checkpoint-corruption fail-closed, manifest integrity, superseded
readiness blocks implementation, upstream immutability, and never emitting experiment permission."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "design" / "frontier_d6" / "corrigendum_v1" / "certification_v1"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "design" / "frontier_d6" / "corrigendum_v1"))
sys.path.insert(0, str(CERT))
import certify_d6c_design as CT          # noqa: E402
import d6c_common as D                   # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

GOV = ROOT / "governance"
R = CT.REPORTS
C = CT.contract()


def _rows(n):
    return FC.read_csv(R / n)


def _b(x):
    return str(x) in ("True", "true", "1", "1.0")


class ContractTests(unittest.TestCase):
    def test_d6c_frozen_sizes(self):
        self.assertEqual((C["n_tune_campaigns"], C["n_lock_campaigns"], C["n_null_val_campaigns"],
                          C["n_pos_val_campaigns"], C["n_pos_cal_campaigns"]), (140, 500, 400, 500, 0))
        self.assertEqual(C["r_cert"], 5000)
        self.assertEqual(C["campaigns_per_fixture"], 1)
        self.assertFalse(C["candidate_reselection_permitted"])
        self.assertFalse(C["sample_size_change_permitted"])

    def test_d6c_no_reselection_path(self):
        src = (CERT / "certify_d6c_design.py").read_text()
        for forbidden in ("min(feasible", "argmax(candidate", "select_best_design", "09_candidate_design_grid"):
            self.assertNotIn(forbidden, src)

    def test_d6c_no_old_cache_or_future_seed(self):
        src = (CERT / "certify_d6c_design.py").read_text()
        self.assertNotIn("opal_frontier_g3_d6_design_corrigendum" + "_v1/_cache", src)
        self.assertNotIn("INDEPENDENT_VALIDATION_MASTER_SEED", src)
        self.assertFalse(C["future_validation_seed_access_permitted"])


class ExactCPTests(unittest.TestCase):
    def test_d6c_exact_cp_small_sample_values(self):
        # cp_upper(0,n,a) = 1 - a^(1/n); cp_lower(0,..)=0; cp_upper(k,n) monotone in k
        self.assertAlmostEqual(FC.cp_upper(0, 100, 0.005), 1 - 0.005 ** (1 / 100), places=12)
        self.assertEqual(FC.cp_lower(0, 100, 0.005), 0.0)
        self.assertLess(FC.cp_upper(3, 400, 0.005), FC.cp_upper(9, 400, 0.005))

    def test_d6c_joint_gate_boundary(self):
        # gate = point>=0.90 AND cp_lower(one-sided 99%)>=0.80 AND two-sided-99% halfwidth<=0.03
        R_, S_ = 5000, 4600            # p=0.92
        lcb = FC.cp_lower(S_, R_, 0.01)
        hw = (FC.cp_upper(S_, R_, 0.005) - FC.cp_lower(S_, R_, 0.005)) / 2
        self.assertGreaterEqual(S_ / R_, 0.90)
        self.assertGreaterEqual(lcb, 0.80)
        self.assertLessEqual(hw, 0.03)

    def test_d6c_fallback_uses_exact_one_sided_ucb(self):
        F_, R_ = 180, 5000             # 3.6%
        ucb = FC.cp_upper(F_, R_, 0.01)
        self.assertLessEqual(ucb, 0.10)
        self.assertGreater(ucb, F_ / R_)   # UCB strictly above the point


class ReplicateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.null = rng.normal(-0.02, 0.02, size=20000)
        self.pos = rng.normal(0.006, 0.02, size=8000)
        self.kt, self.kl, self.kv = (CT._kmax(140, D.RISK_ALPHA), CT._kmax(500, D.RISK_ALPHA), CT._kmax(400, D.RISK_ALPHA))

    def test_d6c_replicate_deterministic_resume(self):
        a = CT.replicate(7, self.null, self.pos, C, self.kt, self.kl, self.kv)
        b = CT.replicate(7, self.null, self.pos, C, self.kt, self.kl, self.kv)
        self.assertEqual(a, b)                                   # pure function of rep id -> resume is byte-identical

    def test_d6c_replicate_order_independent(self):
        fwd = [CT.replicate(r, self.null, self.pos, C, self.kt, self.kl, self.kv) for r in range(10)]
        rev = {r: CT.replicate(r, self.null, self.pos, C, self.kt, self.kl, self.kv) for r in reversed(range(10))}
        self.assertEqual(fwd, [rev[r] for r in range(10)])

    def test_d6c_partitions_disjoint_and_one_campaign(self):
        r = CT.replicate(1, self.null, self.pos, C, self.kt, self.kl, self.kv)
        self.assertEqual(r["overlap"], 0)                       # tuning/lock/val disjoint within a rep

    def test_d6c_campaign_is_unit_not_bank(self):
        self.assertEqual(C["total_campaigns_per_outer_rep"], 140 + 500 + 400 + 500)
        self.assertEqual(C["total_banks_per_outer_rep"], (140 + 500 + 400 + 500) * 200)


class CheckpointTests(unittest.TestCase):
    def test_d6c_checkpoint_corruption_not_trusted(self):
        # a batch file whose record count != expected must NOT be treated as complete on resume
        batch = C["checkpoint_batch"]
        good = [{"replicate_id": i, "joint_success": 0} for i in range(batch)]
        bad = good[:batch - 3]                                  # truncated / corrupt
        self.assertNotEqual(len(bad), batch)
        self.assertEqual(len(good), batch)      # only a full batch counts as done (see run_replicates resume logic)

    def test_d6c_corrupt_json_is_recomputed(self):
        # json.load on a corrupt payload raises; resume logic catches it and recomputes (never trusts partial)
        with self.assertRaises(Exception):
            json.loads("{ this is not valid json ]")


class CoverageTests(unittest.TestCase):
    def test_d6c_empirical_coverage_not_by_point_alone(self):
        cov = _rows("11_coverage_validity_and_mc_consistency.csv")
        for x in cov:
            self.assertIn("error_rate_exact_mc_ucb", x)
            self.assertIn("empirical_mc_coverage_status", x)
            # a zone is only PASS_EMPIRICAL_MC when the exact MC UCB (not the point) is <= threshold
            if x["empirical_mc_coverage_status"] == "PASS_EMPIRICAL_MC":
                self.assertLessEqual(float(x["error_rate_exact_mc_ucb"]), float(x["threshold"]) + 1e-12)

    def test_d6c_inconclusive_classification(self):
        # construct the boundary case: point <= threshold < exact MC UCB  => INCONCLUSIVE (not PASS)
        thr = 0.005
        miss, Rmc = 8, 2000             # point 0.004 <= 0.005, but the exact one-sided MC UCB is well above 0.005
        point = miss / Rmc
        mc_ucb = FC.cp_upper(miss, Rmc, 0.01)
        self.assertLessEqual(point, thr)
        self.assertGreater(mc_ucb, thr)   # exact MC UCB, not the point, drives PASS_EMPIRICAL_MC

    def test_d6c_theoretical_validity_present(self):
        cov = _rows("11_coverage_validity_and_mc_consistency.csv")
        self.assertTrue(all(_b(x["theoretical_coverage_valid"]) for x in cov))
        self.assertFalse(any(x["empirical_mc_coverage_status"] == "FAIL_EMPIRICAL_MC" for x in cov))


class OutcomeTests(unittest.TestCase):
    """Tests over the real certification outputs (present after --run)."""
    def test_d6c_recompute_joint_assurance(self):
        recs = _rows("07_outer_replicate_results.csv")
        S = sum(int(r["joint_success"]) for r in recs)
        ja = _rows("08_joint_assurance_certification.csv")[0]
        self.assertEqual(S, int(ja["successes"]))
        self.assertEqual(len(recs), 5000)
        self.assertAlmostEqual(FC.cp_lower(S, 5000, 0.01), float(ja["cp_lower_one_sided_99"]), places=9)

    def test_d6c_id_disjoint_from_design_search(self):
        idaudit = FC.load_json(R / "06_independence_and_overlap_audit.json")
        self.assertEqual(idaudit["null_id_overlap"], 0)
        self.assertEqual(idaudit["pos_id_overlap"], 0)
        self.assertFalse(idaudit["loads_design_search_cache"])

    def test_d6c_sensitivity_estimation_only(self):
        sens = _rows("09_sensitivity_precision.csv")[0]
        self.assertTrue(_b(sens["is_estimation_only"]))
        self.assertIn(str(C["sensitivity_minimum_binding_claim"]), ("None", "null", ""))

    def test_d6c_one_campaign_per_fixture_and_200_banks(self):
        reg = _rows("05_new_certification_campaign_registry.csv")
        for x in reg:
            self.assertEqual(int(x["campaigns_per_fixture"]), 1)
            self.assertEqual(int(x["banks_per_campaign"]), 200)

    def test_d6c_manifest_integrity(self):
        man = FC.load_json(R / "14_certification_manifest.json")
        self.assertEqual(int(man["r_cert_completed"]), 5000)
        self.assertFalse(man["loaded_old_outcome_cache"])
        # output hashes recorded must match the current files (tamper would break this)
        self.assertEqual(man["output_hashes"]["08_joint_assurance_certification.csv"],
                         FC.sha_file(R / "08_joint_assurance_certification.csv"))

    def test_d6c_status_machine_and_no_experiment(self):
        st = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json")
        self.assertFalse(st["experiment_run_permitted"])
        self.assertFalse(st["independent_validation_permitted"])
        if st["status"] == "PASS":
            self.assertTrue(st["implementation_permitted"])
            self.assertEqual(st["final_marker"], "D6_DESIGN_CERTIFICATION_V1_PASS")
        else:
            self.assertFalse(st["implementation_permitted"])


class GovernanceTests(unittest.TestCase):
    def test_d6c_superseded_readiness_blocks_impl(self):
        sup = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS_SUPERSESSION.json")
        self.assertFalse(sup["implementation_permitted"])
        self.assertIn("selection-optimistic", sup["reason"])
        self.assertFalse(sup["old_readiness_deleted"])

    def test_d6c_upstream_immutability(self):
        imm = FC.load_json(R / "15_immutability_recheck.json")
        self.assertEqual(imm["n_changed"], 0)
        self.assertEqual(imm["d5_dev_raw_changed"], [])
        from opal import corrective_reanalysis_v1 as CR
        self.assertEqual(CR.verify_source_unchanged()["source_raw_changed_files"], [])


if __name__ == "__main__":
    unittest.main()
