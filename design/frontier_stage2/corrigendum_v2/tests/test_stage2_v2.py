"""Stage-2 v2 corrigendum behaviour tests. Real function tests for the corrected inference."""
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import stage2_v2_common as C          # noqa: E402
import compute_power_inference_v2 as P  # noqa: E402

CFG = C.F1.load_json(C.CONFIG_FROZEN) if C.CONFIG_FROZEN.is_file() else {}
PW = C.F1.load_json(C.REPORTS / "power_inference_v2.json") if (C.REPORTS / "power_inference_v2.json").is_file() else {}


class CPTests(unittest.TestCase):
    def test_cp_upper_exact(self):
        # CP upper for 0/100 and 11/300 (the audited case)
        self.assertGreater(C.cp_upper(11, 300), 0.05)     # 11/300 UCB exceeds 0.05 -> v1 was not certified
        self.assertLess(C.cp_upper(0, 300), 0.02)

    def test_cp_lower_exact(self):
        self.assertLess(C.cp_lower(240, 300), 0.85)
        self.assertEqual(C.cp_lower(0, 100), 0.0)

    def test_reps_precision_rule(self):
        n = C.reps_to_certify_fp(target_fp=0.02)
        self.assertLessEqual(C.cp_upper(round(0.02 * n), n), C.NULL_FP_MAX)
        r = C.reps_to_certify_power(assumed_power=0.92)
        self.assertGreaterEqual(C.cp_lower(round(0.92 * r), r), C.POWER_TARGET)


class MaxtClusterTests(unittest.TestCase):
    def test_maxt_crit_exceeds_pointwise(self):
        rng = random.Random(3)
        members = {"a": {"kind": "mean", "block": "B", "clusters": [rng.gauss(0, 1) for _ in range(30)]},
                   "b": {"kind": "mean", "block": "B", "clusters": [rng.gauss(0, 1) for _ in range(30)]},
                   "c": {"kind": "mean", "block": "B", "clusters": [rng.gauss(0, 1) for _ in range(30)]}}
        _band, crit = C.cluster_maxt(members, {"B": 30}, rng)
        self.assertGreater(crit, 1.6448536269514722)   # simultaneous > pointwise

    def test_cluster_bootstrap_resamples_fixtures(self):
        # SE from fixture clustering >> naive bank-level SE (v1 defect): heterogeneous clusters -> larger SE
        rng = random.Random(1)
        clusters = [0.0] * 20 + [0.2] * 20       # heterogeneous fixtures
        members = {"m": {"kind": "mean", "block": "B", "clusters": clusters}}
        band, _ = C.cluster_maxt(members, {"B": len(clusters)}, rng)
        self.assertGreater(band["m"]["se"], 0.005)     # real cross-cluster spread captured

    def test_pc3_joint_ratio_bootstrap(self):
        # ratio recomputes num/den jointly per resample
        rng = random.Random(2)
        num = [0.1, 0.2, 0.05, 0.3]; den = [0.2, 0.4, 0.1, 0.6]
        members = {"r": {"kind": "ratio", "block": "B", "num": num, "den": den}}
        band, _ = C.cluster_maxt(members, {"B": 4}, rng)
        self.assertAlmostEqual(band["r"]["point"], sum(num) / sum(den), places=9)

    def test_pc4_diff_two_blocks(self):
        rng = random.Random(4)
        members = {"d": {"kind": "diff", "block_a": "P", "block_b": "N", "a": [0.1] * 10, "b": [0.01] * 12}}
        band, _ = C.cluster_maxt(members, {"P": 10, "N": 12}, rng)
        self.assertAlmostEqual(band["d"]["point"], 0.09, places=9)


class PowerTests(unittest.TestCase):
    def test_power_certified(self):
        self.assertEqual(PW.get("status"), "STAGE2_V2_POWER_CERTIFIED")

    def test_chosen_fixtures_gt_v1(self):
        self.assertGreater(PW.get("chosen_fixtures_per_stratum", 0), 3)

    def test_power_uses_cp_lower_not_point(self):
        d = next(x for x in PW["designs"] if x["fixtures_per_stratum"] == PW["chosen_fixtures_per_stratum"])
        self.assertGreaterEqual(d["power_cp_lower"], C.POWER_TARGET)

    def test_fp_certified_by_cp_upper(self):
        self.assertLessEqual(PW["diagnostic"]["fp_cp_upper"], C.NULL_FP_MAX)
        self.assertTrue(PW["diagnostic"]["fp_certified"])

    def test_f24_not_certified(self):
        d24 = next((x for x in PW["designs"] if x["fixtures_per_stratum"] == 24), None)
        if d24:
            self.assertLess(d24["power_cp_lower"], PW["designs"][-1]["power_cp_lower"] + 1e-9)


class GovernanceTests(unittest.TestCase):
    def test_v1_marked_failed(self):
        r = C.F1.load_json(C.V1_READINESS)
        self.assertEqual(r["status"], "DESIGN_POWER_INFERENCE_AUDIT_FAILED_NOT_READY_TO_IMPLEMENT")

    def test_audit_four_findings(self):
        a = C.F1.load_json(C.AUDIT)
        self.assertEqual(len(a["findings"]), 4)

    def test_config_no_placeholder(self):
        s = json.dumps(CFG)
        for t in ("AUTHOR_PENDING", "TODO", "TBD", "<placeholder>"):
            self.assertNotIn(t, s)

    def test_cluster_unit_fixture(self):
        self.assertEqual(CFG["cluster_inference"]["unit"], "fixture")

    def test_no_new_experiment(self):
        self.assertIs(CFG["new_experiment_started"], False)

    def test_d2_immutability(self):
        import hashlib
        m = C.F1.load_json(C.ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json")["separated_hashes"]
        raw = C.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
        fs = sorted(raw.iterdir(), key=lambda p: p.name)
        self.assertEqual(hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest(),
                         m["raw_fingerprint_name_size"])

    def test_readiness_v2_only_if_certified(self):
        if C.READINESS_V2.is_file():
            r = C.F1.load_json(C.READINESS_V2)
            if r["status"].startswith("READY"):
                self.assertEqual(PW["status"], "STAGE2_V2_POWER_CERTIFIED")


if __name__ == "__main__":
    unittest.main()
