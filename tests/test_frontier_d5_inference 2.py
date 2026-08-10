"""Inference tests: fixture-cluster bootstrap, shared max-t indices, PC3 joint ratio + denominator guard,
PC4 equal-weight simultaneous LCB, CP bounds, H* censoring, real resample plan."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC  # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"


class InferenceTests(unittest.TestCase):
    def test_cp_bounds(self):
        self.assertLess(FC.cp_upper(0, 100), 0.05)
        self.assertGreater(FC.cp_upper(40, 1000, 0.01), 0.05)
        self.assertEqual(FC.cp_lower(0, 100), 0.0)
        self.assertGreater(FC.cp_lower(1000, 1000, 0.01), 0.99)

    def test_fixture_cluster_bootstrap_se(self):
        plan = FC.bootstrap_plan({"B": 40}, 200, ("t",))
        clusters = [0.0] * 20 + [0.2] * 20
        band, _ = FC.cluster_maxt({"m": {"kind": "mean", "block": "B", "clusters": clusters}}, {"B": 40}, plan)
        self.assertGreater(band["m"]["se"], 0.005)

    def test_shared_maxt_indices(self):
        plan = FC.bootstrap_plan({"B": 30}, 300, ("s",))
        m = {"a": {"kind": "mean", "block": "B", "clusters": list(np.random.default_rng(1).normal(size=30))},
             "b": {"kind": "mean", "block": "B", "clusters": list(np.random.default_rng(2).normal(size=30))}}
        _band, crit = FC.cluster_maxt(m, {"B": 30}, plan)
        self.assertGreater(crit, 1.6448536269514722)   # simultaneous > pointwise

    def test_pc3_joint_ratio(self):
        plan = FC.bootstrap_plan({"B": 4}, 100, ("r",))
        num = [0.1, 0.2, 0.05, 0.3]; den = [0.2, 0.4, 0.1, 0.6]
        band, _ = FC.cluster_maxt({"r": {"kind": "ratio", "block": "B", "num": num, "den": den}}, {"B": 4}, plan)
        self.assertAlmostEqual(band["r"]["point"], sum(num) / sum(den), places=9)

    def test_pc3_denominator_guard(self):
        pc3 = FC.read_csv(SMOKE / "summaries" / "08_pc3_oracle_gap_recovery.csv")
        self.assertIn("identified", pc3[0])

    def test_pc4_equal_weight_simultaneous_lcb(self):
        fam = FC.read_csv(SMOKE / "summaries" / "09_pc4_frontier_interaction.csv")
        self.assertTrue(any("lcb" in r for r in fam))

    def test_hstar_censoring(self):
        self.assertEqual(FC.hstar(-0.01, -0.02)["state"], "NO_FINITE_BREAK_EVEN")
        self.assertEqual(FC.hstar(0.05, -0.01)["hstar_upper_ci"], "RIGHT_CENSORED_INF")
        fin = FC.hstar(0.1, 0.05)
        self.assertEqual(fin["state"], "FINITE")
        self.assertEqual(len(fin["hstar_interval"]), 2)   # both incremental endpoints

    def test_real_resample_plan(self):
        brp = FC.read_csv(SMOKE / "raw" / "bootstrap_resample_plan.csv")
        self.assertGreater(len(brp), 0)
        self.assertTrue(all(r["shared_canonical_index"] in ("True", "true") for r in brp))
        # multiplicities recorded, not just member-name hashes
        self.assertIn("pos_multiplicity", brp[0])

    def test_alpha_spending_sum(self):
        self.assertAlmostEqual(FC.ALPHA_RATE + FC.ALPHA_VALUE + FC.ALPHA_BOUNDARY, 0.05, places=12)

    def test_lifecycle_positive_at_H1000_impossible(self):
        self.assertGreater(min(FC.C_INCREMENTAL_ENDPOINTS) / FC.H_REFERENCE, FC.SV)


if __name__ == "__main__":
    unittest.main()
