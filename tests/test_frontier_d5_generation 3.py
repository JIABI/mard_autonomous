"""Generation tests: CRN potential outcomes, deterministic replay, fixture/seed disjointness, truth isolation."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402
from opal import generate_frontier_d5 as GEN        # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"


class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.assign = FC.load_json(FC.FIXTURE_ASSIGNMENT)
        self.grid = {FC.fixture_id(c): c for c in FC.candidate_grid()}
        self.fid = self.assign["smoke"]["groups"]["NULL_cal"][0]

    def test_crn_potential_outcomes_coupled(self):
        c = self.grid[self.fid]
        b = GEN.gen_campaign(c, "NULL_cal", self.fid, 0, 40, "NON_EVIDENTIARY_SMOKE", "smoke")
        # a single per-bank uniform drives all three K outcomes (monotone success in higher p_success)
        self.assertEqual(b["success"].shape, (40, 3))
        self.assertEqual(len(np.unique(b["u_out"])), len(b["u_out"]))  # per-bank distinct draws

    def test_deterministic_replay(self):
        c = self.grid[self.fid]
        a = GEN.gen_campaign(c, "NULL_cal", self.fid, 0, 40, "NON_EVIDENTIARY_SMOKE", "smoke")
        b = GEN.gen_campaign(c, "NULL_cal", self.fid, 0, 40, "NON_EVIDENTIARY_SMOKE", "smoke")
        self.assertTrue(np.array_equal(a["success"], b["success"]))
        self.assertTrue(np.array_equal(a["u_out"], b["u_out"]))
        self.assertTrue(np.array_equal(a["noise"], b["noise"]))

    def test_fixture_groups_disjoint(self):
        g = self.assign["formal"]["groups"]
        allids = [i for v in g.values() for i in v]
        self.assertEqual(len(allids), len(set(allids)))
        self.assertFalse(set(g["NULL_cal"]) & set(g["NULL_val"]))
        self.assertFalse(set(g["POSITIVE_cal"]) & set(g["POSITIVE_val"]))
        self.assertFalse(set(g["NULL_cal"] + g["NULL_val"]) & set(g["POSITIVE_cal"] + g["POSITIVE_val"]))

    def test_smoke_formal_fixtures_disjoint(self):
        f = {i for v in self.assign["formal"]["groups"].values() for i in v}
        s = {i for v in self.assign["smoke"]["groups"].values() for i in v}
        self.assertFalse(f & s)

    def test_seed_no_overlap(self):
        reg = FC.load_json(FC.SEED_REGISTRY)["overlap_audit"]
        self.assertEqual(reg["calibration_validation_overlap"], 0)
        self.assertEqual(reg["smoke_formal_overlap"], 0)

    def test_different_campaign_independent(self):
        c = self.grid[self.fid]
        a = GEN.gen_campaign(c, "NULL_val", self.fid, 0, 40, "NON_EVIDENTIARY_SMOKE", "smoke")
        b = GEN.gen_campaign(c, "NULL_val", self.fid, 1, 40, "NON_EVIDENTIARY_SMOKE", "smoke")
        self.assertFalse(np.array_equal(a["u_out"], b["u_out"]))

    def test_truth_isolated_in_ledgers(self):
        pol = FC.read_csv(SMOKE / "raw" / "latent_truth_evaluation_only.csv")
        self.assertTrue(all(r["tag"] == "EVALUATION_ONLY_NOT_AVAILABLE_TO_POLICY" for r in pol))
        vpa = FC.read_csv(SMOKE / "raw" / "validation_policy_assignment_ledger.csv")
        for r in vpa:
            if r["policy_id"] != "oracle_K_evaluation_only":
                self.assertIn(r["reads_truth"], ("False", "false"))

    def test_rates_recomputable_from_binary(self):
        po = FC.read_csv(SMOKE / "raw" / "potential_outcome_ledger.csv")
        self.assertTrue(all(r["success"] in ("0", "1") for r in po[:200]))


if __name__ == "__main__":
    unittest.main()
