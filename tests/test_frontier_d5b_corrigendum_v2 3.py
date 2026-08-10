"""D5B design corrigendum V2 tests: exact coverage reclassification, degenerate-M rejection, total-vs-per-
fixture units, exposed-grid status."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "design" / "frontier_d5b"))
from opal import frontier_d5_common as FC   # noqa: E402

R = ROOT / "reports" / "opal_frontier_g3_d5b_design_corrigendum_v2"
RES = FC.load_json(R / "D5B_DESIGN_CORRIGENDUM_V2_RESULT.json")
COV = FC.read_csv(R / "02_exact_mc_coverage_reassessment.csv")
FINAL_V2 = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_FINAL_ADJUDICATION_V2.json")


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


class CorrigendumV2Tests(unittest.TestCase):
    def test_d5b_exact_coverage_reclassification(self):
        # coverage validity comes from the EXACT MC UCB, not point+tolerance
        self.assertTrue(all("error_rate_exact_UCB" in r and "error_count" in r for r in COV))
        # v1's 28 coverage-valid candidates are corrected (V2 finds none valid under exact 0.005)
        self.assertNotEqual(RES["v2_coverage_valid_candidate_M_values"], list(range(1, 29)))

    def test_d5b_pos_boundary_00148_not_valid_at_0005(self):
        # a POS-boundary bound whose exact UCB > 0.005 must be coverage_valid=false
        for r in COV:
            if r["truth_zone"] == "POS_boundary" and _f(r["error_rate_exact_UCB"]) > 0.005:
                self.assertIn(r["coverage_valid"], ("False", "false"))

    def test_d5b_degenerate_m1_rejected(self):
        deg = FC.read_csv(R / "03_degenerate_variance_audit.csv")
        for r in deg:
            if int(r["M"]) <= 2:
                self.assertIn(r["coverage_valid"], ("False", "false"))
                self.assertEqual(r["degeneracy_reason"], "WITHIN_FIXTURE_VARIANCE_COLLAPSE")

    def test_d5b_total_vs_per_fixture_units(self):
        u = FC.read_csv(R / "05_required_campaign_units.csv")
        keys = {r["quantity"] for r in u}
        self.assertTrue(any("campaigns_per_fixture" in k for k in keys))
        self.assertIn("n_total_campaign_observations_required", keys)
        self.assertIn("number_of_positive_fixtures", keys)

    def test_d5b_n260_total_low_power(self):
        # n_total = 260 TOTAL observations gives near-zero power
        self.assertLess(RES["n_total_260_power"], 0.05)

    def test_d5b_m260_per_fixture_large_total(self):
        # ~260-370 campaigns PER FIXTURE x 1120 fixtures is hundreds of thousands of total campaigns
        self.assertGreater(RES["total_campaigns_required"], 200000)
        self.assertEqual(RES["number_of_positive_fixtures"], 1120)

    def test_d5b_grid_marked_exposed(self):
        self.assertEqual(RES["exposed_grid_status"], "D5B_UNUSED_GRID_MECHANISM_TRUTH_EXPOSED_FOR_DESIGN")
        self.assertFalse(RES["unused_grid_independent_validation_eligible"])
        self.assertFalse(FINAL_V2["unused_grid_independent_validation_eligible"])

    def test_d5b_verdict_unchanged_and_frozen(self):
        self.assertEqual(RES["design_status"], "OPAL_FRONTIER_G3_D5B_DESIGN_NOT_FEASIBLE")
        self.assertFalse(RES["independent_validation_permitted"])
        self.assertEqual(FINAL_V2["design_status"], "D5B_DESIGN_NOT_FEASIBLE_FROZEN")
        self.assertTrue(FINAL_V2["d5_and_d5_corrective_results_unchanged"])

    def test_d5b_v1_source_unchanged(self):
        snap = FC.load_json(ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_PRECORRIGENDUM_V2_HASHES.json")
        for rel, rec in snap["files"].items():
            self.assertEqual(FC.sha_file(rel), rec["sha256"], rel)


if __name__ == "__main__":
    unittest.main()
