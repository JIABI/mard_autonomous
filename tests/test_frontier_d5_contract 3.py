"""Contract-level tests: global (not fixture-specific) fixed-K, frozen numbers, binding pools, WEAK."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402
from opal import audit_frontier_d5_contract as A    # noqa: E402


class ContractTests(unittest.TestCase):
    def test_contract_audit_pass(self):
        self.assertEqual(A.run()["status"], "IMPLEMENTATION_CONTRACT_AUDIT_PASS")

    def test_global_not_fixture_specific_fixed_K(self):
        cfg = FC.load_json(FC.CONFIG_FROZEN)
        fk = cfg["deployment_isomorphic_calibration"]["fixed_K"].lower()
        self.assertIn("global", fk)
        self.assertIn("all validation fixtures", fk)
        self.assertNotIn("fixture-specific", fk)
        self.assertNotIn("per fixture", fk)

    def test_binding_pools_ge_160(self):
        self.assertGreaterEqual(len(FC.binding_pool("NULL_OPPORTUNITY")), 160)
        self.assertGreaterEqual(len(FC.binding_pool("POSITIVE_ACTIONABLE_OPPORTUNITY")), 160)

    def test_binding_pool_fixed_K_is_baseline(self):
        for reg in ("NULL_OPPORTUNITY", "POSITIVE_ACTIONABLE_OPPORTUNITY"):
            for c in FC.binding_pool(reg)[:15]:
                self.assertEqual(FC.oracle(c)["fixed_K"], FC.BASELINE_K)

    def test_lambda_grid_exact(self):
        cfg = FC.load_json(FC.CONFIG_FROZEN)
        self.assertEqual([pid for pid, _l, _g in FC.CORE_LAMBDA_GRID], cfg["retained_frozen"]["lambda_family"])
        self.assertAlmostEqual(FC.LAMBDAS[2][0], 0.8416212335729143, places=12)

    def test_frozen_numbers(self):
        self.assertAlmostEqual(FC.EPSILON, 0.0133, places=6)
        self.assertEqual((FC.ALPHA_RATE, FC.ALPHA_VALUE, FC.ALPHA_BOUNDARY), (0.01, 0.035, 0.005))
        self.assertEqual(FC.C_INCREMENTAL_ENDPOINTS, [2737.152, 2845.152])
        self.assertEqual(FC.RHO_MIN, 0.25)
        self.assertEqual(FC.DELTA_F, 0.01)

    def test_weak_not_sampled(self):
        assign = FC.load_json(FC.FIXTURE_ASSIGNMENT)
        self.assertEqual(assign["weak_stratum"], "NOT_SAMPLED_IN_V3_PRIMARY_BUDGET")

    def test_fixture_id_parity_with_frozen_grid(self):
        gf = FC.load_json(FC.GRID_FREEZE)
        self.assertEqual(gf["n_candidate_fixtures"], sum(1 for _ in FC.candidate_grid()))


if __name__ == "__main__":
    unittest.main()
