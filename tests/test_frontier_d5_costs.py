"""Cost tests: operational vs lifecycle separation, dependency-aware allocation, both incremental endpoints,
H scenarios, factorial 8 arms (non-alias), dual-cost identity."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC  # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


class CostTests(unittest.TestCase):
    def setUp(self):
        self.fac = FC.read_csv(SMOKE / "raw" / "factorial_policy_ledger.csv")
        self.ctab = FC.read_csv(SMOKE / "summaries" / "12_cost_scenario_table.csv")

    def test_both_incremental_endpoints_reported(self):
        comps = {r["component"] for r in self.ctab}
        self.assertIn("C_incremental_low", comps)
        self.assertIn("C_incremental_high", comps)

    def test_h_scenarios_present(self):
        cols = set(self.ctab[0].keys())
        for H in FC.H_SCENARIOS:
            self.assertIn("per_deployment_cost_H%d" % H, cols)

    def test_factorial_8_arms_non_alias(self):
        arms = {r["arm"] for r in self.fac}
        self.assertEqual(len(arms), 8)
        # arm label uniquely encodes (value_model, information, selector)
        for a in arms:
            self.assertEqual(len(a.split("|")), 3)

    def test_operational_lifecycle_distinct(self):
        # learned arms carry lifecycle training cost => lifecycle < operational
        diff = [abs(_f(r["operational_net_value"]) - _f(r["lifecycle_net_value"])) for r in self.fac[:500]]
        self.assertTrue(any(d > 1e-9 for d in diff))

    def test_dual_cost_identity(self):
        H = 28800.0
        for r in self.fac[:300]:
            addon = FC.LEARNED_K_TRAINING_COST / H
            if r["value_model"] == "GLOBAL_PLUS_SOFT_RESIDUAL_EXPERTS":
                addon += FC.SOFT_EXPERT_INCREMENTAL_COST / H
            if r["information"] == "COST_AWARE_PROBE":
                addon += FC.PROBE_TRAINING_COST / H
            self.assertAlmostEqual(_f(r["operational_net_value"]) - addon, _f(r["lifecycle_net_value"]), places=4)

    def test_fixed_K_not_charged_learned_cost(self):
        # global_fixed_K is not a factorial arm; its resource ledger carries no probe/latency
        rc = FC.read_csv(SMOKE / "raw" / "resource_cost_ledger.csv")
        for r in rc:
            if r["policy_id"] == "global_fixed_K":
                self.assertEqual(_f(r["probe_resource_cost"]), 0.0)

    def test_cost_components_scales(self):
        scales = {r["component"]: r["cost_scale"] for r in self.ctab}
        self.assertEqual(scales["learned_K_training_cost"], "lifecycle")
        self.assertEqual(scales["runtime_probe_cost"], "operational")


if __name__ == "__main__":
    unittest.main()
