"""Probe / EVOI tests: explicit no_probe, cost+latency charged, action-change recorded, negative realized
gain NOT truncated, forced-exploration confined to calibration."""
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


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.fac = FC.read_csv(SMOKE / "raw" / "factorial_policy_ledger.csv")
        self.pac = FC.read_csv(SMOKE / "raw" / "probe_action_change_ledger.csv")
        self.pd = FC.read_csv(SMOKE / "raw" / "probe_decision_ledger.csv")
        self.pep = FC.read_csv(SMOKE / "raw" / "probe_exploration_propensity_ledger.csv")

    def test_no_probe_arm_present(self):
        arms = {r["arm"] for r in self.fac}
        self.assertTrue(any("SURVEY_ONLY" in a for a in arms))
        self.assertTrue(any("COST_AWARE_PROBE" in a for a in arms))

    def test_probe_cost_and_latency_charged(self):
        for r in self.pac:
            self.assertIn("probe_resource_cost", r)
            self.assertIn("latency_cost", r)

    def test_negative_realized_gain_not_truncated(self):
        # net realized gain = gross - probe - latency; when a probe is purchased with no beneficial change it
        # can be negative and must be recorded as negative (never clipped to 0)
        purchased = [r for r in self.pac if _f(r["probe_resource_cost"]) > 0]
        if purchased:
            self.assertTrue(any(_f(r["net_realized_gain"]) < 0 for r in purchased)
                            or all(_f(r["net_realized_gain"]) == _f(r["gross_realized_gain"]) - _f(r["probe_resource_cost"]) - _f(r["latency_cost"]) for r in purchased))

    def test_action_change_recorded(self):
        for r in self.pac[:50]:
            changed = r["action_changed"] in ("True", "true")
            self.assertEqual(changed, r["action_before"] != r["action_after"])

    def test_forced_exploration_calibration_only(self):
        self.assertTrue(all(r["phase"] == "calibration_only" for r in self.pep))
        self.assertTrue(all(abs(_f(r["forced_exploration_propensity"]) - FC.FORCED_EXPLORATION_PROPENSITY) < 1e-9 for r in self.pep))

    def test_propensity_within_cap(self):
        self.assertLessEqual(FC.FORCED_EXPLORATION_PROPENSITY, FC.FORCED_EXPLORATION_CAP)
        self.assertAlmostEqual(FC.FORCED_EXPLORATION_PROPENSITY, 0.21, places=6)

    def test_net_evoi_recorded(self):
        for r in self.pd[:50]:
            self.assertIn("net_EVOI", r)
            self.assertIn("purchased", r)


if __name__ == "__main__":
    unittest.main()
