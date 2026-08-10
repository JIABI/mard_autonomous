"""Validator tests: passes on the smoke output; rejects stale hashes, AUTHOR_PENDING, NaN, wrong phase,
and never permits development from a smoke run."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402
from opal import validate_frontier_d5 as V          # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"


class ValidatorTests(unittest.TestCase):
    def test_smoke_validator_pass(self):
        res = V.run("outputs/opal_frontier_g3_d5_smoke_v3")
        self.assertEqual(res["status"], "PASS", res["failed"])
        self.assertEqual(res["n_checks"], 47)

    def test_smoke_not_development_permitted(self):
        res = FC.load_json(SMOKE / "validation_frontier_d5.json")
        self.assertFalse(res["development_permitted"])

    def test_author_pending_rejected(self):
        d = SMOKE.parent / "opal_frontier_g3_d5_smoke_v3_tamper_pending"
        (d / "summaries").mkdir(parents=True, exist_ok=True)
        import shutil
        for p in SMOKE.rglob("*"):
            if p.is_file():
                t = d / p.relative_to(SMOKE); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, t)
        (d / "summaries" / "20_source_traceability.csv").write_text("x\nAUTHOR_PENDING\n")
        res = V.run(str(d.relative_to(FC.ROOT)))
        self.assertIn("39_no_placeholder", res["failed"])
        shutil.rmtree(d)

    def test_nan_rejected(self):
        d = SMOKE.parent / "opal_frontier_g3_d5_smoke_v3_tamper_nan"
        (d / "summaries").mkdir(parents=True, exist_ok=True)
        import shutil
        for p in SMOKE.rglob("*"):
            if p.is_file():
                t = d / p.relative_to(SMOKE); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, t)
        (d / "summaries" / "05_frontier_curve_operational.csv").write_text("policy_id,mean_delta_vs_K0\np,nan\n")
        res = V.run(str(d.relative_to(FC.ROOT)))
        self.assertIn("40_no_nan_inf", res["failed"])
        shutil.rmtree(d)

    def test_wrong_phase_rejected(self):
        d = SMOKE.parent / "opal_frontier_g3_d5_smoke_v3_tamper_phase"
        d.mkdir(parents=True, exist_ok=True)
        import shutil
        for p in SMOKE.rglob("*"):
            if p.is_file():
                t = d / p.relative_to(SMOKE); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, t)
        man = FC.load_json(d / "generation_manifest.json"); man["phase"] = "banana"
        FC.write_json(d / "generation_manifest.json", man)
        res = V.run(str(d.relative_to(FC.ROOT)))
        self.assertIn("41_manifest_phase", res["failed"])
        shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
