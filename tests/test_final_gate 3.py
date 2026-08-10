"""Mutation tests for the adoption-v4 FINAL GATE (governance/adoption_v4_final_gate.py).

These do not depend on the heavy smoke fixture. They drive the gate's --check-only path with
temporary readiness files (via --readiness) so the real FINAL_ADOPTION_V4_READINESS.json is never
touched, and assert that the gate REFUSES: a missing readiness, a NOT_READY readiness, a readiness
whose bound code hashes no longer match the current files, and a readiness whose recorded
smoke/reanalysis reports are missing.
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GATE = ROOT / "governance" / "adoption_v4_final_gate.py"

# import the gate module to reuse its current-code-hash computation
_spec = importlib.util.spec_from_file_location("adoption_v4_final_gate", GATE)
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


def run_check(readiness_path):
    r = subprocess.run([sys.executable, str(GATE), "--check-only", "--readiness", str(readiness_path)],
                       capture_output=True, text=True)
    out = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
    return r.returncode, out


def write(tmp, obj):
    p = Path(tmp) / "FINAL_ADOPTION_V4_READINESS.json"
    p.write_text(json.dumps(obj, indent=2))
    return p


class FinalGateTests(unittest.TestCase):
    def test_rejects_missing_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, out = run_check(Path(tmp) / "nope.json")
            self.assertNotEqual(rc, 0)
            self.assertEqual(out.get("status"), "NO_READINESS_FILE")

    def test_rejects_not_ready_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, {"status": "NOT_READY_ADOPTION_V4_FINAL_GATE_INCOMPLETE",
                            "development_permitted": False,
                            "readiness_bound_to_code_hashes": G.code_hashes(),
                            "gate_detail": {"recorded_paths": {}}})
            rc, out = run_check(p)
            self.assertNotEqual(rc, 0)
            self.assertFalse(out["development_permitted"])

    def test_rejects_hash_mismatch(self):
        # READY + permitted, but bound hashes do not match current files -> stale -> refuse
        with tempfile.TemporaryDirectory() as tmp:
            bad = {k: "0" * 64 for k in G.code_hashes()}
            p = write(tmp, {"status": G.READY_MARKER, "development_permitted": True,
                            "readiness_bound_to_code_hashes": bad,
                            "gate_detail": {"recorded_paths": {}}})
            rc, out = run_check(p)
            self.assertNotEqual(rc, 0)
            self.assertFalse(out["code_hashes_match_current"])
            self.assertTrue(out["stale_readiness"])

    def test_rejects_missing_smoke_report(self):
        # correct current hashes, but the recorded smoke/reanalysis reports are absent -> live gates fail
        with tempfile.TemporaryDirectory() as tmp:
            p = write(tmp, {"status": G.READY_MARKER, "development_permitted": True,
                            "readiness_bound_to_code_hashes": G.code_hashes(),
                            "gate_detail": {"recorded_paths": {"smoke": "does/not/exist",
                                                               "reanalysis": "does/not/exist",
                                                               "test_evidence": "does/not/exist"}}})
            rc, out = run_check(p)
            self.assertNotEqual(rc, 0)
            self.assertTrue(out["code_hashes_match_current"])           # hashes fine
            self.assertFalse(out["live_gates"]["smoke_validator_pass"]) # but reports missing
            self.assertFalse(out["development_permitted"])

    def test_write_readiness_not_ready_when_gates_fail(self):
        # --write-readiness with bogus inputs must ATOMICALLY write a NOT_READY file, exit non-zero
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "FINAL_ADOPTION_V4_READINESS.json"
            r = subprocess.run([sys.executable, str(GATE), "--write-readiness",
                                "--smoke", "does/not/exist", "--reanalysis", "does/not/exist",
                                "--test-evidence", "does/not/exist", "--readiness", str(rp)],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertTrue(rp.is_file())
            v = json.loads(rp.read_text())
            self.assertFalse(v["development_permitted"])
            self.assertEqual(v["status"], "NOT_READY_ADOPTION_V4_FINAL_GATE_INCOMPLETE")
            self.assertTrue((Path(tmp) / "FINAL_ADOPTION_V4_READINESS.md").is_file())


if __name__ == "__main__":
    unittest.main()
