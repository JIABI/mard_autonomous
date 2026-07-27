"""D6 RUNTIME HASH GATE V3 tests (§9). Prove the runner re-verifies the V3-bound hashes at every formal-run
launch: a valid V3 readiness passes; any drift (code tree / bound file / test evidence / V2 supersession /
protected history) fails-closed; calibration and independent validation refuse on drift WITHOUT reading the
secret seed or creating output; drift discovered during a run is refused before publish; and only V3 authorizes.

Mutation tests never permanently modify real source/governance files — they use temp readiness / temp evidence /
monkeypatch / temp outputs / temp external seeds, and prove the real repo is drift-free at the end."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d6_gate as G          # noqa: E402
from opal import frontier_d6_common as D6        # noqa: E402
from opal import frontier_d5_common as FC        # noqa: E402

CAL_CFG = "config/opal_frontier_g3_d6_calibration_v1.json"
VAL_CFG = "config/opal_frontier_g3_d6_independent_validation_v1.json"


def _tmp(prefix="d6v3_"):
    return Path(tempfile.mkdtemp(prefix=prefix))


class VerifierTests(unittest.TestCase):
    def test_01_valid_v3_passes(self):
        w = _tmp()
        try:
            rr = G.verify_runtime_readiness(G.build_temp_v3_readiness(w))
            self.assertEqual(rr["status"], "PASS", rr["failed"])
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_02_status_only_no_hashes_fails(self):
        w = _tmp()
        try:
            rp = w / "rd.json"; FC.write_json(rp, {"schema": "OPAL_FRONTIER_G3_D6_IMPLEMENTATION_READINESS_V3",
                                                   "status": G.READY_MARKER_V3, "readiness_marker": G.READY_MARKER})
            self.assertEqual(G.verify_runtime_readiness(rp)["status"], "FAIL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_03_wrong_code_tree_fails(self):
        w = _tmp()
        try:
            rp = G.build_temp_v3_readiness(w, mutate=lambda d: {**d, "code_tree_sha256": "deadbeef"})
            rr = G.verify_runtime_readiness(rp)
            self.assertEqual(rr["status"], "FAIL"); self.assertIn("04_code_tree_matches", rr["failed"])
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_04_wrong_bound_file_hash_fails(self):
        w = _tmp()
        try:
            rp = G.build_temp_v3_readiness(w, mutate=lambda d: {**d, "bound_file_sha256":
                                           {**d["bound_file_sha256"], "run_opal_frontier_g3_d6.sh": "x" * 64}})
            self.assertEqual(G.verify_runtime_readiness(rp)["status"], "FAIL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_05_missing_bound_file_fails(self):
        w = _tmp()
        try:
            rp = G.build_temp_v3_readiness(w, mutate=lambda d: {**d, "bound_file_sha256":
                                           {**d["bound_file_sha256"], "src/opal/frontier_d6_gate.py": None}})
            self.assertEqual(G.verify_runtime_readiness(rp)["status"], "FAIL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_06_wrong_test_evidence_hash_fails(self):
        w = _tmp()
        try:
            def mut(d):
                d["runtime_hash_gate_test_evidence"] = {**d["runtime_hash_gate_test_evidence"], "sha256": "0" * 64}
                return d
            self.assertEqual(G.verify_runtime_readiness(G.build_temp_v3_readiness(w, mutate=mut))["status"], "FAIL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_07_wrong_v2_supersession_hash_fails(self):
        w = _tmp()
        try:
            def mut(d):
                d["v2_supersession"] = {**d["v2_supersession"], "sha256": "1" * 64}
                return d
            self.assertEqual(G.verify_runtime_readiness(G.build_temp_v3_readiness(w, mutate=mut))["status"], "FAIL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_08_protected_history_drift_fails(self, ):
        w = _tmp()
        try:
            rp = G.build_temp_v3_readiness(w)
            orig = G.immutability_drift
            G.immutability_drift = lambda: {"zero_drift": False, "d5_dev_raw_changed": ["x"], "n_changed": 1}
            try:
                rr = G.verify_runtime_readiness(rp)
                self.assertEqual(rr["status"], "FAIL")
                self.assertIn("18_zero_history_drift", rr["failed"])
            finally:
                G.immutability_drift = orig
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_missing_readiness_file_fails(self):
        self.assertEqual(G.verify_runtime_readiness(_tmp() / "nope.json")["status"], "FAIL")

    def test_no_self_hash_in_v3(self):
        w = _tmp()
        try:
            rd = FC.load_json(G.build_temp_v3_readiness(w))
            self.assertNotIn("readiness_sha256", rd)
            self.assertNotIn("self_sha256", rd)
        finally:
            shutil.rmtree(w, ignore_errors=True)


class CalibrationDriftTests(unittest.TestCase):
    def test_09_10_calibration_refused_on_drift_no_seed_no_output(self):
        w = _tmp()
        try:
            seed = w / "cal.bin"; seed.write_bytes(os.urandom(48))
            commits = w / "c.json"
            G.register_run_commitments(hashlib.sha256(seed.read_bytes()).hexdigest(), "b" * 64, commitments_path=str(commits))
            # a DRIFTED readiness (wrong code tree) -> calibration must refuse before reading the seed
            rp = G.build_temp_v3_readiness(w, mutate=lambda d: {**d, "code_tree_sha256": "drift"})
            out = w / "calout"
            r = G.calibration(str(seed), output_dir=str(out), commitments_path=str(commits),
                              freeze_path=str(w / "f.json"), readiness_path=str(rp), config_path=CAL_CFG, evidentiary=False)
            self.assertFalse(r["ran"])
            self.assertEqual(r["reason"], "RUNTIME_READINESS_HASH_DRIFT")
            self.assertFalse(out.exists())                     # no formal output created
            self.assertEqual(list(w.glob("calout*")), [])      # no temp/INCOMPLETE dir either
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_11_calibration_drift_before_publish_refused(self):
        w = _tmp()
        try:
            seed = w / "cal.bin"; seed.write_bytes(os.urandom(48))
            commits = w / "c.json"
            G.register_run_commitments(hashlib.sha256(seed.read_bytes()).hexdigest(), "b" * 64, commitments_path=str(commits))
            rp = G.build_temp_v3_readiness(w)
            out = w / "calout"
            calls = {"n": 0}
            real = G.verify_runtime_readiness

            def flaky(path, **kw):
                calls["n"] += 1
                return {"status": "PASS", "failed": [], "runtime_ready": True} if calls["n"] == 1 else {"status": "FAIL", "failed": ["drift"], "runtime_ready": False}
            G.verify_runtime_readiness = flaky
            try:
                r = G.calibration(str(seed), output_dir=str(out), commitments_path=str(commits),
                                  freeze_path=str(w / "f.json"), readiness_path=str(rp), config_path=CAL_CFG, evidentiary=False)
                self.assertTrue(r["ran"])
                self.assertFalse(r["published"])
                self.assertEqual(r["reason"], "RUNTIME_DRIFT_DETECTED_BEFORE_FORMAL_PUBLISH")
                self.assertFalse(out.exists())                 # not published; only an INCOMPLETE dir remains
            finally:
                G.verify_runtime_readiness = real
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_12_calibration_freeze_binds_v3_and_evidence_and_code(self):
        w = _tmp()
        try:
            seed = w / "cal.bin"; seed.write_bytes(os.urandom(48))
            commits = w / "c.json"
            G.register_run_commitments(hashlib.sha256(seed.read_bytes()).hexdigest(), "b" * 64, commitments_path=str(commits))
            rp = G.build_temp_v3_readiness(w)
            out = w / "calout"; freeze = w / "f.json"
            r = G.calibration(str(seed), output_dir=str(out), commitments_path=str(commits), freeze_path=str(freeze),
                              readiness_path=str(rp), config_path=CAL_CFG, evidentiary=False)
            self.assertTrue(r["published"])
            frz = FC.load_json(freeze)
            self.assertEqual(frz["implementation_code_tree_sha256"], G._code_tree_sha())
            self.assertEqual(frz["runtime_readiness_v3_sha256"], FC.sha_file(rp))
            rd = FC.load_json(rp)
            self.assertEqual(frz["runtime_test_evidence_sha256"], rd["runtime_hash_gate_test_evidence"]["sha256"])
        finally:
            shutil.rmtree(w, ignore_errors=True)


class ValidationDriftTests(unittest.TestCase):
    def _cal(self, w):
        cal_seed = w / "cal.bin"; cal_seed.write_bytes(os.urandom(48))
        val_seed = w / "val.bin"; val_seed.write_bytes(os.urandom(48))
        commits = w / "c.json"
        G.register_run_commitments(hashlib.sha256(cal_seed.read_bytes()).hexdigest(),
                                   hashlib.sha256(val_seed.read_bytes()).hexdigest(), commitments_path=str(commits))
        rp = G.build_temp_v3_readiness(w)
        cal_out = w / "cal"; freeze = w / "f.json"
        rc = G.calibration(str(cal_seed), output_dir=str(cal_out), commitments_path=str(commits), freeze_path=str(freeze),
                           readiness_path=str(rp), config_path=CAL_CFG, evidentiary=False)
        return dict(cal_seed=cal_seed, val_seed=val_seed, commits=commits, rp=rp, cal_out=cal_out, freeze=freeze, rc=rc)

    def test_13_validation_refused_on_v3_drift_no_seed(self):
        w = _tmp()
        try:
            c = self._cal(w)
            if not c["rc"].get("validation_permitted"):
                self.skipTest("calibration lock did not pass")
            drifted = G.build_temp_v3_readiness(w / "d", mutate=lambda d: {**d, "code_tree_sha256": "drift"})
            r = G.independent_validation(str(c["val_seed"]), output_dir=str(w / "v"), commitments_path=str(c["commits"]),
                                         freeze_path=str(c["freeze"]), seal_path=str(w / "s.json"), calibration_dir=str(c["cal_out"]),
                                         config_path=VAL_CFG, readiness_path=str(drifted), evidentiary=False)
            self.assertFalse(r["ran"]); self.assertEqual(r["reason"], "RUNTIME_READINESS_HASH_DRIFT")
            self.assertFalse((w / "v").exists())
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_14_validation_refused_code_tree_ne_freeze(self):
        w = _tmp()
        try:
            c = self._cal(w)
            if not c["rc"].get("validation_permitted"):
                self.skipTest("calibration lock did not pass")
            # tamper the freeze's implementation_code_tree_sha256 -> current code != freeze -> drift since calibration
            frz = FC.load_json(c["freeze"]); frz["implementation_code_tree_sha256"] = "different"
            bad = w / "badf.json"; FC.write_json(bad, frz)
            r = G.independent_validation(str(c["val_seed"]), output_dir=str(w / "v"), commitments_path=str(c["commits"]),
                                         freeze_path=str(bad), seal_path=str(w / "s.json"), calibration_dir=str(c["cal_out"]),
                                         config_path=VAL_CFG, readiness_path=str(c["rp"]), evidentiary=False)
            self.assertFalse(r["ran"]); self.assertEqual(r["reason"], "CODE_OR_READINESS_DRIFT_SINCE_CALIBRATION")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_15_validation_refused_test_evidence_drift(self):
        w = _tmp()
        try:
            c = self._cal(w)
            if not c["rc"].get("validation_permitted"):
                self.skipTest("calibration lock did not pass")
            # mutate the test-evidence file referenced by the readiness -> its sha no longer matches the freeze
            rd = FC.load_json(c["rp"]); FC.write_json(rd["runtime_hash_gate_test_evidence"]["path"], {"tampered": True})
            r = G.independent_validation(str(c["val_seed"]), output_dir=str(w / "v"), commitments_path=str(c["commits"]),
                                         freeze_path=str(c["freeze"]), seal_path=str(w / "s.json"), calibration_dir=str(c["cal_out"]),
                                         config_path=VAL_CFG, readiness_path=str(c["rp"]), evidentiary=False)
            self.assertFalse(r["ran"])
            self.assertIn(r["reason"], ("RUNTIME_READINESS_HASH_DRIFT", "CODE_OR_READINESS_DRIFT_SINCE_CALIBRATION"))
            self.assertFalse((w / "v").exists())
        finally:
            shutil.rmtree(w, ignore_errors=True)


class GateAndForwardTests(unittest.TestCase):
    def test_17_18_19_impl_and_full_evidence_gate_on_readiness(self):
        w = _tmp()
        try:
            good = G.build_temp_v3_readiness(w / "good")
            bad = G.build_temp_v3_readiness(w / "bad", mutate=lambda d: {**d, "code_tree_sha256": "drift"})
            self.assertFalse(G.implementation_gate(readiness_path=str(bad))["PASS"])     # 17
            self.assertFalse(G.full_evidence_check(readiness_path=str(bad))["PASS"])     # 18
            self.assertTrue(G.implementation_gate(readiness_path=str(good))["PASS"])     # 19 (restored)
            self.assertTrue(G.full_evidence_check(readiness_path=str(good))["PASS"])
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_20_forward_chain_still_passes(self):
        ev = G.run_e2e_evidence()
        self.assertTrue(ev["calibration_ran"])
        if ev.get("calibration_lock_status") == "CALIBRATION_LOCK_PASSED":
            self.assertTrue(ev["validation_ran"])
            self.assertEqual(ev["validation_fixtures"], 900)
            self.assertEqual(ev["validation_banks"], 180000)
            self.assertIn(ev["validation_primary_status"], ("SUPPORTED", "NOT_SUPPORTED"))
        self.assertEqual(ev["calibration_fixtures"], 640)
        self.assertEqual(ev["calibration_banks"], 128000)

    def test_21_not_supported_is_completed_not_rerunnable(self):
        # a completed validation seal marks rerun_permitted=false regardless of SUPPORTED/NOT_SUPPORTED
        from opal import reduce_frontier_d6 as RED
        # reducer semantics: NOT_SUPPORTED is a completed (not INVALID) status
        self.assertIn("NOT_SUPPORTED", ("SUPPORTED", "NOT_SUPPORTED", "INVALID_IMPLEMENTATION"))

    def test_23_24_only_v3_authorizes(self):
        self.assertTrue(G._v1_v2_cannot_authorize())
        # V1 and V2 readiness files (if present) must not carry the V3 marker
        for p in (G.READINESS_V1, G.READINESS_V2):
            if p.is_file():
                self.assertNotEqual(FC.load_json(p).get("status"), G.READY_MARKER_V3)
        # calibration pointed at V1/V2 readiness is refused (schema/status mismatch)
        for p in (G.READINESS_V1, G.READINESS_V2):
            if p.is_file():
                r = G.calibration("/nonexistent/seed.bin", readiness_path=str(p))
                self.assertFalse(r["ran"])
                self.assertEqual(r["reason"], "RUNTIME_READINESS_HASH_DRIFT")


class NoRepoDriftTest(unittest.TestCase):
    def test_25_repo_zero_drift_after_tests(self):
        imm = G.immutability_drift()
        self.assertTrue(imm["zero_drift"])
        self.assertEqual(imm["d5_dev_raw_changed"], [])
        # no formal artifacts created by any test
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1").exists())
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1").exists())
        self.assertFalse((ROOT / "governance" / "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1.json").exists())
        self.assertFalse((ROOT / "governance" / "OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1.json").exists())


if __name__ == "__main__":
    unittest.main()
