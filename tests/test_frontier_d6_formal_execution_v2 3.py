"""D6 Corrigendum V1 FORMAL FORWARD-PATH tests (§9) — prove a valid secret seed ACTUALLY executes
generate->reduce->validate->freeze/seal, not just that bad inputs are refused. The end-to-end run uses temp
secret seed files OUTSIDE the repo, test-only non-evidentiary configs, and temp output paths; it never touches
the formal output dirs, never registers the author's commitments, and leaks no seed into the repo.

The test secret seeds are arbitrary fixed byte strings (NOT chosen for any scientific outcome); the tests assert
implementation/data integrity and that the experiment COMPLETED, accepting either SUPPORTED or NOT_SUPPORTED."""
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
from opal import frontier_d6_gate as GATE          # noqa: E402
from opal import frontier_d6_common as D6          # noqa: E402
from opal import reduce_frontier_d6 as RED         # noqa: E402
from opal import validate_frontier_d6 as VAL       # noqa: E402
from opal import frontier_d5_common as FC          # noqa: E402

SCRATCH = Path("/private/tmp/claude-501/-Users-bella-PycharmProjects-pythonProject-mard/"
               "5d5e324a-dd9a-4658-a5b3-f4f45be72bd5/scratchpad")
CAL_CFG = "config/opal_frontier_g3_d6_calibration_v1.json"
VAL_CFG = "config/opal_frontier_g3_d6_independent_validation_v1.json"
# arbitrary fixed 48-byte test secrets (NOT selected for any scientific result)
CAL_SECRET = b"D6_FORMAL_EXEC_TEST_CALIBRATION_SECRET_v2_arb01"
VAL_SECRET = b"D6_FORMAL_EXEC_TEST_VALIDATION__SECRET_v2_arb02"

_WORK = None
_E2E = {}


def setUpModule():
    global _WORK, _E2E
    _WORK = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="d6fx_"))
    cal_seed = _WORK / "calibration_seed.bin"; cal_seed.write_bytes(CAL_SECRET)
    val_seed = _WORK / "validation_seed.bin"; val_seed.write_bytes(VAL_SECRET)
    cal_com = hashlib.sha256(CAL_SECRET).hexdigest()
    val_com = hashlib.sha256(VAL_SECRET).hexdigest()
    commits = _WORK / "commitments.json"
    readiness = GATE.build_temp_v3_readiness(_WORK)             # a VALID V3 readiness that passes the runtime gate
    cal_out = _WORK / "calibration"; val_out = _WORK / "validation"
    cal_freeze = _WORK / "cal_freeze.json"; val_seal = _WORK / "val_seal.json"
    reg = GATE.register_run_commitments(cal_com, val_com, commitments_path=str(commits))
    rc = GATE.calibration(str(cal_seed), output_dir=str(cal_out), commitments_path=str(commits),
                          freeze_path=str(cal_freeze), readiness_path=str(readiness), config_path=CAL_CFG, evidentiary=False)
    rv = None
    if rc.get("validation_permitted"):
        rv = GATE.independent_validation(str(val_seed), output_dir=str(val_out), commitments_path=str(commits),
                                         freeze_path=str(cal_freeze), seal_path=str(val_seal), calibration_dir=str(cal_out),
                                         config_path=VAL_CFG, readiness_path=str(readiness), evidentiary=False)
    _E2E.update(dict(work=_WORK, cal_seed=cal_seed, val_seed=val_seed, cal_com=cal_com, val_com=val_com,
                     commits=commits, readiness=readiness, cal_out=cal_out, val_out=val_out,
                     cal_freeze=cal_freeze, val_seal=val_seal, register=reg, rc=rc, rv=rv))


def tearDownModule():
    if _WORK and _WORK.exists():
        shutil.rmtree(_WORK, ignore_errors=True)


class ForwardPathTests(unittest.TestCase):
    def test_01_commitments_registered(self):
        self.assertTrue(_E2E["register"]["registered"])

    def test_02_calibration_actually_ran(self):
        self.assertTrue(_E2E["rc"]["ran"])
        self.assertTrue(_E2E["rc"]["published"])

    def test_03_calibration_volumes(self):
        meta = FC.load_json(_E2E["cal_out"] / "generate_meta.json")
        self.assertEqual(meta["total_fixtures"], 640)          # 140 tuning + 500 lock
        self.assertEqual(meta["total_banks"], 128000)

    def test_04_calibration_not_invalid(self):
        st = FC.load_json(_E2E["cal_out"] / "reports" / "00_run_status.json")
        self.assertEqual(st["primary_claim_status"], "NOT_EVALUATED_CALIBRATION")
        self.assertIn(st["calibration_lock_status"], ("CALIBRATION_LOCK_PASSED", "CALIBRATION_LOCK_FAILED_FALLBACK"))

    def test_05_calibration_validator_pass(self):
        v = FC.load_json(_E2E["cal_out"] / "reports" / "d6_formal_validation.json")
        self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_PASS")
        self.assertEqual(v["run_role"], "CALIBRATION")

    def test_06_calibration_freeze_written(self):
        frz = FC.load_json(_E2E["cal_freeze"])
        self.assertIn(frz["status"], ("CALIBRATION_LOCK_PASSED", "CALIBRATION_LOCK_FAILED_FALLBACK"))
        self.assertFalse(frz["second_tau_tried"])
        if frz["status"] == "CALIBRATION_LOCK_PASSED":
            self.assertIsNotNone(frz["tau"])
            self.assertTrue(frz["validation_permitted"])

    def test_07_validation_uses_frozen_tau_no_select(self):
        if not _E2E["rv"]:
            self.skipTest("calibration lock did not pass with this arbitrary test seed")
        frz = FC.load_json(_E2E["cal_freeze"])
        p3 = FC.load_json(_E2E["val_out"] / "reports" / "03_threshold_freeze_manifest.json")
        self.assertEqual(p3["tau"], frz["tau"])
        self.assertEqual(p3["tau_source"], "calibration_freeze")
        self.assertFalse(p3["select_tau_called_in_validation"])
        self.assertEqual(len(FC.read_csv(_E2E["val_out"] / "raw" / "threshold_candidate_ledger.csv")), 0)

    def test_08_validation_actually_ran_and_volumes(self):
        self.assertIsNotNone(_E2E["rv"], "validation should run when calibration locked")
        self.assertTrue(_E2E["rv"]["ran"] and _E2E["rv"]["published"])
        meta = FC.load_json(_E2E["val_out"] / "generate_meta.json")
        self.assertEqual(meta["total_fixtures"], 900)          # 400 NULL val + 500 POS val
        self.assertEqual(meta["total_banks"], 180000)

    def test_09_validation_completed_supported_or_not(self):
        st = FC.load_json(_E2E["val_out"] / "reports" / "00_run_status.json")
        self.assertIn(st["primary_claim_status"], ("SUPPORTED", "NOT_SUPPORTED"))
        v = FC.load_json(_E2E["val_out"] / "reports" / "d6_formal_validation.json")
        self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_PASS")   # integrity PASS regardless of scientific verdict

    def test_10_validation_cp_n_is_400_not_banks(self):
        p4 = FC.load_json(_E2E["val_out"] / "reports" / "04_primary_claim.json")
        self.assertEqual(p4["cp_n"], 400)                      # distinct fixtures, not 80,000 banks

    def test_11_final_seal_single_run(self):
        seal = FC.load_json(_E2E["val_seal"])
        self.assertTrue(seal["single_run_completed"])
        self.assertFalse(seal["rerun_permitted"])
        self.assertEqual(seal["sensitivity_role"], "ESTIMATION_ONLY")

    def test_12_cross_run_fixtures_disjoint(self):
        cal = {r["fixture_id"] for r in FC.read_csv(_E2E["cal_out"] / "raw" / "fixture_registry.csv")}
        val = {r["fixture_id"] for r in FC.read_csv(_E2E["val_out"] / "raw" / "fixture_registry.csv")}
        self.assertEqual(len(cal & val), 0)

    def test_13_no_seed_leak_into_outputs(self):
        for d in (_E2E["cal_out"], _E2E["val_out"]):
            self.assertTrue(VAL._no_seed_plaintext(d))
        for d in (_E2E["cal_out"], _E2E["val_out"]):
            for p in d.rglob("*"):
                if p.is_file():
                    self.assertNotIn(CAL_SECRET, p.read_bytes())
                    self.assertNotIn(VAL_SECRET, p.read_bytes())


class RejectionTests(unittest.TestCase):
    def _fresh(self):
        w = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="d6rej_"))
        return w

    def test_wrong_role_seed_rejected(self):
        # validation seed presented to the calibration commitment slot -> commitment mismatch
        w = self._fresh()
        try:
            seed = w / "s.bin"; seed.write_bytes(os.urandom(32))
            commits = w / "c.json"
            GATE.register_run_commitments("a" * 64, "b" * 64, commitments_path=str(commits))
            ok, dg, reason = GATE._verify_seed(str(seed), "a" * 64)
            self.assertFalse(ok); self.assertEqual(reason, "SEED_COMMITMENT_MISMATCH")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_identical_cal_val_commitment_rejected(self):
        w = self._fresh()
        try:
            r = GATE.register_run_commitments("c" * 64, "c" * 64, commitments_path=str(w / "c.json"))
            self.assertFalse(r["registered"])
            self.assertEqual(r["reason"], "CALIBRATION_AND_VALIDATION_COMMITMENTS_IDENTICAL")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_repo_internal_seed_path_rejected(self):
        with self.assertRaises(ValueError):
            D6.read_seed_file("config/opal_frontier_g3_d6_calibration_v1.json")

    def test_commitment_registry_no_overwrite(self):
        w = self._fresh()
        try:
            c = w / "c.json"
            self.assertTrue(GATE.register_run_commitments("a" * 64, "b" * 64, commitments_path=str(c))["registered"])
            r2 = GATE.register_run_commitments("d" * 64, "e" * 64, commitments_path=str(c))
            self.assertFalse(r2["registered"])
            self.assertEqual(r2["reason"], "COMMITMENT_REGISTRY_ALREADY_EXISTS_REFUSING_OVERWRITE")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_calibration_output_no_rerun(self):
        # a second calibration into the already-published temp dir is refused
        seed = _E2E["cal_seed"]
        r = GATE.calibration(str(seed), output_dir=str(_E2E["cal_out"]), commitments_path=str(_E2E["commits"]),
                             freeze_path=str(_E2E["cal_freeze"]), readiness_path=str(_E2E["readiness"]),
                             config_path=CAL_CFG, evidentiary=False)
        self.assertFalse(r["ran"])
        self.assertEqual(r["reason"], "CALIBRATION_OUTPUT_EXISTS_REFUSING_RERUN")

    def test_validation_no_rerun_when_sealed(self):
        if not _E2E["rv"]:
            self.skipTest("no validation run")
        r = GATE.independent_validation(str(_E2E["val_seed"]), output_dir=str(_E2E["val_out"]),
                                        commitments_path=str(_E2E["commits"]), freeze_path=str(_E2E["cal_freeze"]),
                                        seal_path=str(_E2E["val_seal"]), calibration_dir=str(_E2E["cal_out"]),
                                        config_path=VAL_CFG, readiness_path=str(_E2E["readiness"]), evidentiary=False)
        self.assertFalse(r["ran"])
        self.assertIn(r["reason"], ("VALIDATION_OUTPUT_EXISTS_REFUSING_RERUN", "VALIDATION_ALREADY_SEALED_SINGLE_RUN_ONLY"))

    def test_calibration_freeze_tamper_rejected(self):
        # tamper the frozen tau -> validation refuses (calibration output run-seal / drift or tau mismatch)
        if not _E2E["rc"].get("validation_permitted"):
            self.skipTest("no passed calibration")
        w = self._fresh()
        try:
            frz = FC.load_json(_E2E["cal_freeze"]); frz["tau"] = (frz["tau"] or 0.0) + 0.5
            bad = w / "bad_freeze.json"; FC.write_json(bad, frz)
            out = w / "v"
            r = GATE.independent_validation(str(_E2E["val_seed"]), output_dir=str(out), commitments_path=str(_E2E["commits"]),
                                            freeze_path=str(bad), seal_path=str(w / "seal.json"), calibration_dir=str(_E2E["cal_out"]),
                                            config_path=VAL_CFG, readiness_path=str(_E2E["readiness"]), evidentiary=False)
            # the freeze's run-seal no longer matches the (unchanged) calibration output -> drift refusal,
            # OR the tampered tau propagates and the validator rejects; either way NOT published
            self.assertFalse(r.get("published", False))
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_validation_seed_equals_calibration_rejected(self):
        if not _E2E["rc"].get("validation_permitted"):
            self.skipTest("no passed calibration")
        w = self._fresh()
        try:
            # register a registry whose validation commitment == calibration commitment's seed
            commits = w / "c.json"
            FC.write_json(commits, {"schema": "OPAL_FRONTIER_G3_D6_RUN_COMMITMENTS_V1",
                                    "calibration_commitment_sha256": _E2E["cal_com"],
                                    "validation_commitment_sha256": hashlib.sha256(CAL_SECRET).hexdigest()})
            r = GATE.independent_validation(str(_E2E["cal_seed"]), output_dir=str(w / "v"), commitments_path=str(commits),
                                            freeze_path=str(_E2E["cal_freeze"]), seal_path=str(w / "s.json"),
                                            calibration_dir=str(_E2E["cal_out"]), config_path=VAL_CFG, readiness_path=str(_E2E["readiness"]), evidentiary=False)
            self.assertFalse(r["ran"])
            self.assertIn(r["reason"], ("VALIDATION_AND_CALIBRATION_COMMITMENTS_IDENTICAL", "VALIDATION_SEED_EQUALS_CALIBRATION_SEED"))
        finally:
            shutil.rmtree(w, ignore_errors=True)


class MutationAndSemanticTests(unittest.TestCase):
    def test_tuning_row_injected_into_validation_rejected(self):
        if not _E2E["rv"]:
            self.skipTest("no validation run")
        w = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="d6mv_"))
        try:
            d = w / "val"; shutil.copytree(_E2E["val_out"], d)
            # inject a NULL_TUNING campaign into the potential-outcome ledger so a tuning partition appears
            po = FC.read_csv(d / "raw" / "potential_outcome_ledger.csv")
            inj = dict(po[0]); inj["partition"] = "NULL_TUNING"; inj["campaign_id"] = "NULL_TUNING:FXD6_injected:0"
            inj["bank_id"] = "NULL_TUNING:FXD6_injected:0:0"
            FC.write_csv(d / "raw" / "potential_outcome_ledger.csv", po + [inj])
            v = VAL.validate(d, frozen_tau=FC.load_json(_E2E["cal_freeze"])["tau"], calibration_dir=str(_E2E["cal_out"]))
            self.assertEqual(v["status"], "D6_FORMAL_VALIDATION_FAILED")
            self.assertIn("V1_no_tuning_or_lock_rows", v["failed"])
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_cross_run_fixture_overlap_rejected(self):
        if not _E2E["rv"]:
            self.skipTest("no validation run")
        # a validation dir whose fixtures overlap the calibration set must fail cross-run disjointness
        v = VAL.validate(_E2E["val_out"], frozen_tau=FC.load_json(_E2E["cal_freeze"])["tau"],
                         calibration_dir=str(_E2E["val_out"]))   # compare val against itself -> full overlap
        self.assertIn("V7_cross_run_disjoint", v["failed"])

    def test_not_supported_is_a_completed_experiment(self):
        # force a NOT_SUPPORTED by reducing the validation raw with a very low frozen tau (all NULL flag)
        if not _E2E["rv"]:
            self.skipTest("no validation run")
        w = Path(tempfile.mkdtemp(dir=str(SCRATCH), prefix="d6ns_"))
        try:
            d = w / "val"; shutil.copytree(_E2E["val_out"], d)
            red = RED.reduce_run(d, frozen_tau=D6.D6C.NEG_INF)     # tau=-inf -> every NULL flags -> FPR=1
            self.assertEqual(red["status"], "NOT_SUPPORTED")       # a COMPLETED experiment, not INVALID
            self.assertNotEqual(red["status"], "INVALID_IMPLEMENTATION")
        finally:
            shutil.rmtree(w, ignore_errors=True)

    def test_scorer_equivalence_zero(self):
        eq = D6.scorer_equivalence(100)
        self.assertTrue(eq["equivalent"])
        self.assertEqual(eq["max_abs_diff"], 0.0)

    def test_smoke_writes_no_formal_freeze_or_seal(self):
        # the module-level e2e used TEMP freeze/seal; the real formal freeze/seal must not exist
        self.assertFalse((ROOT / "governance" / "OPAL_FRONTIER_G3_D6_CALIBRATION_FREEZE_V1.json").is_file())
        self.assertFalse((ROOT / "governance" / "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_SEAL_V1.json").is_file())
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_calibration_v1").exists())
        self.assertFalse((ROOT / "outputs" / "opal_frontier_g3_d6_independent_validation_v1").exists())

    def test_history_zero_drift_after_formal_e2e(self):
        imm = GATE.immutability_drift()
        self.assertTrue(imm["zero_drift"])
        self.assertEqual(imm["d5_dev_raw_changed"], [])


if __name__ == "__main__":
    unittest.main()
