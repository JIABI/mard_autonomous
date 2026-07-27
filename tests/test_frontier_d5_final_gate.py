"""Final-gate tests: protected history unchanged, dev gate-check creates no output, smoke non-evidentiary,
deterministic smoke, readiness binding, lock-validation blocked, immutability of v3/D2 frozen objects."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402
from opal import frontier_d5_gate as G              # noqa: E402

SMOKE = ROOT / "outputs" / "opal_frontier_g3_d5_smoke_v3"
DEV_DIR = ROOT / "outputs" / "opal_frontier_g3_d5_development_v3"


class FinalGateTests(unittest.TestCase):
    def test_protected_history_unchanged(self):
        ok, drift = FC.verify_baseline()
        self.assertTrue(ok, drift[:5])

    def test_dev_gate_check_no_output(self):
        existed = DEV_DIR.exists()
        out = G.dev_gate_check()
        self.assertFalse(out["development_output_created"])
        self.assertFalse(DEV_DIR.exists() and not existed)

    def test_smoke_non_evidentiary(self):
        red = FC.load_json(SMOKE / "reduction_result.json")
        self.assertFalse(red["evidentiary"])
        self.assertEqual(red["claim_status"], "NOT_EVALUATED_SMOKE")

    def test_v3_frozen_config_immutable(self):
        freeze = FC.load_json(FC.V3_FREEZE)
        self.assertEqual(FC.sha_file(FC.CONFIG_FROZEN), freeze["frozen_config_sha256"])

    def test_d2_fingerprint_immutable(self):
        import hashlib, json
        m = FC.load_json(FC.ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json")["separated_hashes"]
        raw = FC.ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000" / "raw"
        fs = sorted(raw.iterdir(), key=lambda p: p.name)
        fp = hashlib.sha256(json.dumps([[p.name, p.stat().st_size] for p in fs]).encode()).hexdigest()
        self.assertEqual(fp, m["raw_fingerprint_name_size"])

    def test_readiness_binding_hashes(self):
        hashes = G.rebind_hashes()
        self.assertEqual(hashes["frozen_config_sha256"], FC.sha_file(FC.CONFIG_FROZEN))
        self.assertEqual(hashes["implementation_code_hash"], G.code_tree_hash())

    def test_lock_validation_gate_missing_markers(self):
        adj = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DEVELOPMENT_ADJUDICATION_V3.json"
        frz = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_LOCK_MODEL_FREEZE_V3.json"
        self.assertFalse(adj.exists())
        self.assertFalse(frz.exists())

    def test_corrective_task_creates_no_new_dev_output(self):
        # development completed legitimately (corrective-task premise); the invariant now is that the
        # corrective reanalysis neither re-created nor modified the development output (generator not invoked)
        from opal import corrective_reanalysis_v1 as CR
        if DEV_DIR.exists():
            v = CR.verify_source_unchanged()
            self.assertEqual(v["source_raw_changed_files"], [])
            self.assertFalse(v["source_generation_manifest_changed"])
            cm = FC.load_json(DEV_DIR.parent / "opal_frontier_g3_d5_development_v3_corrective_reanalysis_v1" / "corrective_reanalysis_manifest.json")
            self.assertEqual(cm.get("generator_invocation_count"), 0)
        else:
            self.assertFalse(DEV_DIR.exists())


if __name__ == "__main__":
    unittest.main()
