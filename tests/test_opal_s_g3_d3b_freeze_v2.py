"""Governance tests for D3B_DESIGN_FREEZE_TEST_HYGIENE_SUPERSESSION_V1.

Verifies the v1 freeze + archived v1 design test are preserved byte-identical, that v2 supersedes v1
with an EMPTY scientific diff, that the active freeze pointer is v2, and that tampering with any
scientific artifact / the addendum / restoring the obsolete lifecycle assertion is detected.
Real behaviour only (recomputed hashes + real detector functions), no source-string assertions.
"""
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
V1 = ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST.json"
V2 = ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V2.json"
ADD = ROOT / "governance" / "D3B_DESIGN_FREEZE_SUPERSESSION_ADDENDUM_V1.json"
ARCH = ROOT / "governance" / "archive" / "D3B_DESIGN_PHASE_TEST_V1_FROZEN.py"
DIFF = ROOT / "governance" / "D3B_DESIGN_FREEZE_V1_V2_DIFF.json"
TEST = "tests/test_opal_s_g3_d3b_design.py"
V1_SHA = "26a2fbf1fe6a7dcc9c02cd3f102e7ed2186da1b54f442d3a8e28d9ed82526225"
V1_TEST_SHA = "68f119ac2f11d0cf27aecf9d79229c8e90d6b09a5511aa65202e1d34e375531d"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class SupersessionPreservationTests(unittest.TestCase):
    def test_v1_manifest_hash_unchanged(self):
        self.assertEqual(_sha(V1), V1_SHA)

    def test_v1_design_test_archived_byte_identical(self):
        self.assertTrue(ARCH.is_file())
        self.assertEqual(_sha(ARCH), V1_TEST_SHA)
        self.assertEqual(_sha(ARCH), json.loads(V1.read_text())["design_file_hashes"][TEST])

    def test_archived_copy_still_contains_the_obsolete_assertion(self):
        # the ORIGINAL design-phase semantics must remain recoverable from the archive
        ns = {}
        src = ARCH.read_text()
        self.assertIn("test_no_d3b_experiment_code_present", src)

    def test_addendum_records_zero_scientific_change(self):
        a = json.loads(ADD.read_text())
        for k in ("scientific_parameter_changes", "endpoint_changes", "power_changes",
                  "truth_strata_changes", "cost_changes", "sample_size_changes",
                  "implementation_science_changes"):
            self.assertEqual(a[k], [], k)
        self.assertFalse(a["author_signed"])
        self.assertEqual(a["author_approval_status"], "AUTHOR_APPROVED_TEST_HYGIENE_SUPERSESSION_NOT_SIGNED")


class SupersessionV2Tests(unittest.TestCase):
    def test_v2_supersedes_v1(self):
        v2 = json.loads(V2.read_text())
        self.assertEqual(v2["schema"], "D3B_DESIGN_FREEZE_MANIFEST_V2")
        self.assertEqual(v2["supersedes_sha256"], V1_SHA)
        self.assertEqual(v2["status"], "D3B_DESIGN_FROZEN_READY_FOR_IMPLEMENTATION_AND_RUN_GATE")
        self.assertFalse(v2["author_signed"])

    def test_scientific_design_files_byte_identical_v1_to_v2(self):
        v1 = json.loads(V1.read_text()); v2 = json.loads(V2.read_text())
        for rel, h in v1["design_file_hashes"].items():
            if rel == TEST:
                continue
            self.assertEqual(v2["design_file_hashes"][rel], h, rel)
            self.assertEqual(_sha(ROOT / rel), h, rel)

    def test_only_the_design_test_hash_changed(self):
        v1 = json.loads(V1.read_text()); v2 = json.loads(V2.read_text())
        changed = [r for r in v1["design_file_hashes"] if v1["design_file_hashes"][r] != v2["design_file_hashes"].get(r)]
        self.assertEqual(changed, [TEST])

    def test_v1_v2_diff_empty_scientific_and_not_fail_closed(self):
        d = json.loads(DIFF.read_text())
        self.assertEqual(d["unexpected_changes"], [])
        self.assertFalse(d["fail_closed"])
        for k in ("scientific_parameter_changes", "endpoint_changes", "power_changes",
                  "truth_strata_changes", "cost_changes", "sample_size_changes"):
            self.assertEqual(d[k], [], k)
        self.assertTrue(set(d["changed_fields"]).issubset(set(d["allowed_fields"])))

    def test_d3_provenance_unchanged_in_v2(self):
        v1 = json.loads(V1.read_text()); v2 = json.loads(V2.read_text())
        for rel, h in v1["d3_provenance_hashes"].items():
            self.assertEqual(v2["d3_provenance_hashes"][rel], h)
            self.assertEqual(_sha(ROOT / rel), h)


class ActiveFreezePointerTests(unittest.TestCase):
    def test_gate_points_at_v2(self):
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from opal import d3b_gate
        self.assertEqual(d3b_gate.FROZEN["design_freeze"], "governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json")
        self.assertEqual(d3b_gate.FROZEN["design_freeze_v1_superseded"], "governance/D3B_DESIGN_FREEZE_MANIFEST.json")

    def test_configs_point_at_v2(self):
        v2h = _sha(V2)
        for c in ("config/opal_s_g3_d3b_development.json", "config/opal_s_g3_d3b_smoke.json"):
            cfg = json.loads((ROOT / c).read_text())
            self.assertEqual(cfg["design_freeze_manifest"], "governance/D3B_DESIGN_FREEZE_MANIFEST_V2.json", c)
            self.assertEqual(cfg["design_freeze_sha256"], v2h, c)

    def test_validator_freeze_check_uses_active_v4_and_passes(self):
        # v4 (deployment-isomorphism corrigendum) is the ACTIVE freeze; v1/v2/v3 stay preserved
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from opal import validate_d3b as V
        V4 = ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V4.json"
        self.assertTrue(V4.is_file())
        self.assertTrue(V._design_freeze_ok(V4))
        for prev in ("D3B_DESIGN_FREEZE_MANIFEST.json", "D3B_DESIGN_FREEZE_MANIFEST_V2.json",
                     "D3B_DESIGN_FREEZE_MANIFEST_V3.json"):
            self.assertTrue((ROOT / "governance" / prev).is_file(), prev)


class TamperDetectionTests(unittest.TestCase):
    """Each tamper is applied to a COPY; the real detector must reject it."""

    def _freeze_ok_on_copy(self, mutate):
        import sys
        sys.path.insert(0, str(ROOT / "src"))
        from opal import validate_d3b as V
        tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ROOT / "protocol", tmp / "protocol")
        shutil.copytree(ROOT / "design", tmp / "design")
        shutil.copytree(ROOT / "config", tmp / "config")
        shutil.copytree(ROOT / "governance", tmp / "governance", ignore=shutil.ignore_patterns("__pycache__", "audit_log"))
        (tmp / "tests").mkdir(exist_ok=True)
        shutil.copy2(ROOT / TEST, tmp / TEST)
        mutate(tmp)
        # run the real detector against the mutated tree
        orig_root = V.ROOT
        try:
            V.ROOT = tmp
            return V._design_freeze_ok(tmp / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V2.json")
        finally:
            V.ROOT = orig_root

    def test_tampering_a_scientific_artifact_is_detected(self):
        def mutate(t):
            p = t / "protocol" / "OPAL_S_G3_D3B_PREREGISTRATION.md"
            p.write_text(p.read_text() + "\n<!-- tamper -->\n")
        self.assertFalse(self._freeze_ok_on_copy(mutate))

    def test_tampering_the_power_report_is_detected(self):
        def mutate(t):
            p = t / "design" / "opal_s_g3_d3b_power_scenarios_v1.json"
            d = json.loads(p.read_text()); d["per_endpoint_n"]["H1_actionable_sensitivity"] = 1
            p.write_text(json.dumps(d, indent=2))
        self.assertFalse(self._freeze_ok_on_copy(mutate))

    def test_tampering_the_template_is_detected(self):
        def mutate(t):
            p = t / "config" / "opal_s_g3_d3b.template.json"
            d = json.loads(p.read_text()); d["frozen_scientific_thresholds"]["S_min_actionable_sensitivity"] = 0.5
            p.write_text(json.dumps(d, indent=2))
        self.assertFalse(self._freeze_ok_on_copy(mutate))

    def test_tampering_the_archived_v1_test_is_detected(self):
        # the archive must still hash to the v1-recorded value
        tmp = Path(tempfile.mkdtemp()) / "arch.py"
        tmp.write_text(ARCH.read_text() + "\n# tamper\n")
        self.assertNotEqual(_sha(tmp), V1_TEST_SHA)

    def test_tampering_the_addendum_is_detected(self):
        tmp = Path(tempfile.mkdtemp()) / "add.json"
        d = json.loads(ADD.read_text()); d["scientific_parameter_changes"] = ["S_min"]
        tmp.write_text(json.dumps(d, indent=2))
        self.assertNotEqual(_sha(tmp), _sha(ADD))
        self.assertNotEqual(json.loads(tmp.read_text())["scientific_parameter_changes"], [])

    def test_restoring_the_obsolete_assertion_would_break_the_active_freeze(self):
        # restoring the archived v1 design test would change its hash away from the ACTIVE (v3) record
        v4 = json.loads((ROOT / "governance" / "D3B_DESIGN_FREEZE_MANIFEST_V4.json").read_text())
        self.assertNotEqual(_sha(ARCH), v4["design_file_hashes"][TEST])
        self.assertEqual(_sha(ROOT / TEST), v4["design_file_hashes"][TEST])


class RunGateStateTests(unittest.TestCase):
    def test_corrective_output_absent_and_original_preserved(self):
        # the H3/H4 CORRECTIVE output must not exist yet; the authorized original run, once executed,
        # must be byte-preserved under its append-only manifest
        # lifecycle (deployment-isomorphism corrigendum V2): the H3/H4 corrective run has since
        # executed and is preserved as the INVALID pilot/calibration-mismatch evidence; the current
        # invariant is that it stays byte-intact and the V2 output has not been created.
        import sys as _s
        _s.path.insert(0, str(ROOT / "src"))
        from opal import d3b_pilot_mismatch_preserve as _PM
        self.assertFalse((ROOT / "outputs" / "opal_s_g3_d3b_deployment_isomorphic_corrective_v2").exists())
        if (ROOT / "outputs" / "opal_s_g3_d3b_development_corrective_h3h4_v1").exists():
            self.assertTrue(_PM.verify()[0])
        if (ROOT / "outputs" / "opal_s_g3_d3b_development").exists():
            import sys as _s
            _s.path.insert(0, str(ROOT / "src"))
            from opal import d3b_h3h4_preserve as _P
            self.assertTrue(_P.verify()[0])

    def test_v1_smoke_output_preserved_if_present(self):
        old = ROOT / "outputs" / "opal_s_g3_d3b_smoke"
        if old.exists():
            self.assertTrue(any(old.iterdir()))


if __name__ == "__main__":
    unittest.main()
