"""Behavior tests for the outcome-blind HTE03 CTRP compatibility audit."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "design" / "hte_exact" / "audit_ctrp_metadata.py"
SPEC = importlib.util.spec_from_file_location("hte03_ctrp_audit", MODULE_PATH)
AUDIT = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(AUDIT)
CONFIG = ROOT / "config" / "opal_hte03_ctrp_metadata_audit_v1.json"


class CTRPMetadataAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "source"
        self.root.mkdir()
        AUDIT._synthetic_source(self.root, CONFIG)

    def tearDown(self):
        self.tmp.cleanup()

    def test_synthetic_coverage_passes_without_formal_authorization(self):
        result = AUDIT.audit(
            self.root, CONFIG, report_root=None, synthetic_smoke=True
        )
        self.assertEqual(result["status"], "SYNTHETIC_METADATA_COMPATIBILITY_PASS")
        self.assertFalse(result["formal_evaluation_permitted"])
        self.assertFalse(result["outcome_values_accessed"])
        self.assertEqual(result["counts"]["retained_independent_families"], 360)
        self.assertEqual(result["counts"]["global_common_compounds"], 6)
        self.assertEqual(result["counts"]["coverage_witness_size"], 4)
        self.assertEqual(result["failed"], [])

    def test_outcome_values_are_not_loaded_or_emitted(self):
        report = Path(self.tmp.name) / "report"
        result = AUDIT.audit(
            self.root, CONFIG, report_root=report, synthetic_smoke=True
        )
        self.assertFalse(result["outcome_values_accessed"])
        rendered = "\n".join(
            path.read_text() for path in report.rglob("*") if path.is_file()
        )
        self.assertNotIn("SECRET_OUTCOME_", rendered)
        self.assertNotIn("SECRET_EC50_", rendered)

    def test_outcome_like_allowlist_is_rejected(self):
        cfg = json.loads(CONFIG.read_text())
        cfg["source_files"]["coverage"]["identifier_columns"].append(
            "area_under_curve"
        )
        altered = Path(self.tmp.name) / "bad_config.json"
        altered.write_text(json.dumps(cfg))
        with self.assertRaises(AUDIT.CTRPAuditError):
            AUDIT.audit(
                self.root, altered, report_root=None, synthetic_smoke=True
            )

    def test_ambiguous_experiment_to_cell_mapping_fails_check(self):
        spec = json.loads(CONFIG.read_text())["source_files"]["experiments"]
        path = self.root / spec["path"]
        frame = pd.read_csv(path, sep="\t", dtype=str)
        frame.loc[len(frame)] = {
            "experiment_id": "EXP0000",
            "master_ccl_id": "CCL0001",
        }
        frame.to_csv(path, sep="\t", index=False)
        result = AUDIT.audit(
            self.root, CONFIG, report_root=None, synthetic_smoke=True
        )
        self.assertFalse(result["checks"]["05_experiment_to_family_unique"])
        self.assertEqual(
            result["status"], "NOT_COMPATIBLE_FOR_EXACT_COUNTERFACTUAL_DESIGN"
        )

    def test_missing_coverage_identifier_fails_closed(self):
        cfg = json.loads(CONFIG.read_text())
        spec = cfg["source_files"]["coverage"]
        path = self.root / spec["path"]
        frame = pd.read_csv(path, sep="\t")
        frame = frame.drop(columns=["master_cpd_id"])
        frame.to_csv(path, sep="\t", index=False)
        with self.assertRaises(AUDIT.CTRPAuditError):
            AUDIT.audit(
                self.root, CONFIG, report_root=None, synthetic_smoke=True
            )

    def test_no_four_compound_intersection_is_incompatible(self):
        cfg = json.loads(CONFIG.read_text())
        spec = cfg["source_files"]["coverage"]
        path = self.root / spec["path"]
        frame = pd.read_csv(path, sep="\t", dtype=str)
        first_half = frame["experiment_id"].str[3:].astype(int) < 180
        frame = frame[~(
            first_half
            & frame["master_cpd_id"].isin(["CPD004", "CPD005"])
        )]
        other = frame["experiment_id"].str[3:].astype(int) >= 180
        frame = frame[~(
            other
            & frame["master_cpd_id"].isin(["CPD000", "CPD001"])
        )]
        frame.to_csv(path, sep="\t", index=False)
        result = AUDIT.audit(
            self.root, CONFIG, report_root=None, synthetic_smoke=True
        )
        self.assertLess(result["counts"]["global_common_compounds"], 4)
        self.assertFalse(
            result["checks"]["09_four_compound_joint_coverage_witness_exists"]
        )

    def test_family_partition_is_order_invariant(self):
        first = AUDIT.audit(
            self.root, CONFIG, report_root=None, synthetic_smoke=True
        )
        cfg = json.loads(CONFIG.read_text())
        path = self.root / cfg["source_files"]["cell_lines"]["path"]
        frame = pd.read_csv(path, sep="\t")
        frame.iloc[::-1].to_csv(path, sep="\t", index=False)
        second = AUDIT.audit(
            self.root, CONFIG, report_root=None, synthetic_smoke=True
        )
        self.assertEqual(
            first["bindings"]["family_partition_sha256"],
            second["bindings"]["family_partition_sha256"],
        )

    def test_registered_hash_mismatch_fails_closed(self):
        cfg = json.loads(CONFIG.read_text())
        files = AUDIT._resolve_files(self.root, cfg)
        snapshot = {
            "status": "PINNED_AFTER_PROTOCOL_FREEZE_BEFORE_OUTCOME_VALUE_ACCESS",
            "archive_sha256": "a" * 64,
            "protocol_freeze_sha256": AUDIT.sha256_file(AUDIT.FREEZE),
            "members": {
                "coverage": {"sha256": "b" * 64}
            },
        }
        with self.assertRaises(AUDIT.CTRPAuditError):
            AUDIT._check_registered_hashes(files, cfg, snapshot)

    def test_source_snapshot_is_immutable_and_hash_only(self):
        archive = Path(self.tmp.name) / (
            "CTRPv2.0_2015_ctd2_ExpandedDataset.zip"
        )
        archive.write_bytes(b"synthetic archive bytes")
        snapshot_path = Path(self.tmp.name) / "source_snapshot.json"
        first = AUDIT.pin_source_snapshot(
            archive, self.root, CONFIG, snapshot_path
        )
        self.assertEqual(
            first["operation"], "WHOLE_FILE_HASHING_ONLY_NO_TABLE_PARSE"
        )
        self.assertFalse(first["outcome_values_accessed"])
        self.assertNotIn("SECRET_OUTCOME_", snapshot_path.read_text())
        archive.write_bytes(b"mutated archive bytes")
        with self.assertRaises(AUDIT.CTRPAuditError):
            AUDIT.pin_source_snapshot(
                archive, self.root, CONFIG, snapshot_path
            )

    def test_exact_family_requirements(self):
        self.assertEqual(AUDIT.minimum_zero_event_n(0.005, 0.05), 104)
        self.assertEqual(AUDIT.minimum_zero_event_n(0.05, 0.05), 59)


if __name__ == "__main__":
    unittest.main()
