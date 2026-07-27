"""Behavior tests for the HTE03 normalized-AUC source correction."""
from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "design" / "hte_exact" / "correct_ctrp_auc_source.py"
SPEC = importlib.util.spec_from_file_location("ctrp_auc_correction", PATH)
CORR = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(CORR)


class HTE03AUCSourceCorrigendumTests(unittest.TestCase):
    def test_reference_source_and_algorithm_are_hash_pinned(self):
        cfg = CORR.load_config()
        self.assertEqual(
            cfg["source"]["git_commit"],
            "c86e648b266696742a7679361eb2f2f95fcb2ef4",
        )
        self.assertFalse(cfg["normalized_auc_contract"]["outcome_clipping"])
        self.assertFalse(cfg["normalized_auc_contract"]["prediction_clipping"])

    def test_identifier_only_coverage_has_expected_counts(self):
        retained, excluded, summary = CORR.identifier_coverage(
            CORR.load_config()
        )
        self.assertFalse(summary["outcome_values_parsed"])
        self.assertEqual(len(retained), 623)
        self.assertEqual(len(excluded), 6)
        self.assertEqual(summary["retained_partition_counts"], {
            "CALIBRATION": 244,
            "DEVELOPMENT": 125,
            "LOCKED_EVALUATION": 254,
        })

    def test_exclusions_use_only_missingness_not_magnitude(self):
        _, excluded, _ = CORR.identifier_coverage(CORR.load_config())
        self.assertTrue(all(
            row["outcome_magnitudes_used"] is False for row in excluded
        ))
        self.assertEqual(
            {row["family_id"] for row in excluded},
            {"1025", "1108", "156", "459", "623", "636"},
        )

    def test_failed_attempt_did_not_consume_run(self):
        incident = json.loads(
            (
                CORR.REPORT / "06_failed_development_incident.json"
            ).read_text()
        )
        self.assertEqual(incident["development_runs_consumed"], 0)
        self.assertFalse(incident["output_directory_created"])
        self.assertFalse(incident["development_freeze_created"])
        self.assertEqual(
            incident["locked_evaluation_value_rows_semantically_parsed"], 0
        )

    def test_corrective_power_preserves_registered_thresholds(self):
        power = json.loads(
            (CORR.REPORT / "04_corrected_power.json").read_text()
        )
        self.assertTrue(power["planning_only_no_outcome_values_used"])
        self.assertTrue(power["minimum_null_capacity_possible"])
        self.assertFalse(power["scientific_thresholds_changed"])
        self.assertEqual(power["corrected_locked_family_count"], 254)

    def test_corrigendum_freeze_is_current(self):
        check = CORR.freeze_check()
        self.assertTrue(check["current"], check.get("drift"))


if __name__ == "__main__":
    unittest.main()

