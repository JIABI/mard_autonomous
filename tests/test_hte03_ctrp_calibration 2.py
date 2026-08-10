"""Behavior tests for the HTE03 calibration-only implementation."""
from __future__ import annotations

import csv
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from opal.hte03_ctrp_calibration import calibration as C
from opal.hte03_ctrp import development as D
from opal.hte03_ctrp_calibration import run_calibration as R
from opal.hte03_ctrp_calibration import validate_calibration as V
from opal.hte_exact import engine as HTE_ENGINE


class HTE03CTRPACalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = D.load_frozen_contract()
        cls.bundle = C.load_development_bundle()
        cls.observables = C.calibration_observables()
        cls.assignments = C.assign_observables(
            cls.observables, cls.bundle, cls.cfg
        )
        cls.temp = tempfile.TemporaryDirectory(prefix="hte03_cal_test_")
        cls.root = Path(cls.temp.name)
        cls.source = cls.root / "synthetic_auc.tsv"
        C.make_synthetic_calibration_source(
            cls.source,
            cls.observables["family_id"].astype(str).tolist(),
            [
                str(row["master_cpd_id"])
                for row in cls.bundle["panel"]
            ],
        )
        cls.output = cls.root / "output"
        cls.seal = C.write_preoutcome_assignment(
            cls.output, cls.assignments, cls.bundle
        )
        join_ns = time.time_ns()
        cls.auc, cls.isolation = C.load_calibration_auc(
            cls.source,
            {row["family_id"] for row in cls.assignments},
            [
                str(row["master_cpd_id"])
                for row in cls.bundle["panel"]
            ],
        )
        cls.evaluation = C.evaluate_calibration(
            cls.assignments, cls.auc, cls.bundle, cls.cfg
        )
        C.write_calibration_output(
            cls.output,
            cls.assignments,
            cls.auc,
            cls.isolation,
            cls.evaluation,
            cls.seal,
            C.SMOKE_ROLE,
            join_ns,
            D.sha256_file(cls.source),
        )
        cls.validation = V.validate(cls.output, C.SMOKE_ROLE)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_development_freeze_authorizes_only_calibration(self):
        freeze = C.verify_development_freeze()
        self.assertTrue(freeze["hte03_calibration_permitted"])
        self.assertFalse(freeze["hte04_locked_evaluation_permitted"])
        self.assertFalse(freeze["locked_evaluation_outcomes_accessed"])

    def test_assignment_is_complete_and_observable_only(self):
        self.assertEqual(len(self.assignments), 244)
        self.assertTrue(all(
            row["partition"] == "CALIBRATION"
            and row["produced_before_outcome_join"] is True
            and row["threshold_not_applied_at_assignment"] is True
            for row in self.assignments
        ))
        self.assertEqual(
            len({row["decision_input_sha256"] for row in self.assignments}),
            244,
        )

    def test_assignment_scores_are_finite_and_use_frozen_fixed_action(self):
        self.assertTrue(all(
            np.isfinite(float(row["score"]))
            and row["fixed_action"] == self.bundle["fixed_action"]
            for row in self.assignments
        ))
        self.assertTrue(all(
            row["candidate_action"] in D.ACTION_ORDER
            for row in self.assignments
        ))

    def test_calibration_parser_ignores_locked_sentinel(self):
        self.assertEqual(len(self.auc), 244 * 4)
        self.assertEqual(
            self.isolation["semantic_partitions_parsed"], ["CALIBRATION"]
        )
        self.assertEqual(
            self.isolation["locked_evaluation_auc_values_parsed"], 0
        )

    def test_preoutcome_assignment_is_hash_sealed(self):
        assignment = (
            self.output / "raw" / "calibration_policy_assignment_preoutcome.csv"
        )
        self.assertEqual(self.seal["assignment_sha256"], D.sha256_file(assignment))
        self.assertFalse(
            self.seal["calibration_outcomes_accessed_at_seal"]
        )

    def test_synthetic_calibration_has_registered_null_capacity(self):
        summary = self.evaluation["summary"]
        self.assertEqual(summary["n_calibration_families"], 244)
        self.assertGreaterEqual(summary["truth_counts"].get("NULL", 0), 104)

    def test_threshold_selection_is_smallest_exact_cp_eligible(self):
        rows = self.evaluation["threshold_rows"]
        eligible = [
            float(row["tau"]) for row in rows if row["qualifies_risk_rule"]
        ]
        selected = [
            float(row["tau"]) for row in rows if row["selected_threshold"]
        ]
        if eligible:
            self.assertEqual(selected, [min(eligible)])
            self.assertEqual(
                self.evaluation["calibrated_bundle"]["selected_tau"],
                min(eligible),
            )
        else:
            self.assertFalse(selected)
            self.assertTrue(
                self.evaluation["calibrated_bundle"]["always_fallback"]
            )

    def test_exact_cp_edge(self):
        self.assertLessEqual(C.cp_upper(0, 104, 0.005), 0.05)
        self.assertGreater(C.cp_upper(1, 104, 0.005), 0.05)

    def test_data_flow_validator_passes(self):
        self.assertEqual(
            self.validation["status"], "HTE03_CALIBRATION_VALIDATION_PASS"
        )
        self.assertEqual(self.validation["n_failed"], 0)
        self.assertGreaterEqual(self.validation["n_checks"], 28)

    def test_validator_rejects_assignment_changed_after_seal(self):
        mutated = self.root / "mutated"
        shutil.copytree(self.output, mutated)
        target = (
            mutated / "raw" / "calibration_policy_assignment_preoutcome.csv"
        )
        with target.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
            columns = list(rows[0])
        rows[0]["candidate_action"] = (
            "K1" if rows[0]["candidate_action"] != "K1" else "K4"
        )
        with target.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        result = V.validate(mutated, C.SMOKE_ROLE)
        self.assertEqual(result["status"], "HTE03_CALIBRATION_VALIDATION_FAIL")
        self.assertIn("05_assignment_seal_hash", result["failed"])

    def test_calibrated_bundle_does_not_authorize_hte04(self):
        bundle = self.evaluation["calibrated_bundle"]
        self.assertFalse(bundle["hte04_locked_evaluation_permitted"])
        self.assertFalse(bundle["locked_evaluation_outcomes_accessed"])

    def test_calibration_implementation_freeze_is_current(self):
        check = R.implementation_freeze_check()
        self.assertTrue(check["freeze_current"], check["drift"])

    def test_canonical_calibration_smoke_when_present(self):
        if not R.SMOKE_DIR.is_dir():
            self.skipTest("canonical calibration smoke not yet created")
        result = V.validate(R.SMOKE_DIR, C.SMOKE_ROLE)
        self.assertEqual(result["status"], "HTE03_CALIBRATION_VALIDATION_PASS")

    def test_protected_evidence_history_unchanged(self):
        self.assertTrue(HTE_ENGINE.protected_unchanged())


if __name__ == "__main__":
    unittest.main()
