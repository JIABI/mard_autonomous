"""Behavior tests for HTE04 observable assignment and locked evaluation."""
from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from opal.hte03_ctrp import development as D
from opal.hte04_ctrp import evaluation as E
from opal.hte04_ctrp import run as R
from opal.hte04_ctrp import validate as V
from opal.hte_exact import engine as HTE_ENGINE


class HTE04CTRPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = D.load_frozen_contract()
        cls.calibrated, cls.development = E.load_calibrated_bundle()
        cls.observables = E.locked_observables()
        cls.assignments = E.build_locked_assignments(
            cls.observables, cls.development, cls.calibrated, cls.cfg
        )
        cls.temp = tempfile.TemporaryDirectory(prefix="hte04_test_")
        cls.root = Path(cls.temp.name)
        cls.assignment_dir = cls.root / "assignment"
        cls.assignment_artifacts = E.write_assignment_freeze(
            cls.assignment_dir, cls.assignments, cls.calibrated
        )
        cls.source = cls.root / "synthetic_locked_auc.tsv"
        E.make_synthetic_locked_source(
            cls.source,
            [row["family_id"] for row in cls.assignments],
            [
                str(row["master_cpd_id"])
                for row in cls.development["panel"]
            ],
        )
        join_ns = time.time_ns()
        cls.auc, cls.isolation = E.load_locked_auc(
            cls.source,
            {row["family_id"] for row in cls.assignments},
            [
                str(row["master_cpd_id"])
                for row in cls.development["panel"]
            ],
        )
        cls.evaluation = E.evaluate_locked(
            cls.assignments, cls.auc, cls.development, cls.cfg
        )
        cls.output = cls.root / "evaluation"
        E.write_evaluation_output(
            cls.output, cls.assignments, cls.auc, cls.isolation,
            cls.evaluation, cls.assignment_artifacts["seal"], join_ns,
            D.sha256_file(cls.source), E.SMOKE_ROLE,
        )
        cls.assignment_validation = V.validate_assignment(cls.assignment_dir)
        cls.evaluation_validation = V.validate_evaluation(
            cls.output, cls.assignment_dir, E.SMOKE_ROLE
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_calibration_freeze_authorizes_assignment_only(self):
        freeze = E.verify_calibration_freeze()
        self.assertTrue(freeze["hte04_assignment_freeze_permitted"])
        self.assertFalse(freeze["hte04_locked_evaluation_permitted"])
        self.assertFalse(freeze["locked_evaluation_outcomes_accessed"])

    def test_locked_observables_are_exact_and_outcome_free(self):
        self.assertEqual(len(self.observables), 254)
        self.assertEqual(set(self.observables["partition"]), {"LOCKED_EVALUATION"})
        prohibited = {"area_under_curve", "normalized_auc", "efficacy", "outcome"}
        self.assertFalse(prohibited.intersection(self.observables.columns))

    def test_assignments_apply_the_calibrated_rule_exactly(self):
        self.assertEqual(len(self.assignments), 254)
        self.assertTrue(all(
            row["partition"] == "LOCKED_EVALUATION"
            and row["selected_tau"] == 0.5
            and row["locked_outcome_used_for_assignment"] is False
            and row["active"] == (
                row["candidate_action"] != row["fixed_action"]
                and not row["forced_fallback"]
                and row["score"] > row["selected_tau"]
            )
            for row in self.assignments
        ))

    def test_assignment_is_sealed_before_outcomes(self):
        seal = self.assignment_artifacts["seal"]
        path = (
            self.assignment_dir / "raw" / "locked_policy_assignment_preoutcome.csv"
        )
        self.assertEqual(seal["assignment_sha256"], D.sha256_file(path))
        self.assertFalse(seal["locked_evaluation_outcomes_accessed_at_seal"])

    def test_locked_parser_ignores_calibration_sentinel(self):
        self.assertEqual(len(self.auc), 254 * 4)
        self.assertEqual(
            self.isolation["semantic_partitions_parsed"], ["LOCKED_EVALUATION"]
        )
        self.assertEqual(self.isolation["calibration_auc_values_parsed"], 0)

    def test_measured_value_identity(self):
        for row in self.evaluation["primary_rows"]:
            self.assertAlmostEqual(
                row["paired_gain_vs_fixed"],
                row["selected_measured_value"] - row["fixed_measured_value"],
                places=14,
            )
            self.assertGreaterEqual(row["oracle_headroom"], -1e-14)

    def test_exact_cp_edges(self):
        self.assertLessEqual(E.cp_upper(0, 104, 0.005), 0.05)
        self.assertGreater(E.cp_upper(1, 104, 0.005), 0.05)

    def test_zero_variance_paired_bound_is_finite(self):
        result = E.paired_t_bounds(np.zeros(254), 0.025)
        self.assertEqual(result["mean"], 0.0)
        self.assertEqual(result["lower"], 0.0)
        self.assertEqual(result["upper"], 0.0)

    def test_assignment_validator_passes(self):
        self.assertEqual(
            self.assignment_validation["status"],
            "HTE04_ASSIGNMENT_VALIDATION_PASS",
        )
        self.assertEqual(self.assignment_validation["n_failed"], 0)

    def test_evaluation_validator_passes(self):
        self.assertEqual(
            self.evaluation_validation["status"],
            "HTE04_LOCKED_EVALUATION_VALIDATION_PASS",
        )
        self.assertEqual(self.evaluation_validation["n_failed"], 0)
        self.assertGreaterEqual(self.evaluation_validation["n_checks"], 20)

    def test_validator_rejects_changed_assignment(self):
        mutated = self.root / "mutated_assignment"
        shutil.copytree(self.assignment_dir, mutated)
        target = mutated / "raw" / "locked_policy_assignment_preoutcome.csv"
        content = target.read_text()
        target.write_text(content.replace(",K2,", ",K1,", 1))
        result = V.validate_assignment(mutated)
        self.assertEqual(result["status"], "HTE04_ASSIGNMENT_VALIDATION_FAIL")
        self.assertIn("04_assignment_seal_hash", result["failed"])

    def test_sensitivity_is_nonbinding(self):
        sensitivity = self.evaluation["summary"][
            "positive_sensitivity_estimation_only"
        ]
        self.assertIsNone(sensitivity["binding_threshold"])

    def test_implementation_freeze_is_current(self):
        check = R.implementation_freeze_check()
        self.assertTrue(check["freeze_current"], check["drift"])

    def test_canonical_smoke_when_present(self):
        if not R.SMOKE_DIR.is_dir():
            self.skipTest("canonical HTE04 smoke not yet created")
        result = V.validate_evaluation(
            R.SMOKE_DIR, R.SMOKE_DIR / "assignment", E.SMOKE_ROLE
        )
        self.assertEqual(
            result["status"], "HTE04_LOCKED_EVALUATION_VALIDATION_PASS"
        )

    def test_protected_evidence_history_unchanged(self):
        self.assertTrue(HTE_ENGINE.protected_unchanged())


if __name__ == "__main__":
    unittest.main()
