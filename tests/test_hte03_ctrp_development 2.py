"""Behavior tests for the governed HTE03 CTRP development implementation."""
from __future__ import annotations

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from opal.hte03_ctrp import development as D
from opal.hte03_ctrp import run as R
from opal.hte03_ctrp import validate as V
from opal.hte_exact import engine as HTE_ENGINE


class HTE03CTRPDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = D.load_frozen_contract()
        cls.observables, cls.auc, cls.panel = D.synthetic_inputs(
            cls.cfg, n_development=40
        )
        cls.result = D.fit_development(
            cls.observables,
            cls.auc,
            cls.panel,
            cls.cfg,
            bootstrap_reps=12,
        )
        cls.temp = tempfile.TemporaryDirectory(prefix="hte03_dev_test_")
        cls.output = Path(cls.temp.name) / "output"
        isolation = {
            "semantic_partitions_parsed": ["DEVELOPMENT"],
            "calibration_auc_values_parsed": 0,
            "locked_evaluation_auc_values_parsed": 0,
            "outcome_clipping": False,
            "isolation_rule": (
                "IDENTIFIERS_ALLOWLISTED_BEFORE_AREA_UNDER_CURVE_NUMERIC_CONVERSION"
            ),
        }
        D.write_development_output(
            cls.output,
            cls.result,
            cls.auc,
            isolation,
            D.SMOKE_ROLE,
            D.sha256_obj("test-source"),
        )
        cls.validation = V.validate(cls.output, D.SMOKE_ROLE)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_frozen_design_contract_is_current_and_blocks_calibration(self):
        freeze = D.read_json(D.DESIGN_FREEZE)
        self.assertEqual(
            freeze["status"], "FROZEN_BEFORE_CTRP_RESPONSE_VALUE_ACCESS"
        )
        self.assertFalse(
            freeze["hte03_calibration_outcomes_permitted_before_development_freeze"]
        )
        self.assertFalse(freeze["hte04_locked_evaluation_permitted"])

    def test_isolation_parser_never_decodes_calibration_or_locked_sentinels(self):
        with tempfile.TemporaryDirectory(prefix="hte03_parser_") as temporary:
            normalized, development, panel = D.make_normalized_isolation_fixture(
                Path(temporary)
            )
            rows, audit = D.load_normalized_development_auc(
                normalized, development, panel
            )
            self.assertEqual(len(rows), 8)
            self.assertEqual(audit["semantic_partitions_parsed"], ["DEVELOPMENT"])
            self.assertEqual(audit["calibration_auc_values_parsed"], 0)
            self.assertEqual(audit["locked_evaluation_auc_values_parsed"], 0)

    def test_isolation_parser_fails_on_invalid_development_auc(self):
        with tempfile.TemporaryDirectory(prefix="hte03_parser_bad_") as temporary:
            normalized, development, panel = D.make_normalized_isolation_fixture(
                Path(temporary)
            )
            text = normalized.read_text()
            normalized.write_text(text.replace("0.2500", "BAD_DEV", 1))
            with self.assertRaises(D.HTE03DevelopmentError):
                D.load_normalized_development_auc(
                    normalized, development, panel
                )

    def test_normalized_auc_is_not_artificially_clipped(self):
        rows = self.auc.copy()
        rows.loc[0, "median_auc"] = 1.2
        rows.loc[0, "efficacy"] = -0.2
        result = D.fit_development(
            self.observables,
            rows,
            self.panel,
            self.cfg,
            bootstrap_reps=3,
        )
        target = next(
            row for row in result["response_oof"]
            if row["family_id"] == rows.loc[0, "family_id"]
            and row["master_cpd_id"] == rows.loc[0, "master_cpd_id"]
        )
        self.assertAlmostEqual(target["efficacy"], -0.2)

    def test_fold_assignment_is_deterministic_and_complete(self):
        ids = [f"F{i:03d}" for i in range(40)]
        strata = [f"S{i % 7}" for i in range(40)]
        first = D.stable_folds(ids, strata, 5, "TEST")
        second = D.stable_folds(ids, strata, 5, "TEST")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(set(first), set(range(5)))
        self.assertLessEqual(max(np.bincount(first)) - min(np.bincount(first)), 1)

    def test_encoder_maps_unseen_categories_to_other(self):
        encoder = D.fit_encoder(self.observables, self.cfg)
        held = self.observables.iloc[:1].copy()
        held.loc[:, "ccle_primary_site"] = "NEVER_SEEN_SITE"
        matrix = D.transform_encoder(encoder, held, self.cfg)
        index = encoder.feature_names.index("ccle_primary_site==<OTHER>")
        self.assertEqual(matrix[0, index], 1.0)

    def test_nested_models_are_oof_and_complete(self):
        response = self.result["response_oof"]
        values = self.result["value_oof"]
        self.assertEqual(len(response), 40 * 4)
        self.assertEqual(len(values), 40 * 3)
        self.assertEqual(
            {row["outer_fold"] for row in self.result["fold_assignment"]},
            set(range(5)),
        )
        self.assertTrue(all(np.isfinite(row["response_prediction_oof"]) for row in response))
        self.assertTrue(all(np.isfinite(row["predicted_value_oof"]) for row in values))

    def test_measured_value_contract_reconstructs_exactly(self):
        for row in self.result["value_targets"]:
            expected = (
                row["max_selected_efficacy"] - row["incremental_cost"]
            )
            self.assertAlmostEqual(row["measured_value"], expected, places=14)
            self.assertEqual(
                len(row["selected_compound_ids_oof"].split("|")),
                D.ACTION_SLOTS[row["action"]],
            )

    def test_fixed_action_uses_one_se_smaller_k_rule(self):
        targets = np.array([
            [0.50, 0.501, 0.49],
            [0.50, 0.499, 0.49],
            [0.50, 0.502, 0.49],
            [0.50, 0.498, 0.49],
        ])
        fixed, ledger = D.select_fixed_action(targets)
        self.assertEqual(fixed, "K1")
        self.assertEqual(
            sum(bool(row["selected_global_fixed_k"]) for row in ledger), 1
        )

    def test_bootstrap_plan_is_seed_reconstructable(self):
        plan = self.result["bootstrap_plan"]
        self.assertEqual(len(plan), 12)
        self.assertEqual(len({row["seed"] for row in plan}), 1)
        self.assertEqual(
            len({row["canonical_family_index_sha256"] for row in plan}), 1
        )
        self.assertEqual(
            len({row["sample_indices_sha256"] for row in plan}), len(plan)
        )

    def test_bundle_does_not_run_or_authorize_calibration(self):
        bundle = self.result["bundle"]
        self.assertTrue(bundle["calibration_not_run"])
        self.assertFalse(bundle["hte04_locked_evaluation_permitted"])
        self.assertEqual(bundle["bootstrap_family_reps"], 12)
        self.assertEqual(
            set(bundle["bootstrap_value_models"]), set(D.ACTION_ORDER)
        )

    def test_full_data_flow_validator_passes(self):
        self.assertEqual(
            self.validation["status"], "HTE03_DEVELOPMENT_VALIDATION_PASS"
        )
        self.assertEqual(self.validation["n_failed"], 0)
        self.assertGreaterEqual(self.validation["n_checks"], 28)

    def test_validator_rejects_non_development_row(self):
        mutated = Path(self.temp.name) / "mutated"
        shutil.copytree(self.output, mutated)
        target = mutated / "raw" / "development_response_outcomes.csv"
        with target.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
            columns = list(rows[0])
        rows[0]["partition"] = "LOCKED_EVALUATION"
        with target.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        result = V.validate(mutated, D.SMOKE_ROLE)
        self.assertEqual(result["status"], "HTE03_DEVELOPMENT_VALIDATION_FAIL")
        self.assertIn("07_all_rows_development", result["failed"])

    def test_implementation_freeze_is_current(self):
        check = R.implementation_freeze_check()
        self.assertTrue(check["freeze_current"], check["drift"])

    def test_canonical_smoke_is_valid_when_present(self):
        if not R.SMOKE_DIR.is_dir():
            self.skipTest("canonical smoke is created after implementation freeze")
        result = V.validate(R.SMOKE_DIR, D.SMOKE_ROLE)
        self.assertEqual(result["status"], "HTE03_DEVELOPMENT_VALIDATION_PASS")

    def test_protected_evidence_history_is_unchanged(self):
        self.assertTrue(HTE_ENGINE.protected_unchanged())


if __name__ == "__main__":
    unittest.main()
