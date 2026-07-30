"""Contract tests for the OPAL v3 four-stage authorization chain."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3 import inference as I  # noqa: E402
from opal.target_calibrated_v3.calibration import (  # noqa: E402
    _certificate_contract,
    _prepare_frame,
    run_target_calibration,
    select_rule,
    summarize_rule,
)
from opal.target_calibrated_v3.common import (  # noqa: E402
    V3ContractError,
    sha256_file,
)
from opal.target_calibrated_v3.schema_lock import run_schema_lock  # noqa: E402
from opal.target_calibrated_v3.final_evaluation import (  # noqa: E402
    run_final_evaluation,
)
from opal.target_calibrated_v3.final_lock import (  # noqa: E402
    run_final_assignment_lock,
)
from opal.target_calibrated_v3.model import (  # noqa: E402
    fit_development_model,
    score_target_observables,
)
from opal.target_calibrated_v3.power import evaluate_design  # noqa: E402


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class InferenceTests(unittest.TestCase):
    def test_registered_cp_boundaries(self):
        expected = {0: 104, 1: 146, 2: 182, 3: 216, 4: 248, 5: 279, 6: 309}
        observed = {
            false: I.minimum_null_count(false, 0.05, 0.005)
            for false in expected
        }
        self.assertEqual(observed, expected)

    def test_gdsc2_boundaries(self):
        self.assertAlmostEqual(
            I.clopper_pearson_upper(0, 58, 0.005),
            0.08730206266675412,
        )
        self.assertLess(I.clopper_pearson_upper(1, 152, 0.005), 0.05)
        self.assertGreater(I.clopper_pearson_upper(2, 152, 0.005), 0.05)

    def test_fixed_budget_sensitivity_boundary(self):
        self.assertAlmostEqual(I.maximum_sensitivity(12, 145), 12 / 145)

    def test_bounded_lcb_rejects_out_of_range_gain(self):
        with self.assertRaises(V3ContractError):
            I.hoeffding_lower_bound([0.0, 1.1], -0.02, 1.0, 0.025)

    def test_truth_strata_are_deterministic_at_registered_boundaries(self):
        self.assertEqual(I.truth_from_net_gain(0.0, 0.0, 0.005), "NULL")
        self.assertEqual(I.truth_from_net_gain(0.004, 0.0, 0.005), "AMBIGUOUS")
        self.assertEqual(I.truth_from_net_gain(0.005, 0.0, 0.005), "POSITIVE")

    def test_power_integrates_random_stratum_denominators(self):
        cfg = json.loads(
            (
                ROOT / "config/opal_target_calibrated_authorization_v3.json"
            ).read_text()
        )
        assumptions = json.loads(
            (
                ROOT
                / "design/target_calibrated_v3/"
                "opal_v3_power_assumptions_candidate.json"
            ).read_text()
        )
        result = evaluate_design(773, cfg, assumptions)
        self.assertAlmostEqual(result["fpr_pass_probability"], 0.9380, places=3)
        self.assertFalse(result["component_pass"]["value"])


class SchemaLockTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_v3_schema_"))
        self.config = self.tmp / "config.json"
        cfg = json.loads(
            (
                ROOT / "config/opal_target_calibrated_authorization_v3.json"
            ).read_text()
        )
        cfg["schema_lock"]["desired_panel_size"] = 4
        cfg["schema_lock"]["minimum_panel_size"] = 4
        cfg["schema_lock"]["minimum_feature_complete_units_provisional"] = 10
        cfg["target_split"]["partitions"] = [
            {
                "name": "TARGET_TUNING",
                "fraction": 0.2,
                "minimum_feature_complete_units": 1,
            },
            {
                "name": "TARGET_CERTIFICATION",
                "fraction": 0.3,
                "minimum_feature_complete_units": 1,
            },
            {
                "name": "FINAL_LOCK",
                "fraction": 0.5,
                "minimum_feature_complete_units": 1,
            },
        ]
        self.config.write_text(json.dumps(cfg))
        self.units = self.tmp / "units.csv"
        self.actions = self.tmp / "actions.csv"
        self.planned = self.tmp / "planned.csv"
        units = [
            {
                "unit_id": f"U{index:02d}",
                "cluster_id": f"C{index:02d}",
                "decision_time_features_available": "true",
                "seen_in_opened_development": "false",
            }
            for index in range(30)
        ]
        actions = [
            {
                "action_id": f"A{index}",
                "dataset_specific_action_id": f"D{index}",
                "candidate_priority": index,
                "planned_for_dataset": "true",
                "candidate_eligible": "true",
            }
            for index in range(4)
        ]
        planned = [
            {
                "unit_id": unit["unit_id"],
                "action_id": action["action_id"],
                "assay_planned": "true",
            }
            for unit in units
            for action in actions
        ]
        write_csv(self.units, units)
        write_csv(self.actions, actions)
        write_csv(self.planned, planned)
        self.manifest = self.tmp / "manifest.json"
        self._write_manifest()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_manifest(self) -> None:
        manifest = {
            "schema": "OPAL_V3_OUTCOME_INDEPENDENT_ASSAY_MANIFEST_V1",
            "manifest_kind": "PLANNED_ASSAY_DESIGN",
            "target_id": "SYNTHETIC_SCHEMA_TEST",
            "release_id": "V1",
            "created_by_independent_broker": True,
            "independent_broker_attestation": (
                "Only planned design identifiers and decision-time feature "
                "availability were released."
            ),
            "outcome_columns_physically_absent": True,
            "outcome_storage_inaccessible_to_stage_a": True,
            "source_design_manifest_sha256": hashlib.sha256(b"design").hexdigest(),
            "files": {
                "units": {
                    "path": self.units.name,
                    "sha256": sha256_file(self.units),
                },
                "actions": {
                    "path": self.actions.name,
                    "sha256": sha256_file(self.actions),
                },
                "planned_assays": {
                    "path": self.planned.name,
                    "sha256": sha256_file(self.planned),
                },
            },
        }
        self.manifest.write_text(json.dumps(manifest))

    def test_valid_design_manifest_passes_without_null_information(self):
        result = run_schema_lock(
            self.manifest, self.config, self.tmp / "output"
        )
        self.assertEqual(result["status"], "STAGE_A_GO")
        self.assertFalse(result["null_count_available_at_stage_a"])
        seal = json.loads((self.tmp / "output/stage_a_seal.json").read_text())
        self.assertFalse(seal["outcome_values_used"])
        self.assertFalse(seal["confirmatory_evaluation_authorized"])

    def test_outcome_named_column_is_rejected(self):
        rows = []
        with self.units.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            row["AUC"] = "0.5"
        write_csv(self.units, rows)
        self._write_manifest()
        with self.assertRaises(V3ContractError):
            run_schema_lock(
                self.manifest, self.config, self.tmp / "out_forbidden"
            )

    def test_missing_planned_pair_is_no_go_not_silent_exclusion(self):
        with self.planned.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = [
            row
            for row in rows
            if not (row["unit_id"] == "U00" and row["action_id"] == "A0")
        ]
        write_csv(self.planned, rows)
        self._write_manifest()
        result = run_schema_lock(
            self.manifest, self.config, self.tmp / "out_missing"
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertIn(
            "SELECTED_PANEL_NOT_PLANNED_FOR_EVERY_ELIGIBLE_UNIT",
            result["no_go_reasons"],
        )

    def test_replicates_cannot_inflate_independent_cluster_count(self):
        with self.units.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[1]["cluster_id"] = rows[0]["cluster_id"]
        write_csv(self.units, rows)
        self._write_manifest()
        result = run_schema_lock(
            self.manifest, self.config, self.tmp / "out_clustered"
        )
        self.assertEqual(result["status"], "STAGE_A_NO_GO")
        self.assertIn(
            "MULTIUNIT_CLUSTERS_UNSUPPORTED_BY_IID_INFERENCE",
            result["no_go_reasons"],
        )


class TargetCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(
            (
                ROOT / "config/opal_target_calibrated_authorization_v3.json"
            ).read_text()
        )

    @staticmethod
    def _partition(
        name: str, n_null: int, n_positive: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        scores = []
        outcomes = []
        for index in range(n_null + n_positive):
            positive = index >= n_null
            unit_id = f"{name}_{index:04d}"
            scores.append(
                {
                    "unit_id": unit_id,
                    "partition": name,
                    "feature_complete": "true",
                    "predicted_null_probability": 0.01 if positive else 0.9,
                    "predicted_net_benefit": 0.8 if positive else -0.01,
                    "ood_percentile": 0.1,
                }
            )
            outcomes.append(
                {
                    "unit_id": unit_id,
                    "partition": name,
                    "outcome_status": "MEASURED",
                    "truth": "POSITIVE" if positive else "NULL",
                    "gain": 0.8 if positive else -0.02,
                }
            )
        return pd.DataFrame(scores), pd.DataFrame(outcomes)

    def test_rule_selected_on_tuning_and_certified_once(self):
        tune_scores, tune_outcomes = self._partition(
            "TARGET_TUNING", 120, 80
        )
        cert_scores, cert_outcomes = self._partition(
            "TARGET_CERTIFICATION", 150, 100
        )
        tuning = _prepare_frame(tune_scores, tune_outcomes, self.cfg)
        certificate = _prepare_frame(cert_scores, cert_outcomes, self.cfg)
        rule, ledger = select_rule(tuning, self.cfg)
        self.assertIsNotNone(rule)
        self.assertTrue(ledger["tuning_point_contract_met"].any())
        metrics = summarize_rule(
            certificate, rule, self.cfg, certified=True
        )
        self.assertTrue(_certificate_contract(metrics, self.cfg))
        self.assertLessEqual(metrics["false_activation_ucb"], 0.05)
        self.assertLessEqual(metrics["false_discovery_ucb"], 0.25)
        self.assertGreaterEqual(metrics["positive_sensitivity_lcb"], 0.25)
        self.assertGreaterEqual(metrics["executed_value_lcb"], 0.005)

    def test_final_outcomes_are_rejected_from_calibration(self):
        scores, outcomes = self._partition("FINAL_LOCK", 120, 80)
        with self.assertRaises(V3ContractError):
            _prepare_frame(scores, outcomes, self.cfg)

    def test_weak_scores_are_allowed_to_fail_closed(self):
        scores, outcomes = self._partition("TARGET_TUNING", 120, 80)
        scores["predicted_null_probability"] = 0.99
        scores["predicted_net_benefit"] = -1.0
        frame = _prepare_frame(scores, outcomes, self.cfg)
        rule, _ = select_rule(frame, self.cfg)
        self.assertIsNone(rule)

    def test_truth_label_inconsistent_with_gain_is_rejected(self):
        scores, outcomes = self._partition("TARGET_TUNING", 120, 80)
        outcomes.loc[0, "truth"] = "POSITIVE"
        with self.assertRaises(V3ContractError):
            _prepare_frame(scores, outcomes, self.cfg)


class FourStageSmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_v3_four_stage_"))
        self.config = self.tmp / "config.json"
        self.config.write_text(
            (
                ROOT / "config/opal_target_calibrated_authorization_v3.json"
            ).read_text()
        )
        cfg = json.loads(self.config.read_text())
        cfg["schema_lock"]["minimum_feature_complete_units_provisional"] = 540
        cfg["joint_contract"]["design_false_activation_allowance"] = 0
        cfg["target_split"]["partitions"] = [
            {
                "name": "TARGET_TUNING",
                "fraction": 0.2,
                "minimum_feature_complete_units": 100,
            },
            {
                "name": "TARGET_CERTIFICATION",
                "fraction": 0.35,
                "minimum_feature_complete_units": 190,
            },
            {
                "name": "FINAL_LOCK",
                "fraction": 0.45,
                "minimum_feature_complete_units": 250,
            },
        ]
        self.config.write_text(json.dumps(cfg))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_full_four_stage_synthetic_chain(self):
        broker = self.tmp / "broker"
        broker.mkdir()
        units_path = broker / "units.csv"
        actions_path = broker / "actions.csv"
        planned_path = broker / "planned.csv"
        units = [
            {
                "unit_id": f"U{index:04d}",
                "cluster_id": f"C{index:04d}",
                "decision_time_features_available": "true",
                "seen_in_opened_development": "false",
            }
            for index in range(600)
        ]
        actions = [
            {
                "action_id": f"A{index:02d}",
                "dataset_specific_action_id": f"D{index:02d}",
                "candidate_priority": index,
                "planned_for_dataset": "true",
                "candidate_eligible": "true",
            }
            for index in range(16)
        ]
        planned = [
            {
                "unit_id": unit["unit_id"],
                "action_id": action["action_id"],
                "assay_planned": "true",
            }
            for unit in units
            for action in actions
        ]
        write_csv(units_path, units)
        write_csv(actions_path, actions)
        write_csv(planned_path, planned)
        broker_manifest = broker / "manifest.json"
        broker_manifest.write_text(
            json.dumps(
                {
                    "schema": "OPAL_V3_OUTCOME_INDEPENDENT_ASSAY_MANIFEST_V1",
                    "manifest_kind": "PLANNED_ASSAY_DESIGN",
                    "target_id": "SYNTHETIC_FOUR_STAGE",
                    "release_id": "V1",
                    "created_by_independent_broker": True,
                    "independent_broker_attestation": "Synthetic design only.",
                    "outcome_columns_physically_absent": True,
                    "outcome_storage_inaccessible_to_stage_a": True,
                    "source_design_manifest_sha256": hashlib.sha256(
                        b"planned design"
                    ).hexdigest(),
                    "files": {
                        "units": {
                            "path": units_path.name,
                            "sha256": sha256_file(units_path),
                        },
                        "actions": {
                            "path": actions_path.name,
                            "sha256": sha256_file(actions_path),
                        },
                        "planned_assays": {
                            "path": planned_path.name,
                            "sha256": sha256_file(planned_path),
                        },
                    },
                }
            )
        )
        stage_a = self.tmp / "stage_a"
        result_a = run_schema_lock(
            broker_manifest, self.config, stage_a
        )
        self.assertEqual(result_a["status"], "STAGE_A_GO")
        partitions = pd.read_csv(
            stage_a / "unit_partitions.csv", keep_default_na=False
        )

        calibration_scores = []
        calibration_outcomes = []
        final_scores = []
        final_truth: dict[str, tuple[str, float]] = {}
        for row in partitions.to_dict("records"):
            index = int(str(row["unit_id"])[1:])
            positive = index % 10 >= 7
            score = {
                "unit_id": row["unit_id"],
                "partition": row["partition"],
                "feature_complete": "true",
                "predicted_null_probability": 0.01 if positive else 0.9,
                "predicted_net_benefit": 0.8 if positive else -0.01,
                "ood_percentile": 0.1,
            }
            truth = "POSITIVE" if positive else "NULL"
            gain = 0.8 if positive else -0.02
            if row["partition"] == "FINAL_LOCK":
                final_scores.append(score)
                final_truth[str(row["unit_id"])] = (truth, gain)
            else:
                calibration_scores.append(score)
                calibration_outcomes.append(
                    {
                        "unit_id": row["unit_id"],
                        "partition": row["partition"],
                        "outcome_status": "MEASURED",
                        "truth": truth,
                        "gain": gain,
                    }
                )
        score_path = self.tmp / "calibration_scores.csv"
        calibration_outcome_path = self.tmp / "calibration_outcomes.csv"
        write_csv(score_path, calibration_scores)
        write_csv(calibration_outcome_path, calibration_outcomes)
        stage_b = self.tmp / "stage_b"
        result_b = run_target_calibration(
            score_path,
            calibration_outcome_path,
            stage_a,
            self.config,
            stage_b,
        )
        self.assertEqual(result_b["status"], "STAGE_B_GO", msg=result_b)

        score_release = self.tmp / "final_score_release"
        score_release.mkdir()
        final_score_path = score_release / "scores.csv"
        model_path = score_release / "model.bin"
        observables_path = score_release / "observables.bin"
        scoring_seal_path = score_release / "scoring_seal.json"
        write_csv(final_score_path, final_scores)
        model_path.write_bytes(b"synthetic frozen model")
        observables_path.write_bytes(b"synthetic observable snapshot")
        scoring_seal_path.write_text(
            json.dumps(
                {
                    "schema": "OPAL_V3_TARGET_SCORING_SEAL_V1",
                    "status": "OUTCOME_FREE",
                    "hashes": {
                        "config": sha256_file(self.config),
                        "model_bundle": sha256_file(model_path),
                        "target_observables": sha256_file(observables_path),
                        "implementation": sha256_file(
                            ROOT / "src/opal/target_calibrated_v3/model.py"
                        ),
                        "scores": sha256_file(final_score_path),
                    },
                }
            )
        )
        score_manifest = score_release / "manifest.json"
        score_manifest.write_text(
            json.dumps(
                {
                    "schema": "OPAL_V3_FINAL_SCORE_MANIFEST_V1",
                    "target_id": "SYNTHETIC_FOUR_STAGE",
                    "produced_before_final_outcome_release": True,
                    "final_outcome_storage_inaccessible": True,
                    "broker_attestation": "Synthetic score-only release.",
                    "files": {
                        "scores": {
                            "path": final_score_path.name,
                            "sha256": sha256_file(final_score_path),
                        },
                        "model_bundle": {
                            "path": model_path.name,
                            "sha256": sha256_file(model_path),
                        },
                        "observable_snapshot": {
                            "path": observables_path.name,
                            "sha256": sha256_file(observables_path),
                        },
                        "scoring_seal": {
                            "path": scoring_seal_path.name,
                            "sha256": sha256_file(scoring_seal_path),
                        },
                    },
                }
            )
        )
        stage_c = self.tmp / "stage_c"
        result_c = run_final_assignment_lock(
            score_manifest,
            stage_a,
            stage_b,
            self.config,
            stage_c,
        )
        self.assertEqual(result_c["status"], "STAGE_C_GO")
        self.assertGreaterEqual(result_c["n_active"], 20)

        outcome_release = self.tmp / "final_outcome_release"
        outcome_release.mkdir()
        outcome_path = outcome_release / "outcomes.csv"
        final_outcomes = [
            {
                "unit_id": unit_id,
                "outcome_status": "MEASURED",
                "truth": truth,
                "gain": gain,
            }
            for unit_id, (truth, gain) in sorted(final_truth.items())
        ]
        write_csv(outcome_path, final_outcomes)
        outcome_manifest = outcome_release / "manifest.json"
        outcome_manifest.write_text(
            json.dumps(
                {
                    "schema": "OPAL_V3_FINAL_OUTCOME_RELEASE_V1",
                    "target_id": "SYNTHETIC_FOUR_STAGE",
                    "one_shot_release": True,
                    "stage_c_assignment_seal_sha256": sha256_file(
                        stage_c / "stage_c_assignment_seal.json"
                    ),
                    "broker_attestation": "Synthetic one-shot release.",
                    "files": {
                        "final_outcomes": {
                            "path": outcome_path.name,
                            "sha256": sha256_file(outcome_path),
                        }
                    },
                }
            )
        )
        stage_d = self.tmp / "stage_d"
        result_d = run_final_evaluation(
            outcome_manifest,
            stage_a,
            stage_b,
            stage_c,
            self.config,
            stage_d,
        )
        self.assertEqual(result_d["status"], "FINAL_JOINT_SUCCESS")
        self.assertTrue(result_d["confirmatory_joint_claim_supported"])
        self.assertFalse(
            result_d["all_policy_metrics"]["forced_activation"][
                "joint_contract_met"
            ]
        )


class TwoPartModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="opal_v3_model_"))
        self.config = self.tmp / "config.json"
        cfg = json.loads(
            (
                ROOT / "config/opal_target_calibrated_authorization_v3.json"
            ).read_text()
        )
        cfg["model_contract"]["n_estimators"] = 20
        cfg["model_contract"]["min_samples_leaf"] = 3
        self.config.write_text(json.dumps(cfg))
        self.spec = self.tmp / "spec.json"
        self.spec.write_text(
            json.dumps(
                {
                    "schema": "OPAL_V3_MODEL_FEATURE_SPEC_V1",
                    "all_features_available_before_decision": True,
                    "feature_snapshot_id": "SYNTHETIC",
                    "numeric_features": ["x_numeric"],
                    "categorical_features": ["x_category"],
                }
            )
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_two_part_enb_model_scores_without_target_outcomes(self):
        development = []
        for index in range(200):
            positive = index % 4 == 0
            development.append(
                {
                    "unit_id": f"D{index:04d}",
                    "dataset": "PRISM",
                    "truth": "POSITIVE" if positive else "NULL",
                    "gain": 0.4 if positive else -0.02,
                    "x_numeric": 1.0 if positive else 0.0,
                    "x_category": "P" if positive else "N",
                }
            )
        development_path = self.tmp / "development.csv"
        write_csv(development_path, development)
        model_dir = self.tmp / "model"
        fit_result = fit_development_model(
            development_path,
            self.spec,
            self.config,
            model_dir,
        )
        self.assertFalse(fit_result["target_outcomes_used"])
        target = [
            {
                "unit_id": f"T{index:03d}",
                "partition": "TARGET_TUNING",
                "feature_complete": "true",
                "x_numeric": 1.0 if index % 2 else 0.0,
                "x_category": "P" if index % 2 else "N",
            }
            for index in range(20)
        ]
        target_path = self.tmp / "target.csv"
        write_csv(target_path, target)
        score_dir = self.tmp / "scores"
        score_result = score_target_observables(
            model_dir / "v3_two_part_enb_model.joblib",
            target_path,
            self.spec,
            self.config,
            score_dir,
        )
        self.assertFalse(score_result["target_outcomes_used"])
        scores = pd.read_csv(score_dir / "target_decision_time_scores.csv")
        self.assertEqual(
            set(scores.columns),
            {
                "unit_id",
                "partition",
                "feature_complete",
                "predicted_null_probability",
                "predicted_net_benefit",
                "ood_percentile",
            },
        )
        self.assertGreater(
            scores.loc[scores["unit_id"] == "T001", "predicted_net_benefit"].iloc[0],
            scores.loc[scores["unit_id"] == "T000", "predicted_net_benefit"].iloc[0],
        )

    def test_target_outcome_column_is_rejected_by_exact_allowlist(self):
        target = [
            {
                "unit_id": "T0",
                "partition": "TARGET_TUNING",
                "feature_complete": "true",
                "x_numeric": 0.0,
                "x_category": "N",
                "gain": 0.5,
            }
        ]
        target_path = self.tmp / "bad_target.csv"
        write_csv(target_path, target)
        with self.assertRaises(V3ContractError):
            score_target_observables(
                self.tmp / "missing-model.joblib",
                target_path,
                self.spec,
                self.config,
                self.tmp / "bad_scores",
            )


if __name__ == "__main__":
    unittest.main()
