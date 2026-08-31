from __future__ import annotations

import dataclasses
import hashlib
import json
import unittest
from types import MappingProxyType

from gate1model.calibration import _calibrate_acquisition_synthetic
from gate1model.comparators import (
    RETURN_CONTRACT_METHOD_ID_MAP,
    _build_preoutcome_action_registry_synthetic,
    primary_registry_aggregate_commitment,
    return_contract_registry_hashes,
)
from gate1model.constants import THRESHOLDS
from gate1model.errors import ModelContractError
from gate1model.features import decode_episode_fields, encode_episode
from gate1model.modeling import (
    _fit_outcome_models_synthetic,
    _predict_outcomes_synthetic,
    _predict_x_only_synthetic,
)
from gate1model.policy import (
    _generate_x_only_action_map_synthetic,
    _seal_synthetic_action_result,
    _serialize_action_map_bound,
    _threshold_actions,
)
from gate1model.private_types import _make_action_provenance, _make_action_result
from gate1model.projections import support_return_projection
from gate1model.statistics import _evaluate_committed_partition_synthetic
from gate1model.support import (
    _preoutcome_support_committed_synthetic,
)

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime
from .test_comparators import comparator_bundle
from .test_model_calibration import calibrated, learned_models


def _x_only(rows):
    return [dataclasses.replace(row, z=None, m_raw=None) for row in rows]


def _new_dose_row(source, dose: int):
    _old_batch, _old_cell, direct_id, _old_dose = decode_episode_fields(source.episode_bytes)
    dose_bytes = str(dose).encode("ascii")
    episode = encode_episode(
        batch=source.batch,
        cell=source.cell,
        direct_id=direct_id,
        canonical_dose_um=dose_bytes,
        component_members=frozenset({direct_id}),
        official_cells=frozenset({b"A", b"B"}),
    )
    return dataclasses.replace(
        source,
        episode_bytes=episode,
        dose_um=float(dose),
        z=None,
        m_raw=None,
    )


def _x_predictions(partition: str, rows, frame_kind: str):
    full_components = tuple(
        sorted({row.component_bytes for row in partition_rows()[partition]})
    )
    return _predict_x_only_synthetic(
        runtime(),
        learned_models(),
        rows,
        manifest(),
        partition_binding(partition),
        frame_binding(partition, frame_kind, rows),
        partition=partition,
        frame_kind=frame_kind,
        partition_components=full_components,
    )


def _registry(partition: str, rows, frame_kind: str):
    predictions = _x_predictions(partition, rows, frame_kind)
    action = _generate_x_only_action_map_synthetic(
        runtime(), calibrated(), predictions, manifest()
    )
    registry = _build_preoutcome_action_registry_synthetic(
        runtime(),
        comparator_bundle(),
        calibrated(),
        predictions,
        manifest(),
        action,
    )
    return predictions, action, registry


class ReauditContractTests(unittest.TestCase):
    def test_reduced_learn_and_calibration_frames_are_rejected(self) -> None:
        learn = partition_rows()["LEARN"]
        reduced_learn = list({row.component_bytes: row for row in learn}.values())
        with self.assertRaises(ModelContractError):
            _fit_outcome_models_synthetic(
                runtime(),
                reduced_learn,
                manifest(),
                partition_binding("LEARN"),
                frame_binding("LEARN", "PRIMARY", learn),
                folds=3,
            )

        calibration_rows = partition_rows()["CALIBRATION"]
        reduced_calibration = list(
            {row.component_bytes: row for row in calibration_rows}.values()
        )
        with self.assertRaises(ModelContractError):
            _calibrate_acquisition_synthetic(
                runtime(),
                reduced_calibration,
                learned_models(),
                manifest(),
                partition_binding("CALIBRATION"),
                frame_binding("CALIBRATION", "PRIMARY", calibration_rows),
                outer_folds=7,
                inner_folds=6,
                minimum_activated_components=7,
                minimum_activation_fraction=0.0,
                required_groups=4,
                required_batches=2,
                required_cells=2,
            )

    def test_added_replaced_or_dose_changed_learn_episode_is_rejected(self) -> None:
        rows = partition_rows()["LEARN"]
        frozen_frame = frame_binding("LEARN", "PRIMARY", rows)
        replacement = _new_dose_row(rows[0], 50)
        variants = (
            [*rows, replacement],
            [replacement, *rows[1:]],
            [dataclasses.replace(rows[0], dose_um=50.0), *rows[1:]],
        )
        for variant in variants:
            with self.subTest(records=len(variant)):
                with self.assertRaises(ModelContractError):
                    _fit_outcome_models_synthetic(
                        runtime(),
                        variant,
                        manifest(),
                        partition_binding("LEARN"),
                        frozen_frame,
                        folds=3,
                    )

    def test_private_fit_is_deeply_immutable_and_has_outer_artifact(self) -> None:
        fit = learned_models().px
        self.assertRegex(fit.fit_artifact_sha256, r"^[0-9a-f]{64}$")
        self.assertEqual(fit.training_frame_stamp.frame_kind, "PRIMARY")
        self.assertEqual(fit.training_frame_stamp.record_count, len(partition_rows()["LEARN"]))
        with self.assertRaises(TypeError):
            fit.fitted["artifact_sha256"] = "0" * 64  # type: ignore[index]
        with self.assertRaises(TypeError):
            fit.fitted["header"]["model_id"] = "CHANGED"  # type: ignore[index]
        beta = fit.fitted["arrays"]["beta"]
        self.assertFalse(beta.flags.writeable)
        with self.assertRaises(ValueError):
            beta[0] = 1.0
        with self.assertRaises(TypeError):
            dataclasses.replace(fit._capability, sha256="0" * 64)
        with self.assertRaises(AttributeError):
            fit._capability.sha256 = "0" * 64

    def test_wrong_threshold_primary_action_is_rejected_by_registry(self) -> None:
        predictions, primary, _registry_value = _registry(
            "CERTIFICATION", _x_only(partition_rows()["CERTIFICATION"]), "PRIMARY"
        )
        other_index = (calibrated().threshold_index + 1) % len(THRESHOLDS)
        other_threshold = THRESHOLDS[other_index]
        wrong_actions = _threshold_actions(primary.scores, other_threshold)
        artifact = _serialize_action_map_bound(primary.frame_stamp, wrong_actions)
        provenance = _make_action_provenance(
            source_kind="SEALED_CALIBRATION_X_ONLY",
            rule_sha256=calibrated().rule_sha256,
            prediction_artifact_sha256=predictions.prediction_artifact_sha256,
            fit_artifact_sha256=calibrated().acquisition_fit.fit_artifact_sha256,
            manifest_sha256=manifest().sha256,
            threshold_index=other_index,
            threshold_value=other_threshold,
            frame_sha256=primary.frame_stamp.frame_sha256,
        )
        wrong = _make_action_result(
            primary.scores, wrong_actions, artifact, primary.frame_stamp, provenance
        )
        with self.assertRaises(ModelContractError):
            _build_preoutcome_action_registry_synthetic(
                runtime(),
                comparator_bundle(),
                calibrated(),
                predictions,
                manifest(),
                wrong,
            )

    def test_committed_evaluator_rejects_post_registry_action(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        _x_prediction, _primary, registry = _registry(
            "CERTIFICATION", _x_only(rows), "PRIMARY"
        )
        outcome = _predict_outcomes_synthetic(
            runtime(),
            learned_models(),
            rows,
            manifest(),
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
        )
        record = registry.records["PRIMARY"]
        result = _evaluate_committed_partition_synthetic(
            rows,
            registry,
            "PRIMARY",
            registry.registry_sha256,
            record.action.action_result_sha256,
            outcome,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
        )
        self.assertEqual(result.registry_sha256, registry.registry_sha256)

        changed = {episode: not action for episode, action in record.action.actions.items()}
        new_action = _seal_synthetic_action_result(
            rows,
            changed,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
        )
        replaced_records = dict(registry.records)
        replaced_records["PRIMARY"] = dataclasses.replace(
            record, action=new_action
        )
        with self.assertRaises(ModelContractError):
            dataclasses.replace(
                registry, records=MappingProxyType(replaced_records)
            )
        with self.assertRaises(ModelContractError):
            _evaluate_committed_partition_synthetic(
                rows,
                registry,
                "PRIMARY",
                registry.registry_sha256,
                new_action.action_result_sha256,
                outcome,
                partition_binding("CERTIFICATION"),
                frame_binding("CERTIFICATION", "PRIMARY", rows),
                partition="CERTIFICATION",
            )

    def test_support_projection_requires_committed_registry_hashes(self) -> None:
        rows = _x_only(partition_rows()["CERTIFICATION"])
        _prediction, _action, registry = _registry(
            "CERTIFICATION", rows, "PRIMARY"
        )
        record = registry.records["PRIMARY"]
        full_components = tuple(sorted({row.component_bytes for row in rows}))
        result = _preoutcome_support_committed_synthetic(
            rows,
            registry,
            "PRIMARY",
            registry.registry_sha256,
            record.action.action_result_sha256,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
            partition_components=full_components,
            minimum_activated_components=1,
            minimum_activation_fraction=0.0,
            required_groups=1,
            required_batches=1,
            required_cells=1,
        )
        self.assertIsInstance(result.passed, bool)
        projection = support_return_projection(rows, registry)
        self.assertEqual(
            projection.return_row["primary_action_registry_sha256"],
            registry.registry_sha256,
        )
        with self.assertRaises(ModelContractError):
            _preoutcome_support_committed_synthetic(
                rows,
                registry,
                "PRIMARY",
                "0" * 64,
                record.action.action_result_sha256,
                partition_binding("CERTIFICATION"),
                frame_binding("CERTIFICATION", "PRIMARY", rows),
                partition="CERTIFICATION",
                frame_kind="PRIMARY",
                partition_components=full_components,
                minimum_activated_components=1,
                minimum_activation_fraction=0.0,
                required_groups=1,
                required_batches=1,
                required_cells=1,
            )

    def test_fake_prediction_values_or_provenance_are_rejected(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        outcome = _predict_outcomes_synthetic(
            runtime(),
            learned_models(),
            rows,
            manifest(),
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", rows),
            partition="CERTIFICATION",
        )
        changed = dict(outcome.px)
        first = next(iter(changed))
        changed[first] += 0.25
        with self.assertRaises(ModelContractError):
            dataclasses.replace(outcome, px=MappingProxyType(changed))
        with self.assertRaises(ModelContractError):
            dataclasses.replace(outcome, model_pair_sha256="0" * 64)

    def test_two_primary_registries_have_exact_aggregate(self) -> None:
        registries = {}
        for partition in ("CERTIFICATION", "FINAL_LOCK"):
            primary_rows = _x_only(partition_rows()[partition])
            _pred, _action, registries[f"{partition}/PRIMARY"] = _registry(
                partition, primary_rows, "PRIMARY"
            )
        self.assertTrue(all(len(value.records) == 110 for value in registries.values()))
        self.assertEqual(
            {value.calibration_rule_sha256 for value in registries.values()},
            {calibrated().rule_sha256},
        )
        aggregate = primary_registry_aggregate_commitment(registries)
        expected_payload = {
            "calibration_rule_sha256": calibrated().rule_sha256,
            "model_pair_sha256": learned_models().model_pair_sha256,
            "protocol": "LINCS_LJP_GATE1_PRIMARY_REGISTRY_AGGREGATE_V1_20260820",
            "registries": {
                key: registries[key].registry_sha256
                for key in (
                    "CERTIFICATION/PRIMARY",
                    "FINAL_LOCK/PRIMARY",
                )
            },
        }
        expected = hashlib.sha256(
            json.dumps(
                expected_payload,
                ensure_ascii=True,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("ascii")
        ).hexdigest()
        self.assertEqual(aggregate, expected)
        return_hashes = return_contract_registry_hashes(registries)
        self.assertEqual(
            set(return_hashes),
            {
                "primary_action_registry_manifest_sha256",
                "all_methods_action_registry_manifest_sha256",
                "calibration_rule_sha256",
                "model_pair_sha256",
            },
        )
        self.assertEqual(
            return_hashes["all_methods_action_registry_manifest_sha256"], aggregate
        )
        self.assertEqual(
            return_hashes["calibration_rule_sha256"], calibrated().rule_sha256
        )
        with self.assertRaises(ModelContractError):
            primary_registry_aggregate_commitment(
                {"CERTIFICATION/PRIMARY": registries["CERTIFICATION/PRIMARY"]}
            )

    def test_oracle_status_and_return_identifier_mapping_are_explicit(self) -> None:
        _pred, _action, registry = _registry(
            "FINAL_LOCK", _x_only(partition_rows()["FINAL_LOCK"]), "PRIMARY"
        )
        self.assertEqual(registry.oracle_status, "DESCRIPTIVE_NOT_IMPLEMENTED")
        self.assertEqual(
            dict(RETURN_CONTRACT_METHOD_ID_MAP),
            {
                "RISK_ONLY_DESCRIPTIVE_SCAN": "RISK_ONLY_LTT",
                "VALUE_ONLY_DESCRIPTIVE_SCAN": "VALUE_ONLY_SIMULTANEOUS_SAFE_IMPROVEMENT",
            },
        )


if __name__ == "__main__":
    unittest.main()
