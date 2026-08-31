from __future__ import annotations

import dataclasses
import unittest

from gate1model.authority import (
    _make_synthetic_binding_universe,
    _make_synthetic_frame_binding,
    _verify_synthetic_frame_binding,
    _verify_synthetic_partition_binding,
)
from gate1model.calibration import _calibrate_acquisition_synthetic
from gate1model.errors import ModelContractError
from gate1model.features import encode_component, encode_episode
from gate1model.policy import _seal_synthetic_action_result
from gate1model.private_types import CalibrationNoRuleResult, EpisodeContribution
from gate1model.projections import (
    _make_outcome_projection,
    _make_support_projection,
    baseline_registry_projection,
    development_return_projection,
    outcome_return_projection,
    support_return_projection,
    validate_dual_partition_outcome_projections,
    validate_outcome_return_projection,
    validate_support_outcome_projection_pair,
    validate_support_return_projection,
)
from gate1model.statistics import _aggregate, _evaluate_partition_synthetic
from gate1model.support import _preoutcome_support

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime
from .test_comparators import comparator_bundle
from .test_model_calibration import calibrated, learned_models
from .test_reaudit_contract import _registry, _x_only


class SafeProjectionTests(unittest.TestCase):
    def test_no_rule_is_a_sealed_returnable_development_outcome(self) -> None:
        rows = partition_rows()["CALIBRATION"]
        result = _calibrate_acquisition_synthetic(
            runtime(),
            rows,
            learned_models(),
            manifest(),
            partition_binding("CALIBRATION"),
            frame_binding("CALIBRATION", "PRIMARY", rows),
            outer_folds=7,
            inner_folds=6,
            minimum_activated_components=8,
            minimum_activation_fraction=0.0,
            required_groups=4,
            required_batches=2,
            required_cells=2,
        )
        self.assertIs(type(result), CalibrationNoRuleResult)
        projection = development_return_projection(
            runtime(), learned_models(), result, None
        )
        self.assertEqual(projection["rule_freeze_status"], "NO_ELIGIBLE_RULE")
        self.assertFalse(
            projection["screen_summary"]["any_candidate_passed_all_screens"]
        )
        hashes = projection["artifact_hashes"]
        self.assertRegex(
            hashes["development_artifact_manifest_sha256"], r"^[0-9a-f]{64}$"
        )
        self.assertIsNone(hashes["rule_manifest_sha256"])
        self.assertIsNone(hashes["baseline_registry_manifest_sha256"])
        self.assertTrue(
            all(
                status == "NOT_REACHED"
                for status in baseline_registry_projection(result, None).values()
            )
        )
        with self.assertRaises(ModelContractError):
            dataclasses.replace(result, no_rule_artifact_sha256="0" * 64)

    def test_success_projection_has_one_canonical_hash_source(self) -> None:
        bundle = comparator_bundle()
        first = development_return_projection(
            runtime(), learned_models(), calibrated(), bundle
        )
        second = development_return_projection(
            runtime(), learned_models(), calibrated(), comparator_bundle()
        )
        self.assertEqual(first, second)
        self.assertEqual(first["rule_freeze_status"], "FROZEN")
        self.assertEqual(
            first["artifact_hashes"]["rule_manifest_sha256"],
            calibrated().rule_sha256,
        )
        self.assertEqual(
            baseline_registry_projection(calibrated(), comparator_bundle())[
                "ORACLE_NET_GAIN_MATCHED"
            ],
            "DESCRIPTIVE_NOT_IMPLEMENTED",
        )
        self.assertFalse(bundle.x_norm_mean.flags.writeable)
        self.assertRegex(bundle.bundle_artifact_sha256, r"^[0-9a-f]{64}$")

    def test_zero_action_support_projects_null_share(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        result = _preoutcome_support(
            rows,
            {row.episode_bytes: False for row in rows},
            expected_components=2,
            minimum_activated_components=1,
            minimum_activation_fraction=0.0,
            required_groups=1,
            required_batches=1,
            required_cells=1,
        )
        self.assertFalse(result.passed)
        self.assertIsNone(result.max_group_action_fraction)

    def test_support_projection_consumes_only_primary_registry(self) -> None:
        rows = _x_only(partition_rows()["CERTIFICATION"])
        _prediction, _action, registry = _registry(
            "CERTIFICATION", rows, "PRIMARY"
        )
        projection = support_return_projection(rows, registry)
        self.assertEqual(projection.return_row["primary_components"], 2)
        self.assertEqual(projection.return_row["primary_episodes"], len(rows))
        self.assertEqual(
            projection.return_row["primary_action_registry_sha256"],
            registry.registry_sha256,
        )
        self.assertNotIn("sensitivity", projection.return_row)
        with self.assertRaises(ModelContractError):
            support_return_projection(rows[:-1], registry)

    def test_stage_time_e0_remains_least_favourable(self) -> None:
        rows = partition_rows()["CERTIFICATION"]
        damaged = list(rows)
        damaged[0] = dataclasses.replace(
            damaged[0], structurally_evaluable=False, m_raw=None
        )
        frame = frame_binding("CERTIFICATION", "PRIMARY", damaged)
        action = _seal_synthetic_action_result(
            damaged,
            {row.episode_bytes: True for row in damaged},
            partition_binding("CERTIFICATION"),
            frame,
            partition="CERTIFICATION",
            frame_kind="PRIMARY",
        )
        zeros = {row.episode_bytes: 0.0 for row in damaged}
        evaluation = _evaluate_partition_synthetic(
            damaged,
            action,
            zeros,
            zeros,
            partition_binding("CERTIFICATION"),
            frame_binding("CERTIFICATION", "PRIMARY", damaged),
            partition="CERTIFICATION",
        )
        contribution = next(
            item
            for item in evaluation.contributions
            if item.episode_bytes == damaged[0].episode_bytes
        )
        self.assertEqual(contribution.false_indicator, 1)
        self.assertEqual(contribution.gross_gain, -2.0)
        self.assertEqual(contribution.net_value, -2.02)

    def test_complete_primary_outcome_projection_and_pair_validators(self) -> None:
        def components(namespace: str, count: int):
            direct = tuple(
                f"{namespace}-{index:03d}".encode("ascii") for index in range(count)
            )
            official = frozenset(direct)
            return direct, tuple(
                encode_component((direct_id,), official) for direct_id in direct
            )

        _learn_ids, learn_components = components("LEARN-P", 1)
        _calibration_ids, calibration_components = components("CAL-P", 1)
        certification_ids, certification_components = components("CERT-P", 21)
        _final_ids, final_components = components("FINAL-P", 1)
        universe = _make_synthetic_binding_universe(
            {
                "LEARN": learn_components,
                "CALIBRATION": calibration_components,
                "CERTIFICATION": certification_components,
                "FINAL_LOCK": final_components,
            }
        )
        partition_token = universe["CERTIFICATION"]
        stamp = _verify_synthetic_partition_binding(
            partition_token,
            certification_components,
            expected_partition="CERTIFICATION",
            expected_count=21,
        )
        cells = tuple(f"C{index}".encode("ascii") for index in range(6))
        official_cells = frozenset(cells)
        rows = []
        for direct_id, component in zip(
            certification_ids, certification_components, strict=True
        ):
            for batch in (b"LJP005", b"LJP006"):
                for cell in cells:
                    episode = encode_episode(
                        batch=batch,
                        cell=cell,
                        direct_id=direct_id,
                        canonical_dose_um=b"1",
                        component_members=frozenset({direct_id}),
                        official_cells=official_cells,
                    )
                    rows.append(
                        EpisodeContribution(
                            episode,
                            component,
                            batch,
                            cell,
                            True,
                            True,
                            0,
                            0.02,
                            0.0,
                        )
                    )
        episodes = tuple(row.episode_bytes for row in rows)
        frame_token = _make_synthetic_frame_binding(
            partition_token,
            frame_kind="PRIMARY",
            episodes=episodes,
        )
        frame = _verify_synthetic_frame_binding(
            frame_token,
            episodes,
            frame_kind="PRIMARY",
            partition_stamp=stamp,
        )
        primary = _aggregate(
            rows,
            expected_components=21,
            technical=True,
            frame_stamp=frame,
            registry_sha256="1" * 64,
            method_id="PRIMARY",
            action_result_sha256="2" * 64,
            prediction_artifact_sha256="3" * 64,
            calibration_rule_sha256="4" * 64,
            model_pair_sha256="8" * 64,
        )
        outcome = outcome_return_projection(primary)
        self.assertEqual(
            validate_outcome_return_projection(
                outcome, expected_partition="CERTIFICATION"
            ),
            outcome.projection_sha256,
        )
        self.assertEqual(outcome.return_row["evaluated_components"], 21)
        self.assertNotIn("sensitivity", outcome.return_row)

        support = _make_support_projection(
            {
                "primary_components": 21,
                "primary_episodes": len(rows),
                "activated_components": 21,
                "activated_primary_episodes": len(rows),
                "component_equal_activation_fraction": 1.0,
                "represented_groups": 12,
                "represented_batches": 2,
                "represented_cells": 6,
                "max_component_equal_action_weight_share": 1.0 / 12.0,
                "primary_action_registry_sha256": "1" * 64,
            },
            {
                "calibration_rule_sha256": "4" * 64,
                "method_id": "PRIMARY",
                "model_pair_sha256": "8" * 64,
                "partition": "CERTIFICATION",
                "primary_action_result_sha256": "2" * 64,
                "primary_frame_kind": "PRIMARY",
                "primary_frame_sha256": frame.frame_sha256,
                "primary_registry_sha256": "1" * 64,
            },
        )
        self.assertEqual(
            validate_support_return_projection(
                support, expected_partition="CERTIFICATION"
            ),
            support.projection_sha256,
        )
        self.assertRegex(
            validate_support_outcome_projection_pair(
                support, outcome, expected_partition="CERTIFICATION"
            ),
            r"^[0-9a-f]{64}$",
        )

        final_row = dict(outcome.return_row)
        final_row.update(
            {
                "partition": "FINAL_LOCK",
                "committed_primary_registry_sha256": "9" * 64,
                "evaluation_artifact_sha256": "a" * 64,
            }
        )
        final_provenance = dict(outcome.provenance)
        final_provenance.update(
            {
                "partition": "FINAL_LOCK",
                "primary_registry_sha256": "9" * 64,
                "primary_evaluation_artifact_sha256": "a" * 64,
            }
        )
        final_projection = _make_outcome_projection(final_row, final_provenance)
        self.assertRegex(
            validate_dual_partition_outcome_projections(outcome, final_projection),
            r"^[0-9a-f]{64}$",
        )

        reused = dict(final_provenance)
        reused["primary_registry_sha256"] = "1" * 64
        reused_row = dict(final_row)
        reused_row["committed_primary_registry_sha256"] = "1" * 64
        with self.assertRaises(ModelContractError):
            validate_dual_partition_outcome_projections(
                outcome, _make_outcome_projection(reused_row, reused)
            )


if __name__ == "__main__":
    unittest.main()
