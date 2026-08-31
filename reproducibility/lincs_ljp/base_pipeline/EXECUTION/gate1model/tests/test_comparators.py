from __future__ import annotations

import unittest
from functools import lru_cache

from gate1model.comparators import (
    COMPARATOR_REGISTRY,
    _build_preoutcome_action_registry_synthetic,
    _fit_comparator_models_synthetic,
    budget_match_actions,
    fixed_action_comparators,
    hash_random_matched_actions,
    risk_only_descriptive_threshold,
    value_only_descriptive_threshold,
)
from gate1model.modeling import _predict_x_only_synthetic
from gate1model.policy import _generate_x_only_action_map_synthetic

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime, synthetic_rows
from .test_model_calibration import calibrated, learned_models


@lru_cache(maxsize=1)
def comparator_bundle():
    return _fit_comparator_models_synthetic(
        runtime(),
        partition_rows()["LEARN"],
        partition_rows()["CALIBRATION"],
        learned_models(),
        manifest(),
        partition_binding("LEARN"),
        partition_binding("CALIBRATION"),
        frame_binding("LEARN", "PRIMARY", partition_rows()["LEARN"]),
        frame_binding("CALIBRATION", "PRIMARY", partition_rows()["CALIBRATION"]),
        outer_folds=7,
        inner_folds=6,
    )


@lru_cache(maxsize=1)
def action_registry():
    rows = partition_rows()["CERTIFICATION"]
    x_only = [
        type(row)(
            row.episode_bytes,
            row.component_bytes,
            row.batch,
            row.cell,
            row.dose_um,
            row.x,
            None,
            None,
        )
        for row in rows
    ]
    predictions = _predict_x_only_synthetic(
        runtime(),
        learned_models(),
        x_only,
        manifest(),
        partition_binding("CERTIFICATION"),
        frame_binding("CERTIFICATION", "PRIMARY", x_only),
        partition="CERTIFICATION",
        frame_kind="PRIMARY",
    )
    primary = _generate_x_only_action_map_synthetic(
        runtime(),
        calibrated(),
        predictions,
        manifest(),
    )
    return _build_preoutcome_action_registry_synthetic(
        runtime(), comparator_bundle(), calibrated(), predictions, manifest(), primary
    )


class ComparatorTests(unittest.TestCase):
    def test_registry_is_fixed_descriptive_and_never_claims_superiority(self) -> None:
        methods = {row.method_id: row for row in COMPARATOR_REGISTRY}
        self.assertEqual(len(methods), len(COMPARATOR_REGISTRY))
        self.assertTrue({"EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT"} <= set(methods))
        self.assertTrue(all(not row.superiority_claim for row in COMPARATOR_REGISTRY))
        self.assertTrue(all(methods[value].inferential_status == "NOT_APPLICABLE" for value in ("EDDI_FULL_AFA", "FULL_EVSI", "SPIBB", "CSPI_MT")))

    def test_fixed_actions_and_route_only_ablation_are_exact(self) -> None:
        rows = synthetic_rows(2)
        scores = {row.episode_bytes: (-0.1 if index % 2 else 0.0) for index, row in enumerate(rows)}
        primary = {episode: index % 3 == 0 for index, episode in enumerate(scores)}
        actions = fixed_action_comparators(scores, primary)
        self.assertEqual(actions["SHARED_SCORE_NO_JOINT_AUTHORIZATION"], primary)
        self.assertTrue(all(actions["ALWAYS_Z"].values()))
        self.assertFalse(any(actions["NEVER_Z"].values()))
        self.assertTrue(all(actions["UNGATED_ENB"][episode] == (score >= 0.0) for episode, score in scores.items()))

    def test_budget_matching_preserves_each_stratum_count(self) -> None:
        rows = synthetic_rows(3)
        primary = {row.episode_bytes: index % 2 == 0 for index, row in enumerate(rows)}
        scores = {row.episode_bytes: float(index % 3) for index, row in enumerate(rows)}
        matched = budget_match_actions(rows, primary, scores, baseline_id="X_ERROR_RISK_MATCHED")
        random = hash_random_matched_actions(rows, primary, 0)
        for candidate in (matched, random):
            strata = {}
            for row in rows:
                key = (row.component_bytes, row.batch, row.cell)
                strata.setdefault(key, []).append(row.episode_bytes)
            for episodes in strata.values():
                self.assertEqual(sum(primary[value] for value in episodes), sum(candidate[value] for value in episodes))

    def test_descriptive_scans_have_no_implicit_gate(self) -> None:
        candidates = (
            {"threshold": -0.1, "distribution_pass": True, "fdp": 0.3, "value": 0.1, "acquisitions": 10},
            {"threshold": 0.1, "distribution_pass": True, "fdp": 0.2, "value": 0.2, "acquisitions": 5},
        )
        self.assertEqual(risk_only_descriptive_threshold(candidates), -0.1)
        self.assertEqual(value_only_descriptive_threshold(candidates, complete_counterfactuals=True), 0.1)
        self.assertIsNone(value_only_descriptive_threshold(candidates, complete_counterfactuals=False))

    def test_complete_preoutcome_registry_has_all_fixed_methods_and_100_random_maps(self) -> None:
        registry = action_registry()
        self.assertEqual(len(registry.records), 110)
        self.assertIn("PRIMARY", registry.records)
        self.assertIn("HASH_RANDOM_MATCHED_100/099", registry.records)
        self.assertNotIn("ORACLE_NET_GAIN_MATCHED", registry.records)
        self.assertRegex(registry.registry_sha256, r"^[0-9a-f]{64}$")
        self.assertTrue(
            all(not record.manifest.method_id.startswith("ORACLE") for record in registry.records.values())
        )

    def test_route_only_is_byte_identical_and_learned_budget_matches_primary(self) -> None:
        records = action_registry().records
        primary = records["PRIMARY"].action
        shared = records["SHARED_SCORE_NO_JOINT_AUTHORIZATION"].action
        self.assertEqual(primary.actions, shared.actions)
        self.assertEqual(primary.artifact.sha256, shared.artifact.sha256)
        for method in (
            "X_ERROR_RISK_MATCHED",
            "METADATA_GAIN_MATCHED",
            "X_NORM_NOVELTY_MATCHED",
            "HASH_RANDOM_MATCHED_100/000",
        ):
            self.assertEqual(sum(primary.actions.values()), sum(records[method].action.actions.values()))

    def test_comparator_models_are_calibration_bound_and_oof_complete(self) -> None:
        bundle = comparator_bundle()
        episodes = {row.episode_bytes for row in partition_rows()["CALIBRATION"]}
        self.assertEqual(set(bundle.x_error_oof_scores), episodes)
        self.assertEqual(set(bundle.metadata_gain_oof_scores), episodes)
        self.assertEqual(bundle.x_error_fit.training_stamp.partition, "CALIBRATION")
        self.assertEqual(bundle.metadata_gain_fit.training_stamp.partition, "CALIBRATION")
        self.assertTrue(bundle.complete_calibration_counterfactuals)


if __name__ == "__main__":
    unittest.main()
