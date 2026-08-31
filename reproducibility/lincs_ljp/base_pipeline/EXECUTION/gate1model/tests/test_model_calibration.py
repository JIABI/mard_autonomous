from __future__ import annotations

import unittest
from functools import lru_cache

from gate1model.calibration import THRESHOLDS, _calibrate_acquisition_synthetic, _choose_candidate, calibrate_acquisition
from gate1model.errors import ModelContractError, ModelFailureCode
from gate1model.features import design_x
from gate1model.modeling import (
    _fit_outcome_models_synthetic,
    _partition_stamp_synthetic,
    _predict_outcomes_bound,
    _predict_raw,
    assign_component_folds,
    fit_outcome_models,
)

from .helpers import frame_binding, manifest, partition_binding, partition_rows, runtime, synthetic_rows


@lru_cache(maxsize=1)
def learned_models():
    return _fit_outcome_models_synthetic(
        runtime(),
        partition_rows()["LEARN"],
        manifest(),
        partition_binding("LEARN"),
        frame_binding("LEARN", "PRIMARY", partition_rows()["LEARN"]),
        folds=3,
    )


@lru_cache(maxsize=1)
def calibrated():
    return _calibrate_acquisition_synthetic(
        runtime(),
        partition_rows()["CALIBRATION"],
        learned_models(),
        manifest(),
        partition_binding("CALIBRATION"),
        frame_binding("CALIBRATION", "PRIMARY", partition_rows()["CALIBRATION"]),
        outer_folds=7,
        inner_folds=6,
        minimum_activated_components=7,
        minimum_activation_fraction=0.0,
        required_groups=4,
        required_batches=2,
        required_cells=2,
    )


class ModelAndCalibrationTests(unittest.TestCase):
    def test_component_folds_are_disjoint_and_deterministic(self) -> None:
        components = tuple(sorted({row.component_bytes for row in synthetic_rows(6)}))
        first = assign_component_folds(components, purpose="OUTCOME_PX_LEARN_CV", folds=3)
        second = assign_component_folds(components, purpose="OUTCOME_PX_LEARN_CV", folds=3)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first.values()), [0, 0, 1, 1, 2, 2])

    def test_lambda_metric_tie_chooses_larger_value(self) -> None:
        self.assertEqual(runtime().reference.choose_lambda({0.1: 0.2, 1.0: 0.2 + 5e-13}), 1.0)

    def test_missing_development_m_stops_before_fit(self) -> None:
        rows = synthetic_rows(6, include_m=False, namespace="LEARN")
        with self.assertRaises(ModelContractError) as context:
            _fit_outcome_models_synthetic(
                runtime(),
                rows,
                manifest(),
                partition_binding("LEARN"),
                frame_binding("LEARN", "PRIMARY", partition_rows()["LEARN"]),
                folds=3,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT)

    def test_calibration_missing_m_stops_before_nested_scoring(self) -> None:
        rows = synthetic_rows(7, namespace="CAL")
        source = rows[0]
        rows[0] = type(source)(
            source.episode_bytes,
            source.component_bytes,
            source.batch,
            source.cell,
            source.dose_um,
            source.x,
            source.z,
            None,
        )
        with self.assertRaises(ModelContractError) as context:
            _calibrate_acquisition_synthetic(
                runtime(),
                rows,
                learned_models(),
                manifest(),
                partition_binding("CALIBRATION"),
                frame_binding("CALIBRATION", "PRIMARY", partition_rows()["CALIBRATION"]),
                outer_folds=7,
                inner_folds=6,
                minimum_activated_components=7,
                minimum_activation_fraction=0.0,
                required_groups=4,
                required_batches=2,
                required_cells=2,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_DEVELOPMENT_M_FRAME_DRIFT)

    def test_learn_calibration_component_overlap_stops(self) -> None:
        with self.assertRaises(ModelContractError) as context:
            _calibrate_acquisition_synthetic(
                runtime(),
                partition_rows()["LEARN"],
                learned_models(),
                manifest(),
                partition_binding("CALIBRATION"),
                frame_binding("CALIBRATION", "PRIMARY", partition_rows()["CALIBRATION"]),
                outer_folds=3,
                inner_folds=2,
                minimum_activated_components=1,
                minimum_activation_fraction=0.0,
                required_groups=1,
                required_batches=1,
                required_cells=1,
            )
        self.assertEqual(context.exception.code, ModelFailureCode.STOP_SPLIT_OR_CROSSFIT_LEAKAGE)

    def test_outcome_models_fit_and_predict_clipped(self) -> None:
        rows = partition_rows()["CALIBRATION"]
        stamp = _partition_stamp_synthetic(partition_binding("CALIBRATION"), rows, partition="CALIBRATION")
        px, pxz = _predict_outcomes_bound(
            runtime(),
            learned_models(),
            rows,
            manifest(),
            stamp,
        )
        self.assertEqual(len(px), 28)
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in px.values()))
        self.assertTrue(all(-1.0 <= value <= 1.0 for value in pxz.values()))

    def test_hash_bound_heldout_column_permutation_stops(self) -> None:
        model = learned_models().px
        rows = synthetic_rows(1)
        columns = list(manifest().x_columns)
        columns[0], columns[1] = columns[1], columns[0]
        with self.assertRaises(ModelContractError):
            _predict_raw(
                runtime(),
                model,
                rows,
                design_x(runtime().numpy, rows, manifest()),
                columns,
                manifest().category_blocks_x,
            )

    def test_nested_oof_covers_each_calibration_episode_once(self) -> None:
        result = calibrated()
        self.assertEqual(len(result.nested_oof_scores), 28)
        self.assertIn(result.threshold, THRESHOLDS)
        self.assertEqual(len(result.private_candidate_rows), 29)

    def test_29_threshold_selection_is_unique_and_ties_choose_larger_threshold(self) -> None:
        self.assertEqual(len(THRESHOLDS), 29)
        self.assertEqual(len(set(THRESHOLDS)), 29)
        rows = (
            {"eligible": True, "value": 0.2, "fdp": 0.1, "acquisitions": 3, "threshold": 0.1},
            {"eligible": True, "value": 0.2 + 5e-13, "fdp": 0.1, "acquisitions": 3, "threshold": 0.2},
        )
        index, selected = _choose_candidate(rows)
        self.assertEqual(index, 1)
        self.assertEqual(selected["threshold"], 0.2)

    def test_production_fit_and_calibration_fail_closed_before_authority_integration(self) -> None:
        with self.assertRaises(ModelContractError) as fit_error:
            fit_outcome_models(
                runtime(),
                partition_rows()["LEARN"],
                manifest(),
                partition_binding("LEARN"),
                frame_binding("LEARN", "PRIMARY", partition_rows()["LEARN"]),
            )
        self.assertEqual(fit_error.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)
        with self.assertRaises(ModelContractError) as calibration_error:
            calibrate_acquisition(
                runtime(),
                partition_rows()["CALIBRATION"],
                learned_models(),
                manifest(),
                partition_binding("CALIBRATION"),
                frame_binding("CALIBRATION", "PRIMARY", partition_rows()["CALIBRATION"]),
            )
        self.assertEqual(calibration_error.exception.code, ModelFailureCode.STOP_CONTRACT_BINDING)


if __name__ == "__main__":
    unittest.main()
