"""Bella-authorized final FDP/value decision rule for one continuation."""

from __future__ import annotations

import math
from typing import Any


FDP_POINT_LIMIT = 0.45
RULE_ID = "BELLA_AUTHORIZED_FDP_POINT_LE_0_45_VALUE_MEAN_GT_0_20260829"


def install_calibration_override(calibration_module: object) -> object:
    """Retain the authorized point-FDP calibration predicate."""

    original = calibration_module._candidate_metrics

    def candidate_metrics(*args: object, **kwargs: object) -> dict[str, object]:
        row = dict(original(*args, **kwargs))
        row["fdp_pass"] = float(row["fdp"]) <= FDP_POINT_LIMIT
        row["eligible"] = bool(
            row["activated_component_pass"]
            and row["activation_fraction_pass"]
            and row["distribution_pass"]
            and row["fdp_pass"]
            and row["value_pass"]
        )
        return row

    calibration_module._candidate_metrics = candidate_metrics
    return original


def outcome_gate(evaluation: object) -> dict[str, Any]:
    """Use point FDP and value mean; retain all technical predicates."""

    fdp_point = float(evaluation.fdp_mean)
    fdp_ucb = float(evaluation.fdp_ucb)
    value_mean = float(evaluation.value_mean)
    value_lcb = float(evaluation.value_lcb)
    max_share = evaluation.max_abs_contribution_fraction
    leave_one = tuple(float(value) for value in evaluation.leave_one_group_out.values())
    finite = all(
        math.isfinite(value)
        for value in (fdp_point, fdp_ucb, value_mean, value_lcb, *leave_one)
    )
    technical_pass = bool(
        evaluation.technical_assessed is True
        and evaluation.technical_pass is True
        and evaluation.zero_absolute_contribution_denominator is False
        and evaluation.zero_remaining_episode_component is False
        and type(max_share) is float
        and math.isfinite(max_share)
        and max_share <= 0.50
        and len(leave_one) == 12
        and min(leave_one) > 0.0
    )
    result = {
        "all_accepted_metrics_finite": finite,
        "fdp_acceptance_measure": "component_equal_fdp_point_estimate",
        "fdp_point_limit": FDP_POINT_LIMIT,
        "fdp_point_pass": finite and fdp_point <= FDP_POINT_LIMIT,
        "fdp_ucb_role": "reported_uncertainty_measure_only",
        "technical_pass": technical_pass,
        "value_acceptance_measure": "component_equal_aggregate_value_mean",
        "value_lcb_role": "reported_uncertainty_measure_only",
        "value_mean_pass": finite and value_mean > 0.0,
    }
    result["all_gates_pass"] = bool(
        result["fdp_point_pass"]
        and result["value_mean_pass"]
        and result["technical_pass"]
    )
    return result
