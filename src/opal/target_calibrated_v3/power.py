"""Prospective assurance and certifiability calculations for OPAL v3."""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from .common import V3ContractError, read_json, sha256_file, write_json
from .inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    minimum_null_count,
)


def maximum_passing_events(
    trials: int, target: float, alpha: float
) -> int:
    low, high = -1, trials
    while low < high:
        middle = (low + high + 1) // 2
        if clopper_pearson_upper(middle, trials, alpha) <= target:
            low = middle
        else:
            high = middle - 1
    return low


def minimum_passing_successes(
    trials: int, target: float, alpha: float
) -> int:
    low, high = 0, trials + 1
    while low < high:
        middle = (low + high) // 2
        if (
            middle <= trials
            and clopper_pearson_lower(middle, trials, alpha) >= target
        ):
            high = middle
        else:
            low = middle + 1
    return low


def _validate_probability(value: Any, label: str) -> float:
    parsed = float(value)
    if not 0.0 < parsed < 1.0:
        raise V3ContractError(f"{label} must lie in (0, 1)")
    return parsed


@lru_cache(maxsize=None)
def _maximum_passing_cached(
    trials: int, target: float, alpha: float
) -> int:
    return maximum_passing_events(trials, target, alpha)


@lru_cache(maxsize=None)
def _minimum_passing_cached(
    trials: int, target: float, alpha: float
) -> int:
    return minimum_passing_successes(trials, target, alpha)


def _upper_bound_pass_probability(
    n_total: int,
    denominator_prevalence: float,
    event_probability: float,
    target: float,
    alpha: float,
) -> float:
    """Integrate exact-binomial certification over a random denominator."""
    denominators = np.arange(n_total + 1, dtype=int)
    denominator_mass = binom.pmf(
        denominators, n_total, denominator_prevalence
    )
    maximum_events = np.asarray(
        [
            _maximum_passing_cached(int(n), float(target), float(alpha))
            for n in denominators
        ],
        dtype=int,
    )
    conditional = np.zeros(n_total + 1, dtype=float)
    valid = maximum_events >= 0
    conditional[valid] = binom.cdf(
        maximum_events[valid],
        denominators[valid],
        event_probability,
    )
    return float(np.dot(denominator_mass, conditional))


def _lower_bound_pass_probability(
    n_total: int,
    denominator_prevalence: float,
    success_probability: float,
    target: float,
    alpha: float,
) -> float:
    """Integrate a one-sided exact lower-bound test over a random denominator."""
    denominators = np.arange(n_total + 1, dtype=int)
    denominator_mass = binom.pmf(
        denominators, n_total, denominator_prevalence
    )
    minimum_successes = np.asarray(
        [
            _minimum_passing_cached(int(n), float(target), float(alpha))
            for n in denominators
        ],
        dtype=int,
    )
    conditional = np.zeros(n_total + 1, dtype=float)
    valid = minimum_successes <= denominators
    conditional[valid] = binom.sf(
        minimum_successes[valid] - 1,
        denominators[valid],
        success_probability,
    )
    return float(np.dot(denominator_mass, conditional))


def _value_assurance(
    n_total: int,
    lower: float,
    upper: float,
    mean_lower: float,
    sd_upper: float,
    certificate_alpha: float,
    component_failure_budget: float,
    value_margin: float,
) -> dict[str, Any]:
    """Rigorous sufficient condition for the all-unit empirical-Bernstein LCB.

    One half of the design failure budget controls the sample-mean lower tail
    by Bernstein's inequality.  The other half controls inflation of the
    empirical standard deviation using the Maurer--Pontil variance bound.
    This is an assurance calculation under the registered mean/SD bounds, not
    an empirical target result.
    """
    if n_total < 2:
        return {
            "assurance_lower_bound": 0.0,
            "certificate_worst_case_lcb": float("-inf"),
            "condition_met": False,
        }
    width = upper - lower
    tail_budget = component_failure_budget / 2.0
    log_tail = math.log(1.0 / tail_budget)
    sample_sd_upper = sd_upper + width * math.sqrt(
        2.0 * log_tail / (n_total - 1)
    )
    mean_lower_tail_radius = math.sqrt(
        2.0 * (sd_upper**2) * log_tail / n_total
    )
    mean_lower_tail_radius += (
        2.0 * width * log_tail / (3.0 * n_total)
    )
    certificate_log = math.log(2.0 / certificate_alpha)
    certificate_radius = math.sqrt(
        2.0
        * (sample_sd_upper**2)
        * certificate_log
        / n_total
    )
    certificate_radius += (
        7.0
        * width
        * certificate_log
        / (3.0 * (n_total - 1))
    )
    worst_lcb = mean_lower - mean_lower_tail_radius - certificate_radius
    condition_met = worst_lcb >= value_margin
    return {
        "assurance_lower_bound": (
            1.0 - component_failure_budget if condition_met else 0.0
        ),
        "sample_sd_upper_at_assurance": sample_sd_upper,
        "mean_lower_tail_radius": mean_lower_tail_radius,
        "certificate_empirical_bernstein_radius_upper": certificate_radius,
        "certificate_worst_case_lcb": worst_lcb,
        "condition_met": condition_met,
    }


def _minimum_registry_for_split(
    selected_partition_n: int,
    cfg: dict[str, Any],
    assurance: float,
) -> dict[str, Any]:
    """Outcome-blind lower bound for meeting every salted-hash split minimum."""
    partitions = cfg["target_split"]["partitions"]
    requirements = []
    for item in partitions:
        minimum = int(item["minimum_feature_complete_units"])
        if str(item["name"]) in {"TARGET_CERTIFICATION", "FINAL_LOCK"}:
            minimum = max(minimum, selected_partition_n)
        requirements.append(
            {
                "name": str(item["name"]),
                "fraction": float(item["fraction"]),
                "minimum": minimum,
            }
        )
    start = sum(item["minimum"] for item in requirements)
    for registry_n in range(start, max(start + 1, 100000)):
        failure_bounds = {
            item["name"]: float(
                binom.cdf(
                    item["minimum"] - 1,
                    registry_n,
                    item["fraction"],
                )
            )
            for item in requirements
        }
        simultaneous_lower = max(0.0, 1.0 - sum(failure_bounds.values()))
        if simultaneous_lower >= assurance:
            return {
                "minimum_registry_units": registry_n,
                "simultaneous_split_assurance_lower_bound": simultaneous_lower,
                "marginal_failure_probability_bounds": failure_bounds,
                "partition_requirements": requirements,
                "method": "BINOMIAL_MARGINALS_WITH_UNION_BOUND",
            }
    raise V3ContractError("split-assurance search exceeded its safety limit")


def evaluate_design(
    n_total: int,
    cfg: dict[str, Any],
    assumptions: dict[str, Any],
) -> dict[str, Any]:
    contract = cfg["joint_contract"]
    pi_null = _validate_probability(
        assumptions["null_prevalence_lower"], "null_prevalence_lower"
    )
    pi_positive = _validate_probability(
        assumptions["positive_prevalence_lower"],
        "positive_prevalence_lower",
    )
    coverage = _validate_probability(
        assumptions["activation_coverage_lower"],
        "activation_coverage_lower",
    )
    p_fpr = _validate_probability(
        assumptions["anticipated_false_activation_rate_upper"],
        "anticipated_false_activation_rate_upper",
    )
    p_fdp = _validate_probability(
        assumptions["anticipated_false_discovery_proportion_upper"],
        "anticipated_false_discovery_proportion_upper",
    )
    p_sensitivity = _validate_probability(
        assumptions["anticipated_positive_sensitivity_lower"],
        "anticipated_positive_sensitivity_lower",
    )
    p_missing = _validate_probability(
        assumptions["missing_probability_upper"],
        "missing_probability_upper",
    )
    assurance = _validate_probability(
        assumptions["joint_assurance"], "joint_assurance"
    )
    if p_fpr >= float(contract["false_activation_rate_target"]):
        raise V3ContractError("anticipated FPR must be below its target")
    if p_fdp >= float(contract["false_discovery_proportion_target"]):
        raise V3ContractError("anticipated FDP must be below its target")
    if p_sensitivity <= float(contract["minimum_positive_sensitivity"]):
        raise V3ContractError("anticipated sensitivity must exceed its target")
    if pi_null + pi_positive > 1.0:
        raise V3ContractError("NULL and POSITIVE prevalence bounds exceed one")
    if pi_null * p_fpr > coverage:
        raise V3ContractError("FPR and prevalence imply impossible coverage")
    if pi_positive * p_sensitivity > coverage:
        raise V3ContractError(
            "positive sensitivity and prevalence imply impossible coverage"
        )
    implied_false_discovery = pi_null * p_fpr / coverage
    if implied_false_discovery > p_fdp:
        raise V3ContractError(
            "FDP upper assumption contradicts prevalence/FPR/coverage bounds"
        )
    component_names = (
        "fpr",
        "fdp",
        "sensitivity",
        "nontrivial_activation",
        "missingness",
        "value",
    )
    beta_component = (1.0 - assurance) / len(component_names)
    component_assurance = 1.0 - beta_component
    fpr_pass_probability = _upper_bound_pass_probability(
        n_total,
        pi_null,
        p_fpr,
        float(contract["false_activation_rate_target"]),
        float(contract["false_activation_alpha"]),
    )
    fdp_pass_probability = _upper_bound_pass_probability(
        n_total,
        coverage,
        p_fdp,
        float(contract["false_discovery_proportion_target"]),
        float(contract["false_discovery_alpha"]),
    )
    sensitivity_pass_probability = _lower_bound_pass_probability(
        n_total,
        pi_positive,
        p_sensitivity,
        float(contract["minimum_positive_sensitivity"]),
        float(contract["positive_sensitivity_alpha"]),
    )
    activation_threshold = max(
        int(contract["minimum_activation_count"]),
        math.ceil(
            float(contract["minimum_activation_coverage"]) * n_total
            - 1e-12
        ),
    )
    activation_pass_probability = float(
        binom.sf(activation_threshold - 1, n_total, coverage)
    )
    missing_limit = float(
        cfg["missingness_contract"]["maximum_final_outcome_missing_fraction"]
    )
    maximum_missing = math.floor(missing_limit * n_total + 1e-12)
    missingness_pass_probability = float(
        binom.cdf(maximum_missing, n_total, p_missing)
    )
    lower, upper = [
        float(item) for item in contract["executed_gain_bounds"]
    ]
    executed_mean = float(assumptions["anticipated_executed_mean_gain_lower"])
    executed_sd_upper = float(assumptions["executed_gain_sd_upper"])
    if not lower < executed_mean <= upper:
        raise V3ContractError(
            "anticipated executed mean violates the bounded endpoint"
        )
    if not 0.0 <= executed_sd_upper <= (upper - lower):
        raise V3ContractError("executed_gain_sd_upper is outside its bound")
    confirmatory_value_margin = float(contract["executed_value_margin"])
    power_value_design_target = float(
        assumptions.get(
            "power_executed_value_lcb_design_target",
            confirmatory_value_margin,
        )
    )
    if power_value_design_target < confirmatory_value_margin:
        raise V3ContractError(
            "power value target cannot be below the confirmatory margin"
        )
    value = _value_assurance(
        n_total,
        lower,
        upper,
        executed_mean,
        executed_sd_upper,
        float(contract["executed_value_alpha"]),
        beta_component,
        power_value_design_target,
    )
    component_probabilities = {
        "fpr": fpr_pass_probability,
        "fdp": fdp_pass_probability,
        "sensitivity": sensitivity_pass_probability,
        "nontrivial_activation": activation_pass_probability,
        "missingness": missingness_pass_probability,
        "value": float(value["assurance_lower_bound"]),
    }
    component_pass = {
        name: probability >= component_assurance
        for name, probability in component_probabilities.items()
    }
    joint_assurance_lower_bound = max(
        0.0,
        1.0
        - sum(1.0 - probability for probability in component_probabilities.values()),
    )
    return {
        "n_total": n_total,
        "expected_null_count_at_boundary": n_total * pi_null,
        "expected_positive_count_at_boundary": n_total * pi_positive,
        "expected_active_count_at_boundary": n_total * coverage,
        "component_assurance_required": component_assurance,
        "component_failure_budget": beta_component,
        "component_pass_probabilities_or_lower_bounds": component_probabilities,
        "fpr_pass_probability": fpr_pass_probability,
        "fdp_pass_probability": fdp_pass_probability,
        "sensitivity_pass_probability": sensitivity_pass_probability,
        "nontrivial_activation_pass_probability": activation_pass_probability,
        "missingness_pass_probability": missingness_pass_probability,
        "activation_count_threshold": activation_threshold,
        "maximum_missing_count": maximum_missing,
        "implied_false_discovery_at_component_boundaries": (
            implied_false_discovery
        ),
        "value_assurance": value,
        "confirmatory_executed_value_margin": confirmatory_value_margin,
        "power_executed_value_lcb_design_target": power_value_design_target,
        "joint_assurance_lower_bound_by_union_bound": (
            joint_assurance_lower_bound
        ),
        "component_pass": component_pass,
        "joint_design_pass": (
            all(component_pass.values())
            and joint_assurance_lower_bound >= assurance
        ),
    }


def run_power_audit(
    config_path: Path,
    assumptions_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    cfg = read_json(config_path)
    assumptions = read_json(assumptions_path)
    if assumptions.get(
        "rates_and_values_follow_registered_worst_case_missingness_recoding"
    ) is not True:
        raise V3ContractError(
            "power assumptions must follow the registered missingness recoding"
        )
    minimum = int(assumptions["minimum_total_units"])
    maximum = int(assumptions["maximum_total_units"])
    if minimum <= 0 or maximum < minimum:
        raise V3ContractError("invalid total-unit search range")
    selected = None
    for n_total in range(minimum, maximum + 1):
        candidate = evaluate_design(n_total, cfg, assumptions)
        if candidate["joint_design_pass"]:
            selected = candidate
            break
    boundaries = {
        str(events): minimum_null_count(
            events,
            float(cfg["joint_contract"]["false_activation_rate_target"]),
            float(cfg["joint_contract"]["false_activation_alpha"]),
        )
        for events in range(7)
    }
    split_plan = None
    if selected is not None:
        split_plan = _minimum_registry_for_split(
            int(selected["n_total"]),
            cfg,
            _validate_probability(
                assumptions["stage_a_split_assurance"],
                "stage_a_split_assurance",
            ),
        )
    value_sensitivity = []
    sensitivity_grid = assumptions.get("value_sensitivity_grid", {})
    mean_grid = sensitivity_grid.get("executed_mean_gain_lower", [])
    sd_grid = sensitivity_grid.get("executed_gain_sd_upper", [])
    if mean_grid and sd_grid:
        value_lower, value_upper = [
            float(item) for item in cfg["joint_contract"]["executed_gain_bounds"]
        ]
        design_target = float(
            assumptions.get(
                "power_executed_value_lcb_design_target",
                cfg["joint_contract"]["executed_value_margin"],
            )
        )
        beta_component = (
            1.0 - float(assumptions["joint_assurance"])
        ) / 6.0
        for mean_lower in mean_grid:
            for sd_upper in sd_grid:
                selected_value_n = None
                selected_value_record = None
                for n_total in range(minimum, maximum + 1):
                    candidate_value = _value_assurance(
                        n_total,
                        value_lower,
                        value_upper,
                        float(mean_lower),
                        float(sd_upper),
                        float(cfg["joint_contract"]["executed_value_alpha"]),
                        beta_component,
                        design_target,
                    )
                    if candidate_value["condition_met"]:
                        selected_value_n = n_total
                        selected_value_record = candidate_value
                        break
                value_sensitivity.append(
                    {
                        "executed_mean_gain_lower": float(mean_lower),
                        "executed_gain_sd_upper": float(sd_upper),
                        "minimum_n_for_value_component": selected_value_n,
                        "value_record_at_minimum": selected_value_record,
                    }
                )
    result = {
        "schema": "OPAL_V3_POWER_ASSURANCE_REPORT_V2",
        "status": (
            "PROVISIONAL_DESIGN_FEASIBLE"
            if selected is not None
            else "PROVISIONAL_DESIGN_INFEASIBLE_WITHIN_SEARCH_RANGE"
        ),
        "selected_design": selected,
        "stage_a_split_plan": split_plan,
        "value_assurance_sensitivity": value_sensitivity,
        "cp_null_boundaries": boundaries,
        "assumptions_are_development_only": True,
        "assurance_scope": (
            "CERTIFICATION_OR_FINAL_PARTITION_CONDITIONAL_ON_A_FIXED_RULE"
        ),
        "tuning_rule_selection_success_included": False,
        "target_hash_split_count_variation_included": True,
        "componentwise_rate_bounds_are_not_observed_target_rates": True,
        "target_outcomes_used": False,
        "confirmatory_target_selected": False,
        "hashes": {
            "config": sha256_file(config_path),
            "assumptions": sha256_file(assumptions_path),
            "implementation": sha256_file(Path(__file__).resolve()),
        },
    }
    write_json(output_path, result)
    return result
