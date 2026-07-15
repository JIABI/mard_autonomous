"""Ordered public ledger schemas, primary keys and row-count contracts."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .config import PaperConfig


@dataclass(frozen=True)
class LedgerSchema:
    number: int
    filename: str
    columns: tuple[str, ...]
    key: tuple[str, ...]


def _s(number: int, filename: str, columns: str, key: str) -> LedgerSchema:
    return LedgerSchema(number, filename, tuple(columns.split()), tuple(key.split()))


SCHEMAS: Mapping[int, LedgerSchema] = {
    1: _s(1, "1_Development_Bank_Ledger_empirical.csv",
          "bank_id split_role bank_class_frozen generator_seed generator_version generator_parameters expected_verdict freeze_hash stage_a_metric stage_a_threshold stage_a_recovered stage_b_n stage_b_n10 stage_b_n01 stage_b_estimate stage_b_ci_low stage_b_ci_high stage_b_status stage_c_n stage_c_n10 stage_c_n01 stage_c_estimate stage_c_ci_low stage_c_ci_high stage_c_status reference_n reference_n10 reference_n01 reference_gap reference_ci_low reference_ci_high final_verdict expected_realized_agreement rule_version CI_method reference_episodes_per_seed reference_seed_count reference_n_total",
          "bank_id"),
    2: _s(2, "2_Supplementary_Data_1_empirical.csv",
          "cohort bank_id bank_class stage_a_eligible opportunity_n10 opportunity_n01 opportunity_hat opportunity_lcb_0.975 opportunity_ucb_0.975 capture_n10 capture_n01 capture_hat capture_lcb_0.975 capture_ucb_0.975 opportunity_reference capture_reference stage_b_pass stage_c_pass final_verdict reference_status false_admission_conservative probe_episodes_opportunity probe_episodes_capture high_budget_episodes_per_seed high_budget_seeds CI_method stage_a_metric",
          "cohort bank_id"),
    3: _s(3, "3_Supplementary_Data_2_empirical.csv",
          "cohort bank_id bank_class final_verdict policy evaluation_seed evaluation_episodes success_count identification_rate",
          "cohort bank_id policy evaluation_seed"),
    4: _s(4, "4_Bank_Twin_Registry.csv",
          "bank_id twin_id bank_class_frozen split_role instrument_id drift_scenario_id generator_seed freeze_hash",
          "twin_id"),
    5: _s(5, "5_Projection_Trajectory.csv",
          "bank_id twin_id episode time coordinate fit_rep train_fold_id evaluation_fold_id projection_model_id projection_model_hash training_sample_count prediction_is_out_of_fold r_t a_L a_A lambda_t",
          "bank_id twin_id episode time coordinate fit_rep"),
    6: _s(6, "6_Projection_Curvature.csv",
          "bank_id twin_id episode time i j Q_ij",
          "bank_id twin_id episode time i j"),
    7: _s(7, "7_Certificate_Scan.csv",
          "bank_id twin_id episode time alpha w_t D_t eta_t psi_t covered confidence_set_version",
          "bank_id twin_id episode time alpha"),
    8: _s(8, "8_Canonical_Refinement_Trajectory.csv",
          "bank_id episode time path_id replacement_flag remaining_budget J_base J_refined S_margin",
          "bank_id episode time path_id"),
    9: _s(9, "9_Deployment_Decision_Trajectory.csv",
          "bank_id common_seed policy mode episode time J_t raw_G_t action_proposed action_accepted routing_state remaining_budget",
          "bank_id common_seed policy mode episode time"),
    10: _s(10, "10_Deployment_Episode_Outcome.csv",
           "bank_id episode common_seed policy mode J V g_calibration_id",
           "bank_id episode common_seed policy mode"),
    11: _s(11, "11_Prospective_Drift_Policy_Ledger.csv",
           "cohort bank_id instrument drift_scenario policy success_count evaluation_episodes",
           "cohort bank_id policy"),
    12: _s(12, "12_Run_Manifest.csv",
           "code_commit_hash config_hash fold_assignment_hash generator_version aggregate_target_constraint post_generation_rebalancing alpha_grid action_normalization J_normalization g_model_id g_fit_split g_derivative_method g_prime_units g_prime_lower g_prime_upper freeze_timestamp generated_files_sha256 analysis_release_version analysis_release_timestamp reduction_code_sha256 plot_code_sha256 file_roles mode",
           "analysis_release_version"),
    13: _s(13, "13_irec_bank_summary.csv",
           "bank_id naive_plug_in_I_rec debiased_cross_fit_I_rec held_out_R_L_minus_R_A CI_low CI_high",
           "bank_id"),
    14: _s(14, "14_certificate_alpha_summary.csv",
           "alpha nominal_coverage mean_I_cert non_empty_fraction mean_w",
           "alpha"),
    15: _s(15, "15_canonical_refinement_audit.csv",
           "total_paths covered_paths replacements observed_delta_V violations min_replacement_slack",
           "total_paths"),
    16: _s(16, "16_transport_summary.csv",
           "cohort instrument scope comparator policy mode calibration_version rho_plus_clock rho_minus_clock eps_nr_M eps_nr_C eps_clock_M eps_clock_C g_prime_lower g_prime_upper LB Delta_V_empirical_full_mode Transport_Validation",
           "cohort instrument scope comparator policy mode"),
    17: _s(17, "17_margin_prediction_summary.csv",
           "held_out_banks spearman_corr_bank_level spearman_p_value association_strength aggregation_rule",
           "held_out_banks"),
    18: _s(18, "18_prospective_prediction_summary.csv",
           "empirical_c empirical_D_cond empirical_D_route derived_prediction actual_future_delta_V actual_future_delta_V_95_CI_lower actual_future_delta_V_95_CI_upper positive_banks prediction_validation",
           "prediction_validation"),
    19: _s(19, "19_gate_roc_drift_summary.csv",
           "eval_target AUC false_admission_count_from_ledger CP_95_upper_bound_joint",
           "eval_target"),
}


FROZEN_COMPAT_DROP: Mapping[int, set[str]] = {
    1: {"reference_episodes_per_seed", "reference_seed_count", "reference_n_total"},
    9: {"action_accepted", "routing_state"},
    15: {"violations", "min_replacement_slack"},
    17: {"spearman_p_value", "aggregation_rule"},
    18: {"positive_banks"},
    12: {"mode"},
}


def columns_for(number: int, mode: str) -> tuple[str, ...]:
    columns = SCHEMAS[number].columns
    if mode == "frozen_v5_compat":
        drop = FROZEN_COMPAT_DROP.get(number, set())
        return tuple(c for c in columns if c not in drop)
    return columns


def expected_source_rows(config: PaperConfig, mode: str, smoke: bool = False) -> Mapping[int, int]:
    if smoke:
        return {}
    confirmatory = sum(int(x) for x in config.get("cohorts.confirmatory").values())
    qualification = sum(sum(int(x) for x in config.get(f"cohorts.{c}").values()) for c in ("earlier_validation", "challenge", "confirmatory"))
    future = sum(int(x) for x in config.get("cohorts.future").values())
    episodes = int(config.get("experiment.projection_episodes"))
    times, coords, fits, alphas = 3, 3, 2, len(config.alpha_grid)
    policy_count = len(config.get("policies.names"))
    eval_seeds = int(config.get("experiment.evaluation_seeds"))
    deployment_episodes = int(config.get("experiment.deployment_episodes"))
    return {
        1: int(config.get("development.total_banks")),
        2: qualification,
        3: confirmatory * policy_count * eval_seeds,
        4: 2 * (qualification + future),
        5: confirmatory * episodes * times * coords * fits,
        6: confirmatory * episodes * times * coords * coords,
        7: confirmatory * episodes * times * alphas,
        8: confirmatory * episodes * times * alphas,
        9: confirmatory * deployment_episodes * (1 if mode == "frozen_v5_compat" else times),
        10: confirmatory * deployment_episodes * 2 * 3,
        11: future * 2,
    }


def validate_frame(
    frame: pd.DataFrame,
    number: int,
    mode: str,
    *,
    expected_rows: int | None = None,
) -> None:
    schema = SCHEMAS[number]
    expected_columns = list(columns_for(number, mode))
    if list(frame.columns) != expected_columns:
        raise ValueError(
            f"file {number} schema mismatch\nexpected={expected_columns}\nactual={list(frame.columns)}"
        )
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"file {number} row count {len(frame)} != {expected_rows}")
    key = [k for k in schema.key if k in frame.columns]
    if frame[key].isna().any().any() or frame.duplicated(key).any():
        raise ValueError(f"file {number} has null or duplicate primary key {key}")
    if frame.empty:
        raise ValueError(f"file {number} is empty")
    numeric = frame.select_dtypes(include="number")
    if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"file {number} contains non-finite numeric values")


def ordered(frame: pd.DataFrame, number: int, mode: str) -> pd.DataFrame:
    columns = list(columns_for(number, mode))
    key = [k for k in SCHEMAS[number].key if k in columns]
    return frame.loc[:, columns].sort_values(key, kind="mergesort").reset_index(drop=True)
