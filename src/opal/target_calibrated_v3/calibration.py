"""Stage B: target-domain rule selection and independent certification."""
from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import binom, nbinom

from .common import (
    V3ContractError,
    canonical_token,
    finite_number,
    parse_bool,
    read_json,
    sha256_file,
    write_json,
)
from .inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
    minimum_null_count,
    truth_from_net_gain,
)


SCORE_COLUMNS = {
    "unit_id",
    "partition",
    "feature_complete",
    "predicted_null_probability",
    "predicted_net_benefit",
    "ood_percentile",
}
OUTCOME_COLUMNS = {
    "unit_id",
    "partition",
    "outcome_status",
    "truth",
    "gain",
}
OUTCOME_STATUSES = {
    "MEASURED",
    "DESIGN_NOT_ASSAYED",
    "TECHNICAL_FAILURE",
    "CURVE_FIT_FAILURE",
    "ID_UNRESOLVED",
}


@dataclass(frozen=True)
class AuthorizationRule:
    predicted_null_probability_max: float
    predicted_net_benefit_min: float
    ood_percentile_max: float

    @property
    def rule_id(self) -> str:
        values = (
            f"pnull_le_{self.predicted_null_probability_max:.12g}",
            f"enb_ge_{self.predicted_net_benefit_min:.12g}",
            f"ood_le_{self.ood_percentile_max:.12g}",
        )
        return canonical_token("__".join(values)).upper()


def candidate_rules(cfg: dict[str, Any]) -> Iterable[AuthorizationRule]:
    gate = cfg["gate"]
    for pnull, enb, ood in itertools.product(
        gate["risk_probability_maxima"],
        gate["predicted_net_benefit_minima"],
        gate["ood_percentile_maxima"],
    ):
        yield AuthorizationRule(float(pnull), float(enb), float(ood))


def _prepare_frame(
    scores: pd.DataFrame,
    outcomes: pd.DataFrame,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    if set(scores.columns) != SCORE_COLUMNS:
        raise V3ContractError(
            "score input must contain exactly the registered decision-time columns"
        )
    if set(outcomes.columns) != OUTCOME_COLUMNS:
        raise V3ContractError(
            "calibration outcome input must contain exactly the registered columns"
        )
    if scores["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate score unit_id")
    if outcomes["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate outcome unit_id")
    frame = scores.merge(
        outcomes,
        on=["unit_id", "partition"],
        validate="one_to_one",
        how="inner",
    )
    if len(frame) != len(scores) or len(frame) != len(outcomes):
        raise V3ContractError("score/outcome calibration unit mismatch")
    if frame["partition"].isin(["FINAL_LOCK"]).any():
        raise V3ContractError("final-lock outcomes entered target calibration")
    allowed = {"TARGET_TUNING", "TARGET_CERTIFICATION"}
    if not set(frame["partition"].astype(str)).issubset(allowed):
        raise V3ContractError("unknown target-calibration partition")
    frame["feature_complete"] = [
        parse_bool(value, label="feature_complete")
        for value in frame["feature_complete"]
    ]
    if not frame["feature_complete"].all():
        raise V3ContractError(
            "primary target-calibration population must be feature complete"
        )
    for column in (
        "predicted_null_probability",
        "predicted_net_benefit",
        "ood_percentile",
    ):
        frame[column] = [
            finite_number(value, label=f"{column}[{index}]")
            for index, value in enumerate(frame[column])
        ]
    if (
        (frame["predicted_null_probability"] < 0).any()
        or (frame["predicted_null_probability"] > 1).any()
        or (frame["ood_percentile"] < 0).any()
        or (frame["ood_percentile"] > 1).any()
    ):
        raise V3ContractError("probability and OOD scores must lie in [0, 1]")
    frame["outcome_status"] = (
        frame["outcome_status"].fillna("").astype(str).str.strip().str.upper()
    )
    invalid_status = sorted(set(frame["outcome_status"]) - OUTCOME_STATUSES)
    if invalid_status:
        raise V3ContractError(f"invalid calibration outcome status: {invalid_status}")
    truth = frame["truth"].fillna("").astype(str).str.strip().str.upper()
    invalid_truth = sorted(set(truth) - {"", "NULL", "POSITIVE", "AMBIGUOUS"})
    if invalid_truth:
        raise V3ContractError(f"invalid truth strata: {invalid_truth}")
    frame["truth"] = truth
    frame["gain"] = pd.to_numeric(frame["gain"], errors="coerce")
    measured = frame["outcome_status"] == "MEASURED"
    if (
        (frame.loc[measured, "truth"] == "").any()
        or frame.loc[measured, "gain"].isna().any()
    ):
        raise V3ContractError("MEASURED calibration outcome lacks truth or gain")
    if (
        (frame.loc[~measured, "truth"] != "").any()
        or frame.loc[~measured, "gain"].notna().any()
    ):
        raise V3ContractError(
            "non-measured calibration outcome must not carry truth or gain"
        )
    outcome_contract = cfg["outcome_contract"]
    expected_truth = [
        truth_from_net_gain(
            value,
            float(outcome_contract["null_gain_upper_inclusive"]),
            float(outcome_contract["positive_gain_lower_inclusive"]),
        )
        for value in frame.loc[measured, "gain"].to_numpy(dtype=float)
    ]
    if list(frame.loc[measured, "truth"].astype(str)) != expected_truth:
        raise V3ContractError(
            "calibration truth stratum does not match the frozen net-gain rule"
        )
    return frame


def apply_rule(frame: pd.DataFrame, rule: AuthorizationRule) -> np.ndarray:
    return (
        frame["feature_complete"].astype(bool).to_numpy()
        & (
            frame["predicted_null_probability"].to_numpy(dtype=float)
            <= rule.predicted_null_probability_max
        )
        & (
            frame["predicted_net_benefit"].to_numpy(dtype=float)
            >= rule.predicted_net_benefit_min
        )
        & (
            frame["ood_percentile"].to_numpy(dtype=float)
            <= rule.ood_percentile_max
        )
    )


def summarize_rule(
    frame: pd.DataFrame,
    rule: AuthorizationRule,
    cfg: dict[str, Any],
    *,
    certified: bool,
) -> dict[str, Any]:
    active = apply_rule(frame, rule)
    truth = frame["truth"].astype(str).to_numpy()
    gain = frame["gain"].to_numpy(dtype=float)
    measured = frame["outcome_status"].astype(str).to_numpy() == "MEASURED"
    observed_truth = measured
    observed_gain = measured & np.isfinite(gain)
    missing_truth = ~measured
    missing_gain = ~observed_gain
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    inactive_missing_truth = (~active) & missing_truth
    false_worst = active & (null | missing_truth)
    null_denominator_worst = int(null.sum() + (active & missing_truth).sum())
    positive_denominator_worst = int(
        positive.sum() + inactive_missing_truth.sum()
    )
    positive_active_observed = int((active & positive).sum())
    false_count_worst = int(false_worst.sum())
    n_active = int(active.sum())
    n_total = len(frame)
    coverage = n_active / n_total if n_total else 0.0
    fpr = (
        false_count_worst / null_denominator_worst
        if null_denominator_worst
        else 1.0
    )
    fdp = false_count_worst / n_active if n_active else 1.0
    sensitivity = (
        positive_active_observed / positive_denominator_worst
        if positive_denominator_worst
        else 0.0
    )
    lower, upper = [
        float(item) for item in cfg["joint_contract"]["executed_gain_bounds"]
    ]
    active_gain_worst = np.where(observed_gain[active], gain[active], lower).astype(
        float
    )
    if len(active_gain_worst):
        if active_gain_worst.min() < lower - 1e-12 or active_gain_worst.max() > upper + 1e-12:
            raise V3ContractError(
                "calibration gain lies outside the registered bounded endpoint"
            )
        conditional_active_mean = float(active_gain_worst.mean())
    else:
        conditional_active_mean = None
    executed_gain_worst = np.zeros(n_total, dtype=float)
    executed_gain_worst[active] = active_gain_worst
    mean_executed_gain = float(executed_gain_worst.mean()) if n_total else 0.0
    missing_fraction = float((missing_truth | missing_gain).mean())
    result: dict[str, Any] = {
        "rule_id": rule.rule_id,
        **asdict(rule),
        "n_primary": n_total,
        "n_active": n_active,
        "activation_coverage": coverage,
        "observed_null": int(null.sum()),
        "worst_case_null_denominator": null_denominator_worst,
        "worst_case_false_activations": false_count_worst,
        "false_activation_rate": fpr,
        "false_discovery_proportion": fdp,
        "observed_positive": int(positive.sum()),
        "observed_ambiguous": int(ambiguous.sum()),
        "worst_case_positive_denominator": positive_denominator_worst,
        "observed_positive_activations": positive_active_observed,
        "observed_ambiguous_activations": int((active & ambiguous).sum()),
        "positive_sensitivity": sensitivity,
        "conditional_active_mean_gain_worst_case": conditional_active_mean,
        "mean_executed_gain_worst_case": mean_executed_gain,
        "missing_fraction": missing_fraction,
    }
    if certified:
        contract = cfg["joint_contract"]
        result["false_activation_ucb"] = clopper_pearson_upper(
            false_count_worst,
            null_denominator_worst,
            float(contract["false_activation_alpha"]),
        )
        result["false_discovery_ucb"] = clopper_pearson_upper(
            false_count_worst,
            n_active,
            float(contract["false_discovery_alpha"]),
        )
        result["positive_sensitivity_lcb"] = clopper_pearson_lower(
            positive_active_observed,
            positive_denominator_worst,
            float(contract["positive_sensitivity_alpha"]),
        )
        if n_active >= 2:
            conditional_lcb = empirical_bernstein_lower_bound(
                active_gain_worst,
                lower,
                upper,
                float(contract["executed_value_alpha"]),
            )
            hoeffding_lcb = hoeffding_lower_bound(
                active_gain_worst,
                lower,
                upper,
                float(contract["executed_value_alpha"]),
            )
            result["conditional_active_gain_lcb"] = conditional_lcb
            result["conditional_active_gain_hoeffding_lcb"] = hoeffding_lcb
        else:
            result["conditional_active_gain_lcb"] = None
            result["conditional_active_gain_hoeffding_lcb"] = None
        if n_total >= 2:
            result["executed_value_lcb"] = empirical_bernstein_lower_bound(
                executed_gain_worst,
                lower,
                upper,
                float(contract["executed_value_alpha"]),
            )
            result["executed_value_hoeffding_lcb"] = hoeffding_lower_bound(
                executed_gain_worst,
                lower,
                upper,
                float(contract["executed_value_alpha"]),
            )
        else:
            result["executed_value_lcb"] = None
            result["executed_value_hoeffding_lcb"] = None
    return result


def _point_contract(metrics: dict[str, Any], cfg: dict[str, Any]) -> bool:
    contract = cfg["joint_contract"]
    missing = cfg["missingness_contract"]
    return bool(
        metrics["n_active"] >= int(contract["minimum_activation_count"])
        and metrics["activation_coverage"]
        >= float(contract["minimum_activation_coverage"])
        and metrics["false_activation_rate"]
        <= float(contract["false_activation_rate_target"])
        and metrics["false_discovery_proportion"]
        <= float(contract["false_discovery_proportion_target"])
        and metrics["positive_sensitivity"]
        >= float(contract["minimum_positive_sensitivity"])
        and metrics["mean_executed_gain_worst_case"]
        >= float(contract["executed_value_margin"])
        and metrics["missing_fraction"]
        <= float(missing["maximum_final_outcome_missing_fraction"])
    )


def _certificate_contract(metrics: dict[str, Any], cfg: dict[str, Any]) -> bool:
    contract = cfg["joint_contract"]
    missing = cfg["missingness_contract"]
    return bool(
        metrics["n_active"] >= int(contract["minimum_activation_count"])
        and metrics["activation_coverage"]
        >= float(contract["minimum_activation_coverage"])
        and metrics["false_activation_ucb"]
        <= float(contract["false_activation_rate_target"])
        and metrics["false_discovery_ucb"]
        <= float(contract["false_discovery_proportion_target"])
        and metrics["positive_sensitivity_lcb"]
        >= float(contract["minimum_positive_sensitivity"])
        and metrics["executed_value_lcb"]
        >= float(contract["executed_value_margin"])
        and metrics["missing_fraction"]
        <= float(missing["maximum_final_outcome_missing_fraction"])
    )


def select_rule(
    tuning: pd.DataFrame, cfg: dict[str, Any]
) -> tuple[AuthorizationRule | None, pd.DataFrame]:
    rows = []
    rules: dict[str, AuthorizationRule] = {}
    for rule in candidate_rules(cfg):
        metrics = summarize_rule(tuning, rule, cfg, certified=False)
        metrics["tuning_point_contract_met"] = _point_contract(metrics, cfg)
        rows.append(metrics)
        rules[rule.rule_id] = rule
    ledger = pd.DataFrame(rows)
    eligible = ledger.loc[ledger["tuning_point_contract_met"]].copy()
    if eligible.empty:
        return None, ledger
    selected = eligible.sort_values(
        [
            "mean_executed_gain_worst_case",
            "positive_sensitivity",
            "activation_coverage",
            "false_discovery_proportion",
            "rule_id",
        ],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    ).iloc[0]
    return rules[str(selected["rule_id"])], ledger


def run_target_calibration(
    score_path: Path,
    outcome_path: Path,
    stage_a_dir: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Select on TARGET_TUNING and certify once on TARGET_CERTIFICATION."""
    paths = [
        score_path.resolve(),
        outcome_path.resolve(),
        config_path.resolve(),
        stage_a_dir.resolve() / "stage_a_seal.json",
        stage_a_dir.resolve() / "schema_lock_result.json",
        stage_a_dir.resolve() / "unit_partitions.csv",
    ]
    if not all(path.is_file() for path in paths):
        raise V3ContractError("target calibration input is missing")
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    stage_a_seal = read_json(stage_a_dir / "stage_a_seal.json")
    stage_a_result = read_json(stage_a_dir / "schema_lock_result.json")
    if (
        stage_a_seal.get("status") != "STAGE_A_GO"
        or stage_a_result.get("status") != "STAGE_A_GO"
        or stage_a_seal.get("outcome_values_used")
        or stage_a_seal.get("truth_strata_used")
        or stage_a_seal["hashes"]["config"] != sha256_file(config_path)
        or stage_a_seal["hashes"]["unit_partitions"]
        != sha256_file(stage_a_dir / "unit_partitions.csv")
    ):
        raise V3ContractError("Stage-A hash chain or GO status failed")
    scores = pd.read_csv(score_path, keep_default_na=False)
    outcomes = pd.read_csv(outcome_path, keep_default_na=False)
    frame = _prepare_frame(scores, outcomes, cfg)
    partitions = pd.read_csv(
        stage_a_dir / "unit_partitions.csv", keep_default_na=False
    )
    expected = partitions.loc[
        partitions["partition"].isin(
            ["TARGET_TUNING", "TARGET_CERTIFICATION"]
        ),
        ["unit_id", "partition"],
    ]
    observed_pairs = set(
        map(tuple, frame[["unit_id", "partition"]].astype(str).to_numpy())
    )
    expected_pairs = set(
        map(tuple, expected[["unit_id", "partition"]].astype(str).to_numpy())
    )
    if observed_pairs != expected_pairs:
        raise V3ContractError(
            "calibration files do not exactly match Stage-A target partitions"
        )
    tuning = frame.loc[frame["partition"] == "TARGET_TUNING"].reset_index(drop=True)
    certificate = frame.loc[
        frame["partition"] == "TARGET_CERTIFICATION"
    ].reset_index(drop=True)
    selected, ledger = select_rule(tuning, cfg)
    reasons: list[str] = []
    certificate_metrics: dict[str, Any] | None = None
    if selected is None:
        reasons.append("NO_TUNING_RULE_MEETS_POINT_CONTRACT")
    else:
        certificate_metrics = summarize_rule(
            certificate, selected, cfg, certified=True
        )
        certificate_metrics["joint_certificate_met"] = _certificate_contract(
            certificate_metrics, cfg
        )
        if not certificate_metrics["joint_certificate_met"]:
            reasons.append("INDEPENDENT_TARGET_CERTIFICATE_FAILED")
    final_count = int((partitions["partition"] == "FINAL_LOCK").sum())
    observed_certificate_null = int(
        (certificate["truth"].astype(str) == "NULL").sum()
    )
    null_prevalence_lcb = clopper_pearson_lower(
        observed_certificate_null,
        len(certificate),
        float(cfg["joint_contract"]["null_prevalence_planning_alpha"]),
    )
    null_prevalence_planning_alpha = float(
        cfg["joint_contract"]["null_prevalence_planning_alpha"]
    )
    required_nulls = minimum_null_count(
        int(cfg["joint_contract"]["design_false_activation_allowance"]),
        float(cfg["joint_contract"]["false_activation_rate_target"]),
        float(cfg["joint_contract"]["false_activation_alpha"]),
    )
    final_null_assurance_target = float(
        cfg["joint_contract"]["final_null_count_assurance"]
    )
    if not 0.0 < final_null_assurance_target < 1.0:
        raise V3ContractError("final NULL-count assurance must lie in (0, 1)")
    if null_prevalence_lcb > 0:
        final_null_count_pass_probability = float(
            binom.sf(
                required_nulls - 1,
                final_count,
                null_prevalence_lcb,
            )
        )
        failures_quantile = nbinom.ppf(
            final_null_assurance_target,
            required_nulls,
            null_prevalence_lcb,
        )
        required_final_count = (
            required_nulls + int(failures_quantile)
            if np.isfinite(failures_quantile)
            else None
        )
    else:
        final_null_count_pass_probability = 0.0
        required_final_count = None
    if final_null_count_pass_probability < final_null_assurance_target:
        reasons.append("FINAL_LOCK_UNDERPOWERED_FOR_REGISTERED_FALSE_ALLOWANCE")
    status = "STAGE_B_GO" if not reasons else "STAGE_B_NO_GO"
    output_dir.mkdir(parents=True)
    ledger_path = output_dir / "tuning_rule_ledger.csv"
    result_path = output_dir / "target_calibration_result.json"
    rule_path = output_dir / "selected_rule.json"
    seal_path = output_dir / "stage_b_seal.json"
    ledger.to_csv(ledger_path, index=False)
    rule_record = (
        {
            "schema": "OPAL_V3_SELECTED_AUTHORIZATION_RULE_V1",
            "rule_id": selected.rule_id,
            **asdict(selected),
        }
        if selected is not None
        else {
            "schema": "OPAL_V3_SELECTED_AUTHORIZATION_RULE_V1",
            "rule_id": None,
        }
    )
    write_json(rule_path, rule_record)
    result = {
        "schema": "OPAL_V3_TARGET_CALIBRATION_RESULT_V1",
        "status": status,
        "target_id": stage_a_result["target_id"],
        "selected_rule": rule_record,
        "certificate_metrics": certificate_metrics,
        "final_power_plan": {
            "observed_certificate_null": observed_certificate_null,
            "certificate_n": len(certificate),
            "null_prevalence_lcb": null_prevalence_lcb,
            "null_prevalence_planning_alpha": (
                null_prevalence_planning_alpha
            ),
            "registered_false_activation_allowance": int(
                cfg["joint_contract"]["design_false_activation_allowance"]
            ),
            "required_final_nulls": required_nulls,
            "final_null_count_assurance_target": final_null_assurance_target,
            "final_null_count_pass_probability_at_prevalence_lcb": (
                final_null_count_pass_probability
            ),
            "combined_final_null_count_assurance_lower_bound": max(
                0.0,
                final_null_assurance_target
                - null_prevalence_planning_alpha,
            ),
            "required_final_feature_complete_units": required_final_count,
            "available_final_feature_complete_units": final_count,
        },
        "no_go_reasons": sorted(set(reasons)),
        "final_outcomes_used": False,
        "confirmatory_evaluation_authorized": status == "STAGE_B_GO",
    }
    write_json(result_path, result)
    seal = {
        "schema": "OPAL_V3_STAGE_B_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "target_id": stage_a_result["target_id"],
        "target_tuning_outcomes_used": True,
        "target_certification_outcomes_used": True,
        "final_outcomes_used": False,
        "hashes": {
            "config": sha256_file(config_path),
            "stage_a_seal": sha256_file(stage_a_dir / "stage_a_seal.json"),
            "scores": sha256_file(score_path),
            "target_calibration_outcomes": sha256_file(outcome_path),
            "implementation": sha256_file(Path(__file__).resolve()),
            "tuning_rule_ledger": sha256_file(ledger_path),
            "selected_rule": sha256_file(rule_path),
            "target_calibration_result": sha256_file(result_path),
        },
    }
    write_json(seal_path, seal)
    result["stage_b_seal_sha256"] = sha256_file(seal_path)
    return result
