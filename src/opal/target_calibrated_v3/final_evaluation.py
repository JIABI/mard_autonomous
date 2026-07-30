"""Stage D: one-shot, intention-to-authorize final evaluation."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    V3ContractError,
    parse_bool,
    read_json,
    resolve_record_path,
    sha256_file,
    write_json,
)
from .inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
    truth_from_net_gain,
)


OUTCOME_RELEASE_SCHEMA = "OPAL_V3_FINAL_OUTCOME_RELEASE_V1"
OUTCOME_COLUMNS = {"unit_id", "outcome_status", "truth", "gain"}
OUTCOME_STATUSES = {
    "MEASURED",
    "DESIGN_NOT_ASSAYED",
    "TECHNICAL_FAILURE",
    "CURVE_FIT_FAILURE",
    "ID_UNRESOLVED",
}
POLICY_COLUMNS = {
    "always_k0": "always_k0_active",
    "forced_activation": "forced_activation_active",
    "simple_uncertainty_gate": "simple_uncertainty_gate_active",
    "expected_net_benefit": "expected_net_benefit_active",
    "risk_only_matched_threshold": "risk_only_matched_threshold_active",
    "opal_v3_full_pipeline": "opal_v3_active",
}


def _load_outcome_release(
    manifest_path: Path,
) -> tuple[dict[str, Any], Path]:
    manifest = read_json(manifest_path)
    checks = {
        "schema": manifest.get("schema") == OUTCOME_RELEASE_SCHEMA,
        "target_id": bool(str(manifest.get("target_id", "")).strip()),
        "one_shot": parse_bool(
            manifest.get("one_shot_release", False),
            label="one_shot_release",
        ),
        "after_assignment_seal": bool(
            str(manifest.get("stage_c_assignment_seal_sha256", "")).strip()
        ),
        "broker_attestation": bool(
            str(manifest.get("broker_attestation", "")).strip()
        ),
    }
    failed = [key for key, passed in checks.items() if not passed]
    if failed:
        raise V3ContractError(f"final outcome release failed: {failed}")
    files = manifest.get("files")
    if not isinstance(files, dict) or "final_outcomes" not in files:
        raise V3ContractError("final outcome manifest has no outcome file")
    return manifest, resolve_record_path(manifest_path, files["final_outcomes"])


def _prepare_outcomes(path: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    outcomes = pd.read_csv(path, keep_default_na=False)
    if set(outcomes.columns) != OUTCOME_COLUMNS:
        raise V3ContractError(
            "final outcomes must use the registered canonical columns"
        )
    if outcomes["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate final outcome unit_id")
    outcomes["outcome_status"] = (
        outcomes["outcome_status"].astype(str).str.strip().str.upper()
    )
    invalid_status = sorted(set(outcomes["outcome_status"]) - OUTCOME_STATUSES)
    if invalid_status:
        raise V3ContractError(f"invalid outcome status: {invalid_status}")
    outcomes["truth"] = (
        outcomes["truth"].fillna("").astype(str).str.strip().str.upper()
    )
    invalid_truth = sorted(
        set(outcomes["truth"]) - {"", "NULL", "POSITIVE", "AMBIGUOUS"}
    )
    if invalid_truth:
        raise V3ContractError(f"invalid final truth strata: {invalid_truth}")
    outcomes["gain"] = pd.to_numeric(outcomes["gain"], errors="coerce")
    measured = outcomes["outcome_status"] == "MEASURED"
    if (
        (outcomes.loc[measured, "truth"] == "").any()
        or outcomes.loc[measured, "gain"].isna().any()
    ):
        raise V3ContractError("MEASURED outcome lacks truth or bounded gain")
    if (
        (outcomes.loc[~measured, "truth"] != "").any()
        or outcomes.loc[~measured, "gain"].notna().any()
    ):
        raise V3ContractError(
            "non-measured outcome must not carry derived truth or gain"
        )
    lower, upper = [
        float(item) for item in cfg["joint_contract"]["executed_gain_bounds"]
    ]
    measured_gain = outcomes.loc[measured, "gain"].to_numpy(dtype=float)
    if len(measured_gain) and (
        measured_gain.min() < lower - 1e-12
        or measured_gain.max() > upper + 1e-12
    ):
        raise V3ContractError("final gain violates its preregistered bounds")
    outcome_contract = cfg["outcome_contract"]
    expected_truth = [
        truth_from_net_gain(
            value,
            float(outcome_contract["null_gain_upper_inclusive"]),
            float(outcome_contract["positive_gain_lower_inclusive"]),
        )
        for value in measured_gain
    ]
    if list(outcomes.loc[measured, "truth"].astype(str)) != expected_truth:
        raise V3ContractError(
            "final truth stratum does not match the frozen net-gain rule"
        )
    return outcomes


def _policy_metrics(
    frame: pd.DataFrame,
    active: np.ndarray,
    policy: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    active = np.asarray(active, dtype=bool)
    truth = frame["truth"].astype(str).to_numpy()
    gain = frame["gain"].to_numpy(dtype=float)
    measured = frame["outcome_status"].astype(str).to_numpy() == "MEASURED"
    missing_truth = ~measured
    missing_gain = ~np.isfinite(gain)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    false_worst = active & (null | missing_truth)
    inactive_missing = (~active) & missing_truth
    n_null_worst = int(null.sum() + (active & missing_truth).sum())
    false_count = int(false_worst.sum())
    n_positive_worst = int(positive.sum() + inactive_missing.sum())
    positive_active = int((active & positive).sum())
    n_active = int(active.sum())
    n = len(frame)
    coverage = n_active / n if n else 0.0
    lower, upper = [
        float(item) for item in cfg["joint_contract"]["executed_gain_bounds"]
    ]
    active_gain = np.where(
        np.isfinite(gain[active]), gain[active], lower
    ).astype(float)
    conditional_mean = float(active_gain.mean()) if n_active else None
    executed_gain = np.zeros(n, dtype=float)
    executed_gain[active] = active_gain
    mean_executed = float(executed_gain.mean()) if n else 0.0
    fpr = false_count / n_null_worst if n_null_worst else 1.0
    fdp = false_count / n_active if n_active else 1.0
    sensitivity = (
        positive_active / n_positive_worst if n_positive_worst else 0.0
    )
    contract = cfg["joint_contract"]
    risk_ucb = clopper_pearson_upper(
        false_count,
        n_null_worst,
        float(contract["false_activation_alpha"]),
    )
    fdp_ucb = clopper_pearson_upper(
        false_count,
        n_active,
        float(contract["false_discovery_alpha"]),
    )
    sensitivity_lcb = clopper_pearson_lower(
        positive_active,
        n_positive_worst,
        float(contract["positive_sensitivity_alpha"]),
    )
    if n_active >= 2:
        active_lcb = empirical_bernstein_lower_bound(
            active_gain,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        )
        active_hoeffding_lcb = hoeffding_lower_bound(
            active_gain,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        )
    else:
        active_lcb = None
        active_hoeffding_lcb = None
    if n >= 2:
        value_lcb = empirical_bernstein_lower_bound(
            executed_gain,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        )
        value_hoeffding_lcb = hoeffding_lower_bound(
            executed_gain,
            lower,
            upper,
            float(contract["executed_value_alpha"]),
        )
    else:
        value_lcb = None
        value_hoeffding_lcb = None
    missing_fraction = float((missing_truth | missing_gain).mean())
    joint = bool(
        n_active >= int(contract["minimum_activation_count"])
        and coverage >= float(contract["minimum_activation_coverage"])
        and risk_ucb <= float(contract["false_activation_rate_target"])
        and fdp_ucb <= float(contract["false_discovery_proportion_target"])
        and sensitivity_lcb >= float(contract["minimum_positive_sensitivity"])
        and value_lcb >= float(contract["executed_value_margin"])
        and missing_fraction
        <= float(
            cfg["missingness_contract"][
                "maximum_final_outcome_missing_fraction"
            ]
        )
    )
    information_cost = float(
        cfg["action_contract"]["incremental_information_cost"]
    )
    return {
        "policy": policy,
        "n_primary": n,
        "n_active": n_active,
        "activation_coverage": coverage,
        "observed_null": int(null.sum()),
        "worst_case_null_denominator": n_null_worst,
        "worst_case_false_activations": false_count,
        "false_activation_rate": fpr,
        "false_activation_ucb": risk_ucb,
        "false_discovery_proportion": fdp,
        "false_discovery_ucb": fdp_ucb,
        "observed_positive": int(positive.sum()),
        "observed_ambiguous": int(ambiguous.sum()),
        "worst_case_positive_denominator": n_positive_worst,
        "observed_positive_activations": positive_active,
        "observed_ambiguous_activations": int((active & ambiguous).sum()),
        "positive_sensitivity": sensitivity,
        "positive_sensitivity_lcb": sensitivity_lcb,
        "conditional_active_mean_gain_worst_case": conditional_mean,
        "conditional_active_gain_lcb": active_lcb,
        "conditional_active_gain_hoeffding_lcb": active_hoeffding_lcb,
        "mean_executed_gain_worst_case": mean_executed,
        "executed_value_lcb": value_lcb,
        "executed_value_hoeffding_lcb": value_hoeffding_lcb,
        "missing_or_unevaluable_count": int(missing_truth.sum()),
        "missing_fraction": missing_fraction,
        "incremental_information_cost_total": information_cost * n_active,
        "incremental_information_cost_per_unit": information_cost * coverage,
        "fallback_frequency": 1.0 - coverage,
        "joint_contract_met": joint,
    }


def run_final_evaluation(
    outcome_manifest_path: Path,
    stage_a_dir: Path,
    stage_b_dir: Path,
    stage_c_dir: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Evaluate all sealed policies exactly once on broker-released outcomes."""
    outcome_manifest_path = outcome_manifest_path.resolve()
    stage_a_dir = stage_a_dir.resolve()
    stage_b_dir = stage_b_dir.resolve()
    stage_c_dir = stage_c_dir.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    required = [
        outcome_manifest_path,
        config_path,
        stage_a_dir / "stage_a_seal.json",
        stage_b_dir / "stage_b_seal.json",
        stage_c_dir / "stage_c_assignment_seal.json",
        stage_c_dir / "final_preoutcome_assignments.csv",
        stage_c_dir / "preoutcome_nontriviality_result.json",
    ]
    if not all(path.is_file() for path in required):
        raise V3ContractError("final evaluation input is missing")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    stage_c_seal = read_json(stage_c_dir / "stage_c_assignment_seal.json")
    stage_c_result = read_json(
        stage_c_dir / "preoutcome_nontriviality_result.json"
    )
    if (
        stage_c_seal.get("status") != "STAGE_C_GO"
        or stage_c_result.get("status") != "STAGE_C_GO"
        or stage_c_seal.get("final_outcomes_used")
        or not stage_c_seal.get("confirmatory_evaluation_authorized")
        or stage_c_seal["hashes"]["config"] != sha256_file(config_path)
        or stage_c_seal["hashes"]["stage_a_seal"]
        != sha256_file(stage_a_dir / "stage_a_seal.json")
        or stage_c_seal["hashes"]["stage_b_seal"]
        != sha256_file(stage_b_dir / "stage_b_seal.json")
        or stage_c_seal["hashes"]["assignments"]
        != sha256_file(stage_c_dir / "final_preoutcome_assignments.csv")
    ):
        raise V3ContractError("Stage-C assignment seal failed")
    implementation_dir = Path(__file__).resolve().parent
    observed_closure = {
        name: sha256_file(implementation_dir / name)
        for name in (
            "common.py",
            "inference.py",
            "calibration.py",
            "model.py",
            "final_lock.py",
            "final_evaluation.py",
        )
    }
    expected_closure = stage_c_seal["hashes"]["implementation_closure"]
    if observed_closure != expected_closure:
        raise V3ContractError("sealed evaluation implementation closure changed")
    release, outcome_path = _load_outcome_release(outcome_manifest_path)
    if (
        release["stage_c_assignment_seal_sha256"]
        != sha256_file(stage_c_dir / "stage_c_assignment_seal.json")
        or str(release["target_id"]) != str(stage_c_result["target_id"])
    ):
        raise V3ContractError("outcome release does not bind the assignment seal")
    assignments = pd.read_csv(
        stage_c_dir / "final_preoutcome_assignments.csv",
        keep_default_na=False,
    )
    outcomes = _prepare_outcomes(outcome_path, cfg)
    if set(assignments["unit_id"].astype(str)) != set(
        outcomes["unit_id"].astype(str)
    ):
        raise V3ContractError(
            "final outcome release must retain every sealed assignment"
        )
    frame = assignments.merge(
        outcomes, on="unit_id", how="left", validate="one_to_one"
    )
    policy_rows = []
    for policy, column in POLICY_COLUMNS.items():
        if column not in frame:
            raise V3ContractError(f"sealed comparator assignment missing: {column}")
        active = np.asarray(
            [
                parse_bool(value, label=f"{policy}.active")
                for value in frame[column]
            ],
            dtype=bool,
        )
        policy_rows.append(_policy_metrics(frame, active, policy, cfg))
    metrics = pd.DataFrame(policy_rows)
    primary = next(
        row
        for row in policy_rows
        if row["policy"] == "opal_v3_full_pipeline"
    )
    status = (
        "FINAL_JOINT_SUCCESS"
        if primary["joint_contract_met"]
        else "FINAL_JOINT_NOT_SUPPORTED"
    )
    output_dir.mkdir(parents=True)
    metrics_path = output_dir / "final_policy_metrics.csv"
    unit_path = output_dir / "final_intention_to_authorize_units.csv"
    result_path = output_dir / "final_result.json"
    seal_path = output_dir / "stage_d_evaluation_seal.json"
    metrics.to_csv(metrics_path, index=False)
    frame.to_csv(unit_path, index=False)
    result = {
        "schema": "OPAL_V3_FINAL_RESULT_V1",
        "status": status,
        "target_id": stage_c_result["target_id"],
        "primary_policy": primary,
        "all_policy_metrics": {
            row["policy"]: row for row in policy_rows
        },
        "outcome_release_is_one_shot": True,
        "post_outcome_rule_change": False,
        "confirmatory_joint_claim_supported": bool(
            primary["joint_contract_met"]
        ),
    }
    write_json(result_path, result)
    seal = {
        "schema": "OPAL_V3_STAGE_D_EVALUATION_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "target_id": stage_c_result["target_id"],
        "hashes": {
            "config": sha256_file(config_path),
            "stage_c_assignment_seal": sha256_file(
                stage_c_dir / "stage_c_assignment_seal.json"
            ),
            "outcome_release_manifest": sha256_file(outcome_manifest_path),
            "canonical_final_outcomes": sha256_file(outcome_path),
            "implementation_closure": observed_closure,
            "policy_metrics": sha256_file(metrics_path),
            "intention_to_authorize_units": sha256_file(unit_path),
            "final_result": sha256_file(result_path),
        },
    }
    write_json(seal_path, seal)
    result["stage_d_evaluation_seal_sha256"] = sha256_file(seal_path)
    return result
