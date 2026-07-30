"""Stage C: generate and seal final assignments before outcome release."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calibration import (
    SCORE_COLUMNS,
    AuthorizationRule,
    apply_rule,
)
from .common import (
    V3ContractError,
    parse_bool,
    read_json,
    resolve_record_path,
    sha256_file,
    write_json,
)


SCORE_MANIFEST_SCHEMA = "OPAL_V3_FINAL_SCORE_MANIFEST_V1"


def _load_score_manifest(
    manifest_path: Path,
) -> tuple[dict[str, Any], dict[str, Path]]:
    manifest = read_json(manifest_path)
    required_attestations = {
        "schema": manifest.get("schema") == SCORE_MANIFEST_SCHEMA,
        "target_id": bool(str(manifest.get("target_id", "")).strip()),
        "before_release": parse_bool(
            manifest.get("produced_before_final_outcome_release", False),
            label="produced_before_final_outcome_release",
        ),
        "outcome_inaccessible": parse_bool(
            manifest.get("final_outcome_storage_inaccessible", False),
            label="final_outcome_storage_inaccessible",
        ),
        "broker_attestation": bool(
            str(manifest.get("broker_attestation", "")).strip()
        ),
    }
    failed = [key for key, passed in required_attestations.items() if not passed]
    if failed:
        raise V3ContractError(f"final-score manifest failed: {failed}")
    records = manifest.get("files")
    if not isinstance(records, dict):
        raise V3ContractError("final-score manifest has no files object")
    required = {
        "scores",
        "model_bundle",
        "observable_snapshot",
        "scoring_seal",
    }
    if not required.issubset(records):
        raise V3ContractError("final-score manifest is missing required files")
    files = {
        name: resolve_record_path(manifest_path, records[name])
        for name in sorted(required)
    }
    return manifest, files


def _comparator_assignments(
    scores: pd.DataFrame,
    opal_active: np.ndarray,
    rule: AuthorizationRule,
    cfg: dict[str, Any],
) -> pd.DataFrame:
    comparator = cfg["comparators"]
    ood = scores["ood_percentile"].to_numpy(dtype=float)
    enb = scores["predicted_net_benefit"].to_numpy(dtype=float)
    pnull = scores["predicted_null_probability"].to_numpy(dtype=float)
    simple = comparator["simple_uncertainty_gate"]
    output = pd.DataFrame(
        {
            "unit_id": scores["unit_id"].astype(str),
            "always_k0_active": False,
            "forced_activation_active": True,
            "simple_uncertainty_gate_active": (
                (ood <= float(simple["ood_percentile_max"]))
                & (enb >= float(simple["predicted_net_benefit_min"]))
            ),
            "expected_net_benefit_active": (
                enb
                >= float(
                    comparator["expected_net_benefit"][
                        "predicted_net_benefit_min"
                    ]
                )
            ),
            "risk_only_matched_threshold_active": (
                pnull <= rule.predicted_null_probability_max
            ),
            "opal_v3_active": opal_active,
        }
    )
    return output


def run_final_assignment_lock(
    score_manifest_path: Path,
    stage_a_dir: Path,
    stage_b_dir: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Seal final assignments without opening any final outcome."""
    score_manifest_path = score_manifest_path.resolve()
    stage_a_dir = stage_a_dir.resolve()
    stage_b_dir = stage_b_dir.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    required_paths = [
        score_manifest_path,
        config_path,
        stage_a_dir / "stage_a_seal.json",
        stage_a_dir / "schema_lock_result.json",
        stage_a_dir / "unit_partitions.csv",
        stage_b_dir / "stage_b_seal.json",
        stage_b_dir / "target_calibration_result.json",
        stage_b_dir / "selected_rule.json",
    ]
    if not all(path.is_file() for path in required_paths):
        raise V3ContractError("final assignment lock input is missing")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    stage_a_seal = read_json(stage_a_dir / "stage_a_seal.json")
    stage_a_result = read_json(stage_a_dir / "schema_lock_result.json")
    stage_b_seal = read_json(stage_b_dir / "stage_b_seal.json")
    stage_b_result = read_json(stage_b_dir / "target_calibration_result.json")
    selected = read_json(stage_b_dir / "selected_rule.json")
    if (
        stage_a_seal.get("status") != "STAGE_A_GO"
        or stage_b_seal.get("status") != "STAGE_B_GO"
        or stage_b_result.get("status") != "STAGE_B_GO"
        or stage_b_seal.get("final_outcomes_used")
        or stage_a_seal["hashes"]["config"] != sha256_file(config_path)
        or stage_b_seal["hashes"]["config"] != sha256_file(config_path)
        or stage_b_seal["hashes"]["stage_a_seal"]
        != sha256_file(stage_a_dir / "stage_a_seal.json")
        or stage_b_seal["hashes"]["selected_rule"]
        != sha256_file(stage_b_dir / "selected_rule.json")
        or selected.get("rule_id") is None
    ):
        raise V3ContractError("Stage-A/B hash chain or authorization failed")
    score_manifest, score_files = _load_score_manifest(score_manifest_path)
    target_ids = {
        str(stage_a_result["target_id"]),
        str(stage_b_result["target_id"]),
        str(score_manifest["target_id"]),
    }
    if len(target_ids) != 1:
        raise V3ContractError("target ID mismatch across lock stages")
    scoring_seal = read_json(score_files["scoring_seal"])
    if (
        scoring_seal.get("schema") != "OPAL_V3_TARGET_SCORING_SEAL_V1"
        or scoring_seal.get("status") != "OUTCOME_FREE"
        or scoring_seal["hashes"]["config"] != sha256_file(config_path)
        or scoring_seal["hashes"]["model_bundle"]
        != sha256_file(score_files["model_bundle"])
        or scoring_seal["hashes"]["target_observables"]
        != sha256_file(score_files["observable_snapshot"])
        or scoring_seal["hashes"]["scores"]
        != sha256_file(score_files["scores"])
        or scoring_seal["hashes"]["implementation"]
        != sha256_file(Path(__file__).resolve().parent / "model.py")
    ):
        raise V3ContractError("outcome-free target scoring seal failed")
    scores = pd.read_csv(score_files["scores"], keep_default_na=False)
    if set(scores.columns) != SCORE_COLUMNS:
        raise V3ContractError(
            "final score file must contain exactly registered decision-time columns"
        )
    if scores["unit_id"].astype(str).duplicated().any():
        raise V3ContractError("duplicate final score unit_id")
    if set(scores["partition"].astype(str)) != {"FINAL_LOCK"}:
        raise V3ContractError("final score file contains a non-final partition")
    scores["feature_complete"] = [
        parse_bool(value, label="feature_complete")
        for value in scores["feature_complete"]
    ]
    if not scores["feature_complete"].all():
        raise V3ContractError(
            "final primary population contains a feature-incomplete unit"
        )
    for column in (
        "predicted_null_probability",
        "predicted_net_benefit",
        "ood_percentile",
    ):
        scores[column] = pd.to_numeric(scores[column], errors="raise")
    partitions = pd.read_csv(
        stage_a_dir / "unit_partitions.csv", keep_default_na=False
    )
    expected_final = set(
        partitions.loc[
            partitions["partition"] == "FINAL_LOCK", "unit_id"
        ].astype(str)
    )
    if set(scores["unit_id"].astype(str)) != expected_final:
        raise V3ContractError(
            "final scores do not exactly match the sealed final partition"
        )
    rule = AuthorizationRule(
        predicted_null_probability_max=float(
            selected["predicted_null_probability_max"]
        ),
        predicted_net_benefit_min=float(
            selected["predicted_net_benefit_min"]
        ),
        ood_percentile_max=float(selected["ood_percentile_max"]),
    )
    if rule.rule_id != selected["rule_id"]:
        raise V3ContractError("selected rule ID does not match its thresholds")
    opal_active = apply_rule(scores, rule)
    n_active = int(opal_active.sum())
    coverage = float(opal_active.mean())
    final_contract = cfg["final_lock"]
    reasons: list[str] = []
    if n_active < int(final_contract["minimum_preoutcome_activation_count"]):
        reasons.append("PREOUTCOME_ACTIVATION_COUNT_BELOW_MINIMUM")
    if coverage < float(
        final_contract["minimum_preoutcome_activation_coverage"]
    ):
        reasons.append("PREOUTCOME_ACTIVATION_COVERAGE_BELOW_MINIMUM")
    status = "STAGE_C_GO" if not reasons else "STAGE_C_NO_GO"
    comparator = _comparator_assignments(scores, opal_active, rule, cfg)
    assignments = scores.merge(comparator, on="unit_id", validate="one_to_one")
    assignments["opal_v3_selected_action"] = np.where(
        assignments["opal_v3_active"], "K4", "K2"
    )
    assignments["opal_v3_fallback_reason"] = np.where(
        assignments["opal_v3_active"],
        "",
        "FROZEN_RISK_VALUE_SUPPORT_THRESHOLDS_NOT_ALL_MET",
    )
    assignments["final_outcome_used"] = False
    output_dir.mkdir(parents=True)
    assignments_path = output_dir / "final_preoutcome_assignments.csv"
    result_path = output_dir / "preoutcome_nontriviality_result.json"
    seal_path = output_dir / "stage_c_assignment_seal.json"
    assignments.to_csv(assignments_path, index=False)
    result = {
        "schema": "OPAL_V3_PREOUTCOME_NONTRIVIALITY_RESULT_V1",
        "status": status,
        "target_id": stage_a_result["target_id"],
        "policy_id": "OPAL_V3_FULL_PIPELINE",
        "selected_rule_id": rule.rule_id,
        "n_final_units": len(assignments),
        "n_active": n_active,
        "activation_coverage": coverage,
        "no_go_reasons": reasons,
        "final_outcomes_used": False,
        "confirmatory_evaluation_authorized": status == "STAGE_C_GO",
    }
    write_json(result_path, result)
    implementation_dir = Path(__file__).resolve().parent
    implementation_closure = {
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
    seal = {
        "schema": "OPAL_V3_STAGE_C_ASSIGNMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "target_id": stage_a_result["target_id"],
        "final_outcomes_used": False,
        "confirmatory_evaluation_authorized": status == "STAGE_C_GO",
        "hashes": {
            "config": sha256_file(config_path),
            "stage_a_seal": sha256_file(stage_a_dir / "stage_a_seal.json"),
            "stage_b_seal": sha256_file(stage_b_dir / "stage_b_seal.json"),
            "selected_rule": sha256_file(stage_b_dir / "selected_rule.json"),
            "score_manifest": sha256_file(score_manifest_path),
            "scores": sha256_file(score_files["scores"]),
            "model_bundle": sha256_file(score_files["model_bundle"]),
            "observable_snapshot": sha256_file(
                score_files["observable_snapshot"]
            ),
            "scoring_seal": sha256_file(score_files["scoring_seal"]),
            "assignments": sha256_file(assignments_path),
            "preoutcome_nontriviality_result": sha256_file(result_path),
            "implementation_closure": implementation_closure,
        },
    }
    write_json(seal_path, seal)
    result["stage_c_assignment_seal_sha256"] = sha256_file(seal_path)
    return result
