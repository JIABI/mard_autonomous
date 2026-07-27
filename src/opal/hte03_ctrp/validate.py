"""Data-flow and numerical validator for HTE03 development artifacts."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from opal.hte03_ctrp import development as D


REQUIRED_RAW = [
    "development_response_outcomes.csv",
    "outer_fold_assignment.csv",
    "response_ranker_nested_cv.csv",
    "response_oof_predictions.csv",
    "capacity_value_targets.csv",
    "capacity_value_nested_cv.csv",
    "capacity_value_oof_predictions.csv",
    "global_fixed_k_selection_ledger.csv",
    "bootstrap_resample_plan.csv",
    "development_policy_scores.csv",
    "frozen_development_policy_bundle.json",
]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def validate(output_dir: Path, expected_role: str | None = None) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    checks: dict[str, bool] = {}
    required = [raw / name for name in REQUIRED_RAW] + [
        reports / "manifest.json",
        reports / "outcome_isolation_audit.json",
    ]
    checks["01_required_files"] = all(path.is_file() for path in required)
    if not checks["01_required_files"]:
        failed = [name for name, passed in checks.items() if not passed]
        return {
            "status": "HTE03_DEVELOPMENT_VALIDATION_FAIL",
            "n_checks": len(checks),
            "n_failed": len(failed),
            "failed": failed,
            "checks": checks,
        }
    manifest = json.loads((reports / "manifest.json").read_text())
    isolation = json.loads((reports / "outcome_isolation_audit.json").read_text())
    bundle = json.loads(
        (raw / "frozen_development_policy_bundle.json").read_text()
    )
    role = manifest.get("run_role")
    checks["02_role"] = expected_role is None or role == expected_role
    checks["03_development_only_manifest"] = (
        manifest.get("outcome_partitions_accessed") == ["DEVELOPMENT"]
        and manifest.get("calibration_outcomes_accessed") is False
        and manifest.get("locked_evaluation_outcomes_accessed") is False
        and manifest.get("calibration_run") is False
        and manifest.get("hte04_locked_evaluation_run") is False
    )
    checks["04_no_formal_claim"] = manifest.get("formal_evidence_eligible") is False
    checks["05_design_hash_current"] = (
        manifest.get("design_freeze_sha256") == D.sha256_file(D.DESIGN_FREEZE)
        and manifest.get("config_sha256") == D.sha256_file(D.CONFIG)
        and manifest.get("auc_source_corrigendum_freeze_sha256")
        == D.sha256_file(D.CORRIGENDUM_FREEZE)
    )
    checks["06_isolation_semantics"] = (
        isolation.get("semantic_partitions_parsed") == ["DEVELOPMENT"]
        and int(isolation.get("calibration_auc_values_parsed", -1)) == 0
        and int(isolation.get("locked_evaluation_auc_values_parsed", -1)) == 0
        and isolation.get("isolation_rule")
        == "IDENTIFIERS_ALLOWLISTED_BEFORE_AREA_UNDER_CURVE_NUMERIC_CONVERSION"
        and isolation.get("outcome_clipping") is False
    )
    outcome = _rows(raw / "development_response_outcomes.csv")
    folds = _rows(raw / "outer_fold_assignment.csv")
    response = _rows(raw / "response_oof_predictions.csv")
    value_targets = _rows(raw / "capacity_value_targets.csv")
    value_prediction = _rows(raw / "capacity_value_oof_predictions.csv")
    fixed = _rows(raw / "global_fixed_k_selection_ledger.csv")
    bootstrap = _rows(raw / "bootstrap_resample_plan.csv")
    scores = _rows(raw / "development_policy_scores.csv")
    response_cv = _rows(raw / "response_ranker_nested_cv.csv")
    value_cv = _rows(raw / "capacity_value_nested_cv.csv")
    tables = [
        outcome, folds, response, value_targets, value_prediction, scores
    ]
    checks["07_all_rows_development"] = all(
        all(row.get("partition") == "DEVELOPMENT" for row in table)
        for table in tables
    )
    families = {row["family_id"] for row in folds}
    panel = [str(row["master_cpd_id"]) for row in bundle["panel"]]
    checks["08_family_count"] = len(families) == int(
        manifest["n_development_families"]
    )
    checks["09_panel_count"] = len(panel) == 4 and len(set(panel)) == 4
    outcome_keys = {
        (row["family_id"], row["master_cpd_id"]) for row in outcome
    }
    checks["10_complete_measured_panel"] = outcome_keys == {
        (family, compound) for family in families for compound in panel
    }
    checks["11_auc_efficacy_identity"] = all(
        _finite(row["median_auc"])
        and _finite(row["efficacy"])
        and abs(float(row["efficacy"]) - (1.0 - float(row["median_auc"]))) < 1e-12
        for row in outcome
    )
    response_keys = {
        (row["family_id"], row["master_cpd_id"]) for row in response
    }
    checks["12_response_key_match"] = response_keys == outcome_keys
    by_family_ranks: dict[str, list[int]] = defaultdict(list)
    for row in response:
        by_family_ranks[row["family_id"]].append(int(row["rank_oof"]))
    checks["13_rank_permutation"] = all(
        sorted(ranks) == [1, 2, 3, 4] for ranks in by_family_ranks.values()
    )
    target_keys = {(row["family_id"], row["action"]) for row in value_targets}
    checks["14_complete_action_targets"] = target_keys == {
        (family, action) for family in families for action in D.ACTION_ORDER
    }
    efficacy = {
        (row["family_id"], row["master_cpd_id"]): float(row["efficacy"])
        for row in outcome
    }
    identity_ok = True
    for row in value_targets:
        selected = row["selected_compound_ids_oof"].split("|")
        expected_max = max(efficacy[(row["family_id"], compound)] for compound in selected)
        expected_value = expected_max - float(row["incremental_cost"])
        identity_ok &= (
            len(selected) == D.ACTION_SLOTS[row["action"]]
            and abs(float(row["max_selected_efficacy"]) - expected_max) < 1e-12
            and abs(float(row["measured_value"]) - expected_value) < 1e-12
        )
    checks["15_value_identity"] = bool(identity_ok)
    checks["16_oof_value_key_match"] = {
        (row["family_id"], row["action"]) for row in value_prediction
    } == target_keys
    checks["17_five_outer_folds"] = (
        set(int(row["outer_fold"]) for row in folds) == set(range(5))
        and len({row["family_id"] for row in folds}) == len(folds)
    )
    response_selected = Counter()
    for row in response_cv:
        if str(row["selected"]).lower() == "true":
            response_selected[int(row["outer_fold"])] += 1
    checks["18_response_cv_one_selection_per_fold"] = (
        response_selected == Counter({fold: 1 for fold in range(5)})
    )
    value_selected = Counter()
    for row in value_cv:
        if str(row["selected"]).lower() == "true":
            value_selected[(int(row["outer_fold"]), row["action"])] += 1
    checks["19_value_cv_one_selection_per_fold_action"] = (
        value_selected
        == Counter({
            (fold, action): 1
            for fold in range(5) for action in D.ACTION_ORDER
        })
    )
    selected_fixed = [
        row["action"] for row in fixed
        if str(row["selected_global_fixed_k"]).lower() == "true"
    ]
    checks["20_exactly_one_fixed_action"] = (
        selected_fixed == [bundle["fixed_action"]]
        and bundle["fixed_action"] in D.ACTION_ORDER
        and manifest["fixed_action"] == bundle["fixed_action"]
    )
    checks["21_bootstrap_count"] = (
        len(bootstrap) == int(bundle["bootstrap_family_reps"])
        == int(manifest["bootstrap_family_reps"])
    )
    checks["22_bootstrap_reconstructable"] = (
        len({row["bootstrap_id"] for row in bootstrap}) == len(bootstrap)
        and len({row["seed"] for row in bootstrap}) == 1
        and len({row["canonical_family_index_sha256"] for row in bootstrap}) == 1
        and all(row["fixed_action_held"] == bundle["fixed_action"] for row in bootstrap)
    )
    checks["23_score_complete"] = {row["family_id"] for row in scores} == families
    score_ok = True
    for row in scores:
        for name in (
            "predicted_candidate_value_oof", "predicted_fixed_value_oof",
            "predicted_contrast_oof", "bootstrap_contrast_se", "score",
        ):
            score_ok &= _finite(row[name])
        if row["candidate_action"] == row["fixed_action"]:
            score_ok &= (
                abs(float(row["score"])) < 1e-15
                and str(row["forced_fallback"]).lower() == "true"
            )
    checks["24_score_contract"] = bool(score_ok)
    checks["25_bundle_blocks_calibration"] = (
        bundle.get("calibration_not_run") is True
        and bundle.get("hte04_locked_evaluation_permitted") is False
        and bundle.get("calibration_threshold_grid")
        == D.read_json(D.CONFIG)["calibration"]["threshold_grid"]
        and bundle.get("outcome_clipping") is False
        and bundle.get("prediction_clipping") is False
        and bundle.get("normalized_auc_source_mapping_corrigendum_sha256")
        == D.sha256_file(D.CORRIGENDUM_FREEZE)
    )
    checks["26_bundle_bootstrap_complete"] = all(
        len(bundle["bootstrap_value_models"][action])
        == bundle["bootstrap_family_reps"]
        for action in D.ACTION_ORDER
    )
    checks["27_no_author_pending"] = "AUTHOR_PENDING" not in json.dumps(
        {"manifest": manifest, "bundle": bundle, "isolation": isolation}
    )
    checks["28_finite_model_coefficients"] = all(
        np.isfinite(np.asarray(
            bundle["capacity_value_models"][action]["coef"], dtype=float
        )).all()
        for action in D.ACTION_ORDER
    )
    failed = [name for name, passed in checks.items() if not passed]
    result = {
        "status": (
            "HTE03_DEVELOPMENT_VALIDATION_PASS"
            if not failed else "HTE03_DEVELOPMENT_VALIDATION_FAIL"
        ),
        "run_role": role,
        "n_checks": len(checks),
        "n_failed": len(failed),
        "failed": failed,
        "checks": checks,
    }
    D.write_json(reports / "validation_report.json", result)
    return result
