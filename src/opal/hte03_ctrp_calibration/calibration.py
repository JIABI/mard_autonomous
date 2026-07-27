"""Calibration-only assignment, outcome isolation and risk selection for HTE03."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from opal.hte03_ctrp import development as D


DEV_DIR = D.ROOT / "outputs" / "opal_hte03_ctrp_development_v1"
DEV_FREEZE = (
    D.ROOT / "governance" / "OPAL_HTE03_CTRP_DEVELOPMENT_FREEZE_V1.json"
)
DEV_BUNDLE = DEV_DIR / "raw" / "frozen_development_policy_bundle.json"
CALIBRATION_ROLE = "HTE03_CTRP_CALIBRATION_MEASURED_OUTCOMES"
SMOKE_ROLE = "NON_EVIDENTIARY_SYNTHETIC_HTE03_CALIBRATION_SMOKE"


def verify_development_freeze() -> dict:
    if not DEV_FREEZE.is_file() or not DEV_BUNDLE.is_file():
        raise D.HTE03DevelopmentError("successful HTE03 development freeze missing")
    freeze = D.read_json(DEV_FREEZE)
    if freeze.get("status") != (
        "FROZEN_AFTER_SINGLE_CORRECTED_HTE03_DEVELOPMENT_BEFORE_CALIBRATION"
    ):
        raise D.HTE03DevelopmentError("development freeze status is invalid")
    if freeze.get("hte03_calibration_permitted") is not True:
        raise D.HTE03DevelopmentError("development freeze does not permit calibration")
    if freeze.get("calibration_outcomes_accessed") is not False:
        raise D.HTE03DevelopmentError("calibration outcomes already accessed")
    if freeze.get("locked_evaluation_outcomes_accessed") is not False:
        raise D.HTE03DevelopmentError("locked outcomes were accessed")
    for relative, expected in freeze.get("output_files", {}).items():
        path = DEV_DIR / relative
        if not path.is_file() or D.sha256_file(path) != expected:
            raise D.HTE03DevelopmentError(
                f"frozen development output drift: {relative}"
            )
    return freeze


def _ridge(value: dict) -> D.RidgeModel:
    return D.RidgeModel(
        float(value["intercept"]),
        np.asarray(value["coef"], dtype=float),
        float(value["alpha"]),
    )


def load_development_bundle() -> dict:
    verify_development_freeze()
    bundle = D.read_json(DEV_BUNDLE)
    if bundle.get("schema") != "OPAL_HTE03_CTRP_DEVELOPMENT_POLICY_BUNDLE_V1":
        raise D.HTE03DevelopmentError("development policy bundle schema drift")
    if bundle.get("calibration_not_run") is not True:
        raise D.HTE03DevelopmentError("development bundle was mutated by calibration")
    if int(bundle.get("bootstrap_family_reps", 0)) != 500:
        raise D.HTE03DevelopmentError("development bootstrap bundle is incomplete")
    return bundle


def calibration_observables() -> pd.DataFrame:
    _, partitions, observables = D.frozen_registries()
    families = set(
        partitions.loc[
            partitions["partition"].eq("CALIBRATION"), "family_id"
        ].astype(str)
    )
    result = observables[
        observables["family_id"].astype(str).isin(families)
    ].copy()
    result["family_id"] = result["family_id"].astype(str)
    result["partition"] = "CALIBRATION"
    result = result.sort_values("family_id", kind="mergesort").reset_index(drop=True)
    if len(result) != 244 or set(result["family_id"]) != families:
        raise D.HTE03DevelopmentError("corrected CALIBRATION observable registry drift")
    return result


def assign_observables(
    observables: pd.DataFrame, bundle: dict, cfg: dict
) -> list[dict]:
    encoder = D.Encoder.from_dict(bundle["encoder"])
    matrix = D.transform_encoder(encoder, observables, cfg)
    response_models = [
        _ridge(value) for value in bundle["response_ranker"]["compound_models"]
    ]
    response_prediction = D.predict_response(response_models, matrix)
    ranking = D.ranked_compounds(response_prediction)
    point_models = {
        action: _ridge(bundle["capacity_value_models"][action])
        for action in D.ACTION_ORDER
    }
    point = np.column_stack([
        point_models[action].predict(matrix) for action in D.ACTION_ORDER
    ])
    bootstrap = {
        action: [
            _ridge(value) for value in bundle["bootstrap_value_models"][action]
        ]
        for action in D.ACTION_ORDER
    }
    bootstrap_prediction = {
        action: np.vstack([
            model.predict(matrix) for model in bootstrap[action]
        ])
        for action in D.ACTION_ORDER
    }
    fixed = str(bundle["fixed_action"])
    fixed_index = D.ACTION_ORDER.index(fixed)
    panel_ids = [
        str(row["master_cpd_id"]) for row in bundle["panel"]
    ]
    se_floor = float(bundle["se_floor"])
    rows = []
    for index, observable in observables.iterrows():
        candidate_index = max(
            range(len(D.ACTION_ORDER)),
            key=lambda action_index: (
                point[index, action_index],
                -D.ACTION_SLOTS[D.ACTION_ORDER[action_index]],
            ),
        )
        candidate = D.ACTION_ORDER[candidate_index]
        contrast = float(
            point[index, candidate_index] - point[index, fixed_index]
        )
        if candidate == fixed:
            se = 0.0
            score = 0.0
            forced = True
            status = "CANDIDATE_EQUALS_FIXED"
        else:
            contrasts = (
                bootstrap_prediction[candidate][:, index]
                - bootstrap_prediction[fixed][:, index]
            )
            se = float(contrasts.std(ddof=1))
            if not math.isfinite(se) or se < se_floor:
                score = 0.0
                forced = True
                status = "DEGENERATE_SE_FORCE_FIXED"
            else:
                score = contrast / se
                forced = False
                status = "SCORE_DEFINED"
        ordered = [panel_ids[item] for item in ranking[index]]
        decision_fields = {
            key: str(observable[key])
            for key in observables.columns
            if key not in {"partition"}
        }
        row = {
            "family_id": str(observable["family_id"]),
            "partition": "CALIBRATION",
            "fixed_action": fixed,
            "candidate_action": candidate,
            "predicted_candidate_value": float(point[index, candidate_index]),
            "predicted_fixed_value": float(point[index, fixed_index]),
            "predicted_contrast": contrast,
            "bootstrap_contrast_se": se,
            "score": float(score),
            "forced_fallback": forced,
            "score_status": status,
            "ranked_compound_ids": "|".join(ordered),
            "K1_compound_ids": "|".join(ordered[:1]),
            "K2_compound_ids": "|".join(ordered[:2]),
            "K4_compound_ids": "|".join(ordered[:4]),
            "decision_input_sha256": D.sha256_obj(decision_fields),
            "produced_before_outcome_join": True,
            "threshold_not_applied_at_assignment": True,
        }
        rows.append(row)
    return rows


def load_calibration_auc(
    normalized_path: Path,
    calibration_families: set[str],
    panel_ids: list[str],
) -> tuple[pd.DataFrame, dict]:
    panel = set(panel_ids)
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    row_hashes: dict[tuple[str, str], list[str]] = defaultdict(list)
    counts = Counter()
    with normalized_path.open("rb") as handle:
        header = [
            value.decode("utf-8")
            for value in handle.readline().rstrip(b"\r\n").split(b"\t")
        ]
        expected_header = [
            "area_under_curve", "ec50_log2_umol", "pred_pv_high_conc",
            "master_cpd_id", "experiment_id", "master_ccl_id", "growth_mode_id",
        ]
        if header != expected_header:
            raise D.HTE03DevelopmentError("normalized AUC source schema drift")
        for raw in handle:
            counts["normalized_auc_rows_streamed"] += 1
            fields = raw.rstrip(b"\r\n").split(b"\t")
            if len(fields) != len(header):
                raise D.HTE03DevelopmentError("normalized AUC row width drift")
            compound = fields[3].decode("utf-8")
            family = fields[5].decode("utf-8")
            if family not in calibration_families or compound not in panel:
                counts["rows_rejected_before_auc_decode"] += 1
                continue
            try:
                auc = float(fields[0].decode("ascii"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise D.HTE03DevelopmentError(
                    f"invalid normalized CALIBRATION AUC: {family}/{compound}"
                ) from exc
            if not math.isfinite(auc):
                raise D.HTE03DevelopmentError(
                    f"non-finite normalized CALIBRATION AUC: {family}/{compound}"
                )
            key = (family, compound)
            values[key].append(auc)
            row_hashes[key].append(hashlib.sha256(raw).hexdigest())
            counts["semantic_normalized_auc_values_parsed"] += 1
    expected = {
        (family, compound)
        for family in calibration_families for compound in panel_ids
    }
    if set(values) != expected:
        raise D.HTE03DevelopmentError(
            "corrected CALIBRATION normalized-AUC panel support is incomplete"
        )
    rows = []
    for family, compound in sorted(expected):
        auc = float(np.median(values[(family, compound)]))
        rows.append({
            "family_id": family,
            "partition": "CALIBRATION",
            "master_cpd_id": compound,
            "n_curve_repeats": len(values[(family, compound)]),
            "normalized_auc": auc,
            "efficacy": 1.0 - auc,
            "source_rows_sha256": D.sha256_obj(
                sorted(row_hashes[(family, compound)])
            ),
        })
    audit = {
        **dict(counts),
        "calibration_families_requested": len(calibration_families),
        "panel_compounds_requested": len(panel_ids),
        "aggregated_family_compound_rows": len(rows),
        "semantic_partitions_parsed": ["CALIBRATION"],
        "development_auc_values_parsed": 0,
        "locked_evaluation_auc_values_parsed": 0,
        "outcome_clipping": False,
        "source_mapping": "BROAD_REFERENCE_NORMALIZED_AUC_COMMIT_C86E648B",
        "isolation_rule": (
            "IDENTIFIERS_ALLOWLISTED_BEFORE_AREA_UNDER_CURVE_NUMERIC_CONVERSION"
        ),
    }
    return pd.DataFrame(rows), audit


def cp_upper(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return math.nan
    if k >= n:
        return 1.0
    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def evaluate_calibration(
    assignments: list[dict],
    auc_rows: pd.DataFrame,
    bundle: dict,
    cfg: dict,
) -> dict:
    families = [row["family_id"] for row in assignments]
    panel_ids = [
        str(row["master_cpd_id"]) for row in bundle["panel"]
    ]
    efficacy_table = auc_rows.pivot(
        index="family_id", columns="master_cpd_id", values="efficacy"
    ).reindex(index=families, columns=panel_ids)
    if efficacy_table.isna().any().any():
        raise D.HTE03DevelopmentError("CALIBRATION efficacy matrix is incomplete")
    efficacy = efficacy_table.to_numpy(dtype=float)
    panel_index = {compound: index for index, compound in enumerate(panel_ids)}
    lambda_value = float(bundle["lambda_reference"])
    measured = np.empty((len(families), len(D.ACTION_ORDER)), dtype=float)
    value_rows = []
    for index, assignment in enumerate(assignments):
        ranking = [
            panel_index[compound]
            for compound in assignment["ranked_compound_ids"].split("|")
        ]
        for action_index, action in enumerate(D.ACTION_ORDER):
            slots = D.ACTION_SLOTS[action]
            selected = ranking[:slots]
            best = float(np.max(efficacy[index, selected]))
            cost = lambda_value * (slots - 1)
            measured[index, action_index] = best - cost
            value_rows.append({
                "family_id": families[index],
                "partition": "CALIBRATION",
                "action": action,
                "selected_compound_ids": "|".join(
                    panel_ids[item] for item in selected
                ),
                "max_selected_efficacy": best,
                "incremental_cost": cost,
                "measured_value": float(measured[index, action_index]),
            })
    fixed = bundle["fixed_action"]
    fixed_index = D.ACTION_ORDER.index(fixed)
    g0 = float(cfg["truth_strata"]["g0"])
    g1 = float(cfg["truth_strata"]["g1"])
    tolerance = 1e-12
    family_rows = []
    strata = []
    oracle_actions = []
    for index, assignment in enumerate(assignments):
        oracle_index = max(
            range(len(D.ACTION_ORDER)),
            key=lambda action_index: (
                measured[index, action_index],
                -D.ACTION_SLOTS[D.ACTION_ORDER[action_index]],
            ),
        )
        headroom = float(
            measured[index, oracle_index] - measured[index, fixed_index]
        )
        if headroom <= g0 + tolerance:
            stratum = "NULL"
        elif headroom >= g1 - tolerance:
            stratum = "POSITIVE"
        else:
            stratum = "AMBIGUOUS"
        strata.append(stratum)
        oracle_actions.append(D.ACTION_ORDER[oracle_index])
        family_rows.append({
            **assignment,
            "oracle_action_evaluation_only": D.ACTION_ORDER[oracle_index],
            "oracle_headroom_evaluation_only": headroom,
            "truth_stratum_evaluation_only": stratum,
            "fixed_measured_value": float(measured[index, fixed_index]),
        })
    threshold_rows = []
    unit_rows = []
    threshold_grid = [float(value) for value in cfg["calibration"]["threshold_grid"]]
    risk_alpha = float(cfg["calibration"]["risk_alpha"])
    risk_target = float(cfg["calibration"]["risk_target"])
    minimum_null = int(cfg["calibration"]["minimum_null_families"])
    null_count = sum(stratum == "NULL" for stratum in strata)
    positive_count = sum(stratum == "POSITIVE" for stratum in strata)
    for tau in threshold_grid:
        false_activations = 0
        positive_activations = 0
        total_activations = 0
        gains = []
        for index, assignment in enumerate(assignments):
            active = (
                assignment["candidate_action"] != fixed
                and not bool(assignment["forced_fallback"])
                and float(assignment["score"]) > tau
            )
            selected = assignment["candidate_action"] if active else fixed
            selected_index = D.ACTION_ORDER.index(selected)
            gain = float(
                measured[index, selected_index] - measured[index, fixed_index]
            )
            total_activations += int(active)
            false_activations += int(active and strata[index] == "NULL")
            positive_activations += int(active and strata[index] == "POSITIVE")
            gains.append(gain)
            unit_rows.append({
                "family_id": families[index],
                "partition": "CALIBRATION",
                "tau": tau,
                "truth_stratum_evaluation_only": strata[index],
                "candidate_action": assignment["candidate_action"],
                "selected_action": selected,
                "active": active,
                "fixed_action": fixed,
                "oracle_action_evaluation_only": oracle_actions[index],
                "executed_measured_value": float(measured[index, selected_index]),
                "fixed_measured_value": float(measured[index, fixed_index]),
                "paired_gain_vs_fixed": gain,
            })
        ucb = cp_upper(false_activations, null_count, risk_alpha)
        qualifies = (
            null_count >= minimum_null
            and math.isfinite(ucb)
            and ucb <= risk_target
        )
        threshold_rows.append({
            "tau": tau,
            "activation_operator": "SCORE_STRICTLY_GREATER_THAN_TAU",
            "n_calibration_families": len(families),
            "n_null_families": null_count,
            "false_activations": false_activations,
            "false_activation_rate": (
                false_activations / null_count if null_count else None
            ),
            "cp_upper_alpha": risk_alpha,
            "false_activation_cp_upper": ucb,
            "risk_target": risk_target,
            "minimum_null_families": minimum_null,
            "n_positive_families": positive_count,
            "positive_activations": positive_activations,
            "positive_sensitivity_estimation_only": (
                positive_activations / positive_count if positive_count else None
            ),
            "total_activations": total_activations,
            "active_selection_rate": total_activations / len(families),
            "mean_paired_gain_vs_fixed": float(np.mean(gains)),
            "qualifies_risk_rule": bool(qualifies),
            "selected_threshold": False,
        })
    eligible = [row for row in threshold_rows if row["qualifies_risk_rule"]]
    if eligible:
        selected_tau = min(float(row["tau"]) for row in eligible)
        status = "SELECTED_RISK_ELIGIBLE_THRESHOLD"
        always_fallback = False
        for row in threshold_rows:
            row["selected_threshold"] = bool(float(row["tau"]) == selected_tau)
    else:
        selected_tau = None
        status = (
            "ALWAYS_FALLBACK_INSUFFICIENT_NULL_FAMILIES"
            if null_count < minimum_null
            else "ALWAYS_FALLBACK_NO_RISK_ELIGIBLE_THRESHOLD"
        )
        always_fallback = True
    calibrated_bundle = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATED_POLICY_BUNDLE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "development_bundle_path": str(DEV_BUNDLE),
        "development_bundle_sha256": D.sha256_file(DEV_BUNDLE),
        "fixed_action": fixed,
        "threshold_grid": threshold_grid,
        "activation_operator": "SCORE_STRICTLY_GREATER_THAN_TAU",
        "selected_tau": selected_tau,
        "always_fallback": always_fallback,
        "calibration_status": status,
        "n_calibration_families": len(families),
        "n_null_families": null_count,
        "n_positive_families": positive_count,
        "risk_alpha": risk_alpha,
        "risk_target": risk_target,
        "minimum_null_families": minimum_null,
        "hte04_locked_evaluation_permitted": False,
        "locked_evaluation_outcomes_accessed": False,
    }
    summary = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_SUMMARY_V1",
        "status": status,
        "selected_tau": selected_tau,
        "always_fallback": always_fallback,
        "fixed_action": fixed,
        "n_calibration_families": len(families),
        "truth_counts": dict(Counter(strata)),
        "risk_rule_evaluated": True,
        "sensitivity_binding_claim": False,
        "hte04_claim_evaluated": False,
    }
    return {
        "value_rows": value_rows,
        "family_rows": family_rows,
        "threshold_rows": threshold_rows,
        "unit_rows": unit_rows,
        "calibrated_bundle": calibrated_bundle,
        "summary": summary,
    }


def write_preoutcome_assignment(
    output_dir: Path, assignments: list[dict], bundle: dict
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    assignment_path = raw / "calibration_policy_assignment_preoutcome.csv"
    D.write_csv(assignment_path, assignments)
    seal = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_PREOUTCOME_ASSIGNMENT_SEAL_V1",
        "sealed_unix_ns": time.time_ns(),
        "produced_before_calibration_outcome_join": True,
        "assignment_sha256": D.sha256_file(assignment_path),
        "assignment_rows": len(assignments),
        "development_bundle_sha256": D.sha256_file(DEV_BUNDLE),
        "decision_input_family_index_sha256": D.sha256_obj(
            [row["family_id"] for row in assignments]
        ),
        "calibration_outcomes_accessed_at_seal": False,
        "locked_evaluation_outcomes_accessed_at_seal": False,
    }
    D.write_json(reports / "preoutcome_assignment_seal.json", seal)
    return seal


def write_calibration_output(
    output_dir: Path,
    assignments: list[dict],
    auc_rows: pd.DataFrame,
    isolation: dict,
    evaluation: dict,
    seal: dict,
    role: str,
    outcome_join_started_ns: int,
    source_sha256: str,
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    D.write_csv(raw / "calibration_response_outcomes.csv", auc_rows.to_dict("records"))
    D.write_csv(raw / "calibration_measured_value_ledger.csv", evaluation["value_rows"])
    D.write_csv(raw / "calibration_family_evaluation.csv", evaluation["family_rows"])
    D.write_csv(raw / "tau_calibration_ledger.csv", evaluation["threshold_rows"])
    D.write_csv(raw / "tau_unit_evaluation.csv", evaluation["unit_rows"])
    D.write_json(
        raw / "frozen_calibrated_policy_bundle.json",
        evaluation["calibrated_bundle"],
    )
    D.write_json(reports / "outcome_isolation_audit.json", isolation)
    D.write_json(reports / "calibration_summary.json", evaluation["summary"])
    manifest = {
        "schema": "OPAL_HTE03_CTRP_CALIBRATION_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_role": role,
        "formal_evidence_eligible": False,
        "calibration_artifact": True,
        "hte04_locked_evaluation_run": False,
        "outcome_partitions_accessed": ["CALIBRATION"],
        "development_outcomes_accessed_in_this_run": False,
        "locked_evaluation_outcomes_accessed": False,
        "assignment_sealed_before_outcome_join": (
            int(seal["sealed_unix_ns"]) < int(outcome_join_started_ns)
        ),
        "preoutcome_assignment_sha256": seal["assignment_sha256"],
        "preoutcome_assignment_sealed_unix_ns": seal["sealed_unix_ns"],
        "outcome_join_started_unix_ns": outcome_join_started_ns,
        "n_calibration_families": len(assignments),
        "normalized_auc_source_sha256": source_sha256,
        "development_freeze_sha256": D.sha256_file(DEV_FREEZE),
        "development_bundle_sha256": D.sha256_file(DEV_BUNDLE),
        "auc_source_corrigendum_freeze_sha256": D.sha256_file(
            D.CORRIGENDUM_FREEZE
        ),
        "calibration_status": evaluation["summary"]["status"],
        "selected_tau": evaluation["summary"]["selected_tau"],
        "always_fallback": evaluation["summary"]["always_fallback"],
        "hte04_claim_evaluated": False,
    }
    D.write_json(reports / "manifest.json", manifest)
    return manifest


def make_synthetic_calibration_source(
    path: Path, family_ids: list[str], panel_ids: list[str]
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "area_under_curve", "ec50_log2_umol", "pred_pv_high_conc",
            "master_cpd_id", "experiment_id", "master_ccl_id", "growth_mode_id",
        ])
        for index, family in enumerate(family_ids):
            base = 0.45 + 0.02 * math.sin(index)
            for compound in panel_ids:
                writer.writerow([
                    base, "0", "0", compound, f"SYN_{family}", family, "0"
                ])
        # A locked sentinel proves that the CALIBRATION parser does not convert
        # out-of-partition AUC bytes.
        for compound in panel_ids:
            writer.writerow([
                "LOCKED_SENTINEL", "0", "0", compound,
                "SYN_LOCKED", "LOCKED_SENTINEL_FAMILY", "0",
            ])
