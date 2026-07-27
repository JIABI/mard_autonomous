"""Observable-only assignment and measured-outcome evaluation for HTE04."""
from __future__ import annotations

import csv
import hashlib
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, t

from opal.hte03_ctrp import development as D
from opal.hte03_ctrp_calibration import calibration as C


CAL_DIR = D.ROOT / "outputs" / "opal_hte03_ctrp_calibration_v1"
CAL_FREEZE = D.ROOT / "governance" / "OPAL_HTE03_CTRP_CALIBRATION_FREEZE_V1.json"
CAL_BUNDLE = CAL_DIR / "raw" / "frozen_calibrated_policy_bundle.json"
ASSIGNMENT_ROLE = "HTE04_CTRP_OBSERVABLE_ONLY_LOCKED_ASSIGNMENT"
EVALUATION_ROLE = "HTE04_CTRP_ONE_TIME_LOCKED_MEASURED_OUTCOME_EVALUATION"
SMOKE_ROLE = "NON_EVIDENTIARY_SYNTHETIC_HTE04_LOCKED_EVALUATION_SMOKE"


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def verify_calibration_freeze() -> dict:
    if not CAL_FREEZE.is_file() or not CAL_BUNDLE.is_file():
        raise D.HTE03DevelopmentError("successful HTE03 calibration freeze missing")
    freeze = D.read_json(CAL_FREEZE)
    if freeze.get("status") != "FROZEN_AFTER_SINGLE_HTE03_CALIBRATION":
        raise D.HTE03DevelopmentError("HTE03 calibration freeze status is invalid")
    if freeze.get("calibration_status") != "SELECTED_RISK_ELIGIBLE_THRESHOLD":
        raise D.HTE03DevelopmentError("calibration did not select a risk-eligible rule")
    if freeze.get("calibration_runs_consumed") != 1:
        raise D.HTE03DevelopmentError("calibration run count is invalid")
    if freeze.get("hte04_assignment_freeze_permitted") is not True:
        raise D.HTE03DevelopmentError("calibration does not permit HTE04 assignment")
    if freeze.get("hte04_locked_evaluation_permitted") is not False:
        raise D.HTE03DevelopmentError("locked evaluation was prematurely authorized")
    if freeze.get("locked_evaluation_outcomes_accessed") is not False:
        raise D.HTE03DevelopmentError("locked evaluation outcomes were accessed")
    for relative, expected in freeze.get("output_files", {}).items():
        path = CAL_DIR / relative
        if not path.is_file() or D.sha256_file(path) != expected:
            raise D.HTE03DevelopmentError(
                f"frozen calibration output drift: {relative}"
            )
    return freeze


def load_calibrated_bundle() -> tuple[dict, dict]:
    freeze = verify_calibration_freeze()
    calibrated = D.read_json(CAL_BUNDLE)
    development = C.load_development_bundle()
    if calibrated.get("schema") != "OPAL_HTE03_CTRP_CALIBRATED_POLICY_BUNDLE_V1":
        raise D.HTE03DevelopmentError("calibrated policy bundle schema drift")
    if calibrated.get("development_bundle_sha256") != D.sha256_file(C.DEV_BUNDLE):
        raise D.HTE03DevelopmentError("calibrated/development bundle binding drift")
    if calibrated.get("calibration_status") != freeze.get("calibration_status"):
        raise D.HTE03DevelopmentError("calibration status binding drift")
    if calibrated.get("selected_tau") != freeze.get("selected_tau"):
        raise D.HTE03DevelopmentError("calibration threshold binding drift")
    if calibrated.get("always_fallback") is not False:
        raise D.HTE03DevelopmentError("unexpected always-fallback calibration state")
    if calibrated.get("hte04_locked_evaluation_permitted") is not False:
        raise D.HTE03DevelopmentError("calibrated bundle prematurely opens HTE04")
    return calibrated, development


def locked_observables() -> pd.DataFrame:
    _, partitions, observables = D.frozen_registries()
    families = set(
        partitions.loc[
            partitions["partition"].eq("LOCKED_EVALUATION"), "family_id"
        ].astype(str)
    )
    result = observables[
        observables["family_id"].astype(str).isin(families)
    ].copy()
    result["family_id"] = result["family_id"].astype(str)
    result["partition"] = "LOCKED_EVALUATION"
    result = result.sort_values("family_id", kind="mergesort").reset_index(drop=True)
    if len(result) != 254 or set(result["family_id"]) != families:
        raise D.HTE03DevelopmentError(
            "corrected LOCKED_EVALUATION observable registry drift"
        )
    return result


def build_locked_assignments(
    observables: pd.DataFrame,
    development_bundle: dict,
    calibrated_bundle: dict,
    cfg: dict,
) -> list[dict]:
    base = C.assign_observables(observables, development_bundle, cfg)
    tau = float(calibrated_bundle["selected_tau"])
    fixed = str(calibrated_bundle["fixed_action"])
    output = []
    for row in base:
        active = (
            row["candidate_action"] != fixed
            and not bool(row["forced_fallback"])
            and float(row["score"]) > tau
        )
        output.append({
            **row,
            "partition": "LOCKED_EVALUATION",
            "selected_tau": tau,
            "activation_operator": "SCORE_STRICTLY_GREATER_THAN_TAU",
            "active": bool(active),
            "selected_action": row["candidate_action"] if active else fixed,
            "fallback": not active,
            "threshold_not_applied_at_assignment": False,
            "locked_outcome_used_for_assignment": False,
        })
    if len(output) != 254:
        raise D.HTE03DevelopmentError("locked assignment count drift")
    return output


def write_assignment_freeze(
    output_dir: Path,
    assignments: list[dict],
    calibrated_bundle: dict,
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    path = raw / "locked_policy_assignment_preoutcome.csv"
    D.write_csv(path, assignments)
    summary = {
        "schema": "OPAL_HTE04_CTRP_ASSIGNMENT_SUMMARY_V1",
        "n_locked_families": len(assignments),
        "fixed_action": calibrated_bundle["fixed_action"],
        "selected_tau": calibrated_bundle["selected_tau"],
        "active_count": sum(bool(row["active"]) for row in assignments),
        "fallback_count": sum(bool(row["fallback"]) for row in assignments),
        "selected_action_counts": dict(Counter(
            str(row["selected_action"]) for row in assignments
        )),
        "locked_evaluation_outcomes_accessed": False,
    }
    D.write_json(reports / "assignment_summary.json", summary)
    seal = {
        "schema": "OPAL_HTE04_CTRP_PREOUTCOME_ASSIGNMENT_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed_unix_ns": time.time_ns(),
        "status": "HTE04_LOCKED_ASSIGNMENTS_FROZEN_BEFORE_OUTCOME_ACCESS",
        "assignment_sha256": D.sha256_file(path),
        "assignment_rows": len(assignments),
        "family_index_sha256": D.sha256_obj(
            [row["family_id"] for row in assignments]
        ),
        "decision_input_index_sha256": D.sha256_obj(
            [row["decision_input_sha256"] for row in assignments]
        ),
        "development_bundle_sha256": D.sha256_file(C.DEV_BUNDLE),
        "calibrated_bundle_sha256": D.sha256_file(CAL_BUNDLE),
        "calibration_freeze_sha256": D.sha256_file(CAL_FREEZE),
        "selected_tau": calibrated_bundle["selected_tau"],
        "activation_operator": "SCORE_STRICTLY_GREATER_THAN_TAU",
        "locked_evaluation_outcomes_accessed_at_seal": False,
    }
    D.write_json(reports / "preoutcome_assignment_seal.json", seal)
    manifest = {
        "schema": "OPAL_HTE04_CTRP_ASSIGNMENT_MANIFEST_V1",
        "run_role": ASSIGNMENT_ROLE,
        "formal_outcome_claim_evaluated": False,
        "outcome_partitions_accessed": [],
        "locked_evaluation_outcomes_accessed": False,
        "assignment_sha256": seal["assignment_sha256"],
        "assignment_sealed_unix_ns": seal["sealed_unix_ns"],
        "n_locked_families": len(assignments),
        "source_mapping": "BROAD_REFERENCE_NORMALIZED_AUC_COMMIT_C86E648B",
    }
    D.write_json(reports / "manifest.json", manifest)
    return {"seal": seal, "summary": summary, "manifest": manifest}


def load_locked_auc(
    normalized_path: Path,
    locked_families: set[str],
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
        expected = [
            "area_under_curve", "ec50_log2_umol", "pred_pv_high_conc",
            "master_cpd_id", "experiment_id", "master_ccl_id", "growth_mode_id",
        ]
        if header != expected:
            raise D.HTE03DevelopmentError("normalized AUC source schema drift")
        for raw in handle:
            counts["normalized_auc_rows_streamed"] += 1
            fields = raw.rstrip(b"\r\n").split(b"\t")
            if len(fields) != len(header):
                raise D.HTE03DevelopmentError("normalized AUC row width drift")
            compound = fields[3].decode("utf-8")
            family = fields[5].decode("utf-8")
            if family not in locked_families or compound not in panel:
                counts["rows_rejected_before_auc_decode"] += 1
                continue
            try:
                auc = float(fields[0].decode("ascii"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise D.HTE03DevelopmentError(
                    f"invalid locked AUC: {family}/{compound}"
                ) from exc
            if not math.isfinite(auc):
                raise D.HTE03DevelopmentError(
                    f"non-finite locked AUC: {family}/{compound}"
                )
            key = (family, compound)
            values[key].append(auc)
            row_hashes[key].append(hashlib.sha256(raw).hexdigest())
            counts["semantic_normalized_auc_values_parsed"] += 1
    expected_keys = {
        (family, compound)
        for family in locked_families for compound in panel_ids
    }
    if set(values) != expected_keys:
        raise D.HTE03DevelopmentError(
            "LOCKED_EVALUATION normalized-AUC panel support is incomplete"
        )
    rows = []
    for family, compound in sorted(expected_keys):
        auc = float(np.median(values[(family, compound)]))
        rows.append({
            "family_id": family,
            "partition": "LOCKED_EVALUATION",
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
        "locked_families_requested": len(locked_families),
        "panel_compounds_requested": len(panel_ids),
        "aggregated_family_compound_rows": len(rows),
        "semantic_partitions_parsed": ["LOCKED_EVALUATION"],
        "development_auc_values_parsed": 0,
        "calibration_auc_values_parsed": 0,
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


def cp_interval(
    k: int, n: int, alpha: float = 0.05
) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def paired_t_bounds(values: np.ndarray, alpha: float) -> dict:
    values = np.asarray(values, dtype=float)
    n = int(values.size)
    mean = float(values.mean()) if n else math.nan
    if n < 2:
        return {
            "n": n, "mean": mean, "sd": math.nan, "se": math.nan,
            "lower": math.nan, "upper": math.nan,
        }
    sd = float(values.std(ddof=1))
    se = sd / math.sqrt(n)
    critical = float(t.ppf(1.0 - alpha, n - 1))
    if se == 0.0:
        lower = upper = mean
    else:
        lower = mean - critical * se
        upper = mean + critical * se
    return {
        "n": n, "mean": mean, "sd": sd, "se": se,
        "critical": critical, "lower": lower, "upper": upper,
    }


def evaluate_locked(
    assignments: list[dict],
    auc_rows: pd.DataFrame,
    development_bundle: dict,
    cfg: dict,
) -> dict:
    families = [str(row["family_id"]) for row in assignments]
    panel_ids = [
        str(row["master_cpd_id"]) for row in development_bundle["panel"]
    ]
    efficacy_table = auc_rows.pivot(
        index="family_id", columns="master_cpd_id", values="efficacy"
    ).reindex(index=families, columns=panel_ids)
    if efficacy_table.isna().any().any():
        raise D.HTE03DevelopmentError("locked efficacy matrix is incomplete")
    efficacy = efficacy_table.to_numpy(dtype=float)
    panel_index = {compound: index for index, compound in enumerate(panel_ids)}
    fixed = str(development_bundle["fixed_action"])
    fixed_index = D.ACTION_ORDER.index(fixed)
    g0 = float(cfg["truth_strata"]["g0"])
    g1 = float(cfg["truth_strata"]["g1"])
    lambdas = [float(cfg["value_contract"]["lambda_reference"])] + [
        float(value) for value in cfg["value_contract"]["lambda_sensitivity"]
        if float(value) != float(cfg["value_contract"]["lambda_reference"])
    ]
    scale_rows = []
    primary_rows = []
    tolerance = 1e-12
    for lambda_value in lambdas:
        label = "PRIMARY" if lambda_value == float(
            cfg["value_contract"]["lambda_reference"]
        ) else "DESCRIPTIVE_SENSITIVITY"
        for index, assignment in enumerate(assignments):
            ranking = [
                panel_index[value]
                for value in assignment["ranked_compound_ids"].split("|")
            ]
            values = []
            for action in D.ACTION_ORDER:
                slots = D.ACTION_SLOTS[action]
                best = float(np.max(efficacy[index, ranking[:slots]]))
                values.append(best - lambda_value * (slots - 1))
            oracle_index = max(
                range(len(D.ACTION_ORDER)),
                key=lambda item: (
                    values[item], -D.ACTION_SLOTS[D.ACTION_ORDER[item]]
                ),
            )
            selected = str(assignment["selected_action"])
            selected_index = D.ACTION_ORDER.index(selected)
            headroom = float(values[oracle_index] - values[fixed_index])
            if headroom <= g0 + tolerance:
                stratum = "NULL"
            elif headroom >= g1 - tolerance:
                stratum = "POSITIVE"
            else:
                stratum = "AMBIGUOUS"
            row = {
                "family_id": families[index],
                "partition": "LOCKED_EVALUATION",
                "cost_scale": label,
                "lambda": lambda_value,
                "fixed_action": fixed,
                "candidate_action": assignment["candidate_action"],
                "selected_action": selected,
                "active": as_bool(assignment["active"]),
                "fallback": as_bool(assignment["fallback"]),
                "truth_stratum_evaluation_only": stratum,
                "oracle_action_evaluation_only": D.ACTION_ORDER[oracle_index],
                "fixed_measured_value": float(values[fixed_index]),
                "selected_measured_value": float(values[selected_index]),
                "oracle_measured_value": float(values[oracle_index]),
                "paired_gain_vs_fixed": float(
                    values[selected_index] - values[fixed_index]
                ),
                "oracle_headroom": headroom,
                "exact_counterfactual_measured_lookup": True,
            }
            scale_rows.append(row)
            if label == "PRIMARY":
                primary_rows.append(row)
    if len(primary_rows) != len(assignments):
        raise D.HTE03DevelopmentError("primary locked evaluation count drift")

    truth = [row["truth_stratum_evaluation_only"] for row in primary_rows]
    null_rows = [row for row in primary_rows if row["truth_stratum_evaluation_only"] == "NULL"]
    positive_rows = [
        row for row in primary_rows
        if row["truth_stratum_evaluation_only"] == "POSITIVE"
    ]
    false_activations = sum(bool(row["active"]) for row in null_rows)
    positive_activations = sum(bool(row["active"]) for row in positive_rows)
    risk_alpha = float(cfg["locked_evaluation"]["risk_claim_alpha"])
    value_alpha = float(cfg["locked_evaluation"]["paired_value_claim_alpha"])
    risk_ucb = cp_upper(false_activations, len(null_rows), risk_alpha)
    minimum_null = int(cfg["calibration"]["minimum_null_families"])
    risk_supported = (
        len(null_rows) >= minimum_null
        and math.isfinite(risk_ucb)
        and risk_ucb <= float(cfg["calibration"]["risk_target"])
    )
    gains = np.asarray(
        [float(row["paired_gain_vs_fixed"]) for row in primary_rows],
        dtype=float,
    )
    paired = paired_t_bounds(gains, value_alpha)
    value_supported = bool(paired["lower"] > 0.0)
    significant_adverse = bool(paired["upper"] < 0.0)
    if significant_adverse:
        primary_status = "FAIL_SIGNIFICANT_ADVERSE_PAIRED_VALUE"
    elif risk_supported and value_supported:
        primary_status = "SUPPORTED"
    elif not risk_supported:
        primary_status = "NOT_SUPPORTED_NULL_RISK"
    else:
        primary_status = "NOT_SUPPORTED_VALUE_LOWER_BOUND"

    summaries = []
    for lambda_value in lambdas:
        rows = [row for row in scale_rows if row["lambda"] == lambda_value]
        for stratum in ["ALL", "NULL", "AMBIGUOUS", "POSITIVE"]:
            subset = rows if stratum == "ALL" else [
                row for row in rows
                if row["truth_stratum_evaluation_only"] == stratum
            ]
            n = len(subset)
            active = sum(bool(row["active"]) for row in subset)
            fallback = sum(bool(row["fallback"]) for row in subset)
            headroom = float(np.mean([
                float(row["oracle_headroom"]) for row in subset
            ])) if n else None
            mean_gain = float(np.mean([
                float(row["paired_gain_vs_fixed"]) for row in subset
            ])) if n else None
            active_lo, active_hi = cp_interval(active, n)
            summaries.append({
                "cost_scale": (
                    "PRIMARY" if lambda_value == float(
                        cfg["value_contract"]["lambda_reference"]
                    ) else "DESCRIPTIVE_SENSITIVITY"
                ),
                "lambda": lambda_value,
                "truth_stratum": stratum,
                "n_families": n,
                "active_count": active,
                "active_rate": active / n if n else None,
                "active_rate_ci_lo": active_lo,
                "active_rate_ci_hi": active_hi,
                "fallback_count": fallback,
                "fallback_rate": fallback / n if n else None,
                "mean_paired_gain_vs_fixed": mean_gain,
                "mean_oracle_headroom": headroom,
                "recovered_fraction": (
                    mean_gain / headroom
                    if n and headroom is not None and headroom > 0 else None
                ),
                "recovered_fraction_status": (
                    "DEFINED_POSITIVE_HEADROOM"
                    if n and headroom is not None and headroom > 0
                    else "NOT_DEFINED_NONPOSITIVE_OR_EMPTY_HEADROOM"
                ),
            })
    pos_lo, pos_hi = cp_interval(positive_activations, len(positive_rows))
    summary = {
        "schema": "OPAL_HTE04_CTRP_LOCKED_EVALUATION_SUMMARY_V1",
        "primary_status": primary_status,
        "binding_claim": (
            "NULL_RISK_CONTROL_AND_POSITIVE_PAIRED_VALUE_LOWER_BOUND"
        ),
        "n_locked_families": len(primary_rows),
        "truth_counts": dict(Counter(truth)),
        "fixed_action": fixed,
        "selected_tau": float(assignments[0]["selected_tau"]),
        "active_count": sum(bool(row["active"]) for row in primary_rows),
        "fallback_count": sum(bool(row["fallback"]) for row in primary_rows),
        "selected_action_counts": dict(Counter(
            str(row["selected_action"]) for row in primary_rows
        )),
        "null_risk": {
            "n_null": len(null_rows),
            "false_activations": false_activations,
            "point": false_activations / len(null_rows) if null_rows else None,
            "exact_cp_upper_alpha": risk_alpha,
            "exact_cp_upper": risk_ucb,
            "risk_target": float(cfg["calibration"]["risk_target"]),
            "minimum_null": minimum_null,
            "supported": risk_supported,
        },
        "paired_value": {
            **paired,
            "one_sided_alpha": value_alpha,
            "lower_bound_strictly_positive": value_supported,
            "significant_adverse": significant_adverse,
        },
        "positive_sensitivity_estimation_only": {
            "n_positive": len(positive_rows),
            "active": positive_activations,
            "point": (
                positive_activations / len(positive_rows)
                if positive_rows else None
            ),
            "exact_95_ci_lo": pos_lo,
            "exact_95_ci_hi": pos_hi,
            "binding_threshold": None,
        },
        "offline_exact_counterfactual_measured_outcomes": True,
        "online_deployment_claim": False,
        "facility_economics_claim": False,
    }
    return {
        "scale_rows": scale_rows,
        "primary_rows": primary_rows,
        "summary_rows": summaries,
        "summary": summary,
    }


def write_evaluation_output(
    output_dir: Path,
    assignments: list[dict],
    auc_rows: pd.DataFrame,
    isolation: dict,
    evaluation: dict,
    assignment_seal: dict,
    outcome_join_started_ns: int,
    source_sha256: str,
    role: str,
) -> dict:
    raw = output_dir / "raw"
    reports = output_dir / "reports"
    raw.mkdir(parents=True, exist_ok=False)
    reports.mkdir(parents=True, exist_ok=False)
    D.write_csv(raw / "locked_policy_assignment_frozen.csv", assignments)
    D.write_csv(raw / "locked_response_outcomes.csv", auc_rows.to_dict("records"))
    D.write_csv(raw / "locked_family_primary_evaluation.csv", evaluation["primary_rows"])
    D.write_csv(raw / "locked_cost_scale_evaluation.csv", evaluation["scale_rows"])
    D.write_csv(raw / "locked_summary_by_stratum.csv", evaluation["summary_rows"])
    D.write_json(reports / "outcome_isolation_audit.json", isolation)
    D.write_json(reports / "locked_evaluation_summary.json", evaluation["summary"])
    manifest = {
        "schema": "OPAL_HTE04_CTRP_LOCKED_EVALUATION_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_role": role,
        "formal_evidence_eligible": role == EVALUATION_ROLE,
        "one_time_locked_evaluation": role == EVALUATION_ROLE,
        "outcome_partitions_accessed": ["LOCKED_EVALUATION"],
        "development_outcomes_accessed_in_this_run": False,
        "calibration_outcomes_accessed_in_this_run": False,
        "locked_evaluation_outcomes_accessed": True,
        "assignment_sealed_before_outcome_join": (
            int(assignment_seal["sealed_unix_ns"]) < int(outcome_join_started_ns)
        ),
        "assignment_sha256": assignment_seal["assignment_sha256"],
        "assignment_sealed_unix_ns": assignment_seal["sealed_unix_ns"],
        "outcome_join_started_unix_ns": outcome_join_started_ns,
        "n_locked_families": len(assignments),
        "normalized_auc_source_sha256": source_sha256,
        "calibration_freeze_sha256": D.sha256_file(CAL_FREEZE),
        "calibrated_bundle_sha256": D.sha256_file(CAL_BUNDLE),
        "primary_status": evaluation["summary"]["primary_status"],
    }
    D.write_json(reports / "manifest.json", manifest)
    return manifest


def make_synthetic_locked_source(
    path: Path,
    family_ids: list[str],
    panel_ids: list[str],
) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([
            "area_under_curve", "ec50_log2_umol", "pred_pv_high_conc",
            "master_cpd_id", "experiment_id", "master_ccl_id", "growth_mode_id",
        ])
        for index, family in enumerate(family_ids):
            base = 0.45 + 0.01 * math.sin(index)
            for compound in panel_ids:
                writer.writerow([
                    base, "0", "0", compound, f"SYN_{family}", family, "0"
                ])
        for compound in panel_ids:
            writer.writerow([
                "CALIBRATION_SENTINEL", "0", "0", compound,
                "SYN_CAL", "CALIBRATION_SENTINEL_FAMILY", "0",
            ])
