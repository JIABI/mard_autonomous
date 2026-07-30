#!/usr/bin/env python3
"""Evaluate the sealed HTE11 v2 assignments on official GDSC2 AUC."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v1.json"
CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v2.json"
PROTOCOL = ROOT / "protocol/OPAL_HTE11_GDSC2_EXTERNAL_LOCK_PROTOCOL_V2.md"
ASSIGNMENT_DIR = ROOT / "outputs/opal_hte11_gdsc2_preoutcome_assignment_v2"
ASSIGNMENTS = ASSIGNMENT_DIR / "gdsc2_preoutcome_assignments_v2.csv"
ASSIGNMENT_SEAL = ASSIGNMENT_DIR / "assignment_seal.json"
MODEL = ASSIGNMENT_DIR / "hte11_v2_full_refit_gate.joblib"
PLAN_SEAL = ASSIGNMENT_DIR / "evaluation_plan_seal.json"
OUTCOME = (
    ROOT
    / "external_data/hte/HTE11_GDSC2_LOCK/raw_outcome/"
    "GDSC2_fitted_dose_response_27Oct23.xlsx"
)
OUTPUT = ROOT / "outputs/opal_hte11_gdsc2_external_lock_evaluation_v2"
REPORT = ROOT / "reports/opal_hte11_gdsc2_external_lock_evaluation_v2"


class HTE11EvaluationError(RuntimeError):
    """Fail-closed HTE11 evaluation error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=json_default) + "\n"
    )


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value)!r}")


def canonical(column: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(column).upper()).strip("_")


def load_chain() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    if not OUTCOME.is_file():
        raise HTE11EvaluationError(f"reserved outcome is missing: {OUTCOME}")
    cfg = json.loads(CONFIG.read_text())
    base = json.loads(BASE_CONFIG.read_text())
    seal = json.loads(ASSIGNMENT_SEAL.read_text())
    plan = json.loads(PLAN_SEAL.read_text())
    assignments = pd.read_csv(ASSIGNMENTS, keep_default_na=False)
    expected = seal["hashes"]
    observed = {
        "config": sha256_file(CONFIG),
        "protocol": sha256_file(PROTOCOL),
        "implementation": sha256_file(
            ROOT / "analysis/prepare_hte11_gdsc2_external_lock_v2.py"
        ),
        "assignments": sha256_file(ASSIGNMENTS),
        "budget_ledger": sha256_file(
            ASSIGNMENT_DIR / "development_budget_ledger.csv"
        ),
        "oof_predictions": sha256_file(
            ASSIGNMENT_DIR / "prism16_oof_gate_predictions.csv"
        ),
        "full_refit_model": sha256_file(MODEL),
    }
    if observed != expected:
        raise HTE11EvaluationError("v2 assignment seal hash chain failed")
    if (
        plan["evaluation_implementation_sha256"]
        != sha256_file(Path(__file__).resolve())
        or plan["assignment_seal_sha256"] != sha256_file(ASSIGNMENT_SEAL)
        or plan["outcome_file_present_at_plan_seal"]
        or plan["outcome_body_rows_read_at_plan_seal"] != 0
        or seal["gdsc2_outcome_file_present_at_seal"]
        or seal["gdsc2_outcome_body_rows_read"] != 0
        or seal["gdsc2_outcome_values_used"]
        or len(assignments) != int(seal["n_assignments"])
        or int(assignments["v2_active"].astype(str).str.lower().eq("true").sum())
        != int(seal["chosen_activation_budget"])
        or assignments["outcome_values_used"]
        .astype(str)
        .str.lower()
        .ne("false")
        .any()
    ):
        raise HTE11EvaluationError("pre-outcome governance chain failed")
    return cfg, base, assignments


def locate_data_sheet() -> tuple[str, dict[str, str]]:
    workbook = pd.ExcelFile(OUTCOME)
    aliases = {
        "model_id": ("SANGER_MODEL_ID", "SANGER_MODELID"),
        "drug_id": ("DRUG_ID",),
        "auc": ("AUC",),
        "drug_name": ("DRUG_NAME",),
        "cell_line_name": ("CELL_LINE_NAME",),
    }
    for sheet in workbook.sheet_names:
        header = pd.read_excel(OUTCOME, sheet_name=sheet, nrows=0)
        lookup = {canonical(column): str(column) for column in header.columns}
        resolved: dict[str, str] = {}
        for field, candidates in aliases.items():
            match = next((lookup[item] for item in candidates if item in lookup), None)
            if match is not None:
                resolved[field] = match
        if all(field in resolved for field in ("model_id", "drug_id", "auc")):
            return str(sheet), resolved
    raise HTE11EvaluationError(
        "no worksheet has SANGER_MODEL_ID, DRUG_ID and AUC"
    )


def read_selected_outcomes(
    assignments: pd.DataFrame, base: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    sheet, columns = locate_data_sheet()
    usecols = list(dict.fromkeys(columns.values()))
    data = pd.read_excel(OUTCOME, sheet_name=sheet, usecols=usecols)
    data = data.rename(
        columns={source: destination for destination, source in columns.items()}
    )
    data["model_id"] = data["model_id"].fillna("").astype(str).str.strip()
    data["drug_id"] = pd.to_numeric(data["drug_id"], errors="coerce")
    data["auc"] = pd.to_numeric(data["auc"], errors="coerce")
    model_ids = set(assignments["model_id"].astype(str))
    panel = base["transport_panel"]["compounds"]
    drug_ids = {int(item["gdsc_drug_id"]) for item in panel}
    selected = data.loc[
        data["model_id"].isin(model_ids) & data["drug_id"].isin(drug_ids)
    ].copy()
    selected = selected.loc[np.isfinite(selected["auc"])].copy()
    selected["drug_id"] = selected["drug_id"].astype(int)
    if selected.duplicated(["model_id", "drug_id"]).any():
        duplicates = selected.loc[
            selected.duplicated(["model_id", "drug_id"], keep=False),
            ["model_id", "drug_id"],
        ]
        raise HTE11EvaluationError(
            "duplicate model/drug outcome rows: "
            + duplicates.head(10).to_dict("records").__repr__()
        )
    observed_drugs = set(selected["drug_id"].unique())
    missing_drugs = sorted(drug_ids - observed_drugs)
    if missing_drugs:
        raise HTE11EvaluationError(
            f"frozen GDSC2 drug IDs absent from outcome: {missing_drugs}"
        )
    id_to_key = {
        int(item["gdsc_drug_id"]): str(item["compound_key"])
        for item in panel
    }
    selected["compound_key"] = selected["drug_id"].map(id_to_key)
    panel_order = [str(item["compound_key"]) for item in panel]
    matrix = selected.pivot(
        index="model_id", columns="compound_key", values="auc"
    ).reindex(
        index=assignments["model_id"].astype(str),
        columns=panel_order,
    )
    matrix.index.name = "model_id"
    audit = {
        "worksheet": sheet,
        "resolved_columns": columns,
        "workbook_rows_read": len(data),
        "selected_finite_rows": len(selected),
        "n_registered_models": len(assignments),
        "n_models_with_any_selected_outcome": int(
            matrix.notna().any(axis=1).sum()
        ),
        "n_panel_drugs": len(panel_order),
        "finite_outcomes_per_model_quantiles": {
            str(key): float(value)
            for key, value in matrix.notna()
            .sum(axis=1)
            .quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
            .items()
        },
    }
    return matrix, audit, selected


def actual_values(
    outcomes: pd.DataFrame,
    assignments: pd.DataFrame,
    base: dict[str, Any],
) -> pd.DataFrame:
    panel = base["transport_panel"]
    values = outcomes.to_numpy(dtype=float)
    finite_count = np.isfinite(values).sum(axis=1)
    with np.errstate(all="ignore"):
        medians = np.nanmedian(values, axis=1)
        q75 = np.nanpercentile(values, 75, axis=1)
        q25 = np.nanpercentile(values, 25, axis=1)
    iqr = q75 - q25
    valid = (
        (finite_count >= int(panel["minimum_finite_outcomes"]))
        & np.isfinite(medians)
        & np.isfinite(iqr)
        & (iqr > float(panel["within_cell_iqr_floor"]))
    )
    efficacy = (medians[:, None] - values) / iqr[:, None]
    efficacy[~valid] = np.nan
    assignment_index = assignments.set_index("model_id").reindex(outcomes.index)
    ranking = assignment_index[
        [f"rank_{rank}_index" for rank in range(1, 5)]
    ].to_numpy(dtype=int)
    top4 = np.take_along_axis(efficacy, ranking, axis=1)
    valid &= np.isfinite(top4).all(axis=1)
    action_values = np.full((len(outcomes), 3), np.nan, dtype=float)
    lam = float(panel["lambda_after_scaling"])
    for column, count in enumerate((1, 2, 4)):
        chosen = np.take_along_axis(
            efficacy[valid], ranking[valid, :count], axis=1
        )
        action_values[valid, column] = (
            np.nanmax(chosen, axis=1) - lam * (count - 1)
        )
    headroom = np.nanmax(action_values, axis=1) - action_values[:, 1]
    truth = np.where(
        headroom <= float(panel["g0_after_scaling"]) + 1e-12,
        "NULL",
        np.where(
            headroom >= float(panel["g1_after_scaling"]) - 1e-12,
            "POSITIVE",
            "AMBIGUOUS",
        ),
    )
    actual = assignment_index.reset_index()
    actual["n_finite_panel_outcomes"] = finite_count
    actual["within_cell_auc_median"] = medians
    actual["within_cell_auc_iqr"] = iqr
    actual["evaluable"] = valid
    actual["measured_value_K1"] = action_values[:, 0]
    actual["measured_value_K2"] = action_values[:, 1]
    actual["measured_value_K4"] = action_values[:, 2]
    actual["gain_K4_vs_K2"] = action_values[:, 2] - action_values[:, 1]
    actual["oracle_headroom_evaluation_only"] = headroom
    actual["truth_stratum_evaluation_only"] = truth
    return actual.loc[valid].reset_index(drop=True)


def cp_upper(x: int, n: int, confidence: float) -> float:
    if n <= 0 or x >= n:
        return 1.0
    return float(beta_distribution.ppf(confidence, x + 1, n - x))


def mean_lcb(values: np.ndarray, confidence: float) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("-inf")
    sd = float(values.std(ddof=1))
    if sd == 0.0:
        return float(values.mean())
    return float(
        values.mean()
        - student_t.ppf(confidence, len(values) - 1)
        * sd
        / math.sqrt(len(values))
    )


def summarize_policy(
    actual: pd.DataFrame,
    active: np.ndarray,
    name: str,
    cfg: dict[str, Any],
    base: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    active = np.asarray(active, dtype=bool)
    truth = actual["truth_stratum_evaluation_only"].astype(str).to_numpy()
    gains = actual["gain_K4_vs_K2"].to_numpy(dtype=float)
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    complete = actual["complete_ccle_omics"].astype(bool).to_numpy()
    false = int((active & null).sum())
    positive_active = int((active & positive).sum())
    executed = np.where(active, gains, 0.0)
    contract = cfg["external_contract"]
    risk_ucb = cp_upper(
        false,
        int(null.sum()),
        float(contract["false_activation_confidence"]),
    )
    complete_null = null & complete
    complete_false = int((active & complete_null).sum())
    complete_risk_ucb = cp_upper(
        complete_false,
        int(complete_null.sum()),
        float(contract["false_activation_confidence"]),
    )
    value_lcb = mean_lcb(
        executed, float(contract["executed_value_confidence"])
    )
    coverage = float(active.mean())
    sensitivity = (
        positive_active / int(positive.sum()) if positive.sum() else 0.0
    )
    incremental_cost = (
        float(base["transport_panel"]["lambda_after_scaling"]) * 2.0
    )
    minimal = bool(
        risk_ucb <= float(contract["false_activation_target"])
        and int(active.sum()) >= int(contract["minimum_activation_count"])
        and coverage >= float(contract["minimum_activation_coverage"])
        and positive_active >= 1
        and float(executed.mean()) > 0.0
        and value_lcb > 0.0
    )
    strict = bool(
        minimal
        and sensitivity
        >= float(contract["minimum_positive_sensitivity_strict"])
    )
    summary = {
        "policy": name,
        "n_evaluable": len(actual),
        "truth_counts": {
            "NULL": int(null.sum()),
            "AMBIGUOUS": int(ambiguous.sum()),
            "POSITIVE": int(positive.sum()),
        },
        "n_active": int(active.sum()),
        "activation_coverage": coverage,
        "fallback_frequency": float(1.0 - coverage),
        "false_activations": false,
        "false_activation_rate": (
            false / int(null.sum()) if null.sum() else math.nan
        ),
        "false_activation_ucb_99_5": risk_ucb,
        "complete_case_n_null": int(complete_null.sum()),
        "complete_case_false_activations": complete_false,
        "complete_case_false_activation_ucb_99_5": complete_risk_ucb,
        "positive_activations": positive_active,
        "positive_sensitivity": sensitivity,
        "ambiguous_activations": int((active & ambiguous).sum()),
        "mean_executed_gain": float(executed.mean()),
        "executed_gain_lcb_97_5": value_lcb,
        "activated_mean_gain": (
            float(gains[active].mean()) if active.any() else math.nan
        ),
        "harmful_activations": int((active & (gains < 0)).sum()),
        "incremental_information_cost_total": float(
            incremental_cost * active.sum()
        ),
        "incremental_information_cost_per_evaluable": float(
            incremental_cost * active.mean()
        ),
        "minimal_joint_contract_met": minimal,
        "strict_joint_contract_met": strict,
    }
    rows = actual[
        [
            "model_id",
            "depmap_id",
            "truth_stratum_evaluation_only",
            "gain_K4_vs_K2",
            "measured_value_K2",
            "measured_value_K4",
            "complete_ccle_omics",
        ]
    ].copy()
    rows["policy"] = name
    rows["active"] = active
    rows["selected_action"] = np.where(active, "K4", "K2")
    rows["executed_gain_vs_K2"] = executed
    rows["fallback"] = ~active
    return summary, rows


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        print("refusing to overwrite versioned HTE11 evaluation", file=sys.stderr)
        return 1
    cfg, base, assignments = load_chain()
    outcomes, outcome_audit, selected = read_selected_outcomes(
        assignments, base
    )
    actual = actual_values(outcomes, assignments, base)
    if actual.empty:
        raise HTE11EvaluationError("no evaluable locked GDSC2 units")

    policy_flags: dict[str, np.ndarray] = {
        "always_K2": np.zeros(len(actual), dtype=bool),
        "always_K4": np.ones(len(actual), dtype=bool),
        "v1_simple_uncertainty_gate": actual[
            "simple_uncertainty_gate_active"
        ].astype(bool).to_numpy(),
        "v1_evsi_expected_net_benefit": actual[
            "evsi_expected_net_benefit_active"
        ].astype(bool).to_numpy(),
        "v1_ltt_crc_risk_gate": actual[
            "ltt_crc_risk_gate_active"
        ].astype(bool).to_numpy(),
        "v1_full_intersection": actual[
            "opal_full_pipeline_active"
        ].astype(bool).to_numpy(),
        "opal_hte11_v2_risk_budgeted": actual["v2_active"]
        .astype(bool)
        .to_numpy(),
    }
    for budget in (5, 7, 10, 12, 16):
        rank = pd.to_numeric(actual["v2_risk_budget_rank"], errors="coerce")
        policy_flags[f"descriptive_top_{budget}_budget"] = (
            rank.le(budget).fillna(False).to_numpy()
        )
    summaries: dict[str, Any] = {}
    row_tables = []
    for name, active in policy_flags.items():
        summary, rows = summarize_policy(actual, active, name, cfg, base)
        summaries[name] = summary
        row_tables.append(rows)
    result = {
        "schema": "OPAL_HTE11_GDSC2_EXTERNAL_LOCK_RESULTS_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "ONE_SHOT_PUBLIC_ARCHIVE_INDEPENDENT_CELL_LINE_AND_CROSS_ASSAY_EXTERNAL_LOCK"
        ),
        "selected_policy": summaries["opal_hte11_v2_risk_budgeted"],
        "comparators": {
            key: value
            for key, value in summaries.items()
            if key != "opal_hte11_v2_risk_budgeted"
        },
        "outcome_audit": outcome_audit,
    }

    OUTPUT.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    outcomes.reset_index().to_csv(
        OUTPUT / "resolved_gdsc2_auc_matrix.csv", index=False
    )
    selected.to_csv(OUTPUT / "resolved_gdsc2_selected_long_rows.csv", index=False)
    actual.to_csv(OUTPUT / "gdsc2_actual_values.csv", index=False)
    pd.concat(row_tables, ignore_index=True).to_csv(
        OUTPUT / "all_policy_rows.csv", index=False
    )
    pd.DataFrame(summaries.values()).to_csv(
        OUTPUT / "policy_summary_table.csv", index=False
    )
    write_json(OUTPUT / "results_summary.json", result)
    manifest = {
        "schema": "OPAL_HTE11_GDSC2_EXTERNAL_LOCK_EVALUATION_MANIFEST_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outcome": {
            "path": str(OUTCOME.relative_to(ROOT)),
            "sha256": sha256_file(OUTCOME),
            "size_bytes": OUTCOME.stat().st_size,
        },
        "input_hashes": {
            "base_config": sha256_file(BASE_CONFIG),
            "config": sha256_file(CONFIG),
            "protocol": sha256_file(PROTOCOL),
            "assignments": sha256_file(ASSIGNMENTS),
            "assignment_seal": sha256_file(ASSIGNMENT_SEAL),
            "evaluation_plan_seal": sha256_file(PLAN_SEAL),
        },
        "output_hashes": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT.iterdir())
            if path.is_file()
        },
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
    }
    write_json(OUTPUT / "evaluation_manifest.json", manifest)
    selected_summary = summaries["opal_hte11_v2_risk_budgeted"]
    interpretation = f"""# HTE11 GDSC2 external-lock result

The sealed v2 policy was evaluated once on official GDSC2 AUC. Among
{selected_summary['n_evaluable']} evaluable unseen cell lines, the truth
strata were {selected_summary['truth_counts']['POSITIVE']} POSITIVE,
{selected_summary['truth_counts']['AMBIGUOUS']} AMBIGUOUS and
{selected_summary['truth_counts']['NULL']} NULL.

The policy activated {selected_summary['n_active']} rows, recovered
{selected_summary['positive_activations']} POSITIVE rows
({selected_summary['positive_sensitivity']:.3%} sensitivity), and produced
{selected_summary['false_activations']} false activations. The one-sided 99.5%
false-activation upper bound was
{selected_summary['false_activation_ucb_99_5']:.6f}. Mean executed gain was
{selected_summary['mean_executed_gain']:.6g}, with one-sided 97.5% LCB
{selected_summary['executed_gain_lcb_97_5']:.6g}.

Minimal joint contract:
{selected_summary['minimal_joint_contract_met']}. Strict joint contract:
{selected_summary['strict_joint_contract_met']}.
"""
    (REPORT / "RESULTS_INTERPRETATION.md").write_text(interpretation)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
