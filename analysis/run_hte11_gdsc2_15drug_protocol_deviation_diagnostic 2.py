#!/usr/bin/env python3
"""Post-opening 15-drug diagnostic after the sealed GDSC2 lock failed.

This analysis is not confirmatory. It drops the frozen doxorubicin entry only
after the official workbook showed that the compound is absent, then rebuilds
the PRISM development contract and GDSC2 assignments on the remaining drugs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta as beta_distribution

import prepare_hte11_gdsc2_external_lock as p11
import prepare_hte11_gdsc2_external_lock_v2 as p12
import run_hte10_risk_calibrated_gate_development as h10
import run_hte11_gdsc2_external_lock_evaluation_v2 as evaluation


ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v1.json"
V2_CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v2.json"
V2_ASSIGNMENTS = (
    ROOT
    / "outputs/opal_hte11_gdsc2_preoutcome_assignment_v2/"
    "gdsc2_preoutcome_assignments_v2.csv"
)
FEATURES = (
    ROOT
    / "external_data/hte/HTE11_GDSC2_LOCK/derived/"
    "gdsc2_decision_time_ccle_features_v1.csv"
)
OUTCOME = (
    ROOT
    / "external_data/hte/HTE11_GDSC2_LOCK/raw_outcome/"
    "GDSC2_fitted_dose_response_27Oct23.xlsx"
)
OUTPUT = (
    ROOT
    / "outputs/opal_hte11_gdsc2_15drug_protocol_deviation_diagnostic_v1"
)
REPORT = (
    ROOT
    / "reports/opal_hte11_gdsc2_15drug_protocol_deviation_diagnostic_v1"
)


class DiagnosticError(RuntimeError):
    """Post-opening diagnostic error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=evaluation.json_default)
        + "\n"
    )


def read_outcome_matrix(
    assignments: pd.DataFrame, base15: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sheet, columns = evaluation.locate_data_sheet()
    data = pd.read_excel(
        OUTCOME, sheet_name=sheet, usecols=list(dict.fromkeys(columns.values()))
    ).rename(
        columns={source: destination for destination, source in columns.items()}
    )
    data["model_id"] = data["model_id"].fillna("").astype(str).str.strip()
    data["drug_id"] = pd.to_numeric(data["drug_id"], errors="coerce")
    data["auc"] = pd.to_numeric(data["auc"], errors="coerce")
    panel = base15["transport_panel"]["compounds"]
    drug_ids = {int(item["gdsc_drug_id"]) for item in panel}
    selected = data.loc[
        data["model_id"].isin(set(assignments["model_id"].astype(str)))
        & data["drug_id"].isin(drug_ids)
        & np.isfinite(data["auc"])
    ].copy()
    selected["drug_id"] = selected["drug_id"].astype(int)
    if selected.duplicated(["model_id", "drug_id"]).any():
        raise DiagnosticError("duplicate model/drug rows in diagnostic")
    id_to_key = {
        int(item["gdsc_drug_id"]): str(item["compound_key"])
        for item in panel
    }
    selected["compound_key"] = selected["drug_id"].map(id_to_key)
    keys = [str(item["compound_key"]) for item in panel]
    matrix = selected.pivot(
        index="model_id", columns="compound_key", values="auc"
    ).reindex(index=assignments["model_id"].astype(str), columns=keys)
    matrix.index.name = "model_id"
    audit = {
        "worksheet": sheet,
        "workbook_rows_read": len(data),
        "selected_finite_rows": len(selected),
        "n_drugs": len(keys),
        "finite_outcomes_per_model_quantiles": {
            str(k): float(v)
            for k, v in matrix.notna()
            .sum(axis=1)
            .quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
            .items()
        },
    }
    return matrix, audit


def diagnostic_budget_ledger(
    development: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return the full fixed-budget ledger, falling back if none is eligible."""
    requirements = cfg["gate"]["development_requirements"]
    truth = development["truth"].astype(str).to_numpy()
    gains = pd.to_numeric(
        development["gain_K4_vs_K2"], errors="raise"
    ).to_numpy(dtype=float)
    complete = (
        pd.to_numeric(development["expression_profile_available"]).eq(1)
        & pd.to_numeric(development["mutation_profile_available"]).eq(1)
        & pd.to_numeric(development["copy_number_profile_available"]).eq(1)
    ).to_numpy()
    eligible_indices = np.where(complete)[0]
    ranked_indices = eligible_indices[
        p12.stable_order(predictions.iloc[eligible_indices])
    ]
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    rows = []
    for budget in cfg["gate"]["candidate_activation_budgets"]:
        active = np.zeros(len(development), dtype=bool)
        active[ranked_indices[: int(budget)]] = True
        false = int((active & null).sum())
        positive_active = int((active & positive).sum())
        executed = np.where(active, gains, 0.0)
        risk_ucb = float(
            beta_distribution.ppf(
                float(requirements["false_activation_confidence"]),
                false + 1,
                int(null.sum()) - false,
            )
        )
        value_lcb = p12.mean_lcb(
            executed, float(requirements["executed_value_confidence"])
        )
        row = {
            "activation_budget": int(budget),
            "n_active": int(active.sum()),
            "activation_coverage": float(active.mean()),
            "n_null": int(null.sum()),
            "false_activations": false,
            "false_activation_ucb": risk_ucb,
            "n_positive": int(positive.sum()),
            "positive_activations": positive_active,
            "positive_sensitivity": (
                positive_active / int(positive.sum())
                if positive.sum()
                else 0.0
            ),
            "mean_executed_gain": float(executed.mean()),
            "executed_gain_lcb": value_lcb,
        }
        row["eligible"] = bool(
            risk_ucb <= float(requirements["false_activation_target"])
            and row["n_active"] >= int(requirements["minimum_activation_count"])
            and row["activation_coverage"]
            >= float(requirements["minimum_activation_coverage"])
            and value_lcb > 0.0
            and false
            <= int(
                requirements[
                    "maximum_false_activations_at_design_boundary"
                ]
            )
        )
        rows.append(row)
    ledger = pd.DataFrame(rows)
    eligible = ledger.loc[ledger["eligible"]].copy()
    if eligible.empty:
        return ledger, {
            "activation_budget": 0,
            "eligible": False,
            "fallback_due_to_no_joint_budget": True,
        }
    chosen = (
        eligible.sort_values(
            [
                "positive_sensitivity",
                "executed_gain_lcb",
                "activation_budget",
            ],
            ascending=[False, False, True],
            kind="mergesort",
        )
        .iloc[0]
        .to_dict()
    )
    chosen["fallback_due_to_no_joint_budget"] = False
    return ledger, chosen


def main() -> int:
    if OUTPUT.exists() or REPORT.exists():
        print("refusing to overwrite versioned diagnostic", file=sys.stderr)
        return 1
    if not OUTCOME.is_file():
        raise DiagnosticError("GDSC2 workbook is missing")
    base = json.loads(BASE_CONFIG.read_text())
    cfg = json.loads(V2_CONFIG.read_text())
    base15 = copy.deepcopy(base)
    base15["transport_panel"]["compounds"] = [
        item
        for item in base["transport_panel"]["compounds"]
        if item["compound_key"] != "doxorubicin"
    ]
    if len(base15["transport_panel"]["compounds"]) != 15:
        raise DiagnosticError("15-drug panel construction failed")
    keys = [
        str(item["compound_key"])
        for item in base15["transport_panel"]["compounds"]
    ]
    features = pd.read_csv(FEATURES, keep_default_na=False, low_memory=False)
    response_bundle = joblib.load(
        ROOT / base["development_inputs"]["hte09_response_model"]["path"]
    )
    gdsc_rankings, gdsc_candidates = p11.restricted_predictions(
        features, response_bundle, keys
    )
    gdsc_gate, columns = p11.gate_frame(
        features, gdsc_rankings, gdsc_candidates, keys, None
    )

    prism_registry = pd.read_csv(
        ROOT / "governance/OPAL_HTE09_PRISM_SECONDARY_CELL_REGISTRY_V1.csv",
        dtype=str,
        keep_default_na=False,
    )
    prism_features = (
        pd.read_csv(
            ROOT / base["development_inputs"]["prism_secondary_features"]["path"],
            keep_default_na=False,
            low_memory=False,
        )
        .set_index("depmap_id")
        .reindex(prism_registry["depmap_id"].astype(str))
        .reset_index()
    )
    prism_rankings, prism_candidates = p11.restricted_predictions(
        prism_features, response_bundle, keys
    )
    prism_actual = p11.prism_development_actual(
        prism_features,
        prism_rankings,
        prism_candidates,
        base15,
        keys,
    )
    prism_ids = prism_actual["depmap_id"].astype(str)
    prism_gate, prism_columns = p11.gate_frame(
        prism_features.set_index("depmap_id").reindex(prism_ids).reset_index(),
        prism_rankings.set_index("depmap_id").reindex(prism_ids).reset_index(),
        prism_candidates.set_index("depmap_id").reindex(prism_ids).reset_index(),
        keys,
        prism_actual,
    )
    if columns != prism_columns:
        raise DiagnosticError("PRISM/GDSC feature mismatch")
    h10_cfg = {
        "seed": int(cfg["seed"]),
        "gate": cfg["gate"],
        "cross_fitting": {"outer_folds": int(cfg["gate"]["folds"])},
    }
    oof = h10.crossfit_model(
        prism_gate,
        columns,
        cfg["gate"]["model"],
        h10_cfg,
        folds=int(cfg["gate"]["folds"]),
        seed_offset=33000,
        n_estimators_override=int(cfg["gate"]["model"]["n_estimators"]),
    )
    ledger, chosen = diagnostic_budget_ledger(prism_gate, oof, cfg)
    predictions, model_bundle = p12.fit_full_gate(
        prism_gate, gdsc_gate, columns, cfg
    )
    complete = (
        pd.to_numeric(gdsc_gate["expression_profile_available"]).eq(1)
        & pd.to_numeric(gdsc_gate["mutation_profile_available"]).eq(1)
        & pd.to_numeric(gdsc_gate["copy_number_profile_available"]).eq(1)
    ).to_numpy()
    eligible_indices = np.where(complete)[0]
    order = p12.stable_order(predictions.iloc[eligible_indices])
    ranked_indices = eligible_indices[order]
    active = np.zeros(len(gdsc_gate), dtype=bool)
    budget = int(chosen["activation_budget"])
    if budget > 0:
        active[ranked_indices[:budget]] = True
    predictions["complete_ccle_omics"] = complete
    predictions["diagnostic_budget_rank"] = np.nan
    predictions.loc[
        ranked_indices, "diagnostic_budget_rank"
    ] = np.arange(1, len(ranked_indices) + 1)
    predictions["diagnostic_active"] = active

    registry = pd.read_csv(
        ROOT / cfg["base_lock"]["unseen_registry"]["path"],
        keep_default_na=False,
    )
    drug_ids = {
        str(item["compound_key"]): int(item["gdsc_drug_id"])
        for item in base15["transport_panel"]["compounds"]
    }
    assignments = (
        registry[
            ["registry_order", "model_id", "depmap_id", "model_name", "tissue", "cancer_type"]
        ]
        .merge(gdsc_rankings, on="depmap_id", validate="one_to_one")
        .merge(
            predictions.drop(columns=["row_id"]),
            on="depmap_id",
            validate="one_to_one",
        )
    )
    for rank in range(1, 5):
        assignments[f"rank_{rank}_gdsc_drug_id"] = assignments[
            f"rank_{rank}_compound"
        ].map(drug_ids)
    matrix, outcome_audit = read_outcome_matrix(assignments, base15)
    actual = evaluation.actual_values(matrix, assignments, base15)
    rank = pd.to_numeric(actual["diagnostic_budget_rank"], errors="coerce")
    policies: dict[str, np.ndarray] = {
        "always_K2": np.zeros(len(actual), dtype=bool),
        "always_K4": np.ones(len(actual), dtype=bool),
        "post_opening_15drug_selected_budget": actual[
            "diagnostic_active"
        ].astype(bool).to_numpy(),
    }
    for candidate in (5, 7, 10, 12, 16):
        policies[f"post_opening_15drug_top_{candidate}"] = (
            rank.le(candidate).fillna(False).to_numpy()
        )
    summaries = {}
    policy_rows = []
    for name, flags in policies.items():
        summary, rows = evaluation.summarize_policy(
            actual, flags, name, cfg, base15
        )
        summaries[name] = summary
        policy_rows.append(rows)

    v2_locked = pd.read_csv(V2_ASSIGNMENTS, keep_default_na=False)
    locked_active = v2_locked[
        v2_locked["v2_active"].astype(str).str.lower().eq("true")
    ]
    locked_rank1_doxorubicin = int(
        locked_active["rank_1_compound"].astype(str).eq("doxorubicin").sum()
    )
    failure = {
        "schema": "OPAL_HTE11_GDSC2_LOCK_FAILURE_V2",
        "confirmatory_lock_passed": False,
        "failure_stage": "frozen panel presence check",
        "reason": (
            "Frozen doxorubicin DRUG_ID 1386 is absent from GDSC2; "
            "doxorubicin is absent under every drug ID."
        ),
        "locked_activation_count": len(locked_active),
        "locked_activations_with_doxorubicin_rank1": locked_rank1_doxorubicin,
        "locked_selected_policy_evaluable_count": 0,
        "outcome_sha256": sha256_file(OUTCOME),
        "post_opening_diagnostic_is_confirmatory": False,
    }
    result = {
        "schema": "OPAL_HTE11_GDSC2_15DRUG_PROTOCOL_DEVIATION_DIAGNOSTIC_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "POST_OUTCOME_PROTOCOL_DEVIATION_DIAGNOSTIC_NOT_AN_EXTERNAL_LOCK"
        ),
        "lock_failure": failure,
        "dropped_after_opening": {
            "compound_key": "doxorubicin",
            "frozen_drug_id": 1386,
        },
        "development_selected_budget": chosen,
        "diagnostic_selected_policy": summaries[
            "post_opening_15drug_selected_budget"
        ],
        "comparators": {
            key: value
            for key, value in summaries.items()
            if key != "post_opening_15drug_selected_budget"
        },
        "outcome_audit": outcome_audit,
    }

    OUTPUT.mkdir(parents=True)
    REPORT.mkdir(parents=True)
    assignments.to_csv(OUTPUT / "diagnostic_assignments.csv", index=False)
    actual.to_csv(OUTPUT / "diagnostic_actual_values.csv", index=False)
    matrix.reset_index().to_csv(
        OUTPUT / "diagnostic_resolved_auc_matrix.csv", index=False
    )
    oof.to_csv(OUTPUT / "diagnostic_prism15_oof_predictions.csv", index=False)
    ledger.to_csv(OUTPUT / "diagnostic_budget_ledger.csv", index=False)
    pd.concat(policy_rows, ignore_index=True).to_csv(
        OUTPUT / "diagnostic_all_policy_rows.csv", index=False
    )
    joblib.dump(model_bundle, OUTPUT / "diagnostic_full_refit_model.joblib")
    write_json(OUTPUT / "lock_failure.json", failure)
    write_json(OUTPUT / "results_summary.json", result)
    manifest = {
        "schema": "OPAL_HTE11_GDSC2_15DRUG_DIAGNOSTIC_MANIFEST_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "outcome_sha256": sha256_file(OUTCOME),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "output_hashes": {
            path.name: sha256_file(path)
            for path in sorted(OUTPUT.iterdir())
            if path.is_file()
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "joblib": joblib.__version__,
        },
    }
    write_json(OUTPUT / "manifest.json", manifest)
    selected = summaries["post_opening_15drug_selected_budget"]
    interpretation = f"""# HTE11 GDSC2 lock failure and 15-drug diagnostic

The sealed 16-drug external lock failed its panel-presence check because
doxorubicin is absent from the official GDSC2 workbook. All 12 sealed active
rows ranked doxorubicin first, so the selected locked policy has zero evaluable
activations under its frozen top-four rule. This is a design/metadata failure,
not a negative efficacy result.

After opening, doxorubicin was dropped and the full development and assignment
pipeline was rebuilt on 15 drugs. This diagnostic is not confirmatory. It
produced {selected['n_active']} activations, with
{selected['positive_activations']} POSITIVE and
{selected['false_activations']} NULL activations. The 99.5% risk upper bound is
{selected['false_activation_ucb_99_5']:.6f}; mean executed gain is
{selected['mean_executed_gain']:.6g}, with 97.5% LCB
{selected['executed_gain_lcb_97_5']:.6g}. Minimal joint contract:
{selected['minimal_joint_contract_met']}; strict joint contract:
{selected['strict_joint_contract_met']}.
"""
    (REPORT / "RESULTS_INTERPRETATION.md").write_text(interpretation)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
