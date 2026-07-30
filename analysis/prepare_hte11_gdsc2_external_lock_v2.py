#!/usr/bin/env python3
"""Freeze HTE11 v2 with an OOF-selected risk budget before GDSC2 opening."""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit
from scipy.stats import beta as beta_distribution
from scipy.stats import t as student_t
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

import prepare_hte11_gdsc2_external_lock as p11
import run_hte10_risk_calibrated_gate_development as h10


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/opal_hte11_gdsc2_external_lock_v2.json"
PROTOCOL = ROOT / "protocol/OPAL_HTE11_GDSC2_EXTERNAL_LOCK_PROTOCOL_V2.md"
OUTPUT = ROOT / "outputs/opal_hte11_gdsc2_preoutcome_assignment_v2"
ASSIGNMENTS = OUTPUT / "gdsc2_preoutcome_assignments_v2.csv"
LEDGER = OUTPUT / "development_budget_ledger.csv"
OOF = OUTPUT / "prism16_oof_gate_predictions.csv"
MODEL = OUTPUT / "hte11_v2_full_refit_gate.joblib"
SEAL = OUTPUT / "assignment_seal.json"


class HTE11V2Error(RuntimeError):
    """Fail-closed HTE11 v2 error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, default=p11.h9.h5.json_default)
        + "\n"
    )


def validate(record: dict[str, Any], label: str) -> Path:
    path = ROOT / str(record["path"])
    if not path.is_file() or sha256_file(path) != str(record["sha256"]):
        raise HTE11V2Error(f"{label}: missing or hash-mismatched input")
    return path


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


def stable_order(frame: pd.DataFrame) -> np.ndarray:
    return np.lexsort(
        (
            frame["row_id"].astype(str).to_numpy(),
            frame["ood_percentile"].to_numpy(dtype=float),
            -frame["authorization_score"].to_numpy(dtype=float),
            -frame["predicted_gain_mean"].to_numpy(dtype=float),
        )
    )


def select_budget(
    development: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    gate = cfg["gate"]
    requirements = gate["development_requirements"]
    truth = development["truth"].astype(str).to_numpy()
    gain = pd.to_numeric(
        development["gain_K4_vs_K2"], errors="raise"
    ).to_numpy(dtype=float)
    complete = (
        pd.to_numeric(development["expression_profile_available"]).eq(1)
        & pd.to_numeric(development["mutation_profile_available"]).eq(1)
        & pd.to_numeric(development["copy_number_profile_available"]).eq(1)
    ).to_numpy()
    eligible_indices = np.where(complete)[0]
    order = stable_order(predictions.iloc[eligible_indices])
    ranked_indices = eligible_indices[order]
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    rows = []
    for budget in gate["candidate_activation_budgets"]:
        active = np.zeros(len(development), dtype=bool)
        active[ranked_indices[: int(budget)]] = True
        false = int((active & null).sum())
        positive_active = int((active & positive).sum())
        executed = np.where(active, gain, 0.0)
        risk_ucb = cp_upper(
            false,
            int(null.sum()),
            float(requirements["false_activation_confidence"]),
        )
        value_lcb = mean_lcb(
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
        raise HTE11V2Error("no OOF budget passes risk and value jointly")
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
    return ledger, chosen


def fit_full_gate(
    development: pd.DataFrame,
    evaluation: pd.DataFrame,
    columns: dict[str, list[str]],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    spec = cfg["gate"]["model"]
    categorical = columns["OMICS_categorical"]
    numeric = columns["OMICS_numeric"]
    transformer = h10.make_transformer(categorical, numeric)
    train_matrix = np.asarray(
        transformer.fit_transform(
            h10.feature_frame(development, categorical, numeric)
        )
    )
    evaluation_matrix = np.asarray(
        transformer.transform(
            h10.feature_frame(evaluation, categorical, numeric)
        )
    )
    labels_null = (
        development["truth"].astype(str).to_numpy() == "NULL"
    ).astype(int)
    labels_positive = (
        development["truth"].astype(str).to_numpy() == "POSITIVE"
    ).astype(int)
    gains = pd.to_numeric(
        development["gain_K4_vs_K2"], errors="raise"
    ).to_numpy(dtype=float)
    common = {
        "n_estimators": int(spec["n_estimators"]),
        "min_samples_leaf": int(spec["min_samples_leaf"]),
        "max_features": spec["max_features"],
        "n_jobs": -1,
        "random_state": int(cfg["seed"]),
    }
    null_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    ).fit(train_matrix, labels_null)
    positive_model = ExtraTreesClassifier(
        **common, class_weight="balanced", criterion="entropy"
    ).fit(train_matrix, labels_positive)
    gain_model = ExtraTreesRegressor(
        **common, criterion="squared_error"
    ).fit(train_matrix, gains)
    predicted_null = h10.positive_probability(null_model, evaluation_matrix)
    predicted_positive = h10.positive_probability(
        positive_model, evaluation_matrix
    )
    tree_predictions = np.column_stack(
        [tree.predict(evaluation_matrix) for tree in gain_model.estimators_]
    )
    predicted_gain_mean = tree_predictions.mean(axis=1)
    predicted_gain_q10 = np.quantile(
        tree_predictions,
        float(cfg["gate"]["gain_lower_quantile"]),
        axis=1,
    )
    ood = h10.ood_percentiles(
        train_matrix,
        evaluation_matrix,
        int(cfg["gate"]["ood_neighbours"]),
        int(cfg["gate"]["ood_pca_components"]),
        int(cfg["seed"]) + 1,
    )
    safety = np.clip(1.0 - predicted_null, 1e-6, 1.0)
    opportunity = np.clip(predicted_positive, 1e-6, 1.0)
    value = np.clip(
        expit(
            predicted_gain_q10
            / max(
                float(cfg["gate"]["gain_scale_floor"]),
                float(cfg["gate"]["gain_score_scale"]),
            )
        ),
        1e-6,
        1.0,
    )
    trust = np.clip(1.0 - 0.5 * ood, 1e-6, 1.0)
    score = np.exp(
        (
            np.log(safety)
            + np.log(opportunity)
            + np.log(value)
            + np.log(trust)
        )
        / 4.0
    )
    predictions = pd.DataFrame(
        {
            "depmap_id": evaluation["depmap_id"].astype(str).to_numpy(),
            "row_id": evaluation["row_id"].astype(str).to_numpy(),
            "predicted_null_probability": predicted_null,
            "predicted_positive_probability": predicted_positive,
            "predicted_gain_mean": predicted_gain_mean,
            "predicted_gain_q10": predicted_gain_q10,
            "ood_percentile": ood,
            "authorization_score": score,
        }
    )
    bundle = {
        "schema": "OPAL_HTE11_V2_FULL_REFIT_GATE_V1",
        "transformer": transformer,
        "null_model": null_model,
        "positive_model": positive_model,
        "gain_model": gain_model,
        "feature_columns": columns,
        "model_spec": spec,
        "seed": int(cfg["seed"]),
        "gdsc2_outcomes_used": False,
    }
    return predictions, bundle


def main() -> int:
    targets = [ASSIGNMENTS, LEDGER, OOF, MODEL, SEAL]
    if any(path.exists() for path in targets):
        print("refusing to overwrite versioned HTE11 v2 outputs", file=sys.stderr)
        return 1
    cfg = json.loads(CONFIG.read_text())
    base_cfg = json.loads((ROOT / cfg["base_lock"]["config"]).read_text())
    p11.assert_outcome_absent(base_cfg)
    for label, record in cfg["base_lock"].items():
        if isinstance(record, dict):
            validate(record, label)
    v1_seal = json.loads(
        validate(cfg["base_lock"]["assignment_seal"], "v1 seal").read_text()
    )
    if (
        v1_seal["gdsc2_outcome_file_present_at_seal"]
        or v1_seal["gdsc2_outcome_body_rows_read"] != 0
        or v1_seal["gdsc2_outcome_values_used_for_any_assignment"]
    ):
        raise HTE11V2Error("v1 pre-outcome chain is invalid")

    development = pd.read_csv(
        validate(
            cfg["base_lock"]["prism16_development_rows"],
            "development rows",
        ),
        keep_default_na=False,
        low_memory=False,
    )
    features = pd.read_csv(
        validate(cfg["base_lock"]["gdsc2_features"], "GDSC2 features"),
        keep_default_na=False,
        low_memory=False,
    )
    panel_keys = [
        item["compound_key"]
        for item in base_cfg["transport_panel"]["compounds"]
    ]
    response_bundle = joblib.load(
        ROOT
        / base_cfg["development_inputs"]["hte09_response_model"]["path"]
    )
    rankings, candidates = p11.restricted_predictions(
        features, response_bundle, panel_keys
    )
    evaluation, columns = p11.gate_frame(
        features, rankings, candidates, panel_keys, None
    )

    h10_cfg = {
        "seed": int(cfg["seed"]),
        "gate": cfg["gate"],
        "cross_fitting": {"outer_folds": int(cfg["gate"]["folds"])},
    }
    oof = h10.crossfit_model(
        development,
        columns,
        cfg["gate"]["model"],
        h10_cfg,
        folds=int(cfg["gate"]["folds"]),
        seed_offset=22000,
        n_estimators_override=int(cfg["gate"]["model"]["n_estimators"]),
    )
    ledger, chosen = select_budget(development, oof, cfg)
    external_predictions, model_bundle = fit_full_gate(
        development, evaluation, columns, cfg
    )
    complete = (
        pd.to_numeric(evaluation["expression_profile_available"]).eq(1)
        & pd.to_numeric(evaluation["mutation_profile_available"]).eq(1)
        & pd.to_numeric(evaluation["copy_number_profile_available"]).eq(1)
    ).to_numpy()
    eligible_indices = np.where(complete)[0]
    order = stable_order(external_predictions.iloc[eligible_indices])
    ranked_indices = eligible_indices[order]
    active = np.zeros(len(evaluation), dtype=bool)
    budget = int(chosen["activation_budget"])
    active[ranked_indices[:budget]] = True
    external_predictions["complete_ccle_omics"] = complete
    external_predictions["v2_risk_budget_rank"] = np.nan
    external_predictions.loc[
        ranked_indices, "v2_risk_budget_rank"
    ] = np.arange(1, len(ranked_indices) + 1)
    external_predictions["v2_active"] = active
    external_predictions["v2_selected_action"] = np.where(
        active, "K4", "K2"
    )
    external_predictions["v2_fallback"] = ~active
    external_predictions["outcome_values_used"] = False
    v1_assignments = pd.read_csv(
        validate(cfg["base_lock"]["assignments"], "v1 assignments"),
        keep_default_na=False,
    )
    assignments = v1_assignments.merge(
        external_predictions.drop(columns=["row_id"]),
        on="depmap_id",
        validate="one_to_one",
        suffixes=("_v1", ""),
    )
    if int(assignments["v2_active"].sum()) != budget:
        raise HTE11V2Error("external activation budget was not exactly assigned")
    model_bundle["chosen_budget"] = budget
    model_bundle["chosen_development_metrics"] = chosen

    p11.assert_outcome_absent(base_cfg)
    OUTPUT.mkdir(parents=True)
    assignments.to_csv(ASSIGNMENTS, index=False)
    ledger.to_csv(LEDGER, index=False)
    oof.to_csv(OOF, index=False)
    joblib.dump(model_bundle, MODEL)
    p11.assert_outcome_absent(base_cfg)
    seal = {
        "schema": "OPAL_HTE11_GDSC2_ASSIGNMENT_SEAL_V2",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": (
            "GDSC2_OUTCOME_UNOPENED_RISK_BUDGETED_INDEPENDENT_UNIT_AND_ASSAY_LOCK"
        ),
        "v1_preserved_zero_activation_seal_sha256": sha256_file(
            validate(cfg["base_lock"]["assignment_seal"], "v1 seal")
        ),
        "chosen_activation_budget": budget,
        "chosen_development_metrics": chosen,
        "n_assignments": len(assignments),
        "n_complete_ccle_omics": int(complete.sum()),
        "selected_action_counts": assignments["v2_selected_action"]
        .value_counts()
        .to_dict(),
        "gdsc2_outcome_file_present_at_seal": False,
        "gdsc2_outcome_body_rows_read": 0,
        "gdsc2_outcome_values_used": False,
        "hashes": {
            "config": sha256_file(CONFIG),
            "protocol": sha256_file(PROTOCOL),
            "implementation": sha256_file(Path(__file__).resolve()),
            "assignments": sha256_file(ASSIGNMENTS),
            "budget_ledger": sha256_file(LEDGER),
            "oof_predictions": sha256_file(OOF),
            "full_refit_model": sha256_file(MODEL),
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    write_json(SEAL, seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
