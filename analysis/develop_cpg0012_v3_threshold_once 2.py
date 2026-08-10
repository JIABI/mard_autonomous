#!/usr/bin/env python3
"""Single audited v3 threshold search on opened tuning + certification."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, t as student_t

from cpg0012_self_blind_pipeline import read_json, sha256_file, write_json
from opal.target_calibrated_v3.inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
)


def parse_bool(series: pd.Series) -> np.ndarray:
    return series.astype(str).str.strip().str.lower().eq("true").to_numpy()


def partition_data(
    scores: pd.DataFrame,
    outcomes: pd.DataFrame,
) -> dict[str, np.ndarray]:
    if not scores["unit_id"].astype(str).equals(
        outcomes["unit_id"].astype(str)
    ):
        raise RuntimeError("score/outcome unit order mismatch")
    return {
        "complete": parse_bool(scores["feature_complete"]),
        "pnull": pd.to_numeric(
            scores["predicted_null_probability"], errors="raise"
        ).to_numpy(),
        "ppositive": pd.to_numeric(
            scores["predicted_positive_probability"], errors="raise"
        ).to_numpy(),
        "predicted_gain": pd.to_numeric(
            scores["predicted_gain"], errors="raise"
        ).to_numpy(),
        "ood": pd.to_numeric(
            scores["ood_percentile"], errors="raise"
        ).to_numpy(),
        "measured": outcomes["outcome_status"]
        .astype(str)
        .eq("MEASURED")
        .to_numpy(),
        "truth": outcomes["truth"].fillna("").astype(str).to_numpy(),
        "gain": pd.to_numeric(
            outcomes["gain"], errors="coerce"
        ).to_numpy(),
    }


def metrics(
    data: dict[str, np.ndarray],
    active: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    truth = data["truth"]
    measured = data["measured"]
    gain = data["gain"]
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    false_count = int(false.sum())
    n_active = int(active.sum())
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_denominator = int(
        positive.sum() + ((~active) & missing).sum()
    )
    positive_active = int((active & positive).sum())
    executed = np.zeros(len(active), dtype=float)
    executed[active] = np.where(
        measured[active] & np.isfinite(gain[active]),
        gain[active],
        -1.02,
    )
    confidence = 1.0 - alpha
    mean = float(executed.mean())
    if len(executed) > 1:
        standard_error = float(
            executed.std(ddof=1) / math.sqrt(len(executed))
        )
        t_lcb = float(
            mean
            - student_t.ppf(confidence, len(executed) - 1)
            * standard_error
        )
    else:
        t_lcb = mean
    return {
        "n_primary": int(len(active)),
        "n_active": n_active,
        "coverage": float(active.mean()),
        "false_count": false_count,
        "fpr": (
            float(false_count / null_denominator)
            if null_denominator
            else 1.0
        ),
        "fpr_ucb": clopper_pearson_upper(
            false_count, null_denominator, alpha
        ),
        "fdp": float(false_count / n_active) if n_active else 1.0,
        "fdp_ucb": clopper_pearson_upper(
            false_count, n_active, alpha
        ),
        "positive_active": positive_active,
        "ambiguous_active": int((active & ambiguous).sum()),
        "sensitivity": (
            float(positive_active / positive_denominator)
            if positive_denominator
            else 0.0
        ),
        "sensitivity_lcb": clopper_pearson_lower(
            positive_active, positive_denominator, alpha
        ),
        "mean_executed_gain": mean,
        "value_t_lcb": t_lcb,
        "missing_fraction": float(missing.mean()),
    }


def contract_met(
    row: dict[str, Any],
    contract: dict[str, Any],
) -> bool:
    return bool(
        row["fpr_ucb"] <= float(contract["false_activation_ucb_max"])
        and row["fdp_ucb"] <= float(contract["false_discovery_ucb_max"])
        and row["sensitivity_lcb"]
        >= float(contract["positive_sensitivity_lcb_min"])
        and row["value_t_lcb"]
        > float(contract["executed_value_lcb_min_strict"])
        and row["n_active"] >= int(contract["minimum_activation_count"])
        and row["coverage"]
        >= float(contract["minimum_activation_coverage"])
        and row["missing_fraction"]
        <= float(contract["maximum_missing_fraction"])
    )


def selection_margin_met(row: dict[str, Any]) -> bool:
    return bool(
        row["fpr_ucb"] <= 0.070
        and row["fdp_ucb"] <= 0.335
        and row["sensitivity_lcb"] >= 0.055
        and row["value_t_lcb"] > 0.0005
        and row["n_active"] >= 100
        and row["coverage"] >= 0.05
        and row["missing_fraction"] <= 0.05
    )


def quantiles(
    values: np.ndarray,
    probabilities: np.ndarray,
    extras: list[float],
) -> list[float]:
    finite = values[np.isfinite(values)]
    result = {
        float(item) for item in np.quantile(finite, probabilities)
    }
    result.update(float(item) for item in extras)
    return sorted(result)


def active_mask(
    data: dict[str, np.ndarray],
    pnull_max: float,
    ppositive_min: float,
    gain_min: float,
    ood_max: float,
) -> np.ndarray:
    return (
        data["complete"]
        & (data["pnull"] <= pnull_max)
        & (data["ppositive"] >= ppositive_min)
        & (data["predicted_gain"] >= gain_min)
        & (data["ood"] <= ood_max)
    )


def bca_lcb(
    values: np.ndarray,
    confidence: float,
    resamples: int,
    seed: int,
) -> float:
    if np.all(values == values[0]):
        return float(values[0])
    result = bootstrap(
        (values,),
        np.mean,
        confidence_level=confidence,
        n_resamples=resamples,
        method="BCa",
        alternative="greater",
        random_state=np.random.default_rng(seed),
        batch=500,
    )
    return float(result.confidence_interval.low)


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    certification_seal = read_json(
        args.certification_dir / "v2_certification_seal.json"
    )
    if certification_seal.get("status") != "V2_CERTIFICATION_NO_GO":
        raise RuntimeError("v3 development expects recorded v2 certification NO-GO")
    if certification_seal.get("final_outcome_profiles_accessed"):
        raise RuntimeError("final outcome was accessed before v3 development")
    tuning_raw = pd.read_csv(
        args.v2_development_dir / "multi_extra_leaf2_oof.csv",
        keep_default_na=False,
    )
    tuning_scores = tuning_raw.rename(
        columns={
            "pnull": "predicted_null_probability",
            "ppositive": "predicted_positive_probability",
            "ood": "ood_percentile",
        }
    )
    tuning_scores["feature_complete"] = tuning_scores[
        "outcome_status"
    ].astype(str).eq("MEASURED")
    tuning_outcomes = tuning_raw[
        ["unit_id", "outcome_status", "truth", "gain"]
    ].copy()
    certification_scores = pd.read_csv(
        args.certification_dir / "certification_scores.csv",
        keep_default_na=False,
    )
    certification_outcomes = pd.read_csv(
        args.certification_dir / "certification_outcomes.csv",
        keep_default_na=False,
    )
    tuning = partition_data(tuning_scores, tuning_outcomes)
    certification = partition_data(
        certification_scores, certification_outcomes
    )
    current = config["selected_rule"]
    pnull_grid = quantiles(
        certification["pnull"][certification["complete"]],
        np.linspace(0.02, 0.25, 18),
        [
            float(current["predicted_null_probability_max"]),
            0.20,
            0.225,
            0.25,
            0.275,
            0.30,
        ],
    )
    positive_grid = quantiles(
        certification["ppositive"][certification["complete"]],
        np.linspace(0.45, 0.90, 10),
        [
            float(current["predicted_positive_probability_min"]),
            0.0,
        ],
    )
    gain_grid = quantiles(
        certification["predicted_gain"][certification["complete"]],
        np.linspace(0.55, 0.95, 18),
        [
            float(current["predicted_gain_min"]),
            0.03,
            0.04,
            0.05,
            0.06,
        ],
    )
    ood_grid = [0.70, 0.85, 0.95, 1.00]
    rows: list[dict[str, Any]] = []
    alpha = float(config["primary_contract"]["alpha"])
    for pnull_max in pnull_grid:
        for ppositive_min in positive_grid:
            for gain_min in gain_grid:
                for ood_max in ood_grid:
                    tuning_active = active_mask(
                        tuning,
                        pnull_max,
                        ppositive_min,
                        gain_min,
                        ood_max,
                    )
                    certification_active = active_mask(
                        certification,
                        pnull_max,
                        ppositive_min,
                        gain_min,
                        ood_max,
                    )
                    tuning_metrics = metrics(
                        tuning, tuning_active, alpha
                    )
                    certification_metrics = metrics(
                        certification, certification_active, alpha
                    )
                    tuning_pass = contract_met(
                        tuning_metrics, config["primary_contract"]
                    )
                    certification_pass = contract_met(
                        certification_metrics,
                        config["primary_contract"],
                    )
                    margin_pass = selection_margin_met(
                        certification_metrics
                    )
                    rows.append(
                        {
                            "pnull_max": pnull_max,
                            "ppositive_min": ppositive_min,
                            "predicted_gain_min": gain_min,
                            "ood_max": ood_max,
                            **{
                                f"tuning_{key}": value
                                for key, value in tuning_metrics.items()
                            },
                            **{
                                f"certification_{key}": value
                                for key, value in certification_metrics.items()
                            },
                            "tuning_contract_met": tuning_pass,
                            "certification_contract_met": certification_pass,
                            "certification_margin_met": margin_pass,
                            "both_contracts_met": bool(
                                tuning_pass and certification_pass
                            ),
                        }
                    )
    ledger = pd.DataFrame(rows)
    ledger.to_csv(output / "single_search_ledger.csv", index=False)
    eligible = ledger.loc[
        ledger["both_contracts_met"]
        & ledger["certification_margin_met"]
    ].copy()
    fallback_used = False
    if eligible.empty:
        eligible = ledger.loc[ledger["both_contracts_met"]].copy()
        fallback_used = True
    if eligible.empty:
        selected = None
    else:
        eligible["minimum_sensitivity_lcb"] = eligible[
            [
                "tuning_sensitivity_lcb",
                "certification_sensitivity_lcb",
            ]
        ].min(axis=1)
        eligible["minimum_value_t_lcb"] = eligible[
            [
                "tuning_value_t_lcb",
                "certification_value_t_lcb",
            ]
        ].min(axis=1)
        selected = eligible.sort_values(
            [
                "minimum_sensitivity_lcb",
                "minimum_value_t_lcb",
                "certification_fdp_ucb",
                "certification_coverage",
                "pnull_max",
                "predicted_gain_min",
            ],
            ascending=[False, False, True, False, True, False],
            kind="mergesort",
        ).iloc[0]
    selected_record: dict[str, Any] | None = None
    if selected is not None:
        selected_record = {}
        for key, value in selected.to_dict().items():
            if isinstance(value, (np.bool_, bool)):
                selected_record[str(key)] = bool(value)
            elif isinstance(value, (np.integer, int)):
                selected_record[str(key)] = int(value)
            elif isinstance(value, (np.floating, float)):
                selected_record[str(key)] = float(value)
            else:
                selected_record[str(key)] = value
        for prefix, data, seed in (
            ("tuning", tuning, 2026082001),
            ("certification", certification, 2026082002),
        ):
            active = active_mask(
                data,
                float(selected["pnull_max"]),
                float(selected["ppositive_min"]),
                float(selected["predicted_gain_min"]),
                float(selected["ood_max"]),
            )
            executed = np.zeros(len(active), dtype=float)
            executed[active] = np.where(
                data["measured"][active]
                & np.isfinite(data["gain"][active]),
                data["gain"][active],
                -1.02,
            )
            selected_record[f"{prefix}_value_95_bca_lcb"] = bca_lcb(
                executed, 0.95, 20000, seed
            )
    result = {
        "schema": "OPAL_CPG0012_V3_SINGLE_THRESHOLD_SEARCH",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": (
            "V3_RULE_ELIGIBLE_FOR_FREEZE"
            if selected_record is not None
            else "V3_NO_RULE_ELIGIBLE"
        ),
        "search_is_single_authorized_adjustment": True,
        "final_outcome_profiles_accessed": False,
        "candidate_count": int(len(ledger)),
        "both_contracts_met_count": int(
            ledger["both_contracts_met"].sum()
        ),
        "margin_eligible_count": int(
            (
                ledger["both_contracts_met"]
                & ledger["certification_margin_met"]
            ).sum()
        ),
        "fallback_without_margin_used": fallback_used,
        "selected_rule": selected_record,
        "hashes": {
            "v2_config": sha256_file(args.config),
            "v2_freeze": sha256_file(
                args.freeze_dir / "v2_freeze.json"
            ),
            "v2_certification_seal": sha256_file(
                args.certification_dir / "v2_certification_seal.json"
            ),
            "tuning_oof": sha256_file(
                args.v2_development_dir / "multi_extra_leaf2_oof.csv"
            ),
            "certification_scores": sha256_file(
                args.certification_dir / "certification_scores.csv"
            ),
            "certification_outcomes": sha256_file(
                args.certification_dir / "certification_outcomes.csv"
            ),
            "search_ledger": sha256_file(
                output / "single_search_ledger.csv"
            ),
        },
    }
    write_json(output / "v3_single_search_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if selected_record is not None else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--freeze-dir", type=Path, required=True)
    parser.add_argument("--v2-development-dir", type=Path, required=True)
    parser.add_argument("--certification-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
