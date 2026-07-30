#!/usr/bin/env python3
"""One allowed pooled-development adjustment for the v3 final rule."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cpg0012_self_blind_pipeline import read_json, sha256_file, write_json
from develop_cpg0012_v3_threshold_once import (
    active_mask,
    bca_lcb,
    contract_met,
    metrics,
    partition_data,
)


def concatenate_data(
    left: dict[str, np.ndarray],
    right: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    return {
        key: np.concatenate([left[key], right[key]])
        for key in left
    }


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    first_search = read_json(
        args.first_search_dir / "v3_single_search_result.json"
    )
    if first_search.get("status") != "V3_NO_RULE_ELIGIBLE":
        raise RuntimeError("pooled adjustment requires the recorded first-search NO-GO")
    if first_search.get("final_outcome_profiles_accessed"):
        raise RuntimeError("final outcomes were accessed before pooled adjustment")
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
    pooled = concatenate_data(tuning, certification)
    first_ledger = pd.read_csv(
        args.first_search_dir / "single_search_ledger.csv"
    )
    threshold_columns = [
        "pnull_max",
        "ppositive_min",
        "predicted_gain_min",
        "ood_max",
    ]
    thresholds = first_ledger[threshold_columns].drop_duplicates()
    rows: list[dict[str, Any]] = []
    alpha = float(config["primary_contract"]["alpha"])
    for candidate in thresholds.itertuples(index=False):
        active = active_mask(
            pooled,
            float(candidate.pnull_max),
            float(candidate.ppositive_min),
            float(candidate.predicted_gain_min),
            float(candidate.ood_max),
        )
        row = metrics(pooled, active, alpha)
        row["contract_met"] = contract_met(
            row, config["primary_contract"]
        )
        row["selection_margin_met"] = bool(
            row["fpr_ucb"] <= 0.070
            and row["fdp_ucb"] <= 0.335
            and row["sensitivity_lcb"] >= 0.055
            and row["value_t_lcb"] > 0.0005
            and row["coverage"] >= 0.05
            and row["n_active"] >= 688
            and row["missing_fraction"] <= 0.05
        )
        rows.append(
            {
                "pnull_max": float(candidate.pnull_max),
                "ppositive_min": float(candidate.ppositive_min),
                "predicted_gain_min": float(
                    candidate.predicted_gain_min
                ),
                "ood_max": float(candidate.ood_max),
                **row,
            }
        )
    ledger = pd.DataFrame(rows)
    ledger.to_csv(output / "pooled_adjustment_ledger.csv", index=False)
    eligible = ledger.loc[
        ledger["contract_met"] & ledger["selection_margin_met"]
    ].copy()
    fallback_used = False
    if eligible.empty:
        eligible = ledger.loc[ledger["contract_met"]].copy()
        fallback_used = True
    if eligible.empty:
        selected = None
        selected_record = None
    else:
        selected = eligible.sort_values(
            [
                "sensitivity_lcb",
                "value_t_lcb",
                "fdp_ucb",
                "coverage",
                "pnull_max",
                "predicted_gain_min",
            ],
            ascending=[False, False, True, False, True, False],
            kind="mergesort",
        ).iloc[0]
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
        active = active_mask(
            pooled,
            float(selected["pnull_max"]),
            float(selected["ppositive_min"]),
            float(selected["predicted_gain_min"]),
            float(selected["ood_max"]),
        )
        executed = np.zeros(len(active), dtype=float)
        executed[active] = np.where(
            pooled["measured"][active]
            & np.isfinite(pooled["gain"][active]),
            pooled["gain"][active],
            -1.02,
        )
        selected_record["pooled_value_95_bca_lcb"] = bca_lcb(
            executed, 0.95, 20000, 2026082010
        )
        for prefix, data in (
            ("tuning_descriptive", tuning),
            ("certification_descriptive", certification),
        ):
            active_part = active_mask(
                data,
                float(selected["pnull_max"]),
                float(selected["ppositive_min"]),
                float(selected["predicted_gain_min"]),
                float(selected["ood_max"]),
            )
            for key, value in metrics(
                data, active_part, alpha
            ).items():
                selected_record[f"{prefix}_{key}"] = value
    result = {
        "schema": "OPAL_CPG0012_V3_POOLED_ADJUSTMENT",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": (
            "V3_POOLED_RULE_ELIGIBLE_FOR_FREEZE"
            if selected_record is not None
            else "V3_POOLED_NO_RULE_ELIGIBLE"
        ),
        "this_is_the_single_user_authorized_adjustment": True,
        "future_adjustment_after_this_search_forbidden": True,
        "final_outcome_profiles_accessed": False,
        "pooled_development_units": int(len(pooled["truth"])),
        "candidate_count": int(len(ledger)),
        "contract_eligible_count": int(ledger["contract_met"].sum()),
        "margin_eligible_count": int(
            (ledger["contract_met"] & ledger["selection_margin_met"]).sum()
        ),
        "fallback_without_margin_used": fallback_used,
        "selected_rule": selected_record,
        "hashes": {
            "v2_config": sha256_file(args.config),
            "first_search_result": sha256_file(
                args.first_search_dir / "v3_single_search_result.json"
            ),
            "first_search_ledger": sha256_file(
                args.first_search_dir / "single_search_ledger.csv"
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
            "pooled_adjustment_ledger": sha256_file(
                output / "pooled_adjustment_ledger.csv"
            ),
        },
    }
    write_json(output / "v3_pooled_adjustment_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if selected_record is not None else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--v2-development-dir", type=Path, required=True)
    parser.add_argument("--certification-dir", type=Path, required=True)
    parser.add_argument("--first-search-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
