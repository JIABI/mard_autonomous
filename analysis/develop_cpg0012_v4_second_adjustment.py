#!/usr/bin/env python3
"""Second user-authorized, high-resolution threshold adjustment."""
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
from develop_cpg0012_v3_pooled_adjustment import concatenate_data


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    prior = read_json(
        args.prior_adjustment_dir / "v3_pooled_adjustment_result.json"
    )
    if prior.get("status") != "V3_POOLED_NO_RULE_ELIGIBLE":
        raise RuntimeError("v4 requires the recorded v3 pooled NO-GO")
    if prior.get("final_outcome_profiles_accessed"):
        raise RuntimeError("final outcomes were accessed before v4")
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
    pooled = concatenate_data(
        partition_data(tuning_scores, tuning_outcomes),
        partition_data(certification_scores, certification_outcomes),
    )
    pnull_grid = np.linspace(0.30, 0.40, 41)
    positive_grid = np.concatenate(
        [np.array([-1.02]), np.linspace(0.60, 0.70, 31)]
    )
    gain_grid = np.linspace(0.045, 0.060, 41)
    alpha = float(config["primary_contract"]["alpha"])
    rows: list[dict[str, Any]] = []
    for pnull_max in pnull_grid:
        pnull_mask = pooled["complete"] & (
            pooled["pnull"] <= pnull_max
        )
        for ppositive_min in positive_grid:
            positive_mask = pnull_mask & (
                pooled["ppositive"] >= ppositive_min
            )
            for gain_min in gain_grid:
                active = positive_mask & (
                    pooled["predicted_gain"] >= gain_min
                )
                row = metrics(pooled, active, alpha)
                row["contract_met"] = contract_met(
                    row, config["primary_contract"]
                )
                row["margin_met"] = bool(
                    row["fpr_ucb"] <= 0.070
                    and row["fdp_ucb"] <= 0.345
                    and row["sensitivity_lcb"] >= 0.0525
                    and row["value_t_lcb"] > 0.0005
                    and row["coverage"] >= 0.0525
                    and row["n_active"] >= 722
                    and row["missing_fraction"] <= 0.05
                )
                rows.append(
                    {
                        "pnull_max": float(pnull_max),
                        "ppositive_min": float(ppositive_min),
                        "predicted_gain_min": float(gain_min),
                        "ood_max": 1.0,
                        **row,
                    }
                )
    ledger = pd.DataFrame(rows)
    ledger.to_csv(
        output / "v4_second_adjustment_ledger.csv", index=False
    )
    eligible = ledger.loc[
        ledger["contract_met"] & ledger["margin_met"]
    ].copy()
    fallback_used = False
    if eligible.empty:
        eligible = ledger.loc[ledger["contract_met"]].copy()
        fallback_used = True
    selected_record: dict[str, Any] | None = None
    if not eligible.empty:
        contract = config["primary_contract"]
        eligible["fpr_relative_slack"] = (
            float(contract["false_activation_ucb_max"])
            - eligible["fpr_ucb"]
        ) / float(contract["false_activation_ucb_max"])
        eligible["fdp_relative_slack"] = (
            float(contract["false_discovery_ucb_max"])
            - eligible["fdp_ucb"]
        ) / float(contract["false_discovery_ucb_max"])
        eligible["sensitivity_relative_slack"] = (
            eligible["sensitivity_lcb"]
            - float(contract["positive_sensitivity_lcb_min"])
        ) / float(contract["positive_sensitivity_lcb_min"])
        eligible["coverage_relative_slack"] = (
            eligible["coverage"]
            - float(contract["minimum_activation_coverage"])
        ) / float(contract["minimum_activation_coverage"])
        eligible["value_scaled_slack"] = eligible["value_t_lcb"] / 0.001
        eligible["minimum_relative_slack"] = eligible[
            [
                "fpr_relative_slack",
                "fdp_relative_slack",
                "sensitivity_relative_slack",
                "coverage_relative_slack",
                "value_scaled_slack",
            ]
        ].min(axis=1)
        selected = eligible.sort_values(
            [
                "minimum_relative_slack",
                "value_t_lcb",
                "sensitivity_lcb",
                "fdp_ucb",
                "coverage",
            ],
            ascending=[False, False, False, True, False],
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
            1.0,
        )
        executed = np.zeros(len(active), dtype=float)
        executed[active] = np.where(
            pooled["measured"][active]
            & np.isfinite(pooled["gain"][active]),
            pooled["gain"][active],
            -1.02,
        )
        selected_record["pooled_value_95_bca_lcb"] = bca_lcb(
            executed, 0.95, 20000, 2026082101
        )
        selected_record["bca_value_requirement_met"] = bool(
            selected_record["pooled_value_95_bca_lcb"] > 0.0
        )
        if not selected_record["bca_value_requirement_met"]:
            selected_record = None
    result = {
        "schema": "OPAL_CPG0012_V4_SECOND_ADJUSTMENT",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": (
            "V4_RULE_ELIGIBLE_FOR_FINAL_FREEZE"
            if selected_record is not None
            else "V4_NO_RULE_ELIGIBLE"
        ),
        "second_adjustment_explicitly_authorized_by_user": True,
        "this_overrides_prior_no-further-adjustment_plan": True,
        "no_additional_adjustment_after_v4": True,
        "final_outcome_profiles_accessed": False,
        "pooled_development_units": int(len(pooled["truth"])),
        "candidate_count": int(len(ledger)),
        "contract_eligible_count": int(ledger["contract_met"].sum()),
        "margin_eligible_count": int(
            (ledger["contract_met"] & ledger["margin_met"]).sum()
        ),
        "fallback_without_margin_used": fallback_used,
        "selected_rule": selected_record,
        "hashes": {
            "v2_config": sha256_file(args.config),
            "prior_adjustment_result": sha256_file(
                args.prior_adjustment_dir
                / "v3_pooled_adjustment_result.json"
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
            "v4_ledger": sha256_file(
                output / "v4_second_adjustment_ledger.csv"
            ),
        },
    }
    write_json(output / "v4_second_adjustment_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if selected_record is not None else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--v2-development-dir", type=Path, required=True)
    parser.add_argument("--certification-dir", type=Path, required=True)
    parser.add_argument("--prior-adjustment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
