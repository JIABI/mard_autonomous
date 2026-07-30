#!/usr/bin/env python3
"""Summarize the cpg0012 opened-tuning certifiability boundary."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cpg0012_self_blind_pipeline import read_json, sha256_file, write_json
from opal.target_calibrated_v3.inference import (
    clopper_pearson_lower,
    clopper_pearson_upper,
    empirical_bernstein_lower_bound,
    hoeffding_lower_bound,
)


LOWER_GAIN = -1.02
UPPER_GAIN = 0.98


def metrics(
    method: str,
    active: np.ndarray,
    frame: pd.DataFrame,
    *,
    deployable: bool,
    note: str,
) -> dict[str, Any]:
    truth = frame["truth"].fillna("").astype(str).to_numpy()
    measured = frame["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    gain = pd.to_numeric(frame["gain"], errors="coerce").to_numpy()
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_denominator = int(
        positive.sum() + ((~active) & missing).sum()
    )
    n_active = int(active.sum())
    executed = np.zeros(len(active), dtype=float)
    executed[active] = np.where(
        measured[active] & np.isfinite(gain[active]),
        gain[active],
        LOWER_GAIN,
    )
    false_count = int(false.sum())
    positive_count = int((active & positive).sum())
    fpr = (
        float(false_count / null_denominator)
        if null_denominator
        else 1.0
    )
    fdp = float(false_count / n_active) if n_active else 1.0
    sensitivity = (
        float(positive_count / positive_denominator)
        if positive_denominator
        else 0.0
    )
    return {
        "method": method,
        "deployable": deployable,
        "n_primary": int(len(active)),
        "n_active": n_active,
        "activation_coverage": float(active.mean()),
        "extra_wells": 2 * n_active,
        "extra_fields": 12 * n_active,
        "extra_channel_images": 60 * n_active,
        "false_activations": false_count,
        "null_denominator_worst_case": null_denominator,
        "false_activation_rate": fpr,
        "false_activation_99_5_ucb": clopper_pearson_upper(
            false_count, null_denominator, 0.005
        ),
        "false_discovery_proportion": fdp,
        "false_discovery_99_ucb": clopper_pearson_upper(
            false_count, n_active, 0.01
        ),
        "positive_activations": positive_count,
        "ambiguous_activations": int((active & ambiguous).sum()),
        "positive_denominator_worst_case": positive_denominator,
        "positive_sensitivity": sensitivity,
        "positive_sensitivity_99_lcb": clopper_pearson_lower(
            positive_count, positive_denominator, 0.01
        ),
        "conditional_active_mean_gain": (
            float(executed[active].mean()) if n_active else None
        ),
        "mean_executed_gain": float(executed.mean()),
        "executed_value_97_5_eb_lcb": empirical_bernstein_lower_bound(
            executed, LOWER_GAIN, UPPER_GAIN, 0.025
        ),
        "executed_value_97_5_hoeffding_lcb": hoeffding_lower_bound(
            executed, LOWER_GAIN, UPPER_GAIN, 0.025
        ),
        "point_contract_met": bool(
            n_active >= 20
            and active.mean() >= 0.02
            and fpr <= 0.05
            and fdp <= 0.25
            and sensitivity >= 0.25
            and executed.mean() >= 0.005
        ),
        "confidence_contract_met": bool(
            n_active >= 20
            and active.mean() >= 0.02
            and clopper_pearson_upper(
                false_count, null_denominator, 0.005
            )
            <= 0.05
            and clopper_pearson_upper(false_count, n_active, 0.01)
            <= 0.25
            and clopper_pearson_lower(
                positive_count, positive_denominator, 0.01
            )
            >= 0.25
            and empirical_bernstein_lower_bound(
                executed, LOWER_GAIN, UPPER_GAIN, 0.025
            )
            >= 0.005
        ),
        "note": note,
    }


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    v1 = pd.read_csv(
        args.v1_tuning_dir / "tuning_oof_scores_and_outcomes.csv",
        keep_default_na=False,
    )
    v2_result = read_json(
        args.v2_dir / "v2_tuning_development_result.json"
    )
    if v2_result["status"] != "V2_TUNING_NO_GO":
        raise RuntimeError("boundary report expects the recorded v2 NO-GO")
    if v2_result["certification_profiles_accessed"]:
        raise RuntimeError("certification access detected")
    best_models = [
        item
        for item in v2_result["models"]
        if item.get("best_risk_pure_rule") is not None
    ]
    best_model = sorted(
        best_models,
        key=lambda item: (
            item["best_risk_pure_rule"]["positive_sensitivity"],
            item["best_risk_pure_rule"]["mean_executed_gain"],
        ),
        reverse=True,
    )[0]
    rule = best_model["best_risk_pure_rule"]
    v2 = pd.read_csv(
        args.v2_dir / f"{best_model['model_id'].lower()}_oof.csv",
        keep_default_na=False,
    )
    if not v1["unit_id"].astype(str).equals(v2["unit_id"].astype(str)):
        raise RuntimeError("v1/v2 unit order mismatch")
    feature_complete = v1["feature_complete"].astype(str).eq("True").to_numpy()
    v1_pnull = pd.to_numeric(
        v1["predicted_null_probability"], errors="raise"
    ).to_numpy()
    v1_gain_score = pd.to_numeric(
        v1["predicted_net_benefit"], errors="raise"
    ).to_numpy()
    v1_ood = pd.to_numeric(
        v1["ood_percentile"], errors="raise"
    ).to_numpy()
    v2_active = (
        v2["outcome_status"].astype(str).eq("MEASURED").to_numpy()
        & (
            pd.to_numeric(v2["pnull"], errors="raise").to_numpy()
            <= float(rule["pnull_max"])
        )
        & (
            pd.to_numeric(v2["ppositive"], errors="raise").to_numpy()
            >= float(rule["ppositive_min"])
        )
        & (
            pd.to_numeric(v2["predicted_gain"], errors="raise").to_numpy()
            >= float(rule["predicted_gain_min"])
        )
        & (
            pd.to_numeric(v2["ood"], errors="raise").to_numpy()
            <= float(rule["ood_max"])
        )
    )
    methods = [
        metrics(
            "always_fallback",
            np.zeros(len(v1), dtype=bool),
            v1,
            deployable=True,
            note="Zero-cost safe fallback; nontriviality fails.",
        ),
        metrics(
            "forced_activation",
            np.ones(len(v1), dtype=bool),
            v1,
            deployable=True,
            note="Always acquires two extra wells; risk contract fails.",
        ),
        metrics(
            "simple_uncertainty_gate",
            feature_complete & (v1_ood <= 0.85),
            v1,
            deployable=True,
            note="Frozen OOD-only comparator.",
        ),
        metrics(
            "expected_net_benefit_rule",
            feature_complete & (v1_gain_score >= 0.0),
            v1,
            deployable=True,
            note="Frozen predicted-gain comparator.",
        ),
        metrics(
            "v1_full_most_permissive",
            feature_complete
            & (v1_pnull <= 0.30)
            & (v1_gain_score >= 0.0)
            & (v1_ood <= 0.95),
            v1,
            deployable=True,
            note="Most permissive member of the frozen v1 family.",
        ),
        metrics(
            "v2_best_point_risk_pure",
            v2_active,
            v1,
            deployable=True,
            note=(
                "Best opened-tuning multimodal rule under point FPR<=0.05 "
                "and FDP<=0.25; exploratory and not certified."
            ),
        ),
        metrics(
            "outcome_oracle_positive_only",
            v1["truth"].astype(str).eq("POSITIVE").to_numpy(),
            v1,
            deployable=False,
            note=(
                "Outcome-using diagnostic ceiling, not a decision-time "
                "comparator."
            ),
        ),
    ]
    table = pd.DataFrame(methods)
    table.to_csv(output / "comparator_boundary.csv", index=False)
    best = next(
        item for item in methods if item["method"] == "v2_best_point_risk_pure"
    )
    result = {
        "schema": "OPAL_CPG0012_OPENED_TUNING_BOUNDARY_V1",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": "STOP_BEFORE_CERTIFICATION",
        "evidence_status": (
            "opened TARGET_TUNING analysis; certification and final remain "
            "unopened"
        ),
        "certification_profiles_accessed": False,
        "final_outcome_profiles_accessed": False,
        "best_v2_model": best_model["model_id"],
        "best_v2_rule": rule,
        "best_v2_metrics": best,
        "binding_failures": {
            "positive_sensitivity": {
                "observed": best["positive_sensitivity"],
                "required_point": 0.25,
                "observed_99_lcb": best[
                    "positive_sensitivity_99_lcb"
                ],
            },
            "executed_value": {
                "observed": best["mean_executed_gain"],
                "required_point": 0.005,
                "observed_97_5_eb_lcb": best[
                    "executed_value_97_5_eb_lcb"
                ],
            },
            "false_activation_confidence": {
                "observed": best["false_activation_rate"],
                "required_99_5_ucb": 0.05,
                "observed_99_5_ucb": best[
                    "false_activation_99_5_ucb"
                ],
            },
            "false_discovery_confidence": {
                "observed": best["false_discovery_proportion"],
                "required_99_ucb": 0.25,
                "observed_99_ucb": best["false_discovery_99_ucb"],
            },
        },
        "hashes": {
            "v1_tuning_freeze": sha256_file(
                args.v1_tuning_dir / "tuning_freeze.json"
            ),
            "v1_oof": sha256_file(
                args.v1_tuning_dir
                / "tuning_oof_scores_and_outcomes.csv"
            ),
            "v2_result": sha256_file(
                args.v2_dir / "v2_tuning_development_result.json"
            ),
            "v2_best_oof": sha256_file(
                args.v2_dir
                / f"{best_model['model_id'].lower()}_oof.csv"
            ),
        },
    }
    write_json(output / "boundary_result.json", result)
    report = f"""# cpg0012 opened-tuning certifiability boundary

## Evidence boundary

This is an opened `TARGET_TUNING` development result. The 11,304-unit
certification partition and 11,265-unit final lock remain unopened. The
invalidated endpoint-drift run is excluded; all numbers below retain the
registered v1 256-feature utility and truth labels.

## Result

The frozen v1 family returned `TUNING_NO_GO`: its most permissive rule
activated 4/2,444 units, all NULL. Expanding the raw threshold grid alone did
not resolve the joint constraint.

The corrected multimodal v2 development added only decision-time-available
structure, source, plate-map, well-position, concentration and base-profile
features. Its best point-risk/purity rule activated {best['n_active']}/2,444
units ({best['activation_coverage']:.2%}): {best['positive_activations']}
POSITIVE, {best['false_activations']} false-or-unevaluable and
{best['ambiguous_activations']} AMBIGUOUS. Point FPR was
{best['false_activation_rate']:.2%}, FDP
{best['false_discovery_proportion']:.2%}, positive sensitivity
{best['positive_sensitivity']:.2%}, and mean executed gain
{best['mean_executed_gain']:.6f}.

The rule therefore demonstrates nontrivial activation and a genuine
risk--coverage trade-off, but it fails the frozen 25% sensitivity and 0.005
executed-value requirements. Its 99.5% FPR UCB is
{best['false_activation_99_5_ucb']:.2%}, its 99% FDP UCB is
{best['false_discovery_99_ucb']:.2%}, its 99% sensitivity LCB is
{best['positive_sensitivity_99_lcb']:.2%}, and its 97.5% empirical-Bernstein
executed-value LCB is {best['executed_value_97_5_eb_lcb']:.6f}. It is not
certifiable under the registered joint contract.

## Decision

Stop before certification. Opening certification after this tuning failure
would spend an independent outcome partition on a rule that already misses
the point contract. The proper interpretation is a decision-time
observability/certifiability boundary for this adaptive-replicate action, not
positive external confirmation and not absence of positive opportunities.
"""
    (output / "RESULTS_INTERPRETATION.md").write_text(
        report, encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-tuning-dir", type=Path, required=True)
    parser.add_argument("--v2-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
