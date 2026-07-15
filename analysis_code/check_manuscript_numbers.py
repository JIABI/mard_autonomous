#!/usr/bin/env python3
"""Check headline claims against generated ledgers and propose versioned updates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def extract(stat: Path) -> dict:
    gate = pd.read_csv(stat / "2_Supplementary_Data_1_empirical.csv").query("cohort == 'confirmatory'")
    irec = pd.read_csv(stat / "13_irec_bank_summary.csv")
    means = gate[["bank_id", "bank_class"]].merge(irec, on="bank_id").groupby("bank_class").debiased_cross_fit_I_rec.mean()
    alpha = pd.read_csv(stat / "14_certificate_alpha_summary.csv").sort_values("alpha")
    canonical = pd.read_csv(stat / "15_canonical_refinement_audit.csv").iloc[0]
    transport = pd.read_csv(stat / "16_transport_summary.csv").iloc[0]
    margin = pd.read_csv(stat / "17_margin_prediction_summary.csv").iloc[0]
    prospective = pd.read_csv(stat / "18_prospective_prediction_summary.csv").iloc[0]
    future = pd.read_csv(stat / "11_Prospective_Drift_Policy_Ledger.csv")
    future["rate"] = future.success_count / future.evaluation_episodes
    future_wide = future.pivot(index="bank_id", columns="policy", values="rate")
    positive_banks = int((future_wide.MRAD_gated - future_wide.flexible_one_look).gt(0).sum())
    gate_roc = pd.read_csv(stat / "19_gate_roc_drift_summary.csv").iloc[0]
    result = {
        "r1.class_mean_I_rec": means.to_dict(),
        "r2.mean_I_cert": alpha.mean_I_cert.tolist(),
        "r2.canonical_replacements": int(canonical.replacements),
        "r2.auc": float(gate_roc.AUC),
        "r3.transport_lower_bound": float(transport.LB),
        "r3.transport_observed": float(transport.Delta_V_empirical_full_mode),
        "r3.shadow_spearman": float(margin.spearman_corr_bank_level),
        "r4.coverage": float(prospective.empirical_c),
        "r4.conditional_effect": float(prospective.empirical_D_cond),
        "r4.routing_effect": float(prospective.empirical_D_route),
        "r4.prediction": float(prospective.derived_prediction),
        "r4.future_mean": float(prospective.actual_future_delta_V),
        "r4.future_ci": [float(prospective.actual_future_delta_V_95_CI_lower), float(prospective.actual_future_delta_V_95_CI_upper)],
        "r4.positive_banks": int(prospective.get("positive_banks", positive_banks)),
    }
    return result


def compare(expected: object, actual: object, tolerance: float = 5e-5) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return set(expected) == set(actual) and all(compare(expected[k], actual[k], tolerance) for k in expected)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(compare(a, b, tolerance) for a, b in zip(expected, actual))
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return bool(np.isclose(float(expected), float(actual), atol=tolerance, rtol=0.0))
    return expected == actual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--claims", type=Path, default=Path("paper/published_claims_v5_1.json"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-versioned-differences", action="store_true")
    args = parser.parse_args()
    expected = json.loads(args.claims.read_text(encoding="utf-8"))
    actual = extract(args.statistics.resolve())
    checks = {key: {"match": compare(expected[key], actual[key]), "published": expected[key], "generated": actual[key]} for key in expected}
    passed = all(item["match"] for item in checks.values())
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"passed": passed, "checks": checks}, indent=2), encoding="utf-8")
    if not passed:
        args.report.with_name("proposed_claims_patch.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")
    if not passed and not args.allow_versioned_differences:
        raise SystemExit("manuscript-number check failed; see report and proposed patch")


if __name__ == "__main__":
    main()
