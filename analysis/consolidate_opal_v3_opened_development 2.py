#!/usr/bin/env python3
"""Consolidate the opened CTRP/PRISM target-calibration evidence.

This is a reporting and integrity step over already-opened HTE10 outputs. It
does not tune a new policy and cannot create confirmatory evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/opal_v3_opened_development_consolidation_v1"
VALIDATION = (
    ROOT
    / "reports/opal_hte10_gate_experiments_validation_v1/validation_report.json"
)
DEVELOPMENT = (
    ROOT
    / "outputs/opal_hte10_risk_calibrated_gate_development_v2/reports/"
    "results_summary.json"
)
BASELINES = (
    ROOT
    / "outputs/opal_hte10_risk_calibrated_gate_development_v2/reports/"
    "baseline_metrics.csv"
)
REPEAT_FILES = {
    "PRISM_REPEATED_NESTED": (
        ROOT
        / "outputs/opal_hte10_prism_nested_stability_v1/reports/"
        "repeat_metrics.csv"
    ),
    "PRISM_HALLMARK": (
        ROOT
        / "outputs/opal_hte10_prism_hallmark_stability_v1/reports/"
        "repeat_metrics.csv"
    ),
    "PRISM_CROSS_CONFORMAL": (
        ROOT
        / "outputs/opal_hte10_prism_cross_conformal_stability_v1/reports/"
        "repeat_metrics.csv"
    ),
    "PRISM_PRIMARY_TO_SECONDARY": (
        ROOT
        / "outputs/opal_hte10_prism_primary_to_secondary_gate_v1/reports/"
        "secondary_repeat_metrics.csv"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=True) + "\n",
        encoding="utf-8",
    )


def scalar_metrics(
    dataset: str,
    method: str,
    evidence_role: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "method": method,
        "evidence_role": evidence_role,
        "n_total": metrics["n_total"],
        "n_active": metrics["n_active"],
        "activation_coverage": metrics["activation_coverage"],
        "n_null": metrics["n_null"],
        "false_activations": metrics["false_activations"],
        "false_activation_ucb": metrics["false_activation_ucb"],
        "n_positive": metrics["n_positive"],
        "positive_activations": metrics["positive_activations"],
        "positive_sensitivity": metrics["positive_sensitivity"],
        "positive_sensitivity_lcb": metrics["positive_sensitivity_lcb"],
        "mean_executed_gain": metrics["mean_executed_gain"],
        "executed_gain_lcb": metrics["executed_gain_lcb"],
        "risk_contract_met": metrics["risk_contract_met"],
        "positive_value_met": metrics["positive_value_met"],
        "joint_minimal_contract_met": metrics["joint_minimal_contract_met"],
        "joint_strict_contract_met": metrics["joint_strict_contract_met"],
    }


def repeat_summary(label: str, path: Path) -> dict[str, Any]:
    data = pd.read_csv(path)
    return {
        "analysis": label,
        "n_repeats": len(data),
        "n_active_min": int(data["n_active"].min()),
        "n_active_max": int(data["n_active"].max()),
        "positive_activations_min": int(data["positive_activations"].min()),
        "positive_activations_max": int(data["positive_activations"].max()),
        "false_activations_min": int(data["false_activations"].min()),
        "false_activations_max": int(data["false_activations"].max()),
        "risk_pass_repeats": int(data["risk_contract_met"].astype(bool).sum()),
        "value_pass_repeats": int(data["positive_value_met"].astype(bool).sum()),
        "joint_minimal_pass_repeats": int(
            data["joint_minimal_contract_met"].astype(bool).sum()
        ),
        "joint_strict_pass_repeats": int(
            data["joint_strict_contract_met"].astype(bool).sum()
        ),
        "executed_gain_lcb_min": float(data["executed_gain_lcb"].min()),
        "executed_gain_lcb_max": float(data["executed_gain_lcb"].max()),
        "false_activation_ucb_min": float(data["false_activation_ucb"].min()),
        "false_activation_ucb_max": float(data["false_activation_ucb"].max()),
    }


def main() -> int:
    validation = json.loads(VALIDATION.read_text())
    if not validation.get("all_passed") or validation.get("n_passed") != 31:
        raise RuntimeError("HTE10 independent recomputation has not passed 31/31")
    development = json.loads(DEVELOPMENT.read_text())
    baselines = pd.read_csv(BASELINES)

    rows = []
    for _, baseline in baselines.iterrows():
        rows.append(
            scalar_metrics(
                str(baseline["dataset"]),
                str(baseline["baseline"]),
                "OPENED_DESCRIPTIVE_BASELINE",
                baseline.to_dict(),
            )
        )
    for dataset, record in development.items():
        for model_id, model in record["models"].items():
            rows.append(
                scalar_metrics(
                    dataset,
                    f"nested_gate_{model_id}",
                    "OPENED_NESTED_OOF_DEVELOPMENT",
                    model["nested_risk_calibrated_policy"],
                )
            )
            if model["exploratory_selection"] is not None:
                rows.append(
                    scalar_metrics(
                        dataset,
                        f"posthoc_frontier_{model_id}",
                        "POSTHOC_FRONTIER__NOT_VALID_SELECTION_EVIDENCE",
                        model["exploratory_selection"],
                    )
                )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    operating = pd.DataFrame(rows)
    operating.to_csv(OUTPUT / "operating_points.csv", index=False)
    stability = pd.DataFrame(
        [
            repeat_summary(label, path)
            for label, path in REPEAT_FILES.items()
        ]
    )
    stability.to_csv(OUTPUT / "stability_summary.csv", index=False)

    ctrp_nested = operating.loc[
        (operating["dataset"] == "CTRP")
        & operating["method"].str.startswith("nested_gate_")
    ]
    prism_omics = operating.loc[
        (operating["dataset"] == "PRISM")
        & (operating["method"] == "nested_gate_OMICS_LEAF5")
    ].iloc[0]
    repeated_nested = stability.loc[
        stability["analysis"] == "PRISM_REPEATED_NESTED"
    ].iloc[0]
    conclusion = {
        "schema": "OPAL_V3_OPENED_DEVELOPMENT_CONSOLIDATION_V1",
        "status": "COMPLETE_OPENED_DEVELOPMENT__NOT_CONFIRMATORY",
        "integrity": {
            "hte10_recomputed_checks": validation["n_checks"],
            "hte10_recomputed_checks_passed": validation["n_passed"],
            "all_passed": validation["all_passed"],
        },
        "ctrp": {
            "n_nested_models": len(ctrp_nested),
            "all_nested_models_abstain": bool((ctrp_nested["n_active"] == 0).all()),
            "interpretation": (
                "Decision-time CCLE expression, mutation and copy-number did "
                "not recover stable nontrivial authorization in CTRP."
            ),
        },
        "prism_single_split": {
            "n_active": int(prism_omics["n_active"]),
            "positive_activations": int(prism_omics["positive_activations"]),
            "false_activations": int(prism_omics["false_activations"]),
            "false_activation_ucb": float(prism_omics["false_activation_ucb"]),
            "executed_gain_lcb": float(prism_omics["executed_gain_lcb"]),
            "joint_minimal_contract_met": bool(
                prism_omics["joint_minimal_contract_met"]
            ),
            "joint_strict_contract_met": bool(
                prism_omics["joint_strict_contract_met"]
            ),
        },
        "prism_stability": {
            "joint_minimal_pass_repeats": int(
                repeated_nested["joint_minimal_pass_repeats"]
            ),
            "n_repeats": int(repeated_nested["n_repeats"]),
            "interpretation": (
                "A non-random recoverable signal exists, but the complete "
                "risk-value-nontriviality contract is not stable."
            ),
        },
        "method_decision": (
            "Freeze the multi-head target-calibrated architecture as a "
            "development candidate; do not claim CTRP/PRISM confirmation. "
            "Proceed only to a separately partitioned, procedurally "
            "self-blinded target archive."
        ),
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in [VALIDATION, DEVELOPMENT, BASELINES, *REPEAT_FILES.values()]
        },
    }
    write_json(OUTPUT / "conclusion.json", conclusion)
    interpretation = f"""# OPAL v3 opened-development consolidation

## Evidence boundary

This record consolidates already-opened CTRP and PRISM development analyses.
It is not a new lock, a confirmatory result or a prospective evaluation.
Independent row-level recomputation passed {validation['n_passed']}/{
validation['n_checks']} checks.

## Result

All three CTRP nested gates remained at 0 activations despite the addition of
decision-time CCLE expression, damaging mutation/hotspot and copy-number
features. CTRP therefore remains a negative development result for
nontrivial authorization, not evidence that all target-calibrated gates are
impossible.

On PRISM, the OMICS_LEAF5 nested gate activated
{int(prism_omics['n_active'])} units: {
int(prism_omics['positive_activations'])} POSITIVE, {
int(prism_omics['false_activations'])} NULL and no AMBIGUOUS. The 99.5% false-
activation UCB was {float(prism_omics['false_activation_ucb']):.6f}; the
97.5% executed-value LCB was {
float(prism_omics['executed_gain_lcb']):.6f}. This passed the minimal joint
contract on that split, but not the strict sensitivity/coverage contract.

Across five repeated nested splits, the minimal joint contract passed only
{int(repeated_nested['joint_minimal_pass_repeats'])}/{
int(repeated_nested['n_repeats'])}. Cross-conformal rules preserved zero false
activations but could not prove positive executed value; primary-to-secondary
transport preserved value but violated the false-activation contract.

## Development decision

The opened data establish a recoverable PRISM signal and identify the
risk--coverage instability that the next target must resolve. They do not
support a positive external-validation claim. The next evidentiary step is a
separately partitioned, procedurally self-blinded archive evaluation with a
frozen action, bounded endpoint, minimum nontriviality and full comparator
battery.
"""
    (OUTPUT / "RESULTS_INTERPRETATION.md").write_text(
        interpretation,
        encoding="utf-8",
    )
    print(json.dumps(conclusion, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
