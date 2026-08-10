#!/usr/bin/env python3
"""Read-only integrity and metric audit for the completed v5 final test."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, t as student_t


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    return math.isclose(
        float(left), float(right), rel_tol=tolerance, abs_tol=tolerance
    )


def cp_upper(successes: int, trials: int, alpha: float) -> float:
    if trials == 0 or successes >= trials:
        return 1.0
    return float(beta.ppf(1.0 - alpha, successes + 1, trials - successes))


def cp_lower(successes: int, trials: int, alpha: float) -> float:
    if trials == 0 or successes == 0:
        return 0.0
    return float(beta.ppf(alpha, successes, trials - successes + 1))


def add(
    checks: list[dict[str, Any]],
    name: str,
    passed: bool,
    observed: Any,
    expected: Any,
) -> None:
    checks.append(
        {
            "check": name,
            "passed": bool(passed),
            "observed": observed,
            "expected": expected,
        }
    )


def run(args: argparse.Namespace) -> int:
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = read_json(args.config)
    seal = read_json(args.assignment_dir / "v5_final_assignment_seal.json")
    result = read_json(args.final_dir / "v5_final_result.json")
    metrics = read_json(args.final_dir / "final_primary_metrics.json")
    assignments = pd.read_csv(
        args.assignment_dir / "final_preoutcome_assignments.csv",
        keep_default_na=False,
    )
    outcomes = pd.read_csv(
        args.final_dir / "final_outcomes.csv", keep_default_na=False
    )
    comparators = pd.read_csv(
        args.final_dir / "final_comparator_battery.csv"
    )
    checks: list[dict[str, Any]] = []
    add(
        checks,
        "assignment_seal_status",
        seal.get("status") == "V5_FINAL_ASSIGNMENT_SEALED",
        seal.get("status"),
        "V5_FINAL_ASSIGNMENT_SEALED",
    )
    add(
        checks,
        "final_result_status",
        result.get("status") == "V5_FINAL_PRIMARY_CONTRACT_NOT_MET",
        result.get("status"),
        "V5_FINAL_PRIMARY_CONTRACT_NOT_MET",
    )
    add(
        checks,
        "assignment_seal_precedes_final_result",
        datetime.fromisoformat(
            seal["created_utc"].replace("Z", "+00:00")
        )
        < datetime.fromisoformat(
            result["created_utc"].replace("Z", "+00:00")
        ),
        [seal["created_utc"], result["created_utc"]],
        "strictly increasing timestamps",
    )
    add(
        checks,
        "seal_records_no_final_access",
        seal.get("final_outcome_profiles_accessed") is False,
        seal.get("final_outcome_profiles_accessed"),
        False,
    )
    add(
        checks,
        "result_records_one_shot_final_access",
        result.get("final_outcome_profiles_accessed_once") is True,
        result.get("final_outcome_profiles_accessed_once"),
        True,
    )
    add(
        checks,
        "no_post_final_tuning",
        result.get("post_final_tuning_performed") is False,
        result.get("post_final_tuning_performed"),
        False,
    )
    assignment_path = (
        args.assignment_dir / "final_preoutcome_assignments.csv"
    )
    assignment_hash = sha256_file(assignment_path)
    add(
        checks,
        "assignment_hash_matches_seal",
        seal["hashes"]["final_preoutcome_assignments"]
        == assignment_hash,
        assignment_hash,
        seal["hashes"]["final_preoutcome_assignments"],
    )
    add(
        checks,
        "assignment_hash_matches_final_result",
        result["hashes"]["final_preoutcome_assignments"]
        == assignment_hash,
        assignment_hash,
        result["hashes"]["final_preoutcome_assignments"],
    )
    for name, path in [
        ("v5_config", args.config),
        ("v5_protocol", args.protocol),
        ("v5_pipeline", args.pipeline),
        ("frozen_model_bundle", args.model),
        ("v4_result", args.v4_result),
    ]:
        observed_hash = sha256_file(path)
        add(
            checks,
            f"{name}_hash_matches_seal",
            seal["hashes"][name] == observed_hash,
            observed_hash,
            seal["hashes"][name],
        )
        add(
            checks,
            f"{name}_hash_matches_final_result",
            result["hashes"][name] == observed_hash,
            observed_hash,
            result["hashes"][name],
        )
    add(
        checks,
        "final_metrics_hash",
        result["hashes"]["final_primary_metrics"]
        == sha256_file(args.final_dir / "final_primary_metrics.json"),
        sha256_file(args.final_dir / "final_primary_metrics.json"),
        result["hashes"]["final_primary_metrics"],
    )
    add(
        checks,
        "final_outcomes_hash",
        result["hashes"]["final_outcomes"]
        == sha256_file(args.final_dir / "final_outcomes.csv"),
        sha256_file(args.final_dir / "final_outcomes.csv"),
        result["hashes"]["final_outcomes"],
    )
    add(
        checks,
        "comparator_battery_hash",
        result["hashes"]["final_comparator_battery"]
        == sha256_file(args.final_dir / "final_comparator_battery.csv"),
        sha256_file(args.final_dir / "final_comparator_battery.csv"),
        result["hashes"]["final_comparator_battery"],
    )
    add(
        checks,
        "unit_ids_unique",
        not assignments["unit_id"].duplicated().any()
        and not outcomes["unit_id"].duplicated().any(),
        [
            int(assignments["unit_id"].duplicated().sum()),
            int(outcomes["unit_id"].duplicated().sum()),
        ],
        [0, 0],
    )
    add(
        checks,
        "unit_order_identical",
        assignments["unit_id"].astype(str).equals(
            outcomes["unit_id"].astype(str)
        ),
        len(assignments),
        len(outcomes),
    )
    active = (
        assignments["opal_v5_final_test_active"]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy()
    )
    truth = outcomes["truth"].astype(str).to_numpy()
    measured = (
        outcomes["outcome_status"].astype(str).eq("MEASURED").to_numpy()
    )
    null = truth == "NULL"
    positive = truth == "POSITIVE"
    ambiguous = truth == "AMBIGUOUS"
    missing = ~measured
    false = active & (null | missing)
    n_active = int(active.sum())
    false_count = int(false.sum())
    null_denominator = int(null.sum() + (active & missing).sum())
    positive_active = int((active & positive).sum())
    positive_denominator = int(
        positive.sum() + ((~active) & missing).sum()
    )
    alpha = float(config["primary_contract"]["alpha"])
    recomputed = {
        "n_primary": int(len(outcomes)),
        "n_active": n_active,
        "activation_coverage": float(active.mean()),
        "observed_null": int(null.sum()),
        "worst_case_null_denominator": null_denominator,
        "worst_case_false_activations": false_count,
        "false_activation_rate": float(false_count / null_denominator),
        "false_activation_95_ucb": cp_upper(
            false_count, null_denominator, alpha
        ),
        "false_discovery_proportion": float(false_count / n_active),
        "false_discovery_95_ucb": cp_upper(
            false_count, n_active, alpha
        ),
        "observed_positive": int(positive.sum()),
        "observed_positive_activations": positive_active,
        "positive_sensitivity": float(
            positive_active / positive_denominator
        ),
        "positive_sensitivity_95_lcb": cp_lower(
            positive_active, positive_denominator, alpha
        ),
        "observed_ambiguous": int(ambiguous.sum()),
        "observed_ambiguous_activations": int(
            (active & ambiguous).sum()
        ),
        "missing_fraction": float(missing.mean()),
    }
    gain = pd.to_numeric(outcomes["gain"], errors="coerce").to_numpy(
        dtype=float
    )
    lower = float(config["endpoint"]["gain_bounds"][0])
    executed = np.zeros(len(outcomes), dtype=float)
    executed[active] = np.where(
        measured[active] & np.isfinite(gain[active]),
        gain[active],
        lower,
    )
    recomputed["mean_executed_gain_worst_case"] = float(executed.mean())
    recomputed["executed_value_95_t_lcb"] = float(
        executed.mean()
        - student_t.ppf(0.95, len(executed) - 1)
        * executed.std(ddof=1)
        / math.sqrt(len(executed))
    )
    for name, observed in recomputed.items():
        expected_value = metrics[name]
        passed = (
            observed == expected_value
            if isinstance(observed, int)
            else close(observed, expected_value)
        )
        add(
            checks,
            f"recompute_{name}",
            passed,
            observed,
            expected_value,
        )
    expected_methods = config["comparators"]["methods"]
    add(
        checks,
        "comparator_methods_complete",
        comparators["method"].astype(str).tolist() == expected_methods,
        comparators["method"].astype(str).tolist(),
        expected_methods,
    )
    failed_primary = [
        key
        for key, passed in metrics["primary_checks"].items()
        if not passed
    ]
    add(
        checks,
        "only_false_discovery_failed",
        failed_primary == ["false_discovery"],
        failed_primary,
        ["false_discovery"],
    )
    add(
        checks,
        "strictly_positive_bca_value_lcb",
        float(metrics["executed_value_95_bca_lcb"]) > 0.0,
        metrics["executed_value_95_bca_lcb"],
        "> 0",
    )
    add(
        checks,
        "overall_contract_false",
        metrics["primary_contract_met"] is False,
        metrics["primary_contract_met"],
        False,
    )
    audit = {
        "schema": "OPAL_CPG0012_V5_FINAL_AUDIT",
        "status": (
            "AUDIT_PASS"
            if all(item["passed"] for item in checks)
            else "AUDIT_FAIL"
        ),
        "checks_passed": int(sum(item["passed"] for item in checks)),
        "checks_total": int(len(checks)),
        "checks": checks,
    }
    write_json(output / "v5_final_audit.json", audit)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0 if audit["status"] == "AUDIT_PASS" else 2


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--config", type=Path, required=True)
    value.add_argument("--protocol", type=Path, required=True)
    value.add_argument("--pipeline", type=Path, required=True)
    value.add_argument("--model", type=Path, required=True)
    value.add_argument("--v4-result", type=Path, required=True)
    value.add_argument("--assignment-dir", type=Path, required=True)
    value.add_argument("--final-dir", type=Path, required=True)
    value.add_argument("--output", type=Path, required=True)
    return value


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
