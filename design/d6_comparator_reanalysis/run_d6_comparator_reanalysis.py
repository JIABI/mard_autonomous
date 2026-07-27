#!/usr/bin/env python3
"""Run the frozen reviewer-requested D6 comparator reanalysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT / "config" / "opal_frontier_g3_d6_comparator_reanalysis_v1.json"
FREEZE = PROJECT / "governance" / "OPAL_FRONTIER_G3_D6_COMPARATOR_REANALYSIS_FREEZE_V1.json"


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_manifest_hash(path: Path) -> str:
    """Match: find PATH -type f | sort | xargs shasum -a 256 | shasum -a 256."""
    digest = hashlib.sha256()
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        shown = item.relative_to(PROJECT.parent).as_posix()
        digest.update(f"{file_hash(item)}  {shown}\n".encode())
    return digest.hexdigest()


def read_scores(path: Path) -> tuple[list[str], np.ndarray]:
    ids: list[str] = []
    scores: list[float] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            ids.append(row["fixture_id"])
            scores.append(float(row["diagnostic_score"]))
    if len(ids) != len(set(ids)):
        raise AssertionError(f"Duplicate fixture IDs in {path}")
    return ids, np.asarray(scores, dtype=float)


def cp_two_sided(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - tail, k + 1, n - k))
    return lo, hi


def cp_upper(k: int, n: int, confidence: float = 0.995) -> float:
    return 1.0 if k == n else float(beta.ppf(confidence, k + 1, n - k))


def percentile_interval(values: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(values, tail, method="linear")),
        float(np.quantile(values, 1.0 - tail, method="linear")),
    )


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg = json.loads(config_path.read_text())
    freeze = json.loads(FREEZE.read_text())

    checks: dict[str, bool] = {}
    checks["protocol_hash"] = (
        file_hash(PROJECT / freeze["protocol"]["path"]) == freeze["protocol"]["sha256"]
    )
    checks["config_hash"] = file_hash(config_path) == freeze["config"]["sha256"]
    calibration_freeze = PROJECT / cfg["calibration_freeze"]
    validation_seal = PROJECT / cfg["validation_seal"]
    checks["calibration_freeze_hash"] = (
        file_hash(calibration_freeze)
        == freeze["source_governance"]["calibration_freeze_sha256"]
    )
    checks["validation_seal_hash"] = (
        file_hash(validation_seal)
        == freeze["source_governance"]["independent_validation_seal_sha256"]
    )

    calibration_dir = PROJECT / cfg["calibration_dir"]
    validation_dir = PROJECT / cfg["validation_dir"]
    before_cal = tree_manifest_hash(calibration_dir)
    before_val = tree_manifest_hash(validation_dir)
    checks["calibration_tree_before"] = (
        before_cal
        == freeze["source_tree_hashes_before_analysis"][
            "calibration_v1_shasum_manifest_sha256"
        ]
    )
    checks["validation_tree_before"] = (
        before_val
        == freeze["source_tree_hashes_before_analysis"][
            "independent_validation_v1_shasum_manifest_sha256"
        ]
    )
    if not all(checks.values()):
        raise SystemExit(json.dumps({"status": "FAIL_CLOSED", "checks": checks}, indent=2))

    tune_ids, tune_scores = read_scores(calibration_dir / "raw" / "tuning_score_ledger.csv")
    null_ids, null_scores = read_scores(validation_dir / "raw" / "null_validation_ledger.csv")
    pos_ids, pos_scores = read_scores(validation_dir / "raw" / "positive_validation_ledger.csv")
    checks["n_tune_140"] = len(tune_ids) == 140
    checks["n_null_400"] = len(null_ids) == 400
    checks["n_positive_500"] = len(pos_ids) == 500
    checks["partition_disjoint"] = not (
        set(tune_ids) & set(null_ids)
        or set(tune_ids) & set(pos_ids)
        or set(null_ids) & set(pos_ids)
    )

    cal = json.loads(calibration_freeze.read_text())
    seal = json.loads(validation_seal.read_text())
    frozen_tau = float(cal["tau"])
    checks["tau_matches_seal"] = math.isclose(
        frozen_tau, float(seal["frozen_tau"]), rel_tol=0.0, abs_tol=0.0
    )
    thresholds = {
        "always_abstain": math.inf,
        "always_activate": -math.inf,
        "zero_score": 0.0,
        "gaussian95_tuning": float(
            np.mean(tune_scores) + 1.6448536269514722 * np.std(tune_scores, ddof=1)
        ),
        "empirical95_tuning": float(
            np.sort(tune_scores)[math.ceil(0.95 * len(tune_scores)) - 1]
        ),
        "risk_controlled_d6": frozen_tau,
        "oracle_regime_label": math.nan,
    }

    decisions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for member in cfg["comparators"]:
        name = member["id"]
        if name == "oracle_regime_label":
            decisions[name] = (
                np.zeros(len(null_scores), dtype=bool),
                np.ones(len(pos_scores), dtype=bool),
            )
        else:
            tau = thresholds[name]
            decisions[name] = (null_scores > tau, pos_scores > tau)

    d6_null, d6_pos = decisions["risk_controlled_d6"]
    expected = cfg["validation_reproduction"]
    checks["reproduce_null"] = (
        len(d6_null) == expected["null_n"]
        and int(d6_null.sum()) == expected["null_k_risk_controlled"]
    )
    checks["reproduce_positive"] = (
        len(d6_pos) == expected["positive_n"]
        and int(d6_pos.sum()) == expected["positive_k_risk_controlled"]
    )
    if not all(checks.values()):
        raise SystemExit(json.dumps({"status": "FAIL_CLOSED", "checks": checks}, indent=2))

    summary_rows: list[dict] = []
    threshold_rows: list[dict] = []
    declared = {row["id"]: row for row in cfg["comparators"]}
    for name, (null_call, pos_call) in decisions.items():
        null_k, null_n = int(null_call.sum()), len(null_call)
        pos_k, pos_n = int(pos_call.sum()), len(pos_call)
        fpr_lo, fpr_hi = cp_two_sided(null_k, null_n)
        sen_lo, sen_hi = cp_two_sided(pos_k, pos_n)
        fpr = null_k / null_n
        sensitivity = pos_k / pos_n
        summary_rows.append(
            {
                "comparator": name,
                "threshold": (
                    ""
                    if math.isnan(thresholds[name])
                    else ("inf" if math.isinf(thresholds[name]) and thresholds[name] > 0 else
                          "-inf" if math.isinf(thresholds[name]) else f"{thresholds[name]:.17g}")
                ),
                "null_n": null_n,
                "null_activated": null_k,
                "false_activation_rate": f"{fpr:.12g}",
                "fpr_ci95_lo": f"{fpr_lo:.12g}",
                "fpr_ci95_hi": f"{fpr_hi:.12g}",
                "fpr_ucb995": f"{cp_upper(null_k, null_n):.12g}",
                "positive_n": pos_n,
                "positive_activated": pos_k,
                "sensitivity": f"{sensitivity:.12g}",
                "sensitivity_ci95_lo": f"{sen_lo:.12g}",
                "sensitivity_ci95_hi": f"{sen_hi:.12g}",
                "specificity": f"{1.0-fpr:.12g}",
                "balanced_accuracy": f"{((1.0-fpr)+sensitivity)/2.0:.12g}",
                "overall_activation_rate": f"{(null_k+pos_k)/(null_n+pos_n):.12g}",
                "deployability": declared[name]["deployability"],
                "claim_role": (
                    "ORIGINAL_D6_BINDING_CLAIM"
                    if name == "risk_controlled_d6"
                    else "DESCRIPTIVE_COMPARATOR"
                ),
            }
        )
        threshold_rows.append(
            {
                "comparator": name,
                "threshold_source": declared[name]["threshold_source"],
                "threshold": summary_rows[-1]["threshold"],
            }
        )

    rng = np.random.default_rng(cfg["intervals"]["paired_bootstrap_seed"])
    reps = int(cfg["intervals"]["paired_bootstrap_replicates"])
    null_index = rng.integers(0, len(null_scores), size=(reps, len(null_scores)))
    pos_index = rng.integers(0, len(pos_scores), size=(reps, len(pos_scores)))
    pair_rows: list[dict] = []
    for name, (null_call, pos_call) in decisions.items():
        null_delta = null_call.astype(float) - d6_null.astype(float)
        pos_delta = pos_call.astype(float) - d6_pos.astype(float)
        null_boot = null_delta[null_index].mean(axis=1)
        pos_boot = pos_delta[pos_index].mean(axis=1)
        nlo, nhi = percentile_interval(null_boot)
        plo, phi = percentile_interval(pos_boot)
        pair_rows.append(
            {
                "comparator": name,
                "reference": "risk_controlled_d6",
                "fpr_difference": f"{null_delta.mean():.12g}",
                "fpr_difference_ci95_lo": f"{nlo:.12g}",
                "fpr_difference_ci95_hi": f"{nhi:.12g}",
                "sensitivity_difference": f"{pos_delta.mean():.12g}",
                "sensitivity_difference_ci95_lo": f"{plo:.12g}",
                "sensitivity_difference_ci95_hi": f"{phi:.12g}",
                "interval_role": "DESCRIPTIVE_UNADJUSTED_PAIRED_BOOTSTRAP",
            }
        )

    after_cal = tree_manifest_hash(calibration_dir)
    after_val = tree_manifest_hash(validation_dir)
    checks["calibration_tree_unchanged"] = after_cal == before_cal
    checks["validation_tree_unchanged"] = after_val == before_val
    checks["all_declared_comparators_emitted"] = set(decisions) == set(declared)

    output_dir = PROJECT / cfg["output_dir"]
    summary_dir = output_dir / "summary"
    reports_dir = output_dir / "reports"
    summary_fields = list(summary_rows[0])
    pair_fields = list(pair_rows[0])
    threshold_fields = list(threshold_rows[0])
    write_csv(summary_dir / "01_comparator_operating_characteristics.csv", summary_rows, summary_fields)
    write_csv(summary_dir / "02_paired_differences_vs_d6.csv", pair_rows, pair_fields)
    write_csv(summary_dir / "03_frozen_thresholds.csv", threshold_rows, threshold_fields)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "OPAL_FRONTIER_G3_D6_COMPARATOR_VALIDATION_V1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "evidence_role": cfg["status"],
        "n_checks": len(checks),
        "failed": [key for key, value in checks.items() if not value],
        "checks": checks,
        "source_tree_hashes_after_analysis": {
            "calibration": after_cal,
            "independent_validation": after_val,
        },
    }
    (reports_dir / "validation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (reports_dir / "analysis_manifest.json").write_text(
        json.dumps(
            {
                "schema": "OPAL_FRONTIER_G3_D6_COMPARATOR_ANALYSIS_MANIFEST_V1",
                "status": report["status"],
                "freeze_sha256": file_hash(FREEZE),
                "config_sha256": file_hash(config_path),
                "outputs": {
                    str(path.relative_to(output_dir)): file_hash(path)
                    for path in sorted(summary_dir.glob("*.csv"))
                },
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output_dir": str(output_dir),
                "n_comparators": len(summary_rows),
                "n_checks": len(checks),
                "failed": report["failed"],
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
