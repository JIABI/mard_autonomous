#!/usr/bin/env python3
"""Seal and execute the single-held-out cpg0012 v5 final test."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cpg0012_self_blind_pipeline import (
    read_json,
    sha256_file,
    write_json,
)
from cpg0012_selective_v2_pipeline import (
    apply_rule,
    build_partition_data,
    comparator_assignments,
    evaluate_comparators,
    expected_units,
    predict,
    predictor_data_from_base_profiles,
    read_encrypted_shards,
    read_exposed_shards,
    require_empty_output,
    score_frame,
    summarize,
    verify_freeze,
    verify_v2_freeze,
)


SCRIPT = Path(__file__).resolve()


class V5Error(RuntimeError):
    """Protocol or integrity failure."""


def tree_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(item for item in path.rglob("*") if item.is_file())
    if not files:
        raise V5Error(f"no files found for tree hash: {path}")
    for item in files:
        digest.update(str(item.relative_to(path)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(item).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def verify_common(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    verify_freeze(
        args.preprofile_freeze, args.v1_config, args.stage_a_dir
    )
    model_path = args.v2_freeze_dir / "frozen_model_bundle.joblib"
    verify_v2_freeze(
        args.v2_freeze_dir / "v2_freeze.json",
        args.v2_config,
        args.v2_protocol,
        model_path,
    )
    config = read_json(args.config)
    if config.get("schema") != "OPAL_CPG0012_V5_AMENDED_FINAL_TEST":
        raise V5Error("unexpected v5 config schema")
    v4 = read_json(args.v4_result)
    if v4.get("status") != "V4_NO_RULE_ELIGIBLE":
        raise V5Error("v5 requires the recorded v4 NO-GO")
    if v4.get("final_outcome_profiles_accessed"):
        raise V5Error("v4 indicates prior final outcome access")
    return config, model_path


def v5_assignments(
    complete: np.ndarray,
    pnull: np.ndarray,
    predicted_gain: np.ndarray,
    ood: np.ndarray,
    active: np.ndarray,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    assignments = comparator_assignments(
        complete, pnull, predicted_gain, ood, active, config
    )
    assignments["opal_v5_final_test"] = assignments.pop(
        "opal_selective_v2"
    )
    return assignments


def common_hashes(
    args: argparse.Namespace, model_path: Path
) -> dict[str, str]:
    return {
        "v5_config": sha256_file(args.config),
        "v5_protocol": sha256_file(args.protocol),
        "v5_pipeline": sha256_file(SCRIPT),
        "v2_config": sha256_file(args.v2_config),
        "v2_protocol": sha256_file(args.v2_protocol),
        "v2_freeze": sha256_file(
            args.v2_freeze_dir / "v2_freeze.json"
        ),
        "frozen_model_bundle": sha256_file(model_path),
        "v4_result": sha256_file(args.v4_result),
        "preprofile_freeze": sha256_file(args.preprofile_freeze),
        "unit_partitions": sha256_file(
            args.stage_a_dir / "unit_partitions.csv"
        ),
        "extraction_manifest": sha256_file(
            args.extraction_dir / "extraction_manifest.json"
        ),
        "final_base_tree": tree_sha256(
            args.extraction_dir / "exposed/final_lock_base"
        ),
        "final_outcome_ciphertext_tree": tree_sha256(
            args.extraction_dir / "sealed/final_lock_outcome"
        ),
    }


def run_assign(args: argparse.Namespace) -> int:
    config, model_path = verify_common(args)
    output = args.output.resolve()
    require_empty_output(output)
    bundle = joblib.load(model_path)
    final_base = read_exposed_shards(
        args.extraction_dir / "exposed/final_lock_base"
    )
    expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
    matrix, morphology, complete = predictor_data_from_base_profiles(
        final_base,
        expected,
        bundle["expanded_predictor_preprocessing"],
        bundle["metadata_manifest"],
        args.stage_a_dir,
    )
    pnull, ppositive, predicted_gain, ood = predict(
        matrix, morphology, complete, bundle
    )
    active = apply_rule(
        complete,
        pnull,
        ppositive,
        predicted_gain,
        ood,
        config["selected_rule"],
    )
    scores = score_frame(
        expected,
        complete,
        pnull,
        ppositive,
        predicted_gain,
        ood,
        active,
    ).rename(
        columns={
            "opal_selective_v2_active": "opal_v5_final_test_active"
        }
    )
    assignments = v5_assignments(
        complete, pnull, predicted_gain, ood, active, config
    )
    for method, method_active in assignments.items():
        scores[f"{method}_active"] = method_active
    assignment_path = output / "final_preoutcome_assignments.csv"
    scores.to_csv(assignment_path, index=False)
    contract = config["primary_contract"]
    preoutcome = {
        "n_final_units": int(len(active)),
        "n_active": int(active.sum()),
        "activation_coverage": float(active.mean()),
        "base_missing_fraction": float((~complete).mean()),
        "minimum_activation_count": int(
            contract["minimum_activation_count"]
        ),
        "minimum_activation_coverage": float(
            contract["minimum_activation_coverage"]
        ),
        "maximum_missing_fraction": float(
            contract["maximum_missing_fraction"]
        ),
    }
    preoutcome["nontriviality_met"] = bool(
        preoutcome["n_active"]
        >= preoutcome["minimum_activation_count"]
        and preoutcome["activation_coverage"]
        >= preoutcome["minimum_activation_coverage"]
        and preoutcome["base_missing_fraction"]
        <= preoutcome["maximum_missing_fraction"]
    )
    status = (
        "V5_FINAL_ASSIGNMENT_SEALED"
        if preoutcome["nontriviality_met"]
        else "V5_FINAL_PREOUTCOME_NO_GO"
    )
    seal = {
        "schema": "OPAL_CPG0012_V5_FINAL_ASSIGNMENT_SEAL",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": status,
        "development_release_status": "V4_NO_RULE_ELIGIBLE",
        "evidence_label": config["evidence_label"],
        "selected_rule": config["selected_rule"],
        "preoutcome": preoutcome,
        "final_outcome_profiles_accessed": False,
        "no_post_final_tuning": True,
        "hashes": {
            **common_hashes(args, model_path),
            "final_preoutcome_assignments": sha256_file(
                assignment_path
            ),
        },
    }
    write_json(output / "v5_final_assignment_seal.json", seal)
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0 if preoutcome["nontriviality_met"] else 2


def verify_assignment_seal(
    args: argparse.Namespace,
    seal: dict[str, Any],
    model_path: Path,
) -> Path:
    if seal.get("status") != "V5_FINAL_ASSIGNMENT_SEALED":
        raise V5Error("preoutcome assignment release did not pass")
    if seal.get("final_outcome_profiles_accessed"):
        raise V5Error("assignment seal indicates prior final outcome access")
    if not seal.get("preoutcome", {}).get("nontriviality_met"):
        raise V5Error("preoutcome nontriviality did not pass")
    expected_hashes = common_hashes(args, model_path)
    for key, value in expected_hashes.items():
        if seal["hashes"].get(key) != value:
            raise V5Error(f"assignment seal hash mismatch: {key}")
    assignment_path = (
        args.assignment_dir / "final_preoutcome_assignments.csv"
    )
    if (
        seal["hashes"].get("final_preoutcome_assignments")
        != sha256_file(assignment_path)
    ):
        raise V5Error("final preoutcome assignment hash mismatch")
    return assignment_path


def run_evaluate(args: argparse.Namespace) -> int:
    config, model_path = verify_common(args)
    seal_path = args.assignment_dir / "v5_final_assignment_seal.json"
    seal = read_json(seal_path)
    assignment_path = verify_assignment_seal(
        args, seal, model_path
    )
    output = args.output.resolve()
    require_empty_output(output)
    bundle = joblib.load(model_path)
    final_base = read_exposed_shards(
        args.extraction_dir / "exposed/final_lock_base"
    )
    final_outcome = read_encrypted_shards(
        args.extraction_dir / "sealed/final_lock_outcome",
        args.extraction_dir / "keys/final_lock.key",
        "FINAL_LOCK_OUTCOME",
    )
    profiles = pd.concat([final_base, final_outcome], ignore_index=True)
    expected = expected_units(args.stage_a_dir, "FINAL_LOCK")
    outcome, _ = build_partition_data(
        profiles,
        expected,
        bundle["endpoint_preprocessing"],
        read_json(args.v1_config),
    )
    scores = pd.read_csv(assignment_path, keep_default_na=False)
    if not scores["unit_id"].astype(str).equals(
        expected["unit_id"].astype(str)
    ):
        raise V5Error("final assignment unit order mismatch")
    assignments = {
        method: scores[f"{method}_active"]
        .astype(str)
        .str.lower()
        .eq("true")
        .to_numpy()
        for method in config["comparators"]["methods"]
    }
    comparison = evaluate_comparators(outcome, assignments, config)
    comparison_path = output / "final_comparator_battery.csv"
    outcome_path = output / "final_outcomes.csv"
    comparison.to_csv(comparison_path, index=False)
    outcome.to_csv(outcome_path, index=False)
    primary = summarize(
        outcome,
        assignments["opal_v5_final_test"],
        config,
        bootstrap_seed_offset=2,
    )
    primary_path = output / "final_primary_metrics.json"
    write_json(primary_path, primary)
    status = (
        "V5_FINAL_PRIMARY_CONTRACT_MET"
        if primary["primary_contract_met"]
        else "V5_FINAL_PRIMARY_CONTRACT_NOT_MET"
    )
    result = {
        "schema": "OPAL_CPG0012_V5_FINAL_RESULT",
        "created_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
        "status": status,
        "development_release_status": "V4_NO_RULE_ELIGIBLE",
        "evidence_label": config["evidence_label"],
        "selected_rule": config["selected_rule"],
        "preoutcome": seal["preoutcome"],
        "primary": primary,
        "final_outcome_profiles_accessed_once": True,
        "post_final_tuning_performed": False,
        "hashes": {
            **common_hashes(args, model_path),
            "assignment_seal": sha256_file(seal_path),
            "final_preoutcome_assignments": sha256_file(
                assignment_path
            ),
            "final_comparator_battery": sha256_file(comparison_path),
            "final_outcomes": sha256_file(outcome_path),
            "final_primary_metrics": sha256_file(primary_path),
        },
    }
    write_json(output / "v5_final_result.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if primary["primary_contract_met"] else 2


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser()
    sub = main.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, required=True)
    common.add_argument("--protocol", type=Path, required=True)
    common.add_argument("--v1-config", type=Path, required=True)
    common.add_argument("--v2-config", type=Path, required=True)
    common.add_argument("--v2-protocol", type=Path, required=True)
    common.add_argument("--preprofile-freeze", type=Path, required=True)
    common.add_argument("--stage-a-dir", type=Path, required=True)
    common.add_argument("--extraction-dir", type=Path, required=True)
    common.add_argument("--v2-freeze-dir", type=Path, required=True)
    common.add_argument("--v4-result", type=Path, required=True)

    assign = sub.add_parser("assign", parents=[common])
    assign.add_argument("--output", type=Path, required=True)
    assign.set_defaults(function=run_assign)

    evaluate = sub.add_parser("evaluate", parents=[common])
    evaluate.add_argument("--assignment-dir", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.set_defaults(function=run_evaluate)
    return main


def main() -> int:
    args = parser().parse_args()
    return int(args.function(args))


if __name__ == "__main__":
    raise SystemExit(main())
