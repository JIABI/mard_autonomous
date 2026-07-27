"""Fail-closed compatibility audit for canonical measured HTE data."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from opal.hte_exact import common as C


def _columns(rows: list[dict]) -> set[str]:
    return set(rows[0]) if rows else set()


def _safe(checks: dict, name: str, fn) -> None:
    try:
        checks[name] = bool(fn())
    except Exception:
        checks[name] = False


def audit(config_path: str | Path, canonical_dir: str | Path, report_dir: str | Path | None = None) -> dict:
    config_path = Path(config_path)
    canonical_dir = Path(canonical_dir)
    cfg = C.read_json(config_path)
    outcomes, observables, manifest = C.load_canonical(canonical_dir)
    actions = list(cfg.get("registered_actions") or [])
    checks: dict[str, bool] = {}

    checks["01_nonempty_registered_action_set"] = len(actions) >= 2 and len(actions) == len(set(actions))
    checks["02_outcome_schema_complete"] = C.OUTCOME_REQUIRED <= _columns(outcomes)
    checks["03_observable_schema_complete"] = C.OBSERVABLE_REQUIRED <= _columns(observables)
    checks["04_source_manifest_schema"] = manifest.get("schema") == "OPAL_HTE_CANONICAL_SOURCE_MANIFEST_V1"
    formal = cfg.get("run_role") == C.EVIDENCE_ROLE
    checks["05_measured_physical_outcomes"] = (
        (
            manifest.get("physical_measurements") is True
            or (
                not formal
                and manifest.get("synthetic_physical_measurement_surrogate") is True
            )
        )
        and manifest.get("model_generated_outcomes") is False
    )
    checks["06_license_pass"] = manifest.get("license_status") == "PASS"
    checks["07_mapping_pre_outcome_freeze"] = (
        manifest.get("bundle_selection_algorithm_frozen_before_any_outcome_access") is True
        and manifest.get("mapping_frozen_before_locked_outcome_access") is True
        and manifest.get("bundle_selected_from_development_families_only") is True
    )
    checks["08_static_potential_outcome_contract"] = (
        manifest.get("static_potential_outcomes_supported") is True
        and manifest.get("carryover_or_order_effect_status") in {
            "ABSENT_BY_PARALLEL_DESIGN", "CONTROLLED_BY_REGISTERED_BLOCKING"
        }
    )
    checks["09_no_interference_contract"] = (
        manifest.get("interference_status") in {
            "ABSENT_BY_PHYSICAL_ISOLATION", "CONTROLLED_BY_REGISTERED_BLOCKING"
        }
    )
    checks["10_canonical_hashes_match_manifest"] = (
        manifest.get("canonical_files", {}).get(C.OUTCOME_FILE)
        == C.sha256_file(canonical_dir / C.OUTCOME_FILE)
        and manifest.get("canonical_files", {}).get(C.OBSERVABLE_FILE)
        == C.sha256_file(canonical_dir / C.OBSERVABLE_FILE)
    )
    checks["11_replicate_aggregation_frozen"] = (
        manifest.get("replicate_aggregation") in {
            "NO_REPLICATES_ONE_MEASUREMENT_PER_UNIT_ACTION",
            "MEAN_WITHIN_REGISTERED_TECHNICAL_REPLICATE_BLOCK",
            "MEDIAN_WITHIN_REGISTERED_TECHNICAL_REPLICATE_BLOCK",
        }
    )
    checks["11b_capacity_action_mapping_bound"] = (
        manifest.get("registered_actions_nested") is True
        and manifest.get("bundle_outcomes_all_measured") is True
        and manifest.get("utility_aggregation")
        == "MAX_MEASURED_YIELD_WITHIN_FROZEN_BUNDLE_MINUS_REGISTERED_COST"
        and len(str(manifest.get("action_bundle_registry_sha256", ""))) == 64
    )

    if outcomes and C.OUTCOME_REQUIRED <= _columns(outcomes):
        _safe(checks, "12_valid_partitions", lambda: all(r["partition"] in C.PARTITIONS for r in outcomes))
        family_partition: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in outcomes:
            family_partition[(row["dataset_id"], row["family_id"])].add(row["partition"])
        checks["13_family_level_partitions_disjoint"] = all(
            len(partitions) == 1 for partitions in family_partition.values()
        )
        keys = [C.unit_action_key(row) for row in outcomes]
        checks["14_unique_unit_action_rows"] = len(keys) == len(set(keys))
        checks["15_all_registered_actions_only"] = all(r["action_id"] in actions for r in outcomes)
        _safe(checks, "16_every_row_physically_measured", lambda: all(C.as_bool(r["measured"]) for r in outcomes))
        _safe(checks, "17_outcomes_finite_and_in_bounds", lambda: all(
            float(cfg["outcome_bounds"][0]) <= C.as_float(r["outcome"], "outcome") <= float(cfg["outcome_bounds"][1])
            for r in outcomes
        ))
        _safe(checks, "18_costs_finite_nonnegative", lambda: all(
            C.as_float(r["action_cost"], "action_cost") >= 0 for r in outcomes
        ))
        checks["19_source_row_hash_present"] = all(
            len(str(r["source_row_sha256"])) == 64 for r in outcomes
        )
        by_unit: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for row in outcomes:
            by_unit[C.unit_key(row)].add(row["action_id"])
        checks["20_complete_action_coverage_every_unit"] = (
            bool(by_unit) and all(v == set(actions) for v in by_unit.values())
        )
        strata_action: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in outcomes:
            strata_action[(row["partition"], row["stratum"])].add(row["action_id"])
        checks["21_positive_support_every_partition_stratum"] = (
            bool(strata_action) and all(v == set(actions) for v in strata_action.values())
        )
        observed_partitions = {r["partition"] for r in outcomes}
        checks["22_three_partitions_present"] = observed_partitions == C.PARTITIONS
    else:
        for n in range(12, 23):
            checks.setdefault(f"{n:02d}_outcome_checks_blocked_by_schema", False)

    if observables and C.OBSERVABLE_REQUIRED <= _columns(observables):
        _safe(checks, "23_observables_are_decision_time_only", lambda: all(
            C.as_bool(r["available_before_decision"]) for r in observables
        ))
        checks["24_no_locked_outcome_stage_in_observables"] = all(
            r["source_stage"] in {"PRE_EXPERIMENT_DESCRIPTOR", "PILOT_MEASUREMENT"}
            for r in observables
        )
        obs_keys = [(C.unit_key(r), r["feature_name"]) for r in observables]
        checks["25_unique_feature_per_unit"] = len(obs_keys) == len(set(obs_keys))
        _safe(checks, "26_features_finite", lambda: all(
            bool(str(r["feature_name"]).strip())
            and __import__("math").isfinite(C.as_float(r["feature_value"], "feature_value"))
            for r in observables
        ))
        outcome_units = {C.unit_key(r) for r in outcomes}
        observable_units = {C.unit_key(r) for r in observables}
        checks["27_observable_outcome_units_identical"] = outcome_units == observable_units
        obs_partition: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        for row in observables:
            obs_partition[C.unit_key(row)].add(row["partition"])
        checks["28_observable_unit_partition_unique"] = all(len(v) == 1 for v in obs_partition.values())
    else:
        for n in range(23, 29):
            checks.setdefault(f"{n:02d}_observable_checks_blocked_by_schema", False)

    # The source manifest must bind the canonicalization code and input archive,
    # not merely name them.
    checks["29_raw_source_snapshot_bound"] = (
        len(str(manifest.get("raw_source_sha256", ""))) == 64
        and len(str(manifest.get("canonicalization_code_sha256", ""))) == 64
    )
    checks["30_no_author_pending"] = "AUTHOR_PENDING" not in json.dumps(
        {"config": cfg, "manifest": manifest}, sort_keys=True
    )
    checks["31_formal_dataset_specific_protocol_frozen"] = (
        not formal or (
            cfg.get("protocol_status") == "FROZEN_DATASET_SPECIFIC"
            and cfg.get("external_evaluation_authorized") is True
        )
    )
    checks["31b_formal_governance_bindings_complete"] = (
        not formal or all(
            bool(cfg.get(path_key))
            and len(str(cfg.get(hash_key, ""))) == 64
            for path_key, hash_key in (
                ("dataset_specific_protocol_path", "dataset_specific_protocol_sha256"),
                ("power_report_path", "power_report_sha256"),
            )
        )
    )
    checks["32_smoke_cannot_be_evidence"] = (
        not cfg.get("synthetic_fixture", False)
        or cfg.get("run_role") == C.NON_EVIDENTIARY_ROLE
    )

    failed = [name for name, ok in checks.items() if not ok]
    status = "HTE_COMPATIBILITY_AUDIT_PASS" if not failed else "HTE_COMPATIBILITY_AUDIT_FAIL"
    result = {
        "schema": "OPAL_HTE_COMPATIBILITY_AUDIT_V1",
        "status": status, "run_role": cfg.get("run_role"),
        "formal_evidence_eligible": bool(not failed and formal),
        "n_checks": len(checks), "n_failed": len(failed),
        "failed": failed, "checks": checks,
        "n_outcome_rows": len(outcomes), "n_observable_rows": len(observables),
        "n_units": len({C.unit_key(r) for r in outcomes}),
        "n_families": len({(r["dataset_id"], r["family_id"]) for r in outcomes}),
        "action_counts": dict(Counter(r.get("action_id", "") for r in outcomes)),
        "config_sha256": C.sha256_file(config_path),
        "canonical_outcome_sha256": C.sha256_file(canonical_dir / C.OUTCOME_FILE),
        "canonical_observable_sha256": C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
        "source_manifest_sha256": C.sha256_file(canonical_dir / C.SOURCE_MANIFEST),
    }
    if report_dir is not None:
        report_dir = Path(report_dir)
        C.write_json(report_dir / "hte_compatibility_audit.json", result)
        C.write_csv(
            report_dir / "hte_compatibility_checks.csv",
            [{"check": k, "pass": v} for k, v in checks.items()],
        )
    return result
