"""Outcome-blind-specification adapter for full-factorial measured HTE tables.

The mapping JSON must be frozen before this function opens the raw CSV.  It
defines unit/family/condition keys and nested capacity bundles.  Canonical
action outcomes are then deterministic maxima of physically measured yields
within each frozen bundle.  No bundle is selected or modified from its yield.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from opal.hte_exact import common as C


def _key(prefix: str, columns: list[str], row: dict) -> str:
    payload = [(column, str(row[column])) for column in columns]
    readable = "__".join(f"{k}={v}" for k, v in payload)
    return f"{prefix}:{readable}"


def _condition_id(columns: list[str], row: dict) -> str:
    return "|".join(f"{column}={row[column]}" for column in columns)


def _aggregate(values: list[float], method: str) -> float:
    if method == "MEAN_WITHIN_REGISTERED_TECHNICAL_REPLICATE_BLOCK":
        return float(np.mean(values))
    if method == "MEDIAN_WITHIN_REGISTERED_TECHNICAL_REPLICATE_BLOCK":
        return float(np.median(values))
    if method == "NO_REPLICATES_ONE_MEASUREMENT_PER_UNIT_ACTION":
        if len(values) != 1:
            raise C.HTEContractError(
                f"replicates found under no-replicate contract: n={len(values)}"
            )
        return float(values[0])
    raise C.HTEContractError(f"unsupported replicate aggregation: {method}")


def _validate_mapping(mapping: dict, raw_columns: set[str]) -> None:
    required = {
        "schema", "status", "source_id", "source_url", "source_version",
        "license_status", "dataset_id", "family_columns", "unit_columns",
        "condition_columns", "outcome_column", "registered_actions",
        "action_bundles", "action_costs", "family_partition",
        "numeric_feature_columns", "categorical_feature_levels",
        "replicate_aggregation", "outcome_bounds", "physical_design_contract",
        "bundle_selection_algorithm_frozen_before_any_outcome_access",
        "mapping_frozen_before_locked_outcome_access",
    }
    missing = required - set(mapping)
    if missing:
        raise C.HTEContractError(f"mapping fields missing: {sorted(missing)}")
    if mapping["schema"] != "OPAL_HTE_FULL_FACTORIAL_MAPPING_V1":
        raise C.HTEContractError("wrong mapping schema")
    if mapping["status"] != "FROZEN_BEFORE_LOCKED_OUTCOME_ACCESS":
        raise C.HTEContractError("mapping is not frozen before locked-outcome access")
    if mapping["bundle_selection_algorithm_frozen_before_any_outcome_access"] is not True:
        raise C.HTEContractError("bundle-selection algorithm was not frozen before outcome access")
    if mapping["mapping_frozen_before_locked_outcome_access"] is not True:
        raise C.HTEContractError("mapping pre-locked-outcome declaration is false")
    actions = list(mapping["registered_actions"])
    if list(mapping["action_bundles"]) != actions:
        raise C.HTEContractError("action bundle order differs from registered actions")
    previous: set[str] = set()
    for action in actions:
        bundle = list(mapping["action_bundles"][action])
        if not bundle or len(bundle) != len(set(bundle)):
            raise C.HTEContractError(f"empty or duplicate condition in bundle {action}")
        current = set(bundle)
        if previous and not previous < current:
            raise C.HTEContractError("capacity action bundles must be strictly nested")
        previous = current
    referenced = (
        list(mapping["family_columns"]) + list(mapping["unit_columns"])
        + list(mapping["condition_columns"]) + [mapping["outcome_column"]]
        + list(mapping["numeric_feature_columns"])
        + list(mapping["categorical_feature_levels"])
    )
    absent = set(referenced) - raw_columns
    if absent:
        raise C.HTEContractError(f"raw columns absent: {sorted(absent)}")


def freeze_development_action_bundles(
    raw_csv: str | Path,
    design_spec_path: str | Path,
    frozen_mapping_path: str | Path,
) -> dict:
    """Select nested condition bundles using DEVELOPMENT families only.

    The action labels, target bundle sizes, family split, aggregation and greedy
    objective must already be frozen.  Locked-evaluation outcomes are never
    parsed as numbers.  Adding or mutating them therefore cannot affect the
    selected bundle registry.
    """
    raw_csv, design_spec_path, frozen_mapping_path = map(
        Path, (raw_csv, design_spec_path, frozen_mapping_path)
    )
    spec = C.read_json(design_spec_path)
    if spec.get("status") != "FROZEN_BUNDLE_SELECTION_ALGORITHM_BEFORE_OUTCOME_ACCESS":
        raise C.HTEContractError("bundle-selection design spec is not frozen")
    if spec.get("bundle_selection_method") != "GREEDY_MAX_MEAN_BEST_MEASURED_YIELD_DEVELOPMENT_ONLY":
        raise C.HTEContractError("unsupported bundle-selection method")
    if spec.get("bundle_selection_algorithm_frozen_before_any_outcome_access") is not True:
        raise C.HTEContractError("bundle-selection pre-outcome declaration is false")
    actions = list(spec["registered_actions"])
    sizes = {a: int(spec["action_bundle_sizes"][a]) for a in actions}
    if list(sizes) != actions or sorted(sizes.values()) != list(sizes.values()):
        raise C.HTEContractError("action bundle sizes are not ordered")
    if any(size <= 0 for size in sizes.values()) or len(set(sizes.values())) != len(sizes):
        raise C.HTEContractError("action bundle sizes must be positive and strictly increasing")

    with raw_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        raw_columns = set(reader.fieldnames or [])
    needed = (
        set(spec["family_columns"]) | set(spec["unit_columns"])
        | set(spec["condition_columns"]) | {spec["outcome_column"]}
    )
    if needed - raw_columns:
        raise C.HTEContractError(f"raw columns absent: {sorted(needed - raw_columns)}")

    # Filter on metadata before parsing the outcome cell.
    dev_rows = []
    for row in rows:
        family = _key("family", list(spec["family_columns"]), row)
        partition = spec["family_partition"].get(family)
        if partition not in C.PARTITIONS:
            raise C.HTEContractError(f"family has no valid partition: {family}")
        if partition == "DEVELOPMENT":
            dev_rows.append(row)
    if not dev_rows:
        raise C.HTEContractError("no DEVELOPMENT rows for bundle selection")

    by_unit_condition: dict[tuple[str, str], list[float]] = defaultdict(list)
    all_units = set()
    all_conditions = set()
    for row in dev_rows:
        unit = _key("unit", list(spec["unit_columns"]), row)
        condition = _condition_id(list(spec["condition_columns"]), row)
        value = C.as_float(row[spec["outcome_column"]], spec["outcome_column"])
        all_units.add(unit)
        all_conditions.add(condition)
        by_unit_condition[(unit, condition)].append(value)
    complete_conditions = [
        condition for condition in sorted(all_conditions)
        if all((unit, condition) in by_unit_condition for unit in all_units)
    ]
    if len(complete_conditions) < max(sizes.values()):
        raise C.HTEContractError("insufficient complete conditions for largest capacity action")
    aggregate = spec["replicate_aggregation"]
    measured = {
        (unit, condition): _aggregate(by_unit_condition[(unit, condition)], aggregate)
        for unit in all_units for condition in complete_conditions
    }
    selected: list[str] = []
    objective_ledger = []
    for target_size in range(1, max(sizes.values()) + 1):
        candidate_scores = {}
        for condition in complete_conditions:
            if condition in selected:
                continue
            proposal = selected + [condition]
            candidate_scores[condition] = float(np.mean([
                max(measured[(unit, c)] for c in proposal)
                for unit in sorted(all_units)
            ]))
        chosen = max(candidate_scores, key=lambda c: (candidate_scores[c], c))
        selected.append(chosen)
        objective_ledger.append({
            "step": target_size, "chosen_condition": chosen,
            "development_mean_best_measured_yield": candidate_scores[chosen],
            "n_development_units": len(all_units),
            "locked_evaluation_outcomes_used": False,
        })
    bundles = {action: selected[:sizes[action]] for action in actions}
    frozen = dict(spec)
    frozen.update({
        "status": "FROZEN_BEFORE_LOCKED_OUTCOME_ACCESS",
        "action_bundles": bundles,
        "mapping_frozen_before_locked_outcome_access": True,
        "bundle_selected_from_development_families_only": True,
        "bundle_selection_design_sha256": C.sha256_file(design_spec_path),
        "raw_source_sha256": C.sha256_file(raw_csv),
        "development_family_set_sha256": C.sha256_obj(sorted({
            _key("family", list(spec["family_columns"]), row) for row in dev_rows
        })),
        "locked_evaluation_outcomes_used_for_bundle_selection": False,
        "bundle_selection_ledger": objective_ledger,
    })
    C.write_json(frozen_mapping_path, frozen)
    return {
        "status": "HTE_ACTION_BUNDLES_FROZEN_FROM_DEVELOPMENT_ONLY",
        "action_bundles": bundles,
        "n_development_units": len(all_units),
        "n_complete_conditions": len(complete_conditions),
        "locked_evaluation_outcomes_used": False,
        "frozen_mapping_sha256": C.sha256_file(frozen_mapping_path),
    }


def canonicalize(
    raw_csv: str | Path,
    mapping_path: str | Path,
    canonical_dir: str | Path,
) -> dict:
    raw_csv, mapping_path, canonical_dir = map(Path, (raw_csv, mapping_path, canonical_dir))
    mapping = C.read_json(mapping_path)
    with raw_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        raw_rows = list(reader)
        raw_columns = set(reader.fieldnames or [])
    if not raw_rows:
        raise C.HTEContractError("empty raw HTE table")
    _validate_mapping(mapping, raw_columns)
    actions = list(mapping["registered_actions"])
    bounds = [float(x) for x in mapping["outcome_bounds"]]
    replicate_method = mapping["replicate_aggregation"]

    # Unit metadata must be invariant across its condition rows.
    unit_rows: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for raw_index, row in enumerate(raw_rows):
        family = _key("family", list(mapping["family_columns"]), row)
        unit = _key("unit", list(mapping["unit_columns"]), row)
        partition = mapping["family_partition"].get(family)
        if partition not in C.PARTITIONS:
            raise C.HTEContractError(f"family has no valid frozen partition: {family}")
        key = (mapping["dataset_id"], family, unit)
        row = dict(row)
        row["_raw_index"] = raw_index
        row["_partition"] = partition
        row["_condition_id"] = _condition_id(list(mapping["condition_columns"]), row)
        unit_rows[key].append(row)

    outcome_rows = []
    observable_rows = []
    all_required_conditions = set().union(
        *(set(mapping["action_bundles"][action]) for action in actions)
    )
    for key in sorted(unit_rows):
        rows = unit_rows[key]
        partition = rows[0]["_partition"]
        if any(r["_partition"] != partition for r in rows):
            raise C.HTEContractError(f"unit crosses family partitions: {key}")
        by_condition: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_condition[row["_condition_id"]].append(row)
        missing = all_required_conditions - set(by_condition)
        if missing:
            raise C.HTEContractError(
                f"unit {key} lacks measured frozen conditions: {sorted(missing)}"
            )
        condition_yield: dict[str, float] = {}
        condition_hashes: dict[str, list[str]] = {}
        for condition in sorted(all_required_conditions):
            measured_rows = by_condition[condition]
            values = [
                C.as_float(r[mapping["outcome_column"]], mapping["outcome_column"])
                for r in measured_rows
            ]
            if any(v < bounds[0] or v > bounds[1] for v in values):
                raise C.HTEContractError(
                    f"outcome outside frozen bounds for {key}/{condition}"
                )
            condition_yield[condition] = _aggregate(values, replicate_method)
            condition_hashes[condition] = [
                C.sha256_obj({
                    "raw_index": r["_raw_index"],
                    "condition": condition,
                    "raw_row": {k: v for k, v in r.items() if not k.startswith("_")},
                })
                for r in measured_rows
            ]
        for action in actions:
            bundle = list(mapping["action_bundles"][action])
            measured_value = max(condition_yield[c] for c in bundle)
            source_hash = C.sha256_obj(
                [h for condition in bundle for h in condition_hashes[condition]]
            )
            outcome_rows.append({
                "dataset_id": key[0], "family_id": key[1],
                "partition": partition, "unit_id": key[2],
                "stratum": "EVALUATION_ONLY_NOT_IN_DECISION_LEDGER",
                "action_id": action, "outcome": measured_value,
                "action_cost": float(mapping["action_costs"][action]),
                "measured": True, "source_row_sha256": source_hash,
            })

        first = rows[0]
        for column in mapping["numeric_feature_columns"]:
            values = {C.as_float(r[column], column) for r in rows}
            if len(values) != 1:
                raise C.HTEContractError(
                    f"numeric descriptor {column} varies within unit {key}"
                )
            observable_rows.append({
                "dataset_id": key[0], "family_id": key[1],
                "partition": partition, "unit_id": key[2],
                "feature_name": f"numeric::{column}",
                "feature_value": next(iter(values)),
                "available_before_decision": True,
                "source_stage": "PRE_EXPERIMENT_DESCRIPTOR",
            })
        for column, levels in mapping["categorical_feature_levels"].items():
            observed = {str(r[column]) for r in rows}
            if len(observed) != 1:
                raise C.HTEContractError(
                    f"categorical descriptor {column} varies within unit {key}"
                )
            value = next(iter(observed))
            if value not in levels:
                raise C.HTEContractError(
                    f"unregistered category {column}={value!r}"
                )
            for level in levels:
                observable_rows.append({
                    "dataset_id": key[0], "family_id": key[1],
                    "partition": partition, "unit_id": key[2],
                    "feature_name": f"onehot::{column}::{level}",
                    "feature_value": float(value == level),
                    "available_before_decision": True,
                    "source_stage": "PRE_EXPERIMENT_DESCRIPTOR",
                })
    canonical_dir.mkdir(parents=True, exist_ok=True)
    C.write_csv(canonical_dir / C.OUTCOME_FILE, outcome_rows)
    C.write_csv(canonical_dir / C.OBSERVABLE_FILE, observable_rows)
    contract = mapping["physical_design_contract"]
    manifest = {
        "schema": "OPAL_HTE_CANONICAL_SOURCE_MANIFEST_V1",
        "source_id": mapping["source_id"], "source_url": mapping["source_url"],
        "source_version": mapping["source_version"],
        "license_status": mapping["license_status"],
        "physical_measurements": True, "model_generated_outcomes": False,
        "bundle_selection_algorithm_frozen_before_any_outcome_access": True,
        "mapping_frozen_before_locked_outcome_access": True,
        "bundle_selected_from_development_families_only": True,
        "static_potential_outcomes_supported": bool(
            contract["static_potential_outcomes_supported"]
        ),
        "carryover_or_order_effect_status": contract[
            "carryover_or_order_effect_status"
        ],
        "interference_status": contract["interference_status"],
        "replicate_aggregation": replicate_method,
        "registered_actions_nested": True,
        "bundle_outcomes_all_measured": True,
        "utility_aggregation": "MAX_MEASURED_YIELD_WITHIN_FROZEN_BUNDLE_MINUS_REGISTERED_COST",
        "action_bundle_registry_sha256": C.sha256_obj(mapping["action_bundles"]),
        "raw_source_sha256": C.sha256_file(raw_csv),
        "mapping_sha256": C.sha256_file(mapping_path),
        "canonicalization_code_sha256": C.sha256_file(Path(__file__)),
        "canonical_files": {
            C.OUTCOME_FILE: C.sha256_file(canonical_dir / C.OUTCOME_FILE),
            C.OBSERVABLE_FILE: C.sha256_file(canonical_dir / C.OBSERVABLE_FILE),
        },
    }
    C.write_json(canonical_dir / C.SOURCE_MANIFEST, manifest)
    return {
        "status": "HTE_FULL_FACTORIAL_CANONICALIZATION_COMPLETE",
        "n_raw_rows": len(raw_rows), "n_units": len(unit_rows),
        "n_outcome_rows": len(outcome_rows),
        "n_observable_rows": len(observable_rows),
        "raw_source_sha256": manifest["raw_source_sha256"],
        "mapping_sha256": manifest["mapping_sha256"],
    }
