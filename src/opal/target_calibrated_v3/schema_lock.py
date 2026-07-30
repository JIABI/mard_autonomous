"""Stage A: outcome-independent schema eligibility and deterministic splitting."""
from __future__ import annotations

import itertools
import re
import time
from pathlib import Path
from typing import Any

from .common import (
    V3ContractError,
    csv_header,
    parse_bool,
    read_csv_rows,
    read_json,
    reject_forbidden_columns,
    require_columns,
    require_unique,
    resolve_record_path,
    sha256_file,
    stable_fraction,
    write_csv_rows,
    write_json,
)


UNIT_COLUMNS = [
    "unit_id",
    "cluster_id",
    "decision_time_features_available",
    "seen_in_opened_development",
]
ACTION_COLUMNS = [
    "action_id",
    "dataset_specific_action_id",
    "candidate_priority",
    "planned_for_dataset",
    "candidate_eligible",
]
PLANNED_ASSAY_COLUMNS = ["unit_id", "action_id", "assay_planned"]


def _manifest_files(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, Path]:
    records = manifest.get("files")
    if not isinstance(records, dict):
        raise V3ContractError("manifest files must be an object")
    required = {"units", "actions", "planned_assays"}
    missing = sorted(required - set(records))
    if missing:
        raise V3ContractError(f"manifest is missing file records: {missing}")
    return {
        label: resolve_record_path(manifest_path, records[label])
        for label in sorted(required)
    }


def _manifest_binding_files(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, Path]:
    """Resolve optional governance records that must be bound into the seal."""
    records = manifest.get("binding_records", {})
    if not isinstance(records, dict):
        raise V3ContractError("manifest binding_records must be an object")
    return {
        str(label): resolve_record_path(manifest_path, record)
        for label, record in sorted(records.items())
    }


def _validate_manifest_attestation(
    manifest: dict[str, Any], cfg: dict[str, Any]
) -> None:
    contract = cfg["schema_lock"]
    checks = {
        "schema": manifest.get("schema") == contract["manifest_schema"],
        "manifest_kind": (
            manifest.get("manifest_kind")
            == contract["required_manifest_kind"]
        ),
        "independent_broker": parse_bool(
            manifest.get("created_by_independent_broker", False),
            label="created_by_independent_broker",
        ),
        "outcome_columns_absent": parse_bool(
            manifest.get("outcome_columns_physically_absent", False),
            label="outcome_columns_physically_absent",
        ),
        "outcome_storage_inaccessible": parse_bool(
            manifest.get("outcome_storage_inaccessible_to_stage_a", False),
            label="outcome_storage_inaccessible_to_stage_a",
        ),
        "broker_attestation": bool(
            str(manifest.get("independent_broker_attestation", "")).strip()
        ),
        "target_id": bool(str(manifest.get("target_id", "")).strip()),
        "release_id": bool(str(manifest.get("release_id", "")).strip()),
        "source_design_manifest_sha256": bool(
            re.fullmatch(
                r"[0-9a-f]{64}",
                str(manifest.get("source_design_manifest_sha256", "")).lower(),
            )
        ),
    }
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        raise V3ContractError(f"broker manifest attestation failed: {failed}")


def _select_panel(
    actions: list[dict[str, str]], cfg: dict[str, Any]
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    for row in actions:
        try:
            priority = int(row["candidate_priority"])
        except ValueError as exc:
            raise V3ContractError(
                f"invalid candidate priority for {row['action_id']!r}"
            ) from exc
        if (
            parse_bool(
                row["planned_for_dataset"],
                label=f"{row['action_id']}.planned_for_dataset",
            )
            and parse_bool(
                row["candidate_eligible"],
                label=f"{row['action_id']}.candidate_eligible",
            )
        ):
            eligible.append({**row, "candidate_priority": priority})
    eligible.sort(key=lambda row: (row["candidate_priority"], row["action_id"]))
    desired = int(cfg["schema_lock"]["desired_panel_size"])
    selected = eligible[:desired]
    return selected


def _eligible_units(units: list[dict[str, str]]) -> list[dict[str, str]]:
    output = []
    for row in units:
        complete = parse_bool(
            row["decision_time_features_available"],
            label=f"{row['unit_id']}.decision_time_features_available",
        )
        seen = parse_bool(
            row["seen_in_opened_development"],
            label=f"{row['unit_id']}.seen_in_opened_development",
        )
        if complete and not seen:
            output.append(row)
    return output


def _assign_partitions(
    units: list[dict[str, str]], cfg: dict[str, Any]
) -> list[dict[str, str]]:
    split = cfg["target_split"]
    partitions = split["partitions"]
    total_fraction = sum(float(item["fraction"]) for item in partitions)
    if abs(total_fraction - 1.0) > 1e-12:
        raise V3ContractError("target split fractions must sum to one")
    cumulative: list[tuple[float, str]] = []
    edge = 0.0
    for item in partitions:
        edge += float(item["fraction"])
        cumulative.append((edge, str(item["name"])))
    group_column = str(split["group_column"]).strip()
    if not group_column:
        raise V3ContractError("target split group_column is blank")
    blank_groups = [
        row["unit_id"] for row in units if not str(row.get(group_column, "")).strip()
    ]
    if blank_groups:
        raise V3ContractError(
            f"blank target split groups in {group_column}: {blank_groups[:20]}"
        )
    group_to_partition: dict[str, str] = {}
    for group_id in sorted({row[group_column] for row in units}):
        fraction = stable_fraction(group_id, str(split["salt"]))
        partition = next(
            name for upper, name in cumulative if fraction < upper or upper == 1.0
        )
        group_to_partition[group_id] = partition
    assignments: list[dict[str, str]] = []
    for row in sorted(units, key=lambda item: item["unit_id"]):
        assignment = {
            "unit_id": row["unit_id"],
            "cluster_id": row["cluster_id"],
            "partition": group_to_partition[row[group_column]],
            "decision_time_features_available": "true",
            "seen_in_opened_development": "false",
        }
        if group_column not in assignment:
            assignment[group_column] = row[group_column]
        assignments.append(assignment)
    return assignments


def run_schema_lock(
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate and seal an outcome-independent target-design manifest."""
    manifest_path = manifest_path.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    cfg = read_json(config_path)
    manifest = read_json(manifest_path)
    _validate_manifest_attestation(manifest, cfg)
    files = _manifest_files(manifest_path, manifest)
    binding_files = _manifest_binding_files(manifest_path, manifest)
    forbidden = cfg["schema_lock"]["forbidden_column_tokens"]
    split_group_column = str(cfg["target_split"]["group_column"]).strip()
    required_unit_columns = list(UNIT_COLUMNS)
    if split_group_column not in required_unit_columns:
        required_unit_columns.append(split_group_column)
    required_by_file = {
        "units": required_unit_columns,
        "actions": ACTION_COLUMNS,
        "planned_assays": PLANNED_ASSAY_COLUMNS,
    }
    for label, path in files.items():
        header = csv_header(path)
        require_columns(path, header, required_by_file[label])
        reject_forbidden_columns(path, header, forbidden)
    units = read_csv_rows(files["units"])
    actions = read_csv_rows(files["actions"])
    planned = read_csv_rows(files["planned_assays"])
    require_unique(units, ["unit_id"], label="unit manifest")
    require_unique(actions, ["action_id"], label="action manifest")
    require_unique(
        actions, ["dataset_specific_action_id"], label="dataset action mapping"
    )
    require_unique(planned, ["unit_id", "action_id"], label="planned assay matrix")
    known_units = {row["unit_id"] for row in units}
    known_actions = {row["action_id"] for row in actions}
    for row in planned:
        if row["unit_id"] not in known_units or row["action_id"] not in known_actions:
            raise V3ContractError("planned assay row references an unknown ID")
    selected = _select_panel(actions, cfg)
    eligible_units = _eligible_units(units)
    independent_clusters = {
        str(row["cluster_id"]).strip() for row in eligible_units
    }
    selected_ids = {row["action_id"] for row in selected}
    planned_pairs = {
        (row["unit_id"], row["action_id"])
        for row in planned
        if parse_bool(
            row["assay_planned"],
            label=f"{row['unit_id']}/{row['action_id']}.assay_planned",
        )
    }
    missing_design_pairs = sorted(
        (row["unit_id"], action_id)
        for row, action_id in itertools.product(eligible_units, selected_ids)
        if (row["unit_id"], action_id) not in planned_pairs
    )
    reasons: list[str] = []
    if len(selected) < int(cfg["schema_lock"]["minimum_panel_size"]):
        reasons.append("INSUFFICIENT_DATASET_SPECIFIC_ACTION_PANEL")
    if len(eligible_units) < int(
        cfg["schema_lock"]["minimum_feature_complete_units_provisional"]
    ):
        reasons.append("INSUFFICIENT_FEATURE_COMPLETE_UNSEEN_UNITS")
    if (
        cfg["schema_lock"].get("require_one_unit_per_inference_cluster", False)
        and len(independent_clusters) != len(eligible_units)
    ):
        reasons.append("MULTIUNIT_CLUSTERS_UNSUPPORTED_BY_IID_INFERENCE")
    if missing_design_pairs:
        reasons.append("SELECTED_PANEL_NOT_PLANNED_FOR_EVERY_ELIGIBLE_UNIT")
    assignments = _assign_partitions(eligible_units, cfg)
    split_groups = {
        str(row[split_group_column]).strip() for row in eligible_units
    }
    partition_counts: dict[str, int] = {}
    for row in assignments:
        partition_counts[row["partition"]] = (
            partition_counts.get(row["partition"], 0) + 1
        )
    for item in cfg["target_split"]["partitions"]:
        if partition_counts.get(str(item["name"]), 0) < int(
            item["minimum_feature_complete_units"]
        ):
            reasons.append(f"INSUFFICIENT_{item['name']}_UNITS")
    status = "STAGE_A_GO" if not reasons else "STAGE_A_NO_GO"
    output_dir.mkdir(parents=True)
    panel_path = output_dir / "selected_panel.csv"
    partition_path = output_dir / "unit_partitions.csv"
    result_path = output_dir / "schema_lock_result.json"
    seal_path = output_dir / "stage_a_seal.json"
    write_csv_rows(
        panel_path,
        [
            {
                "panel_rank": index,
                "action_id": row["action_id"],
                "dataset_specific_action_id": row["dataset_specific_action_id"],
                "candidate_priority": row["candidate_priority"],
            }
            for index, row in enumerate(selected, start=1)
        ],
        [
            "panel_rank",
            "action_id",
            "dataset_specific_action_id",
            "candidate_priority",
        ],
    )
    write_csv_rows(
        partition_path,
        assignments,
        [
            "unit_id",
            "cluster_id",
            *(
                [split_group_column]
                if split_group_column not in {"unit_id", "cluster_id"}
                else []
            ),
            "partition",
            "decision_time_features_available",
            "seen_in_opened_development",
        ],
    )
    result = {
        "schema": "OPAL_V3_STAGE_A_SCHEMA_LOCK_RESULT_V1",
        "status": status,
        "target_id": manifest["target_id"],
        "release_id": manifest["release_id"],
        "n_manifest_units": len(units),
        "n_feature_complete_unseen_units": len(eligible_units),
        "n_independent_inference_clusters": len(independent_clusters),
        "split_group_column": split_group_column,
        "n_target_split_groups": len(split_groups),
        "n_selected_panel_actions": len(selected),
        "partition_counts": partition_counts,
        "no_go_reasons": sorted(set(reasons)),
        "missing_design_pair_count": len(missing_design_pairs),
        "missing_design_pair_examples": [
            {"unit_id": unit_id, "action_id": action_id}
            for unit_id, action_id in missing_design_pairs[:20]
        ],
        "null_count_available_at_stage_a": False,
        "outcome_values_available_at_stage_a": False,
        "confirmatory_evaluation_authorized": False,
    }
    write_json(result_path, result)
    seal = {
        "schema": "OPAL_V3_STAGE_A_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "target_id": manifest["target_id"],
        "outcome_values_used": False,
        "truth_strata_used": False,
        "confirmatory_evaluation_authorized": False,
        "hashes": {
            "config": sha256_file(config_path),
            "broker_manifest": sha256_file(manifest_path),
            "broker_units": sha256_file(files["units"]),
            "broker_actions": sha256_file(files["actions"]),
            "broker_planned_assays": sha256_file(files["planned_assays"]),
            "implementation": sha256_file(Path(__file__).resolve()),
            "selected_panel": sha256_file(panel_path),
            "unit_partitions": sha256_file(partition_path),
            "schema_lock_result": sha256_file(result_path),
            "binding_records": {
                label: sha256_file(path)
                for label, path in sorted(binding_files.items())
            },
        },
    }
    write_json(seal_path, seal)
    result["stage_a_seal_sha256"] = sha256_file(seal_path)
    return result
