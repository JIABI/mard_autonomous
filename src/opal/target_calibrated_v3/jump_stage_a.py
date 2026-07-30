"""Outcome-blind JUMP-native Stage-A readiness and schema lock.

This module may read only broker-released design records.  It must never read
images, profiles, morphology, retrieval scores, image-derived quality control
or any other target outcome.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .common import (
    V3ContractError,
    csv_header,
    finite_number,
    parse_bool,
    read_csv_rows,
    read_json,
    reject_forbidden_columns,
    require_columns,
    require_unique,
    resolve_record_path,
    sha256_file,
    write_json,
)
from .schema_lock import run_schema_lock


JUMP_ADAPTER_SCHEMA = "OPAL_V3_JUMP_STAGE_A_BROKER_MANIFEST_V1"
JUMP_FREEZE_SCHEMA = "OPAL_V3_JUMP_NATIVE_ADAPTER_FREEZE_V1"
PLACEHOLDER_TOKENS = {
    "replace",
    "template",
    "placeholder",
    "tbd",
    "unknown",
    "unresolved",
    "not_yet",
}
REQUIRED_BINDING_RECORDS = {
    "source_design_manifest",
    "adapter_freeze",
    "author_nonaccess_attestation",
    "broker_independence_attestation",
    "access_log_snapshot",
    "native_cost_evidence",
    "preprocessing_bundle_manifest",
    "external_gallery_manifest",
    "failure_taxonomy",
}
JUMP_UNIT_COLUMNS = [
    "canonical_inchikey",
    "split_group_id",
    "structure_record_available_pre_imaging",
    "planned_plate_map_present",
    "planned_channel_manifest_complete",
    "planned_cross_site_replicate_pattern_present",
    "source_library_id",
]
JUMP_ACTION_COLUMNS = [
    "channel_bundle",
    "is_fallback_action",
    "is_authorized_increment",
]
JUMP_PLANNED_COLUMNS = [
    "planned_channel_bundle",
    "planned_replicate_count",
    "planned_site_count",
    "pre_imaging_design_row_id",
]


def _meaningful(value: Any, *, label: str) -> str:
    token = str(value).strip()
    lowered = token.lower()
    if (
        not token
        or any(item in lowered for item in PLACEHOLDER_TOKENS)
        or token.startswith("<")
    ):
        raise V3ContractError(f"{label}: unresolved or placeholder value")
    return token


def _sha256(value: Any, *, label: str) -> str:
    token = str(value).strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise V3ContractError(f"{label}: expected a 64-character SHA-256")
    return token


def _channels(value: Any, *, label: str) -> tuple[str, ...]:
    aliases = {
        "DNA": "DNA",
        "RNA": "RNA",
        "ER": "ER",
        "AGP": "AGP",
        "MITO": "MITO",
        "MITOCHONDRIA": "MITO",
    }
    raw = [
        item.strip().upper()
        for item in re.split(r"[|,;+]", str(value))
        if item.strip()
    ]
    try:
        parsed = tuple(aliases[item] for item in raw)
    except KeyError as exc:
        raise V3ContractError(f"{label}: unsupported channel {exc.args[0]!r}") from exc
    if len(set(parsed)) != len(parsed):
        raise V3ContractError(f"{label}: duplicate channels")
    return parsed


def _binding_files(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, Path]:
    records = manifest.get("binding_records")
    if not isinstance(records, dict):
        raise V3ContractError("binding_records must be an object")
    missing = sorted(REQUIRED_BINDING_RECORDS - set(records))
    if missing:
        raise V3ContractError(f"missing JUMP binding records: {missing}")
    return {
        label: resolve_record_path(manifest_path, records[label])
        for label in sorted(REQUIRED_BINDING_RECORDS)
    }


def _input_files(
    manifest_path: Path, manifest: dict[str, Any]
) -> dict[str, Path]:
    records = manifest.get("files")
    if not isinstance(records, dict):
        raise V3ContractError("manifest files must be an object")
    required = {"units", "actions", "planned_assays"}
    missing = sorted(required - set(records))
    if missing:
        raise V3ContractError(f"missing JUMP Stage-A inputs: {missing}")
    return {
        label: resolve_record_path(manifest_path, records[label])
        for label in sorted(required)
    }


def _validate_attestations(
    manifest: dict[str, Any], cfg: dict[str, Any]
) -> None:
    adapter = cfg["jump_adapter"]
    checks = {
        "adapter_schema": manifest.get("adapter_schema") == JUMP_ADAPTER_SCHEMA,
        "target_id": manifest.get("target_id") == adapter["target_id"],
        "created_by_independent_broker": parse_bool(
            manifest.get("created_by_independent_broker", False),
            label="created_by_independent_broker",
        ),
        "source_design_manifest_predates_measurement": parse_bool(
            manifest.get(
                "source_design_manifest_predates_imaging_or_response_measurement",
                False,
            ),
            label="source_design_manifest_predates_imaging_or_response_measurement",
        ),
        "no_post_assay_survival": not parse_bool(
            manifest.get(
                "metadata_release_uses_post_assay_survival_or_qc", True
            ),
            label="metadata_release_uses_post_assay_survival_or_qc",
        ),
        "design_only_overlap": parse_bool(
            manifest.get(
                "development_overlap_audit_uses_design_fields_only", False
            ),
            label="development_overlap_audit_uses_design_fields_only",
        ),
        "scaffold_split_frozen": parse_bool(
            manifest.get("scaffold_split_frozen", False),
            label="scaffold_split_frozen",
        ),
    }
    failed = [label for label, passed in checks.items() if not passed]
    if failed:
        raise V3ContractError(f"JUMP broker attestation failed: {failed}")
    for field in [
        "broker_name",
        "access_control_owner",
        "broker_independence_basis",
        "author_nonaccess_attestation",
        "independent_broker_attestation",
        "access_log_id",
        "release_id",
    ]:
        _meaningful(manifest.get(field, ""), label=field)


def _validate_adapter_freeze(
    freeze: dict[str, Any],
    bindings: dict[str, Path],
) -> dict[str, Any]:
    if freeze.get("schema") != JUMP_FREEZE_SCHEMA:
        raise V3ContractError("invalid JUMP adapter-freeze schema")
    k2 = _channels(freeze.get("k2_channels", ""), label="k2_channels")
    k4 = _channels(freeze.get("k4_channels", ""), label="k4_channels")
    if set(k2) != {"DNA", "RNA"} or len(k2) != 2:
        raise V3ContractError("K2 must be exactly DNA|RNA")
    if (
        len(k4) != 4
        or not {"DNA", "RNA"}.issubset(k4)
        or len(set(k4) & {"ER", "AGP", "MITO"}) != 2
    ):
        raise V3ContractError(
            "K4 must contain DNA, RNA and exactly two of ER, AGP and Mito"
        )
    for field in [
        "query_reference_split_salt",
        "distance_metric",
        "tie_breaking_rule",
        "cost_utility_scale_mapping",
    ]:
        _meaningful(freeze.get(field, ""), label=field)
    if not parse_bool(
        freeze.get("target_fitted_normalization_forbidden", False),
        label="target_fitted_normalization_forbidden",
    ):
        raise V3ContractError("target-fitted normalization must be forbidden")
    if not parse_bool(
        freeze.get("native_incremental_cost_frozen", False),
        label="native_incremental_cost_frozen",
    ):
        raise V3ContractError("native incremental cost is not frozen")
    if not parse_bool(
        freeze.get("image_failure_taxonomy_frozen", False),
        label="image_failure_taxonomy_frozen",
    ):
        raise V3ContractError("image failure taxonomy is not frozen")
    cost = finite_number(
        freeze.get("native_incremental_cost"),
        label="native_incremental_cost",
    )
    margin = finite_number(
        freeze.get("strict_positive_gain_margin"),
        label="strict_positive_gain_margin",
    )
    if cost < 0 or margin <= 0:
        raise V3ContractError("cost must be non-negative and margin strictly positive")
    bounds = freeze.get("executed_gain_bounds")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise V3ContractError("executed_gain_bounds must contain [lower, upper]")
    lower = finite_number(bounds[0], label="executed_gain_bounds[0]")
    upper = finite_number(bounds[1], label="executed_gain_bounds[1]")
    if lower > -1.0 - cost or upper < 1.0 - cost or lower >= upper:
        raise V3ContractError(
            "executed gain bounds do not contain the exact costed range"
        )
    hash_bindings = {
        "native_cost_evidence_sha256": "native_cost_evidence",
        "preprocessing_bundle_sha256": "preprocessing_bundle_manifest",
        "external_gallery_sha256": "external_gallery_manifest",
        "failure_taxonomy_sha256": "failure_taxonomy",
    }
    for field, binding_label in hash_bindings.items():
        registered = _sha256(freeze.get(field, ""), label=field)
        observed = sha256_file(bindings[binding_label])
        if registered != observed:
            raise V3ContractError(
                f"{field} does not bind {binding_label}"
            )
    return {
        "k2_channels": list(k2),
        "k4_channels": list(k4),
        "native_incremental_cost": cost,
        "strict_positive_gain_margin": margin,
        "executed_gain_bounds": [lower, upper],
    }


def _validate_design_tables(
    files: dict[str, Path],
    cfg: dict[str, Any],
    freeze_summary: dict[str, Any],
) -> dict[str, Any]:
    required = {
        "units": JUMP_UNIT_COLUMNS,
        "actions": JUMP_ACTION_COLUMNS,
        "planned_assays": JUMP_PLANNED_COLUMNS,
    }
    forbidden = cfg["schema_lock"]["forbidden_column_tokens"]
    for label, path in files.items():
        header = csv_header(path)
        require_columns(path, header, required[label])
        reject_forbidden_columns(path, header, forbidden)
    units = read_csv_rows(files["units"])
    actions = read_csv_rows(files["actions"])
    planned = read_csv_rows(files["planned_assays"])
    if not units:
        raise V3ContractError("JUMP units.csv contains no units")
    require_unique(units, ["canonical_inchikey"], label="canonical compound")
    require_unique(units, ["cluster_id"], label="inference cluster")
    inchikey = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
    for row in units:
        if not inchikey.fullmatch(row["canonical_inchikey"].strip().upper()):
            raise V3ContractError(
                f"{row['unit_id']}: invalid canonical InChIKey"
            )
        _meaningful(row["split_group_id"], label=f"{row['unit_id']}.split_group_id")
        _meaningful(
            row["source_library_id"], label=f"{row['unit_id']}.source_library_id"
        )
        for field in [
            "structure_record_available_pre_imaging",
            "planned_plate_map_present",
            "planned_channel_manifest_complete",
            "planned_cross_site_replicate_pattern_present",
        ]:
            if not parse_bool(row[field], label=f"{row['unit_id']}.{field}"):
                raise V3ContractError(f"{row['unit_id']}: {field} is false")
    require_unique(actions, ["action_id"], label="JUMP action")
    by_action = {row["action_id"]: row for row in actions}
    if set(by_action) != {"K2", "K4"}:
        raise V3ContractError("JUMP Stage A requires exactly K2 and one frozen K4")
    expected_bundles = {
        "K2": tuple(freeze_summary["k2_channels"]),
        "K4": tuple(freeze_summary["k4_channels"]),
    }
    for action_id, row in by_action.items():
        if _channels(
            row["channel_bundle"], label=f"{action_id}.channel_bundle"
        ) != expected_bundles[action_id]:
            raise V3ContractError(f"{action_id}: channel bundle disagrees with freeze")
        is_fallback = parse_bool(
            row["is_fallback_action"], label=f"{action_id}.is_fallback_action"
        )
        is_increment = parse_bool(
            row["is_authorized_increment"],
            label=f"{action_id}.is_authorized_increment",
        )
        if (action_id == "K2") != is_fallback or (action_id == "K4") != is_increment:
            raise V3ContractError(f"{action_id}: invalid action role")
    require_unique(
        planned,
        ["unit_id", "action_id"],
        label="JUMP planned assay matrix",
    )
    for row in planned:
        action_id = row["action_id"]
        if action_id not in expected_bundles:
            raise V3ContractError(f"planned row has unknown action {action_id!r}")
        if _channels(
            row["planned_channel_bundle"],
            label=f"{row['unit_id']}/{action_id}.planned_channel_bundle",
        ) != expected_bundles[action_id]:
            raise V3ContractError(
                f"{row['unit_id']}/{action_id}: planned channels disagree with freeze"
            )
        try:
            replicates = int(row["planned_replicate_count"])
            sites = int(row["planned_site_count"])
        except ValueError as exc:
            raise V3ContractError("planned replicate/site counts must be integers") from exc
        if replicates < 2 or sites < 2:
            raise V3ContractError(
                f"{row['unit_id']}/{action_id}: cross-site replicate plan is insufficient"
            )
        _meaningful(
            row["pre_imaging_design_row_id"],
            label=f"{row['unit_id']}/{action_id}.pre_imaging_design_row_id",
        )
    return {
        "n_manifest_units": len(units),
        "n_scaffold_split_groups": len(
            {row["split_group_id"].strip() for row in units}
        ),
        "n_actions": len(actions),
        "n_planned_rows": len(planned),
    }


def _validate_jump_packet(
    manifest_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    cfg = read_json(config_path)
    _validate_attestations(manifest, cfg)
    bindings = _binding_files(manifest_path, manifest)
    files = _input_files(manifest_path, manifest)
    source_hash = _sha256(
        manifest.get("source_design_manifest_sha256", ""),
        label="source_design_manifest_sha256",
    )
    if source_hash != sha256_file(bindings["source_design_manifest"]):
        raise V3ContractError(
            "source_design_manifest_sha256 does not bind source_design_manifest"
        )
    freeze = read_json(bindings["adapter_freeze"])
    freeze_summary = _validate_adapter_freeze(freeze, bindings)
    table_summary = _validate_design_tables(files, cfg, freeze_summary)
    return {
        "schema": "OPAL_V3_JUMP_STAGE_A_ADAPTER_VALIDATION_V1",
        "status": "PASS",
        "target_id": manifest["target_id"],
        "release_id": manifest["release_id"],
        "outcome_values_used": False,
        "image_or_profile_data_used": False,
        "freeze": freeze_summary,
        "design": table_summary,
        "binding_hashes": {
            label: sha256_file(path) for label, path in sorted(bindings.items())
        },
    }


def run_jump_stage_a_readiness(
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate a JUMP broker packet and, only if valid, run generic Stage A."""
    manifest_path = manifest_path.resolve()
    config_path = config_path.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise V3ContractError(f"refusing to overwrite non-empty output: {output_dir}")
    try:
        adapter_validation = _validate_jump_packet(manifest_path, config_path)
    except (V3ContractError, OSError, ValueError) as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "schema": "OPAL_V3_JUMP_STAGE_A_READINESS_RESULT_V1",
            "status": "STAGE_A_NO_GO",
            "target_selected": False,
            "outcome_access_authorized": False,
            "outcome_values_used": False,
            "image_or_profile_data_used": False,
            "blockers": [str(exc)],
        }
        write_json(output_dir / "jump_stage_a_readiness_result.json", result)
        return result
    try:
        result = run_schema_lock(manifest_path, config_path, output_dir)
    except (V3ContractError, OSError, ValueError) as exc:
        output_dir.mkdir(parents=True, exist_ok=True)
        result = {
            "schema": "OPAL_V3_JUMP_STAGE_A_READINESS_RESULT_V1",
            "status": "STAGE_A_NO_GO",
            "target_selected": False,
            "outcome_access_authorized": False,
            "outcome_values_used": False,
            "image_or_profile_data_used": False,
            "blockers": [str(exc)],
        }
        write_json(output_dir / "jump_stage_a_readiness_result.json", result)
        return result
    adapter_path = output_dir / "jump_adapter_validation.json"
    write_json(adapter_path, adapter_validation)
    result_path = output_dir / "schema_lock_result.json"
    result.update(
        {
            "jump_native_adapter_validated": True,
            "image_or_profile_data_used": False,
            "stage_a_eligible": result["status"] == "STAGE_A_GO",
            "target_selected": False,
        }
    )
    write_json(result_path, result)
    seal_path = output_dir / "stage_a_seal.json"
    seal = read_json(seal_path)
    seal["hashes"]["schema_lock_result"] = sha256_file(result_path)
    seal["hashes"]["jump_adapter_validation"] = sha256_file(adapter_path)
    seal["hashes"]["jump_adapter_implementation"] = sha256_file(
        Path(__file__).resolve()
    )
    write_json(seal_path, seal)
    result["stage_a_seal_sha256"] = sha256_file(seal_path)
    return result
