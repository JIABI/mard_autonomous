#!/usr/bin/env python3
"""Build the cpg0012 planned unit and replicate-role manifests.

Only design metadata acquired by audit_public_design_metadata.py is read.
No profile, image, QC or morphology-derived object is accepted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ROLE_SALT = "OPAL_CPG0012_REPLICATE_ROLE_V1"
SPLIT_SALT = "OPAL_CPG0012_TARGET_SPLIT_V1_20260729"


class ManifestError(RuntimeError):
    """Raised when the public design records cannot support the adapter."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_rows(path: Path, delimiter: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [
            {key: value.strip() for key, value in row.items()}
            for row in csv.DictReader(handle, delimiter=delimiter)
        ]


def write_rows(
    path: Path,
    rows: Iterable[dict[str, Any]],
    columns: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def split_for_group(split_group_id: str) -> tuple[str, float]:
    token = sha256_text(f"{SPLIT_SALT}|{split_group_id}")
    fraction = int(token[:16], 16) / float(16**16)
    if fraction < 0.10:
        return "TARGET_TUNING", fraction
    if fraction < 0.55:
        return "TARGET_CERTIFICATION", fraction
    return "FINAL_LOCK", fraction


def structure_cluster(sample: str, smiles: str) -> tuple[str, str]:
    normalized = "".join(smiles.split())
    if normalized:
        return "PROVIDED_SMILES_EXACT", sha256_text(f"SMILES|{normalized}")
    return "BROAD_SAMPLE_FALLBACK", sha256_text(f"SAMPLE|{sample}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit_dir = args.audit_dir.resolve()
    output = args.output.resolve()
    metadata = audit_dir / "design_metadata"
    barcode_path = metadata / "platemaps/barcode_platemap.csv"
    templates_dir = metadata / "platemaps/templates"
    compounds_path = metadata / "compound_annotations/cdrp_compounds.tsv"
    required = [barcode_path, templates_dir, compounds_path]
    if not all(path.exists() for path in required):
        raise ManifestError("design-metadata audit outputs are incomplete")

    barcode_rows = read_rows(barcode_path, ",")
    compound_rows = read_rows(compounds_path, "\t")
    if len(barcode_rows) != 405:
        raise ManifestError(f"unexpected barcode count: {len(barcode_rows)}")
    barcodes = [row["Assay_Plate_Barcode"] for row in barcode_rows]
    if len(barcodes) != len(set(barcodes)):
        raise ManifestError("duplicate assay plate barcode")

    annotations: dict[str, dict[str, str]] = {}
    for row in compound_rows:
        sample = row["broad_sample"]
        if sample in annotations:
            raise ManifestError(f"duplicate compound annotation: {sample}")
        annotations[sample] = row

    planned_wells: list[dict[str, Any]] = []
    missing_templates: list[str] = []
    template_row_counts: Counter[int] = Counter()
    duplicate_template_rows_removed = 0
    for barcode in barcode_rows:
        plate_map_name = barcode["Plate_Map_Name"]
        template = templates_dir / f"{plate_map_name}.txt"
        if not template.is_file():
            missing_templates.append(plate_map_name)
            continue
        rows = read_rows(template, "\t")
        if len(rows) < 1:
            raise ManifestError(
                f"platemap {plate_map_name} has invalid row count {len(rows)}"
            )
        rows_by_well: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            rows_by_well[row["well_position"]].append(row)
        deduplicated_rows = []
        for well_position, repeated in sorted(rows_by_well.items()):
            samples = {row["broad_sample"] for row in repeated}
            solvents = {row["solvent"] for row in repeated}
            if len(samples) != 1 or len(solvents) != 1:
                raise ManifestError(
                    f"platemap {plate_map_name} has conflicting duplicate "
                    f"well {well_position}"
                )
            deduplicated_rows.append(repeated[0])
            duplicate_template_rows_removed += len(repeated) - 1
        rows = deduplicated_rows
        if len(rows) > 384:
            raise ManifestError(
                f"platemap {plate_map_name} has {len(rows)} unique physical wells"
            )
        template_row_counts[len(rows)] += 1
        for row in rows:
            sample = row["broad_sample"]
            annotation = annotations.get(sample, {})
            planned_wells.append(
                {
                    "planned_well_id": (
                        f"{barcode['Assay_Plate_Barcode']}:{row['well_position']}"
                    ),
                    "assay_plate_barcode": barcode["Assay_Plate_Barcode"],
                    "plate_map_name": plate_map_name,
                    "well_position": row["well_position"],
                    "broad_sample": sample,
                    "planned_concentration_mM": row["mmoles_per_liter"],
                    "solvent": row["solvent"],
                    "is_target_treatment": bool(sample),
                    "annotation_present": bool(annotation),
                    "cpd_name": annotation.get("cpd_name", ""),
                    "cpd_name_type": annotation.get("cpd_name_type", ""),
                    "pert_type": annotation.get("pert_type", ""),
                    "control_type": annotation.get("control_type", ""),
                    "smiles": annotation.get("smiles", ""),
                }
            )
    if missing_templates:
        raise ManifestError(f"missing platemap templates: {sorted(set(missing_templates))}")
    if not planned_wells:
        raise ManifestError("no planned wells reconstructed")

    treatment_wells = [
        row for row in planned_wells if bool(row["is_target_treatment"])
    ]
    unannotated = sorted(
        {
            row["broad_sample"]
            for row in treatment_wells
            if not bool(row["annotation_present"])
        }
    )
    wells_by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in treatment_wells:
        wells_by_sample[str(row["broad_sample"])].append(row)

    provisional_units = []
    for sample, wells in sorted(wells_by_sample.items()):
        annotation = annotations.get(sample, {})
        cluster_method, split_group_id = structure_cluster(
            sample, annotation.get("smiles", "")
        )
        provisional_units.append(
            {
                "unit_id": sample,
                "broad_sample": sample,
                "cpd_name": annotation.get("cpd_name", ""),
                "cpd_name_type": annotation.get("cpd_name_type", ""),
                "pert_type": annotation.get("pert_type", ""),
                "control_type": annotation.get("control_type", ""),
                "source_name": annotation.get("source_name", ""),
                "smiles": annotation.get("smiles", ""),
                "split_group_method": cluster_method,
                "split_group_id": split_group_id,
                "planned_replicate_count": len(wells),
                "annotation_present": bool(annotation),
            }
        )

    units_by_structure: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in provisional_units:
        units_by_structure[str(unit["split_group_id"])].append(unit)
    representative_for_structure = {
        split_group_id: sorted(
            members,
            key=lambda item: sha256_text(
                f"OPAL_CPG0012_STRUCTURE_REP_V1|{item['unit_id']}"
            ),
        )[0]["unit_id"]
        for split_group_id, members in units_by_structure.items()
    }

    unit_registry = []
    exclusion_ledger = []
    role_manifest = []
    partitions = []
    for unit in provisional_units:
        reasons = []
        if not bool(unit["annotation_present"]):
            reasons.append("MISSING_COMPOUND_ANNOTATION")
        if not str(unit["smiles"]):
            reasons.append("MISSING_STRUCTURE")
        if str(unit["pert_type"]).lower() not in {"trt", "treatment"}:
            reasons.append("NOT_ANNOTATED_TREATMENT")
        if int(unit["planned_replicate_count"]) != 4:
            reasons.append("PLANNED_REPLICATE_COUNT_NOT_FOUR")
        if (
            representative_for_structure[str(unit["split_group_id"])]
            != unit["unit_id"]
        ):
            reasons.append("DUPLICATE_EXACT_PROVIDED_STRUCTURE")
        eligible = not reasons
        partition, split_fraction = split_for_group(str(unit["split_group_id"]))
        registered = {
            **unit,
            "eligible": eligible,
            "exclusion_reason": "|".join(reasons),
            "partition": partition if eligible else "",
            "split_fraction": split_fraction,
        }
        unit_registry.append(registered)
        if reasons:
            exclusion_ledger.append(
                {
                    "unit_id": unit["unit_id"],
                    "split_group_id": unit["split_group_id"],
                    "planned_replicate_count": unit["planned_replicate_count"],
                    "exclusion_reason": "|".join(reasons),
                }
            )
            continue
        wells = wells_by_sample[str(unit["unit_id"])]
        ordered = sorted(
            wells,
            key=lambda row: sha256_text(
                f"{ROLE_SALT}|{unit['unit_id']}|"
                f"{row['assay_plate_barcode']}|{row['well_position']}"
            ),
        )
        roles = [
            "DECISION_TIME_BASE",
            "AUTHORIZED_INCREMENT_1",
            "AUTHORIZED_INCREMENT_2",
            "HELDOUT_VERIFIER",
        ]
        for rank, (well, role) in enumerate(zip(ordered, roles), start=1):
            role_manifest.append(
                {
                    "unit_id": unit["unit_id"],
                    "split_group_id": unit["split_group_id"],
                    "partition": partition,
                    "replicate_role": role,
                    "role_rank": rank,
                    "planned_well_id": well["planned_well_id"],
                    "assay_plate_barcode": well["assay_plate_barcode"],
                    "plate_map_name": well["plate_map_name"],
                    "well_position": well["well_position"],
                    "role_hash": sha256_text(
                        f"{ROLE_SALT}|{unit['unit_id']}|"
                        f"{well['assay_plate_barcode']}|{well['well_position']}"
                    ),
                }
            )
        partitions.append(
            {
                "unit_id": unit["unit_id"],
                "split_group_id": unit["split_group_id"],
                "partition": partition,
                "split_fraction": split_fraction,
            }
        )

    planned_columns = [
        "planned_well_id",
        "assay_plate_barcode",
        "plate_map_name",
        "well_position",
        "broad_sample",
        "planned_concentration_mM",
        "solvent",
        "is_target_treatment",
        "annotation_present",
        "cpd_name",
        "cpd_name_type",
        "pert_type",
        "control_type",
        "smiles",
    ]
    unit_columns = [
        "unit_id",
        "broad_sample",
        "cpd_name",
        "cpd_name_type",
        "pert_type",
        "control_type",
        "source_name",
        "smiles",
        "split_group_method",
        "split_group_id",
        "planned_replicate_count",
        "annotation_present",
        "eligible",
        "exclusion_reason",
        "partition",
        "split_fraction",
    ]
    write_rows(output / "planned_well_manifest.csv", planned_wells, planned_columns)
    write_rows(output / "unit_registry.csv", unit_registry, unit_columns)
    write_rows(
        output / "exclusion_ledger.csv",
        exclusion_ledger,
        [
            "unit_id",
            "split_group_id",
            "planned_replicate_count",
            "exclusion_reason",
        ],
    )
    write_rows(
        output / "replicate_role_manifest.csv",
        role_manifest,
        [
            "unit_id",
            "split_group_id",
            "partition",
            "replicate_role",
            "role_rank",
            "planned_well_id",
            "assay_plate_barcode",
            "plate_map_name",
            "well_position",
            "role_hash",
        ],
    )
    write_rows(
        output / "unit_partitions.csv",
        partitions,
        ["unit_id", "split_group_id", "partition", "split_fraction"],
    )

    eligible_units = [row for row in unit_registry if bool(row["eligible"])]
    partition_counts = Counter(row["partition"] for row in eligible_units)
    replicate_counts = Counter(
        int(row["planned_replicate_count"]) for row in provisional_units
    )
    reasons = Counter()
    for row in exclusion_ledger:
        for reason in str(row["exclusion_reason"]).split("|"):
            reasons[reason] += 1
    status = (
        "STAGE_A_DESIGN_GO__PROFILE_OUTCOMES_REMAIN_UNOPENED"
        if len(eligible_units) >= 3000
        and partition_counts["TARGET_TUNING"] >= 150
        and partition_counts["TARGET_CERTIFICATION"] >= 1253
        and partition_counts["FINAL_LOCK"] >= 1253
        else "STAGE_A_NO_GO"
    )
    source_hashes = {
        "design_audit": sha256_file(audit_dir / "design_audit.json"),
        "barcode_platemap": sha256_file(barcode_path),
        "compound_annotations": sha256_file(compounds_path),
        "download_manifest": sha256_file(audit_dir / "download_manifest.csv"),
    }
    result = {
        "schema": "OPAL_CPG0012_PLANNED_MANIFEST_SUMMARY_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": status,
        "audit_boundary": {
            "design_metadata_only": True,
            "profiles_used": False,
            "images_used": False,
            "morphology_qc_used": False,
            "post_assay_survival_used_for_eligibility": False,
        },
        "counts": {
            "assay_plate_barcodes": len(barcode_rows),
            "planned_wells": len(planned_wells),
            "planned_treatment_wells": len(treatment_wells),
            "blank_or_control_wells": len(planned_wells) - len(treatment_wells),
            "unique_broad_samples_in_platemaps": len(wells_by_sample),
            "unique_exact_provided_structure_clusters": len(units_by_structure),
            "eligible_independent_units": len(eligible_units),
            "replicate_role_rows": len(role_manifest),
            "unannotated_platemap_samples": len(unannotated),
            "duplicate_platemap_rows_removed": duplicate_template_rows_removed,
        },
        "planned_replicate_count_distribution": {
            str(key): value for key, value in sorted(replicate_counts.items())
        },
        "platemap_template_row_count_distribution": {
            str(key): value for key, value in sorted(template_row_counts.items())
        },
        "partition_counts": dict(sorted(partition_counts.items())),
        "exclusion_reason_counts": dict(sorted(reasons.items())),
        "identity_limit": (
            "Exact provided SMILES prevent visible duplicate structures from "
            "crossing partitions; stereochemical/tautomer canonicalization "
            "has not been independently verified."
        ),
        "source_hashes": source_hashes,
    }
    write_json(output / "planned_manifest_summary.json", result)
    output_hashes = {
        path.name: sha256_file(path)
        for path in sorted(output.iterdir())
        if path.is_file() and path.name != "stage_a_design_seal.json"
    }
    seal = {
        "schema": "OPAL_CPG0012_STAGE_A_DESIGN_SEAL_V1",
        "created_utc": result["created_utc"],
        "status": status,
        "source_hashes": source_hashes,
        "output_hashes": output_hashes,
        "profiles_opened": False,
        "final_outcomes_opened": False,
    }
    write_json(output / "stage_a_design_seal.json", seal)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if status.startswith("STAGE_A_DESIGN_GO") else 2


if __name__ == "__main__":
    raise SystemExit(main())
