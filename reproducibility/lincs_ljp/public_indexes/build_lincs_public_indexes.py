#!/usr/bin/env python3
"""Reconstruct public LINCS--LJP episode and component indexes.

This script uses only the four public metadata/outcome-table sources needed to
reconstruct membership and the frozen deterministic component split.  It does
not open the Level-5 expression matrix, decode GR outcome values, fit a model,
select a rule, or reproduce certification/final outcomes.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_SOURCE_SHA256 = {
    "41467_2017_1383_MOESM5_ESM.txt":
        "ac74d5e002f9e8125bc544da09fc487ab8fd0521602f9dcf15bb1b674dc0572e",
    "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz":
        "88c6ca5ff8bb3cf3af22c2eb8cbe769f9ae8e305a760959b18711877d730d61c",
    "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz":
        "000171e8ce17cb00a3e80a907d97f0bc4218077eb4cb2ac03f4e0f9f4f2e5493",
    "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz":
        "b78284478d62029f600d4397334c538d363123110affd2454bf0055bd0678e01",
}
EXPECTED_COMPONENT_COUNTS = {
    "LEARN": 42,
    "CALIBRATION": 21,
    "CERTIFICATION": 21,
    "FINAL_LOCK": 21,
}
EXPECTED_EPISODE_COUNTS = {
    "LEARN": 1649,
    "CALIBRATION": 750,
    "CERTIFICATION": 790,
    "FINAL_LOCK": 860,
}
EPISODE_FILENAME = "lincs_ljp_episode_index.csv"
COMPONENT_FILENAME = "lincs_ljp_component_map.csv"
SCHEMA_FILENAME = "LINCS_LJP_PUBLIC_INDEX_SCHEMA.md"
VALIDATION_FILENAME = "LINCS_LJP_PUBLIC_INDEX_VALIDATION.json"
HASH_FILENAME = "LINCS_LJP_PUBLIC_INDEX_SHA256SUMS.txt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_perturbagen_public_fields(path: Path) -> dict[str, dict[str, str]]:
    values: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {
            "pert_id",
            "canonical_smiles",
            "inchi_key",
            "pert_iname",
            "pert_type",
        }
        if reader.fieldnames is None or set(reader.fieldnames) != required:
            raise ValueError("PERT_METADATA_HEADER_INVALID")
        for row in reader:
            if row["pert_type"].strip() != "trt_cp":
                continue
            pert_id = row["pert_id"].strip()
            for field in ("pert_iname", "canonical_smiles", "inchi_key"):
                value = row[field].strip()
                if value and value.casefold() not in {
                    "na", "n/a", "null", "none", "-666"
                }:
                    values[pert_id][field].add(value)

    resolved: dict[str, dict[str, str]] = {}
    for pert_id, fields in values.items():
        resolved[pert_id] = {
            field: "|".join(sorted(candidates, key=lambda x: x.encode("utf-8")))
            for field, candidates in fields.items()
        }
    return resolved


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--pipeline-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    pipeline_root = args.pipeline_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_hashes = {
        name: sha256_file(source_dir / name) for name in EXPECTED_SOURCE_SHA256
    }
    if source_hashes != EXPECTED_SOURCE_SHA256:
        raise ValueError("PUBLIC_SOURCE_HASH_MISMATCH")

    execution_dir = pipeline_root / "EXECUTION"
    sys.path.insert(0, str(execution_dir))
    from gate1lib import frame_builder as frame_module  # noqa: PLC0415

    lock_path = pipeline_root / "DATA_CONTRACT" / "OFFICIAL_PAYLOAD_LOCK.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    l1000_fields = tuple(lock["join_contract"]["l1000_fields"])
    sig_raw = (source_dir / "GSE70138_Broad_LINCS_sig_info_2017-03-06.txt.gz").read_bytes()
    pert_raw = (source_dir / "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz").read_bytes()
    cell_raw = (source_dir / "GSE70138_Broad_LINCS_cell_info_2017-04-28.txt.gz").read_bytes()
    gr_raw = (source_dir / "41467_2017_1383_MOESM5_ESM.txt").read_bytes()

    source_manifest_sha256 = hashlib.sha256(
        (pipeline_root / "SOURCE_ACQUISITION" / "SOURCE_SPEC.json").read_bytes()
    ).hexdigest()
    frame, _ = frame_module._build_frame(
        sig_raw_gzip=sig_raw,
        pert_raw_gzip=pert_raw,
        cell_raw_gzip=cell_raw,
        gr_raw=gr_raw,
        l1000_fields=l1000_fields,
        source_manifest_sha256=source_manifest_sha256,
        expectations=frame_module._OFFICIAL_EXPECTATIONS,
        gr_reader=frame_module._MemoryGrReader(gr_raw),
    )

    public_fields = read_perturbagen_public_fields(
        source_dir / "GSE70138_Broad_LINCS_pert_info_2017-03-06.txt.gz"
    )
    component_identifier = {
        component_bytes: hashlib.sha256(component_bytes).hexdigest()
        for component_bytes in frame.component_members
    }
    partition_by_component = {
        component: partition
        for partition, components in frame.partition_components.items()
        for component in components
    }

    ordered_records = [frame.records[key] for key in frame.primary_episode_bytes]
    episode_rows: list[dict[str, object]] = []
    component_episode_count: Counter[bytes] = Counter()
    for index, record in enumerate(ordered_records, start=1):
        pert_id = record.key.direct_id
        fields = public_fields.get(pert_id, {})
        episode_rows.append(
            {
                "episode_index": index,
                "episode_key_sha256": hashlib.sha256(record.episode_bytes).hexdigest(),
                "batch": record.key.batch,
                "cell_id": record.key.cell,
                "pert_id": pert_id,
                "pert_iname": fields.get("pert_iname", ""),
                "dose_um": record.key.dose_um,
                "x_sig_id": record.x.sig_id,
                "z_sig_id": record.z.sig_id,
                "component_id": component_identifier[record.component_bytes],
                "partition": record.partition,
            }
        )
        component_episode_count[record.component_bytes] += 1

    component_rows: list[dict[str, object]] = []
    for component_bytes in sorted(frame.component_members):
        members = frame.component_members[component_bytes]
        if len(members) != 1:
            raise ValueError("PUBLIC_COMPONENT_NOT_SINGLETON")
        pert_id = members[0]
        fields = public_fields.get(pert_id, {})
        component_rows.append(
            {
                "component_id": component_identifier[component_bytes],
                "pert_id": pert_id,
                "pert_iname": fields.get("pert_iname", ""),
                "canonical_smiles": fields.get("canonical_smiles", ""),
                "inchi_key": fields.get("inchi_key", ""),
                "partition": partition_by_component[component_bytes],
                "episode_count": component_episode_count[component_bytes],
            }
        )

    component_counts = Counter(row["partition"] for row in component_rows)
    episode_counts = Counter(row["partition"] for row in episode_rows)
    if len(component_rows) != 105 or dict(component_counts) != EXPECTED_COMPONENT_COUNTS:
        raise ValueError("PUBLIC_COMPONENT_COUNTS_MISMATCH")
    if len(episode_rows) != 4049 or dict(episode_counts) != EXPECTED_EPISODE_COUNTS:
        raise ValueError("PUBLIC_EPISODE_COUNTS_MISMATCH")
    if len({row["episode_key_sha256"] for row in episode_rows}) != 4049:
        raise ValueError("PUBLIC_EPISODE_KEY_DUPLICATE")
    if len({row["component_id"] for row in component_rows}) != 105:
        raise ValueError("PUBLIC_COMPONENT_ID_DUPLICATE")
    if {row["component_id"] for row in episode_rows} != {
        row["component_id"] for row in component_rows
    }:
        raise ValueError("PUBLIC_COMPONENT_LINK_MISMATCH")

    episode_path = output_dir / EPISODE_FILENAME
    component_path = output_dir / COMPONENT_FILENAME
    write_csv(
        episode_path,
        [
            "episode_index",
            "episode_key_sha256",
            "batch",
            "cell_id",
            "pert_id",
            "pert_iname",
            "dose_um",
            "x_sig_id",
            "z_sig_id",
            "component_id",
            "partition",
        ],
        episode_rows,
    )
    write_csv(
        component_path,
        [
            "component_id",
            "pert_id",
            "pert_iname",
            "canonical_smiles",
            "inchi_key",
            "partition",
            "episode_count",
        ],
        component_rows,
    )

    output_hashes = {
        EPISODE_FILENAME: sha256_file(episode_path),
        COMPONENT_FILENAME: sha256_file(component_path),
    }
    validation = {
        "artifact": "LINCS_LJP_PUBLIC_INDEXES",
        "component_count": len(component_rows),
        "component_partition_counts": dict(component_counts),
        "episode_count": len(episode_rows),
        "episode_partition_counts": dict(episode_counts),
        "frame_commitments": {
            "primary_episode_set_sha256": frame.primary_episode_set_sha256,
            "retained_frame_sha256": frame.retained_frame_sha256,
            "singleton_component_set_sha256": frame.singleton_component_set_sha256,
        },
        "outcome_or_prediction_fields_included": False,
        "output_sha256": output_hashes,
        "public_source_sha256": source_hashes,
        "reconstruction_scope": (
            "public identifiers, episode membership, and frozen deterministic "
            "component partitions only"
        ),
        "schema_version": "1.0",
        "validation_result": "PASS",
    }
    validation_path = output_dir / VALIDATION_FILENAME
    validation_path.write_text(
        json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    schema_source = Path(__file__).resolve().with_name(SCHEMA_FILENAME)
    schema_path = output_dir / SCHEMA_FILENAME
    if schema_source != schema_path:
        shutil.copyfile(schema_source, schema_path)

    manifest_paths = [
        output_dir / EPISODE_FILENAME,
        output_dir / COMPONENT_FILENAME,
        schema_path,
        output_dir / VALIDATION_FILENAME,
        Path(__file__).resolve(),
    ]
    manifest_lines = [
        f"{sha256_file(path)}  {path.name}"
        for path in sorted(manifest_paths, key=lambda item: item.name)
    ]
    (output_dir / HASH_FILENAME).write_text(
        "\n".join(manifest_lines) + "\n", encoding="utf-8"
    )
    print(json.dumps(validation, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
