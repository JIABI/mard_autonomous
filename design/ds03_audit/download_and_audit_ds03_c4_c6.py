#!/usr/bin/env python3
"""Download pinned scalar Causal Chambers datasets and audit C4–C6."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import stat
import zipfile
from pathlib import Path

import pandas as pd
import requests
import yaml


PROJECT = Path(__file__).resolve().parents[2]
DS03 = PROJECT / "external_data" / "ds03"
METADATA = DS03 / "causal-chamber-metadata"
DIRECTORY = METADATA / "datasets" / "directory.yaml"
OLD_REGISTRY = PROJECT / "governance" / "OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY.csv"
RAW = DS03 / "raw"
ARCHIVES = RAW / "archives"
EXTRACTED = RAW / "extracted"
DERIVED = DS03 / "derived" / "c4_c6_audit_v1"
SALT = "OPAL-DS03-C4C6-20260726-v1"

ADMIN = {"timestamp", "config", "counter", "flag", "intervention", "image_file"}
ACTUATOR_PATTERNS = (
    r"^hatch$",
    r"^pot_",
    r"^osr_",
    r"^v_",
    r"^load_",
    r"^red$",
    r"^green$",
    r"^blue$",
    r"^pol_",
)


def digest(path: Path, algorithm: str = "sha256") -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_extract(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    target_root = target.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            destination = (target / member.filename).resolve()
            if target_root not in destination.parents and destination != target_root:
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        handle.extractall(target)


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    with requests.get(url, stream=True, timeout=(15, 180)) as response:
        response.raise_for_status()
        with temporary.open("wb") as handle:
            for block in response.iter_content(1024 * 1024):
                if block:
                    handle.write(block)
    temporary.replace(output)


def numeric_monotone(series: pd.Series) -> tuple[bool, int]:
    values = pd.to_numeric(series, errors="coerce")
    finite = values.notna()
    if finite.sum() < 2:
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        finite = parsed.notna()
        values = parsed
    if finite.sum() < 2:
        return False, int((~finite).sum())
    clean = values[finite]
    return bool(clean.is_monotonic_increasing), int((~finite).sum())


def classify(columns: list[str]) -> tuple[list[str], list[str]]:
    actuators = [
        name
        for name in columns
        if any(re.search(pattern, name) for pattern in ACTUATOR_PATTERNS)
    ]
    sensors = [
        name
        for name in columns
        if name not in ADMIN and name not in actuators
    ]
    return actuators, sensors


def experiment_csvs(dataset_root: Path) -> list[Path]:
    excluded = ("variables", "config", "manifest", "protocol")
    return sorted(
        path
        for path in dataset_root.rglob("*.csv")
        if not any(token in path.name.lower() for token in excluded)
    )


def assigned_split(dataset: str, experiment: str) -> str:
    value = int(hashlib.sha256(f"{dataset}|{experiment}|{SALT}".encode()).hexdigest(), 16)
    bucket = value % 10
    return "TRAIN" if bucket < 6 else ("CALIBRATION" if bucket < 8 else "LOCKED_EVALUATION")


def audit_dataset(name: str, entry: dict, old: dict) -> tuple[dict, list[dict]]:
    image = bool(entry["image"])
    common = {
        "dataset_id": name,
        "chamber_type": entry["chamber"],
        "image_dataset": str(image).lower(),
        "pinned_url": entry["url"],
        "pinned_md5": entry["md5"],
        "license": old.get("license", "CC BY 4.0"),
    }
    if image:
        return (
            {
                **common,
                "archive_sha256": "",
                "archive_md5_verified": "NOT_DOWNLOADED",
                "n_experiments": 0,
                "n_rows": 0,
                "ordered_timestamp_experiments": 0,
                "n_actuator_columns": old.get("n_actuators", ""),
                "n_sensor_columns": old.get("n_sensors", ""),
                "c1_ordered": old.get("c1_ordered", "UNVERIFIED"),
                "c2_two_probes": old.get("c2_two_probes", "UNVERIFIED"),
                "c3_tracker_response": old.get("c3_tracker_response", "UNVERIFIED"),
                "c4_splits": "NOT_AUDITED_IMAGE_REPRESENTATION_OUT_OF_SCOPE",
                "c5_reproducible": "NOT_AUDITED_IMAGE_REPRESENTATION_OUT_OF_SCOPE",
                "c6_recycling_label": "NOT_AUDITED",
                "study4a_scalar_score_constructible": "false",
                "final_status": "EXCLUDED_IMAGE_REPRESENTATION_CONTRACT_REQUIRED",
                "reason": "Excluded before measurement inspection: image features require a separate representation and compute contract.",
            },
            [],
        )

    archive = ARCHIVES / f"{name}.zip"
    if not archive.exists():
        download(entry["url"], archive)
    observed_md5 = digest(archive, "md5")
    if observed_md5 != entry["md5"]:
        return (
            {
                **common,
                "archive_sha256": digest(archive),
                "archive_md5_verified": "FAIL",
                "n_experiments": 0,
                "n_rows": 0,
                "ordered_timestamp_experiments": 0,
                "n_actuator_columns": 0,
                "n_sensor_columns": 0,
                "c1_ordered": "FAIL",
                "c2_two_probes": "FAIL",
                "c3_tracker_response": "FAIL",
                "c4_splits": "FAIL_ARCHIVE_HASH",
                "c5_reproducible": "FAIL_ARCHIVE_HASH",
                "c6_recycling_label": "NOT_AUDITED",
                "study4a_scalar_score_constructible": "false",
                "final_status": "BLOCKED_ARCHIVE_HASH_MISMATCH",
                "reason": f"Expected MD5 {entry['md5']}; observed {observed_md5}.",
            },
            [],
        )

    target = EXTRACTED / name
    if not target.exists():
        safe_extract(archive, EXTRACTED)
    candidate_roots = [target] + [p for p in EXTRACTED.glob(f"**/{name}") if p.is_dir()]
    dataset_root = next((p for p in candidate_roots if experiment_csvs(p)), None)
    if dataset_root is None:
        raise FileNotFoundError(f"No extracted measurement CSVs for {name}")

    files = experiment_csvs(dataset_root)
    session_rows: list[dict] = []
    schemas: set[tuple[str, ...]] = set()
    all_actuators: set[str] = set()
    all_sensors: set[str] = set()
    total_rows = 0
    ordered_count = 0
    parse_pass = True
    for path in files:
        try:
            frame = pd.read_csv(path)
        except Exception as exc:
            parse_pass = False
            session_rows.append(
                {
                    "dataset_id": name,
                    "experiment": path.stem,
                    "relative_path": path.relative_to(dataset_root).as_posix(),
                    "file_sha256": digest(path),
                    "n_rows": "",
                    "timestamp_ordered": "false",
                    "timestamp_missing": "",
                    "split": assigned_split(name, path.stem),
                    "parse_status": f"FAIL:{type(exc).__name__}",
                }
            )
            continue
        columns = [str(value) for value in frame.columns]
        schemas.add(tuple(columns))
        actuators, sensors = classify(columns)
        all_actuators.update(actuators)
        all_sensors.update(sensors)
        total_rows += len(frame)
        ordered, timestamp_missing = (
            numeric_monotone(frame["timestamp"])
            if "timestamp" in frame
            else (False, len(frame))
        )
        ordered_count += int(ordered)
        session_rows.append(
            {
                "dataset_id": name,
                "experiment": path.stem,
                "relative_path": path.relative_to(dataset_root).as_posix(),
                "file_sha256": digest(path),
                "n_rows": len(frame),
                "timestamp_ordered": str(ordered).lower(),
                "timestamp_missing": timestamp_missing,
                "split": assigned_split(name, path.stem),
                "parse_status": "PASS",
            }
        )

    n_experiments = len(files)
    all_ordered = ordered_count == n_experiments and n_experiments > 0
    c1 = "PASS" if all_ordered else "FAIL"
    c2 = "PASS" if len(all_sensors) >= 2 else "FAIL"
    c3 = (
        "PASS"
        if all_actuators and all_sensors and any("intervention" in schema for schema in schemas)
        else "FAIL"
    )
    split_counts = {
        split: sum(row.get("split") == split for row in session_rows)
        for split in ("TRAIN", "CALIBRATION", "LOCKED_EVALUATION")
    }
    experiment_split = (
        n_experiments >= 3
        and all_ordered
        and all(count > 0 for count in split_counts.values())
    )
    longest = max((int(row["n_rows"]) for row in session_rows if row["n_rows"] != ""), default=0)
    if experiment_split:
        c4 = "PASS_EXPERIMENT_LEVEL"
    elif all_ordered and longest >= 300:
        c4 = "PASS_TIME_SEGMENT_DESCRIPTIVE_ONLY"
    else:
        c4 = "FAIL"
    c5 = (
        "PASS"
        if parse_pass and all_ordered and len(schemas) == 1 and observed_md5 == entry["md5"]
        else "FAIL"
    )
    readme = (METADATA / "datasets" / name / "README.md").read_text(errors="replace")
    randomized = bool(re.search(r"randomi[sz]ed|picked randomly", readme, flags=re.I))
    c6 = (
        "RANDOMIZED_ACTION_NO_PROPENSITY"
        if randomized
        else (
            "ARCHIVAL_INTERVENTIONAL_DESCRIPTIVE"
            if any("intervention" in schema for schema in schemas)
            else "OBSERVATIONAL_DESCRIPTIVE"
        )
    )
    constructible = c1 == c2 == c3 == "PASS" and c4.startswith("PASS") and c5 == "PASS"
    final = (
        "C1_C5_PASS_C6_DESCRIPTIVE"
        if constructible
        else "BLOCKED_MEASUREMENT_COMPATIBILITY"
    )
    return (
        {
            **common,
            "archive_sha256": digest(archive),
            "archive_md5_verified": "PASS",
            "n_experiments": n_experiments,
            "n_rows": total_rows,
            "ordered_timestamp_experiments": ordered_count,
            "n_actuator_columns": len(all_actuators),
            "n_sensor_columns": len(all_sensors),
            "c1_ordered": c1,
            "c2_two_probes": c2,
            "c3_tracker_response": c3,
            "c4_splits": c4,
            "c5_reproducible": c5,
            "c6_recycling_label": c6,
            "study4a_scalar_score_constructible": str(constructible).lower(),
            "final_status": final,
            "reason": (
                f"experiment splits train/calibration/locked={split_counts}; "
                "timestamp rows are repeated measurements, not independent units"
            ),
        },
        session_rows,
    )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_read_only() -> None:
    for path in RAW.rglob("*"):
        if path.is_file():
            path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="required acknowledgement")
    args = parser.parse_args()
    if not args.download:
        raise SystemExit("Use --download to execute the frozen audit.")

    directory = yaml.safe_load(DIRECTORY.read_text())["datasets"]
    old_rows = {
        row["dataset_id"]: row
        for row in csv.DictReader(OLD_REGISTRY.open(newline=""))
    }
    audit_rows: list[dict] = []
    session_rows: list[dict] = []
    for name, entry in directory.items():
        row, sessions = audit_dataset(name, entry, old_rows.get(name, {}))
        audit_rows.append(row)
        session_rows.extend(sessions)
        print(
            json.dumps(
                {
                    "dataset": name,
                    "status": row["final_status"],
                    "n_experiments": row["n_experiments"],
                }
            ),
            flush=True,
        )

    # Preserve the metadata-only template row in the exclusion audit.
    if "template_v1" in old_rows and "template_v1" not in directory:
        audit_rows.append(
            {
                "dataset_id": "template_v1",
                "chamber_type": "template",
                "image_dataset": "false",
                "pinned_url": "",
                "pinned_md5": "",
                "license": old_rows["template_v1"].get("license", "CC BY 4.0"),
                "archive_sha256": "",
                "archive_md5_verified": "NOT_A_DATASET_IN_PINNED_DIRECTORY",
                "n_experiments": 0,
                "n_rows": 0,
                "ordered_timestamp_experiments": 0,
                "n_actuator_columns": 0,
                "n_sensor_columns": 0,
                "c1_ordered": "NOT_APPLICABLE",
                "c2_two_probes": "NOT_APPLICABLE",
                "c3_tracker_response": "NOT_APPLICABLE",
                "c4_splits": "NOT_APPLICABLE",
                "c5_reproducible": "NOT_APPLICABLE",
                "c6_recycling_label": "NOT_APPLICABLE",
                "study4a_scalar_score_constructible": "false",
                "final_status": "EXCLUDED_TEMPLATE_NOT_RELEASED_DATASET",
                "reason": "Metadata template is not an archive listed in the pinned dataset directory.",
            }
        )

    write_csv(DERIVED / "OPAL_CAUSAL_CHAMBERS_TASK_REGISTRY_V2.csv", audit_rows)
    write_csv(DERIVED / "OPAL_CAUSAL_CHAMBERS_SESSION_MANIFEST_V1.csv", session_rows)
    scalar = [row for row in audit_rows if row.get("study4a_scalar_score_constructible") == "true"]
    maximum_sessions = max((int(row["n_experiments"]) for row in scalar), default=0)
    at_least_104 = [row["dataset_id"] for row in scalar if int(row["n_experiments"]) >= 104]
    all_eight = bool(at_least_104) and any(
        row["c6_recycling_label"] == "RANDOMIZED_PROPENSITY_SUPPORTED"
        for row in scalar
        if row["dataset_id"] in at_least_104
    )
    if all_eight:
        decision = "START_STUDY_4A_LOCKED_PHYSICAL_EVALUATION"
    elif scalar:
        decision = "DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY"
    else:
        decision = "DO_NOT_START_STUDY_4A"
    report = {
        "schema": "OPAL_DS03_C4_C6_AUDIT_REPORT_V1",
        "status": "PASS",
        "dataset_repository_commit": "6da4e646cf62bc902f87911c866298a8c98ad2eb",
        "package_commit": "9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6",
        "n_directory_datasets": len(directory),
        "n_scalar_archives_downloaded": sum(row["archive_md5_verified"] == "PASS" for row in audit_rows),
        "n_image_datasets_excluded_before_measurement_inspection": sum(
            row["final_status"] == "EXCLUDED_IMAGE_REPRESENTATION_CONTRACT_REQUIRED"
            for row in audit_rows
        ),
        "n_c1_c5_scalar_constructible": len(scalar),
        "maximum_independent_sessions_in_one_dataset": maximum_sessions,
        "datasets_with_at_least_104_independent_sessions": at_least_104,
        "propensity_supported_datasets": [
            row["dataset_id"]
            for row in scalar
            if row["c6_recycling_label"] == "RANDOMIZED_PROPENSITY_SUPPORTED"
        ],
        "study4a_decision": decision,
        "study4a_reason": (
            "No scalar task provides both >=104 independent experiment sessions and "
            "logged per-action propensities. Timestamp rows were not re-labelled as independent units."
            if not all_eight
            else "All frozen go/no-go conditions passed."
        ),
    }
    (DERIVED / "OPAL_DS03_C4_C6_AUDIT_REPORT_V1.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    make_read_only()
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
