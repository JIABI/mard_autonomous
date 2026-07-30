#!/usr/bin/env python3
"""Create an outcome-blind hash partition for PRISM 23Q2.

Only the CSV header of the outcome matrix is read. No matrix body row or
compound response is opened by this program.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MATRIX = (
    ROOT
    / "external_data/hte/PRISM23Q2/raw/"
    "Repurposing_Public_23Q2_Extended_Primary_Data_Matrix.csv"
)
CELL_META = (
    ROOT
    / "external_data/hte/PRISM23Q2/raw/"
    "Repurposing_Public_23Q2_Cell_Line_Meta_Data.csv"
)
MODEL_META = (
    ROOT
    / "external_data/hte/HTE06_DEPMAP24Q4_CCLE/raw/Model.csv"
)
OUTPUT = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_V1.csv"
SEAL = ROOT / "governance/OPAL_HTE08_PRISM23Q2_PARTITION_SEAL_V1.json"
NAMESPACE = "OPAL_HTE08_PRISM23Q2_PARTITION_V1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    if OUTPUT.exists() or SEAL.exists():
        print("refusing to overwrite the versioned PRISM partition", file=sys.stderr)
        return 1
    with MATRIX.open(newline="") as handle:
        header = next(csv.reader(handle))
    depmap_ids = [item for item in header[1:] if item.startswith("ACH-")]
    if len(depmap_ids) != 919 or len(set(depmap_ids)) != 919:
        print("unexpected PRISM matrix header", file=sys.stderr)
        return 1

    ordered = sorted(
        depmap_ids,
        key=lambda item: hashlib.sha256(
            f"{NAMESPACE}|{item}".encode()
        ).hexdigest(),
    )
    n = len(ordered)
    n_development = round(0.45 * n)
    n_calibration = round(0.25 * n)
    partition_map = {}
    for index, depmap_id in enumerate(ordered):
        if index < n_development:
            partition = "DEVELOPMENT"
        elif index < n_development + n_calibration:
            partition = "CALIBRATION"
        else:
            partition = "LOCKED_EVALUATION"
        partition_map[depmap_id] = partition

    cell = pd.read_csv(CELL_META, dtype=str, keep_default_na=False)
    cell = (
        cell.sort_values(["depmap_id", "culture", "row_id"], kind="mergesort")
        .groupby("depmap_id", as_index=False)
        .agg(
            prism_ccle_name=("ccle_name", "first"),
            prism_cultures=("culture", lambda values: "|".join(sorted(set(values)))),
            prism_pool_ids=("pool_id", lambda values: "|".join(sorted(set(values)))),
        )
    )
    model = pd.read_csv(MODEL_META, dtype=str, keep_default_na=False)
    model_columns = {
        "ModelID": "depmap_id",
        "ModelConditionID": "model_condition_id",
        "ModelName": "depmap_model_name",
        "CCLEName": "depmap_ccle_name",
        "OncotreePrimaryDisease": "oncotree_primary_disease",
        "OncotreeLineage": "oncotree_lineage",
        "OncotreeSubtype": "oncotree_subtype",
        "GrowthPattern": "growth_pattern",
    }
    available = [column for column in model_columns if column in model.columns]
    model = model[available].rename(columns=model_columns)
    if "depmap_id" not in model or model["depmap_id"].duplicated().any():
        print("invalid DepMap model metadata", file=sys.stderr)
        return 1

    output = pd.DataFrame({"depmap_id": depmap_ids})
    output["partition"] = output["depmap_id"].map(partition_map)
    output["partition_hash"] = output["depmap_id"].map(
        lambda item: hashlib.sha256(f"{NAMESPACE}|{item}".encode()).hexdigest()
    )
    output = output.merge(cell, on="depmap_id", how="left", validate="one_to_one")
    output = output.merge(model, on="depmap_id", how="left", validate="one_to_one")
    for column in output.columns:
        output[column] = output[column].fillna("")
    output.to_csv(OUTPUT, index=False)

    counts = output["partition"].value_counts().to_dict()
    expected = {
        "DEVELOPMENT": n_development,
        "CALIBRATION": n_calibration,
        "LOCKED_EVALUATION": n - n_development - n_calibration,
    }
    if counts != expected:
        print(f"partition count mismatch: {counts} != {expected}", file=sys.stderr)
        return 1
    seal = {
        "schema": "OPAL_HTE08_PRISM23Q2_PARTITION_SEAL_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_status": "ANALYST_SIDE_OUTCOME_BLIND_HASH_PARTITION_OF_PUBLIC_ARCHIVE",
        "namespace": NAMESPACE,
        "allocation": {
            "DEVELOPMENT": 0.45,
            "CALIBRATION": 0.25,
            "LOCKED_EVALUATION": 0.30,
        },
        "counts": expected,
        "matrix_path": str(MATRIX.relative_to(ROOT)),
        "matrix_md5_official": "fc3c45140a4141650d92ad7e23fb86bd",
        "matrix_sha256": sha256_file(MATRIX),
        "matrix_body_rows_read_by_partition_program": 0,
        "partition_path": str(OUTPUT.relative_to(ROOT)),
        "partition_sha256": sha256_file(OUTPUT),
        "implementation_sha256": sha256_file(Path(__file__).resolve()),
        "lock_outcomes_permitted_before_assignment_freeze": False,
    }
    SEAL.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n")
    print(json.dumps(seal, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
