#!/usr/bin/env python3
"""Create a read-only frozen-v5.1 regression reference and schema contract."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from mrad.paper_v5.schemas import SCHEMAS


CORRECTED = {
    12: "file12_manifest_v51.csv",
    13: "file13_promoted.csv",
    18: "file18_promoted.csv",
}


def infer_dtype(series: pd.Series) -> str:
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "number"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    return "string"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-statistics", type=Path, required=True)
    parser.add_argument("--corrections", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reference/frozen_v5_1"))
    args = parser.parse_args()
    source, corrections, output = args.frozen_statistics.resolve(), args.corrections.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    contract: dict[str, dict] = {}
    for number in range(1, 20):
        candidates = sorted(source.glob(f"{number}_*.csv"))
        if number in CORRECTED:
            chosen = corrections / CORRECTED[number]
            target_name = candidates[0].name if candidates else {
                12: "12_Run_Manifest.csv", 13: "13_irec_bank_summary.csv",
                18: "18_prospective_prediction_summary.csv",
            }[number]
        else:
            if len(candidates) != 1:
                raise ValueError(f"expected one numbered source for file {number}, found {candidates}")
            chosen, target_name = candidates[0], candidates[0].name
        target = output / target_name
        shutil.copyfile(chosen, target)
        frame = pd.read_csv(target)
        contract[target.name] = {
            "ordered_columns": list(frame.columns),
            "dtypes": {c: infer_dtype(frame[c]) for c in frame.columns},
            "row_count": len(frame),
            "primary_key": [c for c in SCHEMAS[number].key if c in frame.columns],
            "sort_order": [c for c in SCHEMAS[number].key if c in frame.columns],
            "allowed_null_columns": [c for c in frame.columns if frame[c].isna().any()],
        }
    (output.parent / "schema_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        "Frozen v5.1 regression reference. Do not edit. Files 12, 13 and 18 use the final corrected release.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
