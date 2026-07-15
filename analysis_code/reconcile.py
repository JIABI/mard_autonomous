#!/usr/bin/env python3
"""Compare a generated run with a frozen reference without modifying either."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def compare_file(generated: Path, reference: Path) -> dict:
    left, right = pd.read_csv(generated), pd.read_csv(reference)
    result: dict[str, object] = {
        "generated": str(generated), "reference": str(reference),
        "schema_equal": list(left.columns) == list(right.columns),
        "row_count_generated": len(left), "row_count_reference": len(right),
    }
    if not result["schema_equal"] or len(left) != len(right):
        result["status"] = "structural_mismatch"
        result["generated_columns"] = list(left.columns)
        result["reference_columns"] = list(right.columns)
        return result
    differences: dict[str, object] = {}
    for column in left.columns:
        if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column]):
            a, b = left[column].to_numpy(float), right[column].to_numpy(float)
            finite = np.isfinite(a) & np.isfinite(b)
            maximum = float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0
            unequal_nonfinite = int(np.sum(~finite & ~(np.isnan(a) & np.isnan(b))))
            if maximum > 5e-10 or unequal_nonfinite:
                differences[column] = {"max_abs_difference": maximum, "nonfinite_mismatches": unequal_nonfinite}
        else:
            mismatch = left[column].fillna("<NA>").astype(str) != right[column].fillna("<NA>").astype(str)
            if mismatch.any():
                differences[column] = {"mismatched_rows": int(mismatch.sum())}
    result["differences"] = differences
    result["status"] = "match" if not differences else "value_mismatch"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    generated, reference = args.generated.resolve(), args.reference.resolve()
    report: dict[str, dict] = {}
    passed = True
    for number in range(1, 20):
        left = sorted(generated.glob(f"{number}_*.csv"))
        right = sorted(reference.glob(f"{number}_*.csv"))
        if len(left) != 1 or len(right) != 1:
            report[str(number)] = {"status": "missing_or_ambiguous", "generated": [str(x) for x in left], "reference": [str(x) for x in right]}
            passed = False
            continue
        entry = compare_file(left[0], right[0])
        report[left[0].name] = entry
        passed &= entry["status"] == "match"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"passed": passed, "files": report}, indent=2), encoding="utf-8")
    markdown = ["# Reconciliation against frozen v5.1", "", f"Overall exact match: **{passed}**", ""]
    for name, entry in report.items():
        markdown.append(f"- `{name}`: {entry['status']}")
    args.output.with_suffix(".md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    if args.strict and not passed:
        raise SystemExit("strict reconciliation failed; generated data were retained in the run directory")


if __name__ == "__main__":
    main()
