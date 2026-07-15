#!/usr/bin/env python3
"""Regenerate files 13--19 from a staged source-ledger directory.

This implementation is dependency-clean: file 19 consumes the file 13 just
built in this invocation; file 15 consumes auditable coverage provenance; and
promotion is refused unless an explicit reference comparison passes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from mrad.paper_v5.config import load_config
from mrad.paper_v5.ledger_io import LedgerStore
from mrad.paper_v5.reductions import build_13, build_14, build_15, build_16, build_17, build_18, build_19


def coverage_from_file7(certificate: pd.DataFrame) -> pd.DataFrame:
    alpha_order = {a: i + 1 for i, a in enumerate(sorted(certificate.alpha.unique()))}
    return certificate.assign(path_id=certificate.alpha.map(alpha_order))[
        ["bank_id", "episode", "time", "path_id", "covered"]
    ].drop_duplicates()


def compare(generated: Path, reference: Path) -> tuple[bool, dict]:
    report: dict[str, dict] = {}
    passed = True
    for path in sorted(generated.glob("1[3-9]_*.csv")):
        ref = reference / path.name
        if not ref.exists():
            report[path.name] = {"status": "missing_reference"}
            passed = False
            continue
        left, right = pd.read_csv(path), pd.read_csv(ref)
        entry: dict[str, object] = {
            "schema_equal": list(left.columns) == list(right.columns),
            "row_count_equal": len(left) == len(right),
        }
        if not entry["schema_equal"] or not entry["row_count_equal"]:
            entry["status"] = "structural_mismatch"
            passed = False
        else:
            mismatches: dict[str, object] = {}
            for column in left.columns:
                if pd.api.types.is_numeric_dtype(left[column]) and pd.api.types.is_numeric_dtype(right[column]):
                    delta = np.abs(left[column].to_numpy(float) - right[column].to_numpy(float))
                    maximum = float(np.nanmax(delta)) if len(delta) else 0.0
                    if maximum > 5e-10:
                        mismatches[column] = maximum
                elif not left[column].fillna("<NA>").astype(str).equals(right[column].fillna("<NA>").astype(str)):
                    mismatches[column] = "categorical mismatch"
            entry["mismatches"] = mismatches
            entry["status"] = "match" if not mismatches else "value_mismatch"
            passed &= not mismatches
        report[path.name] = entry
    return passed, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/paper_v5.yaml"))
    parser.add_argument("--mode", choices=("frozen_v5_compat", "paper_v5_2_complete"), required=True)
    parser.add_argument("--coverage-events", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--reference", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=Path("summary_comparison.json"))
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    source = LedgerStore(args.statistics.resolve(), args.mode)
    output = args.output.resolve() if args.output else Path(tempfile.mkdtemp(prefix="mrad_summaries_"))
    target = LedgerStore(output, args.mode)

    trajectory, curvature = source.read(5), source.read(6)
    certificate, refinement = source.read(7), source.read(8)
    irec = build_13(trajectory, curvature); target.write(13, irec)
    target.write(14, build_14(trajectory, certificate))
    coverage = pd.read_csv(args.coverage_events) if args.coverage_events else coverage_from_file7(certificate)
    target.write(15, build_15(refinement, coverage))
    target.write(16, build_16(config, source.read(10), args.mode))
    target.write(17, build_17(source.read(9), source.read(10)))
    target.write(18, build_18(source.read(3), source.read(11)))
    target.write(19, build_19(source.read(2), irec))

    passed = True
    report = {"status": "not_compared"}
    if args.reference:
        passed, report = compare(output, args.reference.resolve())
    args.report.resolve().write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.promote:
        if not args.reference or not passed:
            raise SystemExit("promotion refused: an explicit reference comparison must pass")
        for path in sorted(output.glob("1[3-9]_*.csv")):
            shutil.copyfile(path, args.statistics.resolve() / path.name)
    if args.reference and not passed:
        raise SystemExit("summary/reference comparison failed; see report")


if __name__ == "__main__":
    main()
