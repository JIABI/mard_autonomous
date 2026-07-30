#!/usr/bin/env python3
"""Compute provisional joint assurance for the OPAL v3 contract."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.power import run_power_audit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config/opal_target_calibrated_authorization_v3.json",
    )
    parser.add_argument("--assumptions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_power_audit(args.config, args.assumptions, args.output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["selected_design"] is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
