#!/usr/bin/env python3
"""Fit the OPAL v3 two-part ENB model on opened development data."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.model import fit_development_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--feature-spec", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config/opal_target_calibrated_authorization_v3.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = fit_development_model(
        args.development, args.feature_spec, args.config, args.output
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
