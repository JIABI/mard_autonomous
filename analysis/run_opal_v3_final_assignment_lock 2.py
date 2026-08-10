#!/usr/bin/env python3
"""Generate OPAL v3 final assignments before outcome release."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.final_lock import (  # noqa: E402
    run_final_assignment_lock,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-manifest", type=Path, required=True)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--stage-b-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config/opal_target_calibrated_authorization_v3.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_final_assignment_lock(
        args.score_manifest,
        args.stage_a_dir,
        args.stage_b_dir,
        args.config,
        args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "STAGE_C_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
