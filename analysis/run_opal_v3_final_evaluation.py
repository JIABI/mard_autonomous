#!/usr/bin/env python3
"""Run the one-shot OPAL v3 final evaluation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.final_evaluation import (  # noqa: E402
    run_final_evaluation,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outcome-manifest", type=Path, required=True)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--stage-b-dir", type=Path, required=True)
    parser.add_argument("--stage-c-dir", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config/opal_target_calibrated_authorization_v3.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_final_evaluation(
        args.outcome_manifest,
        args.stage_a_dir,
        args.stage_b_dir,
        args.stage_c_dir,
        args.config,
        args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "FINAL_JOINT_SUCCESS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
