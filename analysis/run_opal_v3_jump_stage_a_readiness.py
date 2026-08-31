#!/usr/bin/env python3
"""Run the outcome-blind JUMP-native OPAL v3 Stage-A readiness audit."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from opal.target_calibrated_v3.jump_stage_a import (  # noqa: E402
    run_jump_stage_a_readiness,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config/opal_v3_jump_stage_a_only_candidate.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_jump_stage_a_readiness(
        args.manifest,
        args.config,
        args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "STAGE_A_GO" else 2


if __name__ == "__main__":
    raise SystemExit(main())
