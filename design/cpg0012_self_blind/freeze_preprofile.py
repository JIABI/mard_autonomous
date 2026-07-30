#!/usr/bin/env python3
"""Seal the cpg0012 protocol and implementation before profile download."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]


class FreezeError(RuntimeError):
    """Raised when the pre-profile implementation is not ready to seal."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise FreezeError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage-a-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_path = args.config.resolve()
    stage_a_dir = args.stage_a_dir.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FreezeError(f"refusing to overwrite freeze: {output}")
    config = read_json(config_path)
    summary = read_json(stage_a_dir / "planned_manifest_summary.json")
    seal = read_json(stage_a_dir / "stage_a_design_seal.json")
    if (
        config.get("status") != "PRE_PROFILE_FREEZE_CANDIDATE"
        or summary.get("status")
        != "STAGE_A_DESIGN_GO__PROFILE_OUTCOMES_REMAIN_UNOPENED"
        or seal.get("status")
        != "STAGE_A_DESIGN_GO__PROFILE_OUTCOMES_REMAIN_UNOPENED"
        or seal.get("profiles_opened")
        or seal.get("final_outcomes_opened")
    ):
        raise FreezeError("Stage-A design or config is not eligible to freeze")
    test = subprocess.run(
        [sys.executable, str(ROOT / "tests/test_cpg0012_self_blind_pipeline.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if test.returncode != 0 or "PASS" not in test.stdout:
        raise FreezeError(
            "synthetic pipeline test failed\n"
            + test.stdout[-2000:]
            + test.stderr[-2000:]
        )
    dependencies = [
        ROOT / "analysis/cpg0012_self_blind_pipeline.py",
        ROOT / "tests/test_cpg0012_self_blind_pipeline.py",
        ROOT / "design/cpg0012_self_blind/freeze_preprofile.py",
        ROOT / "src/opal/target_calibrated_v3/calibration.py",
        ROOT / "src/opal/target_calibrated_v3/inference.py",
        ROOT / "src/opal/target_calibrated_v3/common.py",
        ROOT / "protocol/OPAL_CPG0012_SELF_BLIND_PROTOCOL_V1.md",
    ]
    if not all(path.is_file() for path in dependencies):
        raise FreezeError("implementation dependency is missing")
    hashes = {
        "config": sha256_file(config_path),
        "stage_a_design_seal": sha256_file(
            stage_a_dir / "stage_a_design_seal.json"
        ),
        "replicate_role_manifest": sha256_file(
            stage_a_dir / "replicate_role_manifest.csv"
        ),
        "unit_partitions": sha256_file(stage_a_dir / "unit_partitions.csv"),
        "pipeline": sha256_file(
            ROOT / "analysis/cpg0012_self_blind_pipeline.py"
        ),
    }
    result = {
        "schema": "OPAL_CPG0012_PREPROFILE_FREEZE_V1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "PRE_PROFILE_FREEZE_SEALED",
        "target_id": config["target_id"],
        "evidence_label": config["evidence_label"],
        "profiles_opened_before_freeze": False,
        "final_outcomes_opened_before_freeze": False,
        "stage_a_eligible_units": summary["counts"][
            "eligible_independent_units"
        ],
        "stage_a_partition_counts": summary["partition_counts"],
        "hashes": hashes,
        "dependency_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in dependencies
        },
        "test": {
            "command": [
                sys.executable,
                "tests/test_cpg0012_self_blind_pipeline.py",
            ],
            "returncode": test.returncode,
            "stdout_tail": test.stdout[-1000:],
            "stderr_tail": test.stderr[-2000:],
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "irreversibility": (
            "Any change to a bound file after this seal creates a new protocol "
            "version; cpg0012 profiles opened under this seal cannot serve as "
            "the final lock for that changed version."
        ),
    }
    write_json(output, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
