"""Stage-aware R1--R4 orchestration with run-specific outputs."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Literal

import pandas as pd

from .certificates import build_canonical_refinement, build_certificate_scan
from .config import ALLOWED_MODES, PaperConfig
from .ledger_io import LedgerStore, RunPaths
from .manifest import build_manifest
from .policies import build_deployment_ledgers, build_policy_ledger, policy_information_audit
from .projections import build_projection_ledgers, train_projection_models
from .prospective import (
    build_future_ledger,
    calibration_from_policy_ledger,
    write_calibration_artifact,
)
from .qualification import build_development_ledger, build_qualification_ledger
from .reductions import build_available_summaries
from .registry import all_registered_specs, build_twin_registry, development_specs
from .schemas import expected_source_rows


Stage = Literal["r1", "r2", "r3", "r4"]
STAGE_RANK = {"r1": 1, "r2": 2, "r3": 3, "r4": 4}


def _write_coverage(path: Path, frame: pd.DataFrame) -> None:
    frame.sort_values(["bank_id", "episode", "time", "path_id"]).to_csv(path, index=False)


def reproduce(
    config: PaperConfig,
    run_dir: str | Path,
    *,
    mode: str,
    through: Stage = "r4",
    smoke: bool = False,
    generate_figures: bool = True,
    package_root: str | Path | None = None,
) -> RunPaths:
    if mode not in ALLOWED_MODES:
        raise ValueError(f"unsupported mode: {mode}")
    paths = RunPaths.create(run_dir)
    store = LedgerStore(paths.statistics, mode)
    root = Path(package_root or Path(__file__).resolve().parents[2]).resolve()
    expected = expected_source_rows(config, mode, smoke)

    specs = all_registered_specs(config)
    registry = build_twin_registry(config, specs)
    store.write(4, registry, expected_rows=expected.get(4))

    development = build_development_ledger(config, development_specs(config))
    qualification_specs = [s for s in specs.values() if s.cohort != "future"]
    qualification = build_qualification_ledger(config, qualification_specs)
    store.write(1, development, expected_rows=expected.get(1))
    store.write(2, qualification, expected_rows=expected.get(2))

    models = train_projection_models(config, specs, registry, smoke=smoke)
    confirmatory = [s for s in specs.values() if s.cohort == "confirmatory"]
    trajectory, curvature = build_projection_ledgers(config, confirmatory, models, smoke=smoke)
    store.write(5, trajectory, expected_rows=expected.get(5))
    store.write(6, curvature, expected_rows=expected.get(6))

    coverage_path = paths.manifest / "canonical_coverage_events.csv"
    if STAGE_RANK[through] >= STAGE_RANK["r2"]:
        certificate = build_certificate_scan(config, trajectory, curvature)
        refinement, coverage = build_canonical_refinement(config, certificate)
        store.write(7, certificate, expected_rows=expected.get(7))
        store.write(8, refinement, expected_rows=expected.get(8))
        _write_coverage(coverage_path, coverage)

    if STAGE_RANK[through] >= STAGE_RANK["r3"]:
        q_confirm = qualification.query("cohort == 'confirmatory'")
        verdicts = q_confirm.set_index("bank_id").final_verdict.to_dict()
        policy = build_policy_ledger(config, confirmatory, verdicts, smoke=smoke)
        decisions, outcomes = build_deployment_ledgers(config, confirmatory, verdicts, mode, smoke=smoke)
        store.write(3, policy, expected_rows=expected.get(3))
        store.write(9, decisions, expected_rows=expected.get(9))
        store.write(10, outcomes, expected_rows=expected.get(10))
        policy_information_audit().to_csv(paths.reports / "policy_information_access.csv", index=False)

    if through == "r4":
        calibration = calibration_from_policy_ledger(store.read(3))
        calibration_path = write_calibration_artifact(
            paths.manifest / "frozen_confirmatory_calibration.json",
            calibration,
            config_hash=config.hash,
            source_hashes=store.numbered_hashes(),
        )
        future_specs = [s for s in specs.values() if s.cohort == "future"]
        future = build_future_ledger(config, future_specs, calibration_path, smoke=smoke)
        store.write(11, future, expected_rows=expected.get(11))

    build_available_summaries(config, store, coverage_path, through)

    if through == "r4":
        manifest = build_manifest(config, store, root, mode)
        store.write(12, manifest, expected_rows=1)
        if generate_figures:
            subprocess.run(
                [sys.executable, str(root / "plot_code" / "revised_figures.py"),
                 "--statistics", str(paths.statistics), "--output", str(paths.figures)],
                check=True,
            )
            subprocess.run(
                [sys.executable, str(root / "analysis_code" / "build_tables.py"),
                 "--statistics", str(paths.statistics), "--output", str(paths.tables)],
                check=True,
            )
    (paths.manifest / "run_metadata.json").write_text(
        json.dumps({"mode": mode, "through": through, "smoke": smoke, "config_hash": config.hash}, indent=2),
        encoding="utf-8",
    )
    return paths
