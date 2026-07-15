"""Shared parser used by the four subsection runners."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from mrad.paper_v5.config import load_config
from mrad.paper_v5.pipeline import reproduce


def run_subsection(stage: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run MRAD paper subsection {stage.upper()}")
    parser.add_argument("--config", default="configs/paper_v5.yaml")
    parser.add_argument("--mode", choices=("frozen_v5_compat", "paper_v5_2_complete"), default="paper_v5_2_complete")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.run_dir or f"runs/{stage}_{timestamp}")
    paths = reproduce(config, run_dir, mode=args.mode, through=stage, smoke=args.smoke, generate_figures=False)
    print(paths.root)
