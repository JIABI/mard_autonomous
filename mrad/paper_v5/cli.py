"""Command-line interface for the paper pipeline."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .config import ALLOWED_MODES, load_config
from .pipeline import reproduce


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MRAD paper R1--R4 experiments")
    parser.add_argument("--config", default="configs/paper_v5.yaml")
    parser.add_argument("--mode", choices=sorted(ALLOWED_MODES), default=None)
    parser.add_argument("--through", choices=("r1", "r2", "r3", "r4"), default="r4")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-figures", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    config = load_config(args.config)
    mode = args.mode or str(config.get("release.default_mode"))
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.run_dir or f"runs/{'smoke_' if args.smoke else ''}{run_id}")
    paths = reproduce(
        config, run_dir, mode=mode, through=args.through, smoke=args.smoke,
        generate_figures=not args.skip_figures,
    )
    print(paths.root)


if __name__ == "__main__":
    main()
