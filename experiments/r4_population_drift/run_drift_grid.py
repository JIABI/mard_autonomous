"""Optional exploratory drift grid; outputs are never mixed into the paper run."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import pandas as pd

from mrad.paper_v5.config import PaperConfig, load_config
from mrad.paper_v5.pipeline import reproduce


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/paper_v5.yaml")
    parser.add_argument("--output", type=Path, default=Path("runs/exploratory_drift_grid"))
    parser.add_argument("--severity", nargs="+", type=float, default=[0.5, 1.0, 1.5, 2.0])
    args = parser.parse_args()
    base = load_config(args.config)
    rows = []
    for severity in args.severity:
        data = json.loads(json.dumps(base.data))
        data["drift_scenarios"]["Macro_Shift"]["success_shift"] *= severity
        data["drift_scenarios"]["Macro_Shift"]["innovation_multiplier"] = 1.0 + severity * 0.25
        config = PaperConfig(data=data, source=base.source)
        run = args.output / f"severity_{severity:g}"
        paths = reproduce(config, run, mode="paper_v5_2_complete", through="r4", generate_figures=False)
        summary = pd.read_csv(paths.statistics / "18_prospective_prediction_summary.csv").iloc[0]
        rows.append({"severity": severity, **summary.to_dict()})
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "exploratory_drift_grid.csv", index=False)


if __name__ == "__main__":
    main()
