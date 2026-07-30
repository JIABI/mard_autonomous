"""Reproduce the retrospective paired gated-minus-forced D6 contrast.

This script reads the frozen independent-validation ledgers only.  It does not
modify the registered run or evaluate a new policy family.  The bootstrap is
at the fixture level and uses the same fixed seed and replicate count as the
published value-decomposition figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = (
    ROOT
    / "OPAL_G3"
    / "outputs"
    / "opal_frontier_g3_d6_independent_validation_v1"
    / "raw"
)
SOURCE = HERE.parent / "figure_source_data"
TAU = 0.01808060981095313
SEED = 20260728
N_BOOTSTRAP = 10_000


def main() -> None:
    fixtures = pd.read_csv(RAW / "fixture_registry.csv")
    scores = pd.read_csv(RAW / "campaign_diagnostic_score_ledger.csv")[
        ["fixture_id", "diagnostic_score"]
    ]
    paired = fixtures.merge(scores, on="fixture_id", validate="one_to_one")
    paired = paired.loc[
        paired["partition"].eq("POSITIVE_VALIDATION"),
        ["fixture_id", "diagnostic_score"],
    ].copy()
    paired["active"] = paired["diagnostic_score"] > TAU
    paired["gated_value"] = np.where(
        paired["active"], paired["diagnostic_score"], 0.0
    )
    paired["forced_value"] = paired["diagnostic_score"]
    paired["gated_minus_forced"] = (
        paired["gated_value"] - paired["forced_value"]
    )
    paired["analysis_role"] = "RETROSPECTIVE_DESCRIPTIVE_EVALUATION_ONLY"

    values = paired["gated_minus_forced"].to_numpy(dtype=float)
    rng = np.random.default_rng(SEED)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    draws = values[indices].mean(axis=1)
    summary = {
        "analysis_role": "RETROSPECTIVE_DESCRIPTIVE_EVALUATION_ONLY",
        "independent_unit": "fixture",
        "n_fixtures": int(len(values)),
        "tau": TAU,
        "bootstrap_seed": SEED,
        "bootstrap_replicates": N_BOOTSTRAP,
        "mean_gated_value": float(paired["gated_value"].mean()),
        "mean_forced_value": float(paired["forced_value"].mean()),
        "mean_gated_minus_forced": float(values.mean()),
        "bootstrap_95_lo": float(np.quantile(draws, 0.025)),
        "bootstrap_95_hi": float(np.quantile(draws, 0.975)),
        "fraction_gated_minus_forced_negative": float(np.mean(values < 0)),
        "fraction_gated_minus_forced_positive": float(np.mean(values > 0)),
    }

    SOURCE.mkdir(parents=True, exist_ok=True)
    paired.to_csv(
        SOURCE / "simulator_gated_minus_forced_fixture_values.csv", index=False
    )
    pd.DataFrame([summary]).to_csv(
        SOURCE / "simulator_gated_minus_forced_summary.csv", index=False
    )
    (SOURCE / "simulator_gated_minus_forced_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
