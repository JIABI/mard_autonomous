#!/usr/bin/env python3
"""Synthetic integrity tests for the cpg0012 self-blind pipeline."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import cpg0012_self_blind_pipeline as pipeline  # noqa: E402


def synthetic_profiles(n_units: int = 240, n_features: int = 64):
    rng = np.random.default_rng(2026072912)
    rows = []
    expected = []
    features = [f"Cells_Texture_F{index:03d}" for index in range(n_features)]
    for unit_index in range(n_units):
        unit_id = f"U{unit_index:04d}"
        expected.append(
            {
                "unit_id": unit_id,
                "split_group_id": f"G{unit_index:04d}",
                "partition": "TARGET_TUNING",
            }
        )
        latent = rng.normal(size=n_features)
        verifier = latent + rng.normal(scale=0.35, size=n_features)
        base = latent + rng.normal(scale=0.8, size=n_features)
        if unit_index % 3:
            add1 = latent + rng.normal(scale=0.25, size=n_features)
            add2 = latent + rng.normal(scale=0.25, size=n_features)
        else:
            add1 = -latent + rng.normal(scale=0.8, size=n_features)
            add2 = -latent + rng.normal(scale=0.8, size=n_features)
        values = {
            "DECISION_TIME_BASE": base,
            "AUTHORIZED_INCREMENT_1": add1,
            "AUTHORIZED_INCREMENT_2": add2,
            "HELDOUT_VERIFIER": verifier,
        }
        for role, vector in values.items():
            row = {
                "unit_id": unit_id,
                "partition": "TARGET_TUNING",
                "replicate_role": role,
            }
            row.update(dict(zip(features, vector)))
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(expected), features


def main() -> int:
    config = pipeline.read_json(
        ROOT / "config/opal_cpg0012_self_blind_v1.json"
    )
    profiles, expected, features = synthetic_profiles()
    preprocessing = pipeline.fit_preprocessor(profiles, features, config)
    assert len(preprocessing["features"]) == len(features)
    outcome, matrix = pipeline.build_partition_data(
        profiles, expected, preprocessing, config
    )
    assert len(outcome) == len(expected)
    assert (outcome["outcome_status"] == "MEASURED").all()
    assert set(outcome["truth"]).issubset({"NULL", "POSITIVE", "AMBIGUOUS"})
    measured = outcome["outcome_status"].to_numpy() == "MEASURED"
    models = pipeline.fit_heads(
        matrix[measured],
        outcome.loc[measured, "truth"].to_numpy(),
        outcome.loc[measured, "gain"].to_numpy(dtype=float),
        config,
        2026072912,
    )
    pnull, positive, enb = pipeline.predict_heads(models, matrix[:20])
    assert pnull.shape == positive.shape == enb.shape == (20,)
    assert np.all((0 <= pnull) & (pnull <= 1))
    ood, bundle = pipeline.ood_scores(
        matrix[20:], matrix[:20], config, 2026072912
    )
    assert np.all((0 <= ood) & (ood <= 1))
    replay = pipeline.apply_ood_bundle(matrix[:20], bundle)
    assert np.allclose(ood, replay)
    key = pipeline.AESGCM.generate_key(bit_length=256)
    payload = pipeline.frame_to_parquet_bytes(profiles.iloc[:8])
    encrypted = pipeline.encrypt_bytes(payload, key, b"TEST")
    decrypted = pipeline.decrypt_bytes(encrypted, key, b"TEST")
    restored = pipeline.parquet_bytes_to_frame(decrypted)
    assert restored.shape == profiles.iloc[:8].shape
    summary = pipeline.summarize_active(
        outcome, np.ones(len(outcome), dtype=bool), config
    )
    assert summary["n_active"] == len(outcome)
    assert "executed_value_lcb" in summary
    print("cpg0012 synthetic pipeline tests: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
