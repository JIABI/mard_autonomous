"""R4 frozen coverage decomposition and prospective drift evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .config import PaperConfig
from .environment import BankSpec
from .policies import simulate_policy_episode
from .qualification import evaluate_gate
from .seeds import derive_seed, rng


def calibration_from_policy_ledger(policy: pd.DataFrame) -> dict[str, float]:
    bank = (
        policy.groupby(["bank_id", "final_verdict", "policy"], as_index=False).identification_rate.mean()
        .pivot(index=["bank_id", "final_verdict"], columns="policy", values="identification_rate")
        .reset_index()
    )
    admitted = bank.final_verdict.eq("ADMIT")
    diff = bank.MRAD_gated - bank.flexible_one_look
    c = float(admitted.mean())
    d_cond = float(diff[admitted].mean())
    d_route = float(diff[~admitted].mean())
    return {
        "empirical_c": c,
        "empirical_D_cond": d_cond,
        "empirical_D_route": d_route,
        "derived_prediction": c * d_cond + (1.0 - c) * d_route,
    }


def write_calibration_artifact(
    path: str | Path,
    calibration: Mapping[str, float],
    *,
    config_hash: str,
    source_hashes: Mapping[str, str],
) -> Path:
    payload = {
        **{k: float(v) for k, v in calibration.items()},
        "config_hash": config_hash,
        "source_hashes": dict(sorted(source_hashes.items())),
        "frozen_before_future_run": True,
    }
    target = Path(path)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return target


def build_future_ledger(
    config: PaperConfig,
    future_specs: list[BankSpec],
    calibration_artifact: str | Path,
    *,
    smoke: bool = False,
) -> pd.DataFrame:
    calibration = json.loads(Path(calibration_artifact).read_text(encoding="utf-8"))
    if not calibration.get("frozen_before_future_run"):
        raise ValueError("future runner requires a frozen calibration artifact")
    specs = future_specs[:4] if smoke else future_specs
    episodes = min(int(config.get("experiment.future_episodes")), 8) if smoke else int(config.get("experiment.future_episodes"))
    rows: list[dict] = []
    for spec in specs:
        verdict = evaluate_gate(config, spec)["verdict"]
        uniforms = rng(config.master_seed, "future_outcome", spec.bank_id).uniform(size=episodes)
        for policy in ("MRAD_gated", "flexible_one_look"):
            successes = 0
            for episode in range(1, episodes + 1):
                common_seed = derive_seed(config.master_seed, "future", spec.bank_id, episode)
                result = simulate_policy_episode(
                    config, spec, policy, verdict, episode, common_seed,
                    mode="full", stream="future",
                )
                successes += int(uniforms[episode - 1] < result.probability)
            rows.append(
                dict(cohort="future_Q3", bank_id=spec.bank_id, instrument=spec.instrument,
                     drift_scenario=spec.drift_scenario, policy=policy,
                     success_count=successes, evaluation_episodes=episodes)
            )
    return pd.DataFrame(rows)
