"""R1 projection training, out-of-fold ledgers and curvature export."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import PaperConfig
from .environment import BankSpec, simulate_episode
from .registry import accepted_evaluation_twin, projection_training_banks


@dataclass(frozen=True)
class ProjectionPair:
    one_look: Ridge
    adaptive: Ridge
    fold: int
    sample_count: int
    model_hash: str


def _model_hash(one: Ridge, adaptive: Ridge, fold: int, config_hash: str) -> str:
    digest = sha256()
    digest.update(config_hash.encode("ascii"))
    digest.update(str(fold).encode("ascii"))
    for model in (one, adaptive):
        digest.update(np.asarray(model.coef_, dtype="<f8").tobytes())
        digest.update(np.asarray(model.intercept_, dtype="<f8").tobytes())
    return digest.hexdigest()[:16]


def train_projection_models(
    config: PaperConfig,
    specs: Mapping[str, BankSpec],
    registry: pd.DataFrame,
    *,
    smoke: bool = False,
) -> dict[int, ProjectionPair]:
    fold_banks = projection_training_banks(registry)
    train_episodes = int(config.get("projection.training_episodes"))
    if smoke:
        train_episodes = min(train_episodes, 3)
        fold_banks = (fold_banks[0][:4], fold_banks[1][:4])
    result: dict[int, ProjectionPair] = {}
    for fold, banks in enumerate(fold_banks, start=1):
        X_l: list[np.ndarray] = []
        X_a: list[np.ndarray] = []
        Y: list[np.ndarray] = []
        for bank_id in banks:
            spec = specs[bank_id]
            for episode in range(1, train_episodes + 1):
                record = simulate_episode(config, spec, episode, stream=f"projection_train_fold_{fold}")
                X_l.extend(record.one_look_features)
                X_a.extend(record.adaptive_features)
                Y.extend(record.ridge)
        one = Ridge(alpha=float(config.get("projection.ridge_alpha")), fit_intercept=True)
        adaptive = Ridge(alpha=float(config.get("projection.ridge_alpha")), fit_intercept=True)
        one.fit(np.asarray(X_l), np.asarray(Y))
        adaptive.fit(np.asarray(X_a), np.asarray(Y))
        result[fold] = ProjectionPair(
            one_look=one,
            adaptive=adaptive,
            fold=fold,
            sample_count=len(Y),
            model_hash=_model_hash(one, adaptive, fold, config.hash),
        )
    return result


def build_projection_ledgers(
    config: PaperConfig,
    confirmatory: list[BankSpec],
    models: Mapping[int, ProjectionPair],
    *,
    smoke: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    banks = confirmatory[:4] if smoke else confirmatory
    episodes = min(int(config.get("experiment.projection_episodes")), 2) if smoke else int(config.get("experiment.projection_episodes"))
    coordinates = config.coordinates
    rows: list[dict] = []
    q_rows: list[dict] = []
    for spec in banks:
        twin_id = accepted_evaluation_twin(spec.bank_id)
        for episode in range(1, episodes + 1):
            record = simulate_episode(config, spec, episode, stream="projection_evaluation_fold_3")
            for t_index, time in enumerate(config.decision_times):
                Q = record.curvature[t_index]
                if np.linalg.eigvalsh(Q).min() < -1e-10 or not np.allclose(Q, Q.T, atol=1e-12):
                    raise AssertionError("curvature must be symmetric positive semidefinite")
                for i in range(3):
                    for j in range(3):
                        q_rows.append(
                            {"bank_id": spec.bank_id, "twin_id": twin_id, "episode": episode,
                             "time": time, "i": i, "j": j, "Q_ij": float(Q[i, j])}
                        )
                for fit_rep, pair in models.items():
                    a_l = np.asarray(pair.one_look.predict(record.one_look_features[t_index][None, :])[0])
                    a_a = np.asarray(pair.adaptive.predict(record.adaptive_features[t_index][None, :])[0])
                    for coordinate_index, coordinate in enumerate(coordinates):
                        rows.append(
                            {
                                "bank_id": spec.bank_id,
                                "twin_id": twin_id,
                                "episode": episode,
                                "time": time,
                                "coordinate": coordinate,
                                "fit_rep": fit_rep,
                                "train_fold_id": fit_rep,
                                "evaluation_fold_id": 3,
                                "projection_model_id": f"ridge_projection_fold_{fit_rep}",
                                "projection_model_hash": pair.model_hash,
                                "training_sample_count": pair.sample_count,
                                "prediction_is_out_of_fold": 1,
                                "r_t": float(record.ridge[t_index, coordinate_index]),
                                "a_L": float(a_l[coordinate_index]),
                                "a_A": float(a_a[coordinate_index]),
                                "lambda_t": float(config.lambda_weights[t_index]),
                            }
                        )
    trajectory = pd.DataFrame(rows)
    curvature = pd.DataFrame(q_rows)
    _check_projection_invariants(trajectory, curvature)
    return trajectory, curvature


def _check_projection_invariants(trajectory: pd.DataFrame, curvature: pd.DataFrame) -> None:
    base = ["bank_id", "twin_id", "episode", "time", "coordinate"]
    check = trajectory.groupby(base).agg(r_unique=("r_t", "nunique"), lambda_unique=("lambda_t", "nunique"))
    if (check.r_unique != 1).any() or (check.lambda_unique != 1).any():
        raise AssertionError("r_t and lambda_t must be identical across fit replicas")
    if not trajectory.prediction_is_out_of_fold.eq(1).all():
        raise AssertionError("all projection rows must be marked out-of-fold")
    for _, group in curvature.groupby(["bank_id", "twin_id", "episode", "time"]):
        Q = group.pivot(index="i", columns="j", values="Q_ij").to_numpy(float)
        if not np.allclose(Q, Q.T, atol=1e-10) or np.linalg.eigvalsh(Q).min() < -1e-10:
            raise AssertionError("invalid curvature long-table round trip")
