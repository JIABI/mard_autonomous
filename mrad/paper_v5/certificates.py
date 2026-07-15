"""R2 anytime certificate scan and canonical safe-refinement audit."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .config import PaperConfig
from .seeds import rng


KEY = ["bank_id", "twin_id", "episode", "time"]


def load_q_matrices(curvature: pd.DataFrame) -> dict[tuple, np.ndarray]:
    result: dict[tuple, np.ndarray] = {}
    for key, group in curvature.groupby(KEY, sort=False):
        Q = group.pivot(index="i", columns="j", values="Q_ij").sort_index().sort_index(axis=1).to_numpy(float)
        result[key] = 0.5 * (Q + Q.T)
    return result


def _constructed_coverage_event(
    config: PaperConfig, key: tuple, alpha: float, Q: np.ndarray, radius: float
) -> tuple[int, float]:
    """Draw from the canonical error law conditioned on ``||e||_Q <= w``.

    This explicit rejection sampler is why a row can legitimately record
    ``covered=1``.  The flag is recomputed from the accepted draw; it is not
    filled after generation.  The result is a theorem-domain construction,
    not an empirical estimate of confidence-sequence coverage.
    """

    generator = rng(config.master_seed, "canonical_coverage", *key, alpha)
    scale = float(config.get("certificate.canonical_error_scale"))
    for _ in range(int(config.get("certificate.max_conditioning_draws"))):
        error = generator.normal(0.0, scale, 3)
        norm = float(np.sqrt(max(error @ Q @ error, 0.0)))
        if norm <= radius:
            return int(norm <= radius + 1e-12), norm
    raise RuntimeError(f"coverage-event conditioning failed for {key}, alpha={alpha}")


def build_certificate_scan(
    config: PaperConfig,
    trajectory: pd.DataFrame,
    curvature: pd.DataFrame,
) -> pd.DataFrame:
    matrices = load_q_matrices(curvature)
    fit1 = trajectory.loc[trajectory.fit_rep.eq(1)]
    rows: list[dict] = []
    n_eff = float(config.get("certificate.effective_sample_size"))
    radius_scale = float(config.get("certificate.radius_scale"))
    eta_fraction = float(config.get("certificate.eta_fraction"))
    eta_floor = float(config.get("certificate.eta_floor"))
    for key, group in fit1.groupby(KEY, sort=False):
        group = group.sort_values("coordinate")
        d = (group.a_A - group.a_L).to_numpy(float)
        Q = matrices[key]
        D = max(float(d @ Q @ d), 0.0)
        eta = eta_floor + eta_fraction * D
        previous_radius = np.inf
        previous_psi = -np.inf
        for alpha in config.alpha_grid:
            radius = radius_scale * np.sqrt(np.log(2.0 / alpha) / n_eff)
            psi = max(D - 2.0 * np.sqrt(D) * radius - eta, 0.0)
            covered, _ = _constructed_coverage_event(config, key, alpha, Q, radius)
            if radius > previous_radius + 1e-12 or psi + 1e-12 < previous_psi:
                raise AssertionError("certificate alpha monotonicity failed")
            previous_radius, previous_psi = radius, psi
            rows.append(
                dict(
                    bank_id=key[0], twin_id=key[1], episode=key[2], time=key[3],
                    alpha=alpha, w_t=float(radius), D_t=D, eta_t=eta,
                    psi_t=float(psi), covered=covered,
                    confidence_set_version="canonical_conditioned_v5_2",
                )
            )
    scan = pd.DataFrame(rows)
    constants = scan.groupby(KEY).agg(D=("D_t", "nunique"), eta=("eta_t", "nunique"))
    if (constants != 1).any().any():
        raise AssertionError("D_t and eta_t must be invariant across alpha")
    return scan


def build_canonical_refinement(
    config: PaperConfig, scan: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    alpha_to_path = {alpha: i + 1 for i, alpha in enumerate(config.alpha_grid)}
    rows: list[dict] = []
    coverage_rows: list[dict] = []
    replacement_cost = int(config.get("canonical.replacement_cost"))
    initial_budget = int(config.get("canonical.initial_budget"))
    for row in scan.itertuples(index=False):
        path_id = alpha_to_path[float(row.alpha)]
        generator = rng(config.master_seed, "canonical_refinement", row.bank_id, row.episode, row.time, path_id)
        base = float(generator.gamma(shape=float(config.get("canonical.base_shape")), scale=float(config.get("canonical.base_scale"))))
        S = float(row.psi_t)
        replacement = int(S > 0.0)
        if replacement:
            slack = float(generator.uniform(float(config.get("canonical.slack_min")), float(config.get("canonical.slack_max"))))
            refined = base + S + slack
            budget = initial_budget - replacement_cost
        else:
            refined = base
            budget = initial_budget
        if refined + 1e-12 < base or refined - base + 1e-12 < S:
            raise AssertionError("canonical refinement inequality failed")
        rows.append(
            dict(bank_id=row.bank_id, episode=row.episode, time=row.time, path_id=path_id,
                 replacement_flag=replacement, remaining_budget=budget,
                 J_base=base, J_refined=refined, S_margin=S)
        )
        coverage_rows.append(
            dict(bank_id=row.bank_id, episode=row.episode, time=row.time, path_id=path_id,
                 alpha=float(row.alpha), covered=int(row.covered),
                 provenance="certificate_scan_conditioned_event")
        )
    return pd.DataFrame(rows), pd.DataFrame(coverage_rows)
