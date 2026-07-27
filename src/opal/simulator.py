"""OPAL-G3 frozen mechanistic simulator.

Five mechanism families with genuine episode-level stochastic binary outcomes.
Rates are always recomputable from the binary event records. Common random numbers
(CRN) are used only for paired K/policy comparisons within a (bank, friction, seed)
cell, and the CRN id is recorded. Independent seeds produce irregular sampling
variation, never deterministic ramps.

Latent state, generator class and counterfactual outcomes are produced for ORACLE
analysis only and are never exposed to feasible policies (the underwriter consumes
only the registered observable probe features).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np

from .governance import stable_seed

FAMILIES = [
    "stable_immobile",
    "trackable_nonsubstitutable_drift",
    "substitutable_drift",
    "chase_noise_execution_dominant",
    "boundary_mixed_ood",
]
FAMILY_CODE = {f: c for f, c in zip(FAMILIES, ["STB", "TND", "SUB", "CHN", "BND"])}


@dataclass(frozen=True)
class Bank:
    bank_id: str
    phase: str
    family: str
    dim: int
    process_sd: float
    history_sd: float
    tracker_ratio: float      # execution noise / process sd
    drift_rate: float
    substitutability: float
    base_difficulty: float
    ood: float                # 0..1 out-of-support degree
    bank_seed: int
    # D2 mechanism-grid coordinates (empty for D1 family-mixture banks)
    mechanism_cell_id: str = ""
    exec_process_ratio: float = float("nan")
    normalized_drift: float = float("nan")
    cell_substitutability: float = float("nan")
    cell_seed: int = -1
    in_support: int = 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _family_params(rng: np.random.Generator, family: str) -> dict[str, float]:
    """Genuinely different latent regimes per family."""
    if family == "stable_immobile":
        return dict(process_sd=rng.uniform(0.05, 0.12), tracker_ratio=rng.uniform(0.3, 0.6),
                    drift_rate=rng.uniform(0.0, 0.02), substitutability=rng.uniform(0.0, 0.2), ood=0.0)
    if family == "trackable_nonsubstitutable_drift":
        return dict(process_sd=rng.uniform(0.12, 0.25), tracker_ratio=rng.uniform(0.3, 0.7),
                    drift_rate=rng.uniform(0.08, 0.18), substitutability=rng.uniform(0.0, 0.25), ood=0.0)
    if family == "substitutable_drift":
        return dict(process_sd=rng.uniform(0.12, 0.25), tracker_ratio=rng.uniform(0.3, 0.7),
                    drift_rate=rng.uniform(0.06, 0.15), substitutability=rng.uniform(0.55, 0.9), ood=0.0)
    if family == "chase_noise_execution_dominant":
        return dict(process_sd=rng.uniform(0.10, 0.20), tracker_ratio=rng.uniform(1.2, 2.2),
                    drift_rate=rng.uniform(0.02, 0.08), substitutability=rng.uniform(0.0, 0.3), ood=0.0)
    # boundary_mixed_ood
    return dict(process_sd=rng.uniform(0.08, 0.28), tracker_ratio=rng.uniform(0.4, 1.8),
                drift_rate=rng.uniform(0.0, 0.16), substitutability=rng.uniform(0.0, 0.9),
                ood=rng.uniform(0.4, 1.0))


def make_banks(cfg: dict, phase: str, count: int, master_seed: int) -> list[Bank]:
    dim = int(cfg["simulator"]["family_dims"])
    banks: list[Bank] = []
    per_family = count // len(FAMILIES)
    remainder = count - per_family * len(FAMILIES)
    idx = 0
    for fi, family in enumerate(FAMILIES):
        n = per_family + (1 if fi < remainder else 0)
        for j in range(n):
            seed = stable_seed(master_seed, phase, family, j)
            rng = np.random.default_rng(seed)
            fp = _family_params(rng, family)
            banks.append(Bank(
                bank_id=f"OPAL_{phase[:3].upper()}_{FAMILY_CODE[family]}_{idx:04d}",
                phase=phase, family=family, dim=dim,
                process_sd=float(fp["process_sd"]), history_sd=float(rng.uniform(0.05, 0.2)),
                tracker_ratio=float(fp["tracker_ratio"]), drift_rate=float(fp["drift_rate"]),
                substitutability=float(fp["substitutability"]),
                base_difficulty=float(rng.uniform(0.35, 0.6)), ood=float(fp["ood"]),
                bank_seed=int(seed),
            ))
            idx += 1
    return banks


D2_EXEC_PROCESS_RATIO = [0.25, 0.5, 1.0, 2.0, 4.0]
D2_NORMALIZED_DRIFT = [0.0, 0.5, 1.5]
D2_SUBSTITUTABILITY = [0.0, 0.5, 0.9]
D2_BASE_PROCESS_SD = 0.15


def d2_core_cells():
    """The 45 registered core cells (equal-weighted)."""
    cells = []
    for r in D2_EXEC_PROCESS_RATIO:
        for dr in D2_NORMALIZED_DRIFT:
            for s in D2_SUBSTITUTABILITY:
                cells.append((r, dr, s))
    return cells


def _descriptive_region(ratio, drift, subst):
    """Descriptive family region computed AFTER generation (never drives generation)."""
    if ratio >= 2.0:
        return "chase_noise_execution_dominant"
    if drift == 0.0:
        return "stable_immobile"
    if subst >= 0.9:
        return "substitutable_drift"
    return "trackable_nonsubstitutable_drift"


def make_d2_banks(cfg: dict, phase: str, banks_per_cell: int, master_seed: int,
                  ood_banks: int = 0):
    """Generate D2 banks DIRECTLY from the dimensionless mechanism grid. Each of the
    three coordinates maps to a simulator parameter and is consumed by the generator.
    Family labels are descriptive regions computed afterward and never drive
    generation or feasible features."""
    dim = int(cfg["simulator"]["family_dims"])
    banks = []
    idx = 0
    for ci, (ratio, ndrift, subst) in enumerate(d2_core_cells()):
        cell_id = f"C{ci:02d}_r{ratio}_d{ndrift}_s{subst}"
        cell_seed = stable_seed(master_seed, phase, "cell", cell_id)
        for j in range(banks_per_cell):
            seed = stable_seed(cell_seed, "bank", j)
            rng = np.random.default_rng(seed)
            process_sd = float(D2_BASE_PROCESS_SD * rng.uniform(0.9, 1.1))     # within-cell random effect
            tracker_ratio = float(ratio * rng.uniform(0.92, 1.08))            # coord 1 -> execution noise
            drift_rate = float(ndrift * process_sd * rng.uniform(0.9, 1.1))   # coord 2 -> normalized drift
            substitutability = float(min(max(subst * rng.uniform(0.9, 1.1), 0.0), 0.95))  # coord 3
            banks.append(Bank(
                bank_id=f"OPAL_D2{phase[:3].upper()}_{ci:02d}_{j:03d}", phase=phase,
                family=_descriptive_region(ratio, ndrift, subst), dim=dim,
                process_sd=process_sd, history_sd=float(rng.uniform(0.05, 0.2)),
                tracker_ratio=tracker_ratio, drift_rate=drift_rate, substitutability=substitutability,
                base_difficulty=float(rng.uniform(0.35, 0.6)), ood=0.0, bank_seed=int(seed),
                mechanism_cell_id=cell_id, exec_process_ratio=ratio, normalized_drift=ndrift,
                cell_substitutability=subst, cell_seed=int(cell_seed), in_support=1))
            idx += 1
    # separately-registered OOD/abstention set (NOT in the 45-cell primary weighting)
    for k in range(ood_banks):
        seed = stable_seed(master_seed, phase, "ood", k)
        rng = np.random.default_rng(seed)
        banks.append(Bank(
            bank_id=f"OPAL_D2{phase[:3].upper()}_OOD_{k:03d}", phase=phase, family="boundary_mixed_ood",
            dim=dim, process_sd=float(rng.uniform(0.08, 0.28)), history_sd=float(rng.uniform(0.05, 0.2)),
            tracker_ratio=float(rng.uniform(0.4, 4.5)), drift_rate=float(rng.uniform(0.0, 0.3)),
            substitutability=float(rng.uniform(0.0, 0.95)), base_difficulty=float(rng.uniform(0.35, 0.6)),
            ood=float(rng.uniform(0.5, 1.0)), bank_seed=int(seed), mechanism_cell_id="OOD",
            exec_process_ratio=float("nan"), normalized_drift=float("nan"),
            cell_substitutability=float("nan"), cell_seed=-1, in_support=0))
    return banks


@dataclass(frozen=True)
class LatentEpisodeState:
    """Simulator/oracle ONLY. Never passed to a feasible feature extractor."""
    true: np.ndarray


@dataclass(frozen=True)
class ObservedQualificationRecord:
    """The ONLY inputs a feasible policy may see: survey, tracker readings and the
    observed trend signal. It structurally cannot carry the latent trajectory,
    generator parameters, outcomes or oracle records."""
    survey: np.ndarray
    tracker: np.ndarray
    trend_signal: np.ndarray


def _episode_states(bank: Bank, n_episodes: int, seed: int, history_steps: int):
    """Simulate true trajectory (latent) + noisy tracker/survey (observed)."""
    rng = np.random.default_rng(seed)
    d = bank.dim
    steps = history_steps
    process = rng.normal(0, bank.process_sd, size=(n_episodes, steps, d))
    drift = bank.drift_rate * np.arange(1, steps + 1)[None, :, None]
    true = np.cumsum(process, axis=1) + drift
    exec_noise = rng.normal(0, bank.tracker_ratio * bank.process_sd, size=(n_episodes, steps, d))
    tracker = true + exec_noise
    survey = true[:, 0, :] + rng.normal(0, 0.30, size=(n_episodes, d))
    trend_signal = drift[0, -1, 0] + rng.normal(0, 0.15, size=(n_episodes, d))
    return dict(true=true, tracker=tracker, survey=survey, trend_signal=trend_signal, rng=rng)


def observed_record(probe_batch: dict) -> ObservedQualificationRecord:
    """Extract the FEASIBLE observed record. The latent 'true' array is dropped;
    it is structurally absent from the returned object."""
    return ObservedQualificationRecord(
        survey=np.asarray(probe_batch["survey"]),
        tracker=np.asarray(probe_batch["tracker"]),
        trend_signal=np.asarray(probe_batch["trend_signal"]),
    )


def observable_features(bank: Bank, record) -> dict[str, float]:
    """FEASIBLE observable features from tracker/survey ONLY (no latent trajectory).

    Process innovation and execution/measurement noise are separated by an MA(1)
    decomposition of the TRACKER increments, which requires no knowledge of the
    truth: with tracker_t = true_t + eps_t and true_t = true_{t-1} + w_t,
        Var(dTracker) = sigma_w^2 + 2 sigma_eps^2,
        Cov(dTracker_t, dTracker_{t+1}) = -sigma_eps^2.
    When the system is not separately identifiable (e.g. non-negative-variance
    violation, <3 steps) the estimator returns a wide partial-identification CI and
    flags it, rather than recovering the simulator truth indirectly.
    """
    if isinstance(record, dict) and "true" in record:
        raise TypeError("observable_features received a latent state; pass an ObservedQualificationRecord")
    if not isinstance(record, ObservedQualificationRecord):
        raise TypeError("observable_features requires an ObservedQualificationRecord (observed data only)")
    tracker = record.tracker; survey = record.survey; trend = record.trend_signal
    n, steps, d = tracker.shape
    dtr = np.diff(tracker, axis=1)                       # tracker increments (observed)
    var_d = float(np.mean(np.var(dtr.reshape(n, -1), axis=0, ddof=1)))
    if steps >= 3:
        adj = np.mean([np.mean(dtr[:, t, :] * dtr[:, t + 1, :]) for t in range(steps - 2)])
    else:
        adj = 0.0
    sigma_eps2 = max(-float(adj), 0.0)                   # from -Cov of adjacent increments
    sigma_w2 = max(var_d - 2.0 * sigma_eps2, 1e-9)       # process innovation
    identifiable = (adj < 0) and (var_d - 2.0 * sigma_eps2 > 1e-6) and steps >= 3
    ratio_est = float(np.sqrt(max(sigma_eps2, 1e-9) / max(sigma_w2, 1e-9)))
    # bootstrap CI on the ratio from tracker increments only; wide if unidentifiable
    rng = np.random.default_rng(bank.bank_seed ^ 0x5151)
    boots = []
    for _ in range(60):
        idx = rng.integers(0, n, n)
        dd = dtr[idx]
        vv = np.mean(np.var(dd.reshape(n, -1), axis=0, ddof=1))
        aa = np.mean([np.mean(dd[:, t, :] * dd[:, t + 1, :]) for t in range(steps - 2)]) if steps >= 3 else 0.0
        se2 = max(-aa, 0.0); sw2 = max(vv - 2 * se2, 1e-9)
        boots.append(np.sqrt(max(se2, 1e-9) / max(sw2, 1e-9)))
    ci_width = float(np.quantile(boots, 0.975) - np.quantile(boots, 0.025))
    if not identifiable:
        ci_width = max(ci_width, ratio_est)             # partial identification -> wide CI
    return {
        "survey_variance": float(np.mean(np.var(survey, axis=0, ddof=1))),
        "trend_signal_norm": float(np.mean(np.linalg.norm(trend, axis=1))),
        "history_step_variance": var_d,
        "tracker_residual_variance": sigma_eps2,
        "process_proxy_variance": sigma_w2,
        "execution_noise_ratio_estimate": ratio_est,
        "execution_noise_ratio_ci_width": ci_width,
        "noise_partially_identified": float(not identifiable),
    }


EXECUTORS = ("MRAD", "tracker_running_mean")


def evaluate_k(bank: Bank, k: int, seed: int, n_episodes: int, history_steps: int,
               adaptive: bool = True, executor: str = "MRAD") -> dict[str, np.ndarray]:
    """Binary success + resource use for a capacity level K under a named executor.

    K = number of post-time-zero adaptive re-targets allowed. one-look = K0.
    Two genuinely different executors are implemented:
      - MRAD: myopic re-target to the LATEST tracker observation (full exposure to
        execution noise at the final step).
      - tracker_running_mean: non-myopic belief executor that averages the tracker
        observations over the used steps (particle-belief mean), which reduces
        execution-noise chasing and yields different actions and outcomes.
    """
    if executor not in EXECUTORS:
        raise ValueError(f"unknown executor {executor}")
    states = _episode_states(bank, n_episodes, seed, history_steps)
    true = states["true"]; tracker = states["tracker"]; rng = states["rng"]
    final = true[:, -1, :]
    one_look_action = states["survey"]
    if k <= 0 or not adaptive:
        action = one_look_action
        decisions = np.zeros(n_episodes, dtype=int)
    else:
        step_idx = min(k, history_steps - 1)
        decisions = np.full(n_episodes, min(k, history_steps - 1), dtype=int)
        if executor == "MRAD":
            action = tracker[:, step_idx, :]                      # latest observation
        else:  # tracker_running_mean: belief mean over used tracker steps (less noise-chasing)
            action = tracker[:, 1:step_idx + 1, :].mean(axis=1) if step_idx >= 1 else tracker[:, step_idx, :]
    # distance to true final target; substitutability relaxes tolerance
    dist = np.linalg.norm(action - final, axis=1)
    tol = (0.25 + 0.5 * bank.substitutability) * (1.0 + bank.base_difficulty)
    prob = 1.0 / (1.0 + np.exp((dist - tol) / (0.15 + 0.1 * bank.process_sd)))
    prob = np.clip(prob - 0.4 * bank.ood, 0.01, 0.99)
    success = (rng.random(n_episodes) < prob).astype(int)
    tail_event = (dist > 2.5 * tol).astype(int)
    return {
        "success": success, "probability": prob, "adaptive_decisions": decisions,
        "distance": dist, "tail_risk_event": tail_event,
    }


def oracle_counterfactuals(bank: Bank, seed: int, n_episodes: int, history_steps: int, levels: list[int],
                           executor: str = "MRAD"):
    """Per-K potential outcomes under CRN (same seed) — descriptive oracle only."""
    return {k: evaluate_k(bank, k, seed, n_episodes, history_steps, adaptive=True, executor=executor)
            for k in levels}
