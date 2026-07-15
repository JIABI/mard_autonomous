"""Three-coordinate, three-decision mobile-ridge environment."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .config import PaperConfig
from .seeds import derive_seed, rng, short_hash


CLASS_ORDER = (
    "Immobile",
    "Mobile substitutable",
    "Boundary",
    "Mobile non-substitutable",
)


@dataclass(frozen=True)
class BankSpec:
    bank_id: str
    cohort: str
    bank_class: str
    instrument: str
    drift_scenario: str
    generator_seed: int
    base: tuple[float, float, float]
    velocity: tuple[float, float, float]
    innovation_scale: float
    persistence: float
    observation_noise: float
    opportunity: float
    capture: float
    freeze_hash: str


@dataclass(frozen=True)
class Episode:
    ridge: np.ndarray
    survey: np.ndarray
    announced_velocity: np.ndarray
    history: np.ndarray
    one_look_features: np.ndarray
    adaptive_features: np.ndarray
    curvature: np.ndarray


def _class_parameters(config: PaperConfig, bank_class: str) -> Mapping[str, float]:
    return config.get(f"class_parameters.{bank_class}")


def make_bank_spec(
    config: PaperConfig,
    bank_id: str,
    cohort: str,
    bank_class: str,
    instrument: str = "Inst_A",
    drift_scenario: str = "None",
) -> BankSpec:
    if bank_class not in CLASS_ORDER:
        raise ValueError(f"unknown bank class: {bank_class}")
    seed = derive_seed(config.master_seed, "bank", cohort, bank_id, bank_class, instrument, drift_scenario)
    generator = np.random.default_rng(seed)
    p = _class_parameters(config, bank_class)
    base = generator.normal(0.0, float(p["base_scale"]), 3)
    direction = generator.normal(size=3)
    direction /= max(np.linalg.norm(direction), 1e-12)
    velocity = direction * float(p["velocity_scale"])
    if bank_class == "Immobile":
        velocity[:] = 0.0
    drift = config.get(f"drift_scenarios.{drift_scenario}")
    innovation_scale = float(p["innovation_scale"]) * float(drift["innovation_multiplier"])
    observation_noise = float(p["observation_noise"]) * float(drift["observation_noise_multiplier"])
    opportunity = float(np.clip(
        generator.normal(float(p["opportunity_mean"]), float(p["heterogeneity"]))
        + float(drift["opportunity_shift"]), 0.01, 0.99
    ))
    capture = float(np.clip(
        generator.normal(float(p["capture_mean"]), float(p["heterogeneity"]))
        + float(drift["capture_shift"]), 0.01, 0.99
    ))
    payload = (bank_id, cohort, bank_class, seed, *(float(x) for x in base), *(float(x) for x in velocity))
    return BankSpec(
        bank_id=bank_id,
        cohort=cohort,
        bank_class=bank_class,
        instrument=instrument,
        drift_scenario=drift_scenario,
        generator_seed=seed,
        base=tuple(float(x) for x in base),
        velocity=tuple(float(x) for x in velocity),
        innovation_scale=innovation_scale,
        persistence=float(p["persistence"]),
        observation_noise=observation_noise,
        opportunity=opportunity,
        capture=capture,
        freeze_hash=short_hash(*payload),
    )


def _instrument_jacobian(config: PaperConfig, instrument: str, time_index: int) -> np.ndarray:
    matrices = config.get(f"instruments.{instrument}.jacobians")
    matrix = np.asarray(matrices[time_index], dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("each instrument Jacobian must be 3x3")
    return matrix


def curvature_from_discriminability(
    config: PaperConfig,
    instrument: str,
    time_index: int,
    survey: np.ndarray,
) -> np.ndarray:
    """Hessian of the declared local quadratic discriminability loss.

    For forward mean ``mu(a)=B_t a`` with diagonal inverse-noise weight W,
    the negative log-discriminability Hessian is ``B_t.T W B_t``.  A declared
    ridge term stabilizes null directions; no arbitrary PSD draw is used.
    Survey-dependent saturation is known before the decision.
    """

    B = _instrument_jacobian(config, instrument, time_index)
    noise = np.asarray(config.get(f"instruments.{instrument}.noise_sd"), dtype=float)
    saturation = 1.0 / (1.0 + float(config.get("curvature.saturation")) * np.abs(survey))
    W = np.diag(saturation / np.square(noise))
    regularization = float(config.get("curvature.regularization"))
    Q = B.T @ W @ B + regularization * np.eye(3)
    return 0.5 * (Q + Q.T)


def simulate_episode(config: PaperConfig, spec: BankSpec, episode: int, *, stream: str = "projection") -> Episode:
    generator = rng(config.master_seed, stream, spec.bank_id, episode, spec.instrument, spec.drift_scenario)
    times = len(config.decision_times)
    base = np.asarray(spec.base)
    velocity = np.asarray(spec.velocity)
    survey_noise = generator.normal(0.0, spec.observation_noise, 3)
    survey = base + survey_noise

    # Substitutable motion is announced by the initial survey.  For the two
    # history-informative classes the survey announces only the structural
    # drift, while persistent shocks are revealed sequentially.
    announced_velocity = velocity.copy()
    shocks = np.zeros((times + 1, 3))
    state = np.zeros(3)
    for t in range(1, times + 1):
        state = spec.persistence * state + generator.normal(0.0, spec.innovation_scale, 3)
        shocks[t] = state
    if spec.bank_class in {"Immobile", "Mobile substitutable"}:
        shocks[:] = 0.0

    ridge = np.vstack([base + (t + 1) * velocity + shocks[t + 1] for t in range(times)])
    history = np.zeros((times, 3))
    for t in range(1, times):
        observed = shocks[t] + generator.normal(0.0, spec.observation_noise, 3)
        history[t] = observed

    one_features, adaptive_features, curvature = [], [], []
    for t in range(times):
        time_value = np.array([(t + 1) / times], dtype=float)
        one = np.concatenate([survey, announced_velocity, time_value])
        adaptive = np.concatenate([one, history[t]])
        one_features.append(one)
        adaptive_features.append(adaptive)
        curvature.append(curvature_from_discriminability(config, spec.instrument, t, survey))
    return Episode(
        ridge=ridge,
        survey=survey,
        announced_velocity=announced_velocity,
        history=history,
        one_look_features=np.asarray(one_features),
        adaptive_features=np.asarray(adaptive_features),
        curvature=np.asarray(curvature),
    )


def qnorm2(vector: np.ndarray, matrix: np.ndarray) -> float:
    return float(vector @ matrix @ vector)


def qnorm(vector: np.ndarray, matrix: np.ndarray) -> float:
    return float(np.sqrt(max(qnorm2(vector, matrix), 0.0)))
