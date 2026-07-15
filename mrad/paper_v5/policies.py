"""Distinct policy implementations and common-random-number evaluation."""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.special import expit

from .config import PaperConfig
from .environment import BankSpec, Episode, qnorm2, simulate_episode
from .seeds import derive_seed, rng


POLICY_INFORMATION_SETS: Mapping[str, str] = {
    "MRAD_gated": "survey + past observations; routed by frozen verdict",
    "MRAD_ungated": "survey + past observations",
    "flexible_one_look": "initial survey only; entire suffix committed at t=0",
    "frozen_fallback": "registered survey-time fallback schedule",
    "nonmyopic_sequential": "survey + belief history + finite-horizon lookahead",
    "full_latent_PF": "survey + particle-filter history; never the true label/ridge",
    "myopic_EIG": "survey + current belief; one-step information objective",
    "random_acquisition": "budget-matched seeded random schedule",
    "privileged_reference": "simulated ridge and nuisance trajectory; no structural label",
}


@dataclass(frozen=True)
class PolicyEpisodeResult:
    J: float
    V: float
    probability: float
    actions: np.ndarray
    proposed_actions: np.ndarray
    local_scores: np.ndarray
    routing_state: str


def _survey_schedule(record: Episode) -> np.ndarray:
    return np.vstack(
        [record.survey + (t + 1) * record.announced_velocity for t in range(len(record.ridge))]
    )


def _adaptive_schedule(record: Episode, persistence: float) -> np.ndarray:
    schedule = _survey_schedule(record)
    return schedule + persistence * record.history


def policy_actions(
    config: PaperConfig,
    spec: BankSpec,
    record: Episode,
    policy: str,
    verdict: str,
    common_seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Return accepted actions, proposed actions and routing state."""

    fallback = np.repeat(record.survey[None, :], len(record.ridge), axis=0)
    one_look = _survey_schedule(record)
    adaptive = _adaptive_schedule(record, spec.persistence)
    if policy in {"MRAD_gated", "MRAD"}:
        proposed = adaptive
        if verdict == "ADMIT":
            return adaptive, proposed, "ADMIT_TRACKER"
        return fallback, proposed, "FROZEN_FALLBACK"
    if policy == "MRAD_ungated":
        return adaptive, adaptive, "UNGATED_TRACKER"
    if policy == "flexible_one_look":
        return one_look, one_look, "ONE_LOOK_COMMITMENT"
    if policy == "frozen_fallback":
        return fallback, fallback, "FROZEN_FALLBACK"
    if policy == "nonmyopic_sequential":
        horizon_weight = float(config.get("policies.nonmyopic_history_weight"))
        actions = one_look + horizon_weight * spec.persistence * record.history
        return actions, actions, "FINITE_HORIZON_BELIEF"
    if policy == "full_latent_PF":
        # Particle noise is an inference approximation, not access to truth.
        generator = np.random.default_rng(derive_seed(common_seed, "particle_filter", spec.bank_id))
        particles = int(config.get("policies.particle_count"))
        particle_error = generator.normal(0.0, spec.observation_noise / np.sqrt(particles), record.ridge.shape)
        actions = one_look + float(config.get("policies.pf_history_weight")) * record.history + particle_error
        return actions, actions, "PARTICLE_BELIEF"
    if policy == "myopic_EIG":
        step = float(config.get("policies.myopic_step"))
        actions = one_look.copy()
        for t, Q in enumerate(record.curvature):
            direction = np.linalg.eigh(Q)[1][:, 0]
            actions[t] += step * direction
        return actions, actions, "ONE_STEP_EIG"
    if policy == "random_acquisition":
        generator = np.random.default_rng(derive_seed(common_seed, "random_policy", spec.bank_id))
        bounds = np.asarray(config.get("policies.action_bounds"), dtype=float)
        actions = generator.uniform(bounds[:, 0], bounds[:, 1], size=record.ridge.shape)
        return actions, actions, "SEEDED_RANDOM"
    if policy == "privileged_reference":
        actions = record.ridge.copy()
        return actions, actions, "NONDEPLOYABLE_PRIVILEGED"
    raise KeyError(f"unknown policy: {policy}")


def _information_scores(config: PaperConfig, record: Episode, actions: np.ndarray) -> np.ndarray:
    temperature = float(config.get("policies.loss_temperature"))
    losses = np.array([qnorm2(actions[t] - record.ridge[t], record.curvature[t]) for t in range(3)])
    return np.exp(-temperature * np.maximum(losses, 0.0))


def simulate_policy_episode(
    config: PaperConfig,
    spec: BankSpec,
    policy: str,
    verdict: str,
    episode: int,
    common_seed: int,
    *,
    mode: str = "full",
    stream: str = "policy",
) -> PolicyEpisodeResult:
    record = simulate_episode(config, spec, episode, stream=f"{stream}_{common_seed}")
    actions, proposed, routing = policy_actions(config, spec, record, policy, verdict, common_seed)
    local = _information_scores(config, record, actions)
    J = float(np.dot(np.asarray(config.lambda_weights), local))

    # Each ablation is evaluated by a separate call with the same latent seed.
    # The nuisance and clock residual channels are declared and seed-matched.
    mode_generator = np.random.default_rng(derive_seed(common_seed, "mode", mode, spec.bank_id, policy, episode))
    nuisance = float(mode_generator.normal(0.0, float(config.get("transport.nonridge_residual_sd"))))
    clock_residual = float(mode_generator.normal(0.0, float(config.get("transport.clock_residual_sd"))))
    if mode == "full":
        V = J + nuisance + clock_residual
    elif mode == "ridge_frozen":
        V = J + clock_residual
    elif mode == "clock_only":
        V = J
    else:
        raise ValueError(f"unknown deployment mode: {mode}")

    intercept = float(config.get("policies.success_intercept"))
    slope = float(config.get("policies.success_slope"))
    instrument_shift = float(config.get(f"instruments.{spec.instrument}.success_shift"))
    drift_shift = float(config.get(f"drift_scenarios.{spec.drift_scenario}.success_shift"))
    probability = float(expit(intercept + slope * J + instrument_shift + drift_shift))
    return PolicyEpisodeResult(
        J=J, V=float(V), probability=probability, actions=actions,
        proposed_actions=proposed, local_scores=local, routing_state=routing,
    )


def build_policy_ledger(
    config: PaperConfig,
    confirmatory: list[BankSpec],
    verdicts: Mapping[str, str],
    *,
    smoke: bool = False,
) -> pd.DataFrame:
    banks = confirmatory[:4] if smoke else confirmatory
    seeds = min(int(config.get("experiment.evaluation_seeds")), 2) if smoke else int(config.get("experiment.evaluation_seeds"))
    episodes = min(int(config.get("experiment.evaluation_episodes")), 8) if smoke else int(config.get("experiment.evaluation_episodes"))
    policies = list(config.get("policies.names"))
    rows: list[dict] = []
    for spec in banks:
        verdict = verdicts[spec.bank_id]
        for evaluation_seed in range(seeds):
            success_uniforms = rng(config.master_seed, "evaluation_outcome", spec.bank_id, evaluation_seed).uniform(size=episodes)
            counts: dict[str, int] = {}
            for policy in policies:
                successes = 0
                for episode in range(1, episodes + 1):
                    common_seed = derive_seed(config.master_seed, "evaluation", spec.bank_id, evaluation_seed, episode)
                    result = simulate_policy_episode(config, spec, policy, verdict, episode, common_seed)
                    successes += int(success_uniforms[episode - 1] < result.probability)
                counts[policy] = successes
                rows.append(
                    dict(cohort="confirmatory", bank_id=spec.bank_id, bank_class=spec.bank_class,
                         final_verdict=verdict, policy=policy, evaluation_seed=evaluation_seed,
                         evaluation_episodes=episodes, success_count=successes,
                         identification_rate=successes / episodes)
                )
            if verdict == "ADMIT" and counts["MRAD_gated"] != counts["MRAD_ungated"]:
                raise AssertionError("ADMIT routing identity failed")
            if verdict != "ADMIT" and counts["MRAD_gated"] != counts["frozen_fallback"]:
                raise AssertionError("non-qualified routing identity failed")
    return pd.DataFrame(rows)


def build_deployment_ledgers(
    config: PaperConfig,
    confirmatory: list[BankSpec],
    verdicts: Mapping[str, str],
    mode: str,
    *,
    smoke: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    banks = confirmatory[:4] if smoke else confirmatory
    episodes = min(int(config.get("experiment.deployment_episodes")), 2) if smoke else int(config.get("experiment.deployment_episodes"))
    outcomes: list[dict] = []
    decisions: list[dict] = []
    for spec in banks:
        verdict = verdicts[spec.bank_id]
        for episode in range(1, episodes + 1):
            common_seed = derive_seed(config.master_seed, "deployment", spec.bank_id, episode)
            for policy in ("MRAD", "flexible_one_look"):
                for ablation in ("full", "ridge_frozen", "clock_only"):
                    result = simulate_policy_episode(
                        config, spec, policy, verdict, episode, common_seed,
                        mode=ablation, stream="deployment",
                    )
                    outcomes.append(
                        dict(bank_id=spec.bank_id, episode=episode, common_seed=common_seed,
                             policy=policy, mode=ablation, J=result.J, V=result.V,
                             g_calibration_id=str(config.get("transport.g_calibration_id")))
                    )
                    if policy == "MRAD" and ablation == "full":
                        initial_budget = int(config.get("policies.deployment_budget"))
                        for t_index, time in enumerate(config.decision_times):
                            if mode == "frozen_v5_compat" and t_index > 0:
                                continue
                            accepted = result.actions[t_index]
                            proposed = result.proposed_actions[t_index]
                            cumulative = float(np.dot(
                                np.asarray(config.lambda_weights[:t_index + 1]),
                                result.local_scores[:t_index + 1],
                            ))
                            raw_gain = float(
                                result.local_scores[t_index]
                                - float(config.get("policies.shadow_reference_score"))
                            )
                            decisions.append(
                                dict(bank_id=spec.bank_id, common_seed=common_seed, policy="MRAD", mode="full",
                                     episode=episode, time=time, J_t=cumulative, raw_G_t=raw_gain,
                                     action_proposed=json.dumps(proposed.round(8).tolist()),
                                     action_accepted=json.dumps(accepted.round(8).tolist()),
                                     routing_state=result.routing_state,
                                     remaining_budget=initial_budget - (t_index + 1) * int(config.get("policies.cost_per_decision")))
                            )
    return pd.DataFrame(decisions), pd.DataFrame(outcomes)


def policy_information_audit() -> pd.DataFrame:
    return pd.DataFrame(
        [{"policy": policy, "information_set": description} for policy, description in POLICY_INFORMATION_SETS.items()]
    )
