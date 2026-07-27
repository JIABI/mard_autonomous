"""OPAL-G3 D2 sequential reserve/exercise executor with separated CRN (observable-only policy).

Reservation (K_reserved) and exercise (K_exercised) are DISTINCT. A step-level microgate
decides, using ONLY observable history + the registered coordinate posterior (never generator
truth), whether retargeting is worth its cost. Unused reserved units become idle/cancelled;
extra adaptive actions are bought on the spot only where the commitment contract permits.

The simulator uses the true parameters to GENERATE reality; the policy/microgate never reads
them. Every feature the policy consumes is recorded (information-contract audit).

CRN is genuinely separated and K-independent:
  env_seed     -> latent trajectory + process/observation/execution noise + survey (shared across K/executors/arms)
  outcome_seed -> binary-outcome uniform                                            (shared across K/executors/arms)
  policy_seed  -> executor tie-break / exploration substream (consumed; replayable)
"""
from __future__ import annotations

import numpy as np

from .commitment import MODES

# features the feasible policy is allowed to consume at exercise time
FEASIBLE_EXERCISE_FEATURES = ("belief_target", "action_prev", "r_mean", "r_var", "s_mean",
                              "s_var", "proc_hat", "tracker_step_obs")
FORBIDDEN_POLICY_INPUTS = ("true_process_sd", "true_tracker_ratio", "true_drift",
                           "true_substitutability", "true_final_state", "generator_class",
                           "evaluation_outcome", "oracle_value")


def _environment(bank, n_episodes, hs, env_seed):
    """Latent trajectory + feasible observations from env_seed ONLY (no K dependence).
    Uses truth to GENERATE the world; the returned 'true' array is for outcome scoring only,
    never handed to the policy."""
    rng = np.random.default_rng(env_seed)
    d = bank.dim
    process = rng.normal(0, bank.process_sd, size=(n_episodes, hs, d))
    drift = bank.drift_rate * np.arange(1, hs + 1)[None, :, None]
    true = np.cumsum(process, axis=1) + drift
    exec_noise = rng.normal(0, bank.tracker_ratio * bank.process_sd, size=(n_episodes, hs, d))
    tracker = true + exec_noise
    survey = true[:, 0, :] + rng.normal(0, 0.30, size=(n_episodes, d))
    return {"true": true, "tracker": tracker, "survey": survey}


def _success_prob_hat(dist, s_mean, proc_hat, m):
    """FEASIBLE calibrated success model: registered shape, driven by observable estimates
    (coordinate posterior s, observable process scale proc_hat), NOT by generator truth."""
    tol = (m["tol_base"] + m["tol_subst_gain"] * s_mean) * (1.0 + m["nominal_difficulty"])
    scale = m["scale_base"] + m["scale_proc_gain"] * proc_hat
    return 1.0 / (1.0 + np.exp((dist - tol) / max(scale, 1e-6)))


def evaluate_capacity_policy(bank, *, k_reserved, n_episodes, history_steps, executor, mode,
                             contract, exercise_cfg, feasible_belief, env_seed, outcome_seed,
                             policy_seed, record_features=None, force_exercise=False):
    """Sequential reserve/exercise simulation.

    feasible_belief: {r_mean,r_var,s_mean,s_var,proc_hat} — observable estimates ONLY.
    Commitment permissions (spot, deadline) are derived from the registered contract here;
    a caller cannot enable spot under a mode that forbids it.
    force_exercise=True implements the always-exercise comparator (every reserved unit used,
    no microgate) — used only for the `reserve_all_always_exercise` arm.
    """
    if executor not in ("MRAD", "tracker_running_mean"):
        raise ValueError(f"unknown executor {executor}")
    if mode not in MODES:
        raise ValueError(f"unknown commitment mode {mode}")
    spot_allowed = bool(MODES[mode]["spot_allowed"])          # derived from contract, not caller
    m = exercise_cfg["incremental_value_model"]
    env = _environment(bank, n_episodes, history_steps, env_seed)
    true, tracker, survey = env["true"], env["tracker"], env["survey"]
    final = true[:, -1, :]
    v = float(contract["success_value"])
    dec_cost = float(contract["adaptive_decision_cost"])
    delay_cost = float(contract.get("delay_cost_per_unit", 0.0))
    spot_prem = float(contract["spot_purchase_premium"]) * (1.0 + float(MODES[mode]["spot_premium_mult"]))
    margin = float(exercise_cfg["microgate_margin"])
    spot_margin = float(exercise_cfg["spot_microgate_margin"])
    z = float(exercise_cfg["exercise_lcb_level"])
    dp_unc = float(exercise_cfg["delta_p_uncertainty_scale"])

    r_mean = float(feasible_belief["r_mean"]); s_mean = float(feasible_belief["s_mean"])
    r_var = float(feasible_belief["r_var"]); s_var = float(feasible_belief["s_var"])
    proc_hat = float(feasible_belief["proc_hat"])
    # feasible expectation of residual after retargeting: the executor believes its belief
    # target is the truth up to observable execution noise (larger r -> noisier chase)
    expected_residual = m["residual_base"] + m["residual_r_gain"] * r_mean * proc_hat
    if record_features is not None:
        record_features.update({"consumed_features": list(FEASIBLE_EXERCISE_FEATURES),
                                "r_mean": r_mean, "s_mean": s_mean, "proc_hat": proc_hat,
                                "forbidden_inputs_used": []})

    prng = np.random.default_rng(policy_seed)               # policy substream (consumed below)
    tie_jitter = m["tie_jitter"] * prng.standard_normal((n_episodes,))   # replayable exploration jitter
    max_steps = min(int(k_reserved) + (1 if spot_allowed else 0), history_steps - 1)

    action = survey.copy()
    k_ex = np.zeros(n_episodes, dtype=int); k_spot = np.zeros(n_episodes, dtype=int)
    step_rows = []
    for t in range(1, max_steps + 1):
        obs = tracker[:, t, :]
        belief_target = obs if executor == "MRAD" else tracker[:, 1:t + 1, :].mean(axis=1)
        dist_hold = np.linalg.norm(action - belief_target, axis=1)             # observable
        p_hold = _success_prob_hat(dist_hold, s_mean, proc_hat, m)
        p_retarget = _success_prob_hat(np.full(n_episodes, expected_residual), s_mean, proc_hat, m)
        delta_p = p_retarget - p_hold                                          # probability scale
        unc = dp_unc * np.sqrt(r_var + s_var)                                  # propagated posterior unc
        lcb = v * (delta_p + tie_jitter) - dec_cost - z * v * unc
        can_reserve = k_ex < int(k_reserved)
        do_reserve = can_reserve if force_exercise else ((lcb > margin) & can_reserve)
        do_spot = (not force_exercise) & (lcb - v * spot_prem > spot_margin) & (~can_reserve) & spot_allowed
        do = do_reserve | do_spot
        action = np.where(do[:, None], belief_target, action)
        k_ex += do_reserve.astype(int); k_spot += do_spot.astype(int)
        step_rows.append({"step": t, "n_exercise": int(do_reserve.sum()), "n_spot": int(do_spot.sum()),
                          "n_idle_available": int((can_reserve & ~do_reserve).sum()),
                          "mean_delta_p": float(delta_p.mean()), "mean_lcb": float(lcb.mean()),
                          "threshold": margin})
    k_unused = np.clip(int(k_reserved) - k_ex, 0, None)   # raw unexercised; cost_contract classifies per mode

    dist = np.linalg.norm(action - final, axis=1)
    tol = (0.25 + 0.5 * bank.substitutability) * (1.0 + bank.base_difficulty)   # TRUE outcome scoring
    prob = 1.0 / (1.0 + np.exp((dist - tol) / (0.15 + 0.1 * bank.process_sd)))
    prob = np.clip(prob - 0.4 * bank.ood, 0.01, 0.99)
    unif = np.random.default_rng(outcome_seed).random(n_episodes)              # shared binary CRN
    success = (unif < prob).astype(int)
    tail = (dist > 2.5 * tol).astype(int)
    return {"success": success, "probability": prob, "distance": dist, "tail_risk_event": tail,
            "k_reserved": np.full(n_episodes, int(k_reserved)), "k_exercised": k_ex,
            "k_unused": k_unused, "k_spot": k_spot,
            "final_action": action, "unif": unif, "spot_allowed": spot_allowed, "step_ledger": step_rows}


def replay_binary(bank, **kw):
    """CRN audit: recompute the binary success from recorded seeds (byte-identical)."""
    return evaluate_capacity_policy(bank, **kw)["success"]
