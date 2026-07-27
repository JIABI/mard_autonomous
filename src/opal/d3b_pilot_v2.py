"""OPAL-S / G3-D3B deployment-isomorphic pilot selection, shared scorer and exact assurance arithmetic.

Registers and enforces the global invariant

    DEPLOYMENT_INFORMATION_SET_ISOMORPHISM
    Any quantity used at deployment time to decide, route, probe, cost or infer must be computable
    from the information set actually available at deployment time, and training / calibration /
    power simulation / validator replay must produce that quantity through the SAME callable, the
    SAME amount of data, the SAME temporal order and the SAME cost accounting as deployment.

Three things live here so that there is exactly ONE authoritative implementation of each:

  1. select_pilot_indices  -- unbiased, replayable, hash-based pilot bank selection. It reads ONLY
     a frozen namespace, the cell id, the bank index and the frozen master seed. It can never read
     k*, the truth stratum, G_M/G_X/G_A/eta, the survey realization, a model prediction, an action,
     a cost outcome or any evaluation outcome.
  2. score_cell_from_deployment_pilot -- the single scorer used by threshold tuning, lock
     validation, smoke, the official evaluation and the validator replay. It consumes observable
     survey votes from exactly the q selected pilot banks and nothing else: the caller supplies a
     vote_fn(bank_index) -> observable vote, and the scorer calls it only for pilot indices.
  3. Exact frequentist arithmetic -- one-sided Clopper-Pearson lower bounds, exact-binomial lock
     sample sizes, and the exact-binomial routing-assurance N for H4. No normal approximations and
     no hand-entered constants.

The environment generator, R_KSTAR_MIX and the latent ordering are NOT touched by this module.
"""
from __future__ import annotations

import hashlib
import json
import math

from scipy.stats import beta as _beta
from scipy.stats import binom as _binom

from . import d3b_diagnostic as DIAG
from . import d3b_features as F

# ---------------------------------------------------------------- frozen registered constants
NAMESPACE = "D3B_PILOT_SELECTION_V2"
PILOT_SIZES = (4, 6, 8)                                        # preregistered candidate pilot sizes
TAU_GRID = [round(x * 0.001, 4) for x in range(0, 61)]         # frozen 0.000..0.060 step 0.001

GAMMA_OC_TOTAL = 0.025                                         # total OC risk budget (H1,H2,H3)
ALPHA_PER_ENDPOINT = GAMMA_OC_TOTAL / 3.0                      # simultaneous per-endpoint alpha
BETA_H4_ROUTING = 0.025                                        # H4 routing-assurance risk
OVERALL_ASSURANCE_LOWER_BOUND = 1.0 - GAMMA_OC_TOTAL - BETA_H4_ROUTING   # 0.95
REQUIRED_K0_ROUTED_N = 10208                                   # unchanged registered H4 requirement

# endpoint OC targets (unchanged, frozen) and the POWER-ONLY design alternatives for lock sizing
OC_TARGETS = {"H1": 0.90, "H2": 0.95, "H3": 0.95}
LOCK_DESIGN_ALTERNATIVES = {"H1": (0.90, 0.95), "H2": (0.95, 0.99), "H3": (0.95, 0.99)}
LOCK_POWER_TARGET = 0.90

LOCK_STRATUM = {"H1": "LATENT_POSITIVE_ACTIONABLE", "H2": "LATENT_NULL",
                "H3": "LATENT_POSITIVE_NONACTIONABLE"}


# ---------------------------------------------------------------- 1. unbiased pilot selection
def _bank_key(namespace, frozen_master_seed, cell_id, bank_index):
    """Stable per-bank hash key. Depends ONLY on frozen namespace, seed, cell id and bank index."""
    payload = f"{namespace}|{frozen_master_seed}|{cell_id}|{bank_index}".encode()
    return hashlib.sha256(payload).hexdigest()


def select_pilot_indices(cell_id, banks_per_cell, pilot_size, frozen_master_seed,
                         namespace=NAMESPACE):
    """Exactly `pilot_size` bank indices, chosen by smallest stable hash key (ties -> bank index).

    Deterministic and fully replayable from its four registered inputs. Reads no latent, oracle,
    survey, model, action, cost or outcome field of any kind."""
    banks_per_cell = int(banks_per_cell); pilot_size = int(pilot_size)
    if not (0 < pilot_size <= banks_per_cell):
        raise ValueError(f"pilot_size {pilot_size} out of range for banks_per_cell {banks_per_cell}")
    keyed = [(_bank_key(namespace, frozen_master_seed, cell_id, i), i) for i in range(banks_per_cell)]
    keyed.sort(key=lambda t: (t[0], t[1]))
    return sorted(i for _k, i in keyed[:pilot_size])


def deployment_indices(cell_id, banks_per_cell, pilot_size, frozen_master_seed,
                       namespace=NAMESPACE):
    """The deployment banks: exactly the complement of the pilot set."""
    pilot = set(select_pilot_indices(cell_id, banks_per_cell, pilot_size, frozen_master_seed, namespace))
    return [i for i in range(int(banks_per_cell)) if i not in pilot]


def pilot_selection_hash(cell_id, banks_per_cell, pilot_size, frozen_master_seed,
                         namespace=NAMESPACE):
    idx = select_pilot_indices(cell_id, banks_per_cell, pilot_size, frozen_master_seed, namespace)
    return hashlib.sha256(json.dumps(
        [namespace, str(frozen_master_seed), cell_id, int(banks_per_cell), int(pilot_size), idx],
        sort_keys=True).encode()).hexdigest()


def inclusion_probability(pilot_size, banks_per_cell):
    return float(pilot_size) / float(banks_per_cell)


# ---------------------------------------------------------------- 2. the single shared scorer
def score_cell_from_deployment_pilot(*, cell_id, context, banks_per_cell, pilot_size,
                                     frozen_master_seed, vote_fn, model, K0, levels,
                                     registered_contexts, probe_cost, namespace=NAMESPACE):
    """THE deployment-matched cell scorer. Used identically by tuning, lock, smoke, evaluation and
    validator replay -- there is no second implementation.

    `vote_fn(bank_index) -> observable survey vote` is called for the q pilot banks and for nothing
    else, so the returned score provably depends only on the deployment-time information set."""
    pilot = select_pilot_indices(cell_id, banks_per_cell, pilot_size, frozen_master_seed, namespace)
    consumed = []
    votes = []
    for i in pilot:
        consumed.append(i)
        votes.append(vote_fn(i))
    feats = [{"survey_vote": v, "signal_context": context,
              "freq_bucket": F.freq_bucket(F.vote_frequency(votes, v))} for v in votes]
    sc = DIAG.cell_scores(feats, model, K0, levels, registered_contexts, probe_cost)
    digest = hashlib.sha256(json.dumps(
        [[f[k] for k in F.OBSERVABLE_KEYS] for f in feats], sort_keys=True).encode()).hexdigest()
    return {
        "cell_id": cell_id,
        "pilot_indices": pilot,
        "pilot_bank_ids": [f"{cell_id}__b{i}" for i in pilot],
        "pilot_selection_hash": pilot_selection_hash(cell_id, banks_per_cell, pilot_size,
                                                     frozen_master_seed, namespace),
        "pilot_size": int(pilot_size),
        "banks_per_cell": int(banks_per_cell),
        "inclusion_probability": inclusion_probability(pilot_size, banks_per_cell),
        "consumed_bank_indices": consumed,
        "observable_feature_digest": digest,
        "ghat_x": sc["ghat_x"], "gx_lcb": sc["gx_lcb"], "gx_ucb": sc["gx_ucb"],
        "omega_hat": sc["omega_hat"],
        "combined_score": sc["combined_score"], "combined_lcb": sc["combined_lcb"],
        "combined_ucb": sc["combined_ucb"],
        "survey_heterogeneity": sc["survey_heterogeneity"],
    }


# ---------------------------------------------------------------- 3. exact frequentist arithmetic
def cp_lower(successes, n, alpha):
    """One-sided Clopper-Pearson (exact binomial) lower confidence bound at level 1-alpha.

    CP_L(k,n,alpha) = BetaInv(alpha; k, n-k+1), with CP_L(0,n,alpha) = 0. It satisfies the exact
    duality CP_L(k,n,alpha) >= p0  <=>  P(X >= k | n, p0) <= alpha, which is what the lock uses."""
    k, n = int(successes), int(n)
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"invalid binomial (k={k}, n={n})")
    if k == 0:
        return 0.0
    return float(_beta.ppf(alpha, k, n - k + 1))


def exact_tail_ge(threshold, n, p):
    """P(X >= threshold) for X ~ Binomial(n, p). Single authoritative tail definition."""
    return float(_binom.sf(int(threshold) - 1, int(n), float(p)))


def lock_critical_value(n, p0, alpha):
    """Smallest k with CP_L(k,n,alpha) >= p0, i.e. smallest k with P(X>=k | n,p0) <= alpha."""
    lo, hi = 0, int(n)
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_tail_ge(mid, n, p0) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo if exact_tail_ge(lo, n, p0) <= alpha else None


def lock_min_n(p0, p1, power=LOCK_POWER_TARGET, alpha=ALPHA_PER_ENDPOINT, n_max=5000):
    """Smallest n whose exact one-sided binomial test of H0: p <= p0 at level alpha has
    power >= `power` against the POWER-ONLY design alternative p1. Endpoint targets are unchanged."""
    for n in range(1, int(n_max) + 1):
        c = lock_critical_value(n, p0, alpha)
        if c is None or c > n:
            continue
        if exact_tail_ge(c, n, p1) >= power:
            return {"n": n, "critical_value": c, "power_at_p1": exact_tail_ge(c, n, p1),
                    "type_I_at_p0": exact_tail_ge(c, n, p0), "p0": p0, "p1": p1,
                    "alpha": alpha, "power_target": power,
                    "cp_lower_at_critical": cp_lower(c, n, alpha)}
    return None


def lock_sample_sizes(power=LOCK_POWER_TARGET, alpha=ALPHA_PER_ENDPOINT):
    """Exact lock n for each endpoint, recomputed (never hand-entered)."""
    return {e: lock_min_n(p0, p1, power, alpha) for e, (p0, p1) in LOCK_DESIGN_ALTERNATIVES.items()}


def assurance_min_N(required_n=REQUIRED_K0_ROUTED_N, p_lb=None, beta=BETA_H4_ROUTING, n_max=10 ** 7):
    """Smallest N with P(X >= required_n | N, p_lb) >= 1 - beta, X ~ Binomial(N, p_lb).

    Uses the conservative simultaneous lower bound p_lb (binomial domination), never a point
    estimate: if the true routing rate is >= p_lb then the true tail is >= the computed tail."""
    if p_lb is None or not (0.0 < p_lb <= 1.0):
        raise ValueError(f"p_lb must be in (0,1], got {p_lb}")
    required_n = int(required_n); target = 1.0 - float(beta)
    if p_lb >= 1.0:
        return {"N": required_n, "tail": 1.0, "p_lb": 1.0, "beta": beta, "target": target,
                "required_n": required_n}
    lo = required_n
    hi = max(required_n + 1, int(math.ceil(required_n / p_lb)) + 1)
    while exact_tail_ge(required_n, hi, p_lb) < target:
        hi *= 2
        if hi > n_max:
            return None
    while lo < hi:                                   # tail is monotone increasing in N
        mid = (lo + hi) // 2
        if exact_tail_ge(required_n, mid, p_lb) >= target:
            hi = mid
        else:
            lo = mid + 1
    return {"N": lo, "tail": exact_tail_ge(required_n, lo, p_lb), "p_lb": float(p_lb),
            "beta": float(beta), "target": target, "required_n": required_n,
            "tail_definition": "scipy.stats.binom.sf(required_n - 1, N, p_lb)"}


def balanced_allocation(N):
    """Split the eligible N across the two K0-routed provisioning strata: ceil(N/2), floor(N/2)."""
    N = int(N)
    return {"LATENT_NULL": math.ceil(N / 2), "LATENT_POSITIVE_NONACTIONABLE": N // 2}


def software_versions():
    import sys
    import scipy
    return {"python": sys.version.split()[0], "scipy": scipy.__version__,
            "tail_definition": "scipy.stats.binom.sf(k - 1, n, p) = P(X >= k)",
            "cp_definition": "scipy.stats.beta.ppf(alpha, k, n - k + 1), 0 when k == 0"}
