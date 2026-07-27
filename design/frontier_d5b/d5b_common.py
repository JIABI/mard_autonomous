"""OPAL-FRONTIER G3-D5B design engine (finite-grid independent corrective validation).

Design-only: this module never generates independent-validation outcomes. It loads the FROZEN D5
calibration-only deployable bundle (global model, K0=1, lambda_safe, lambda frontier, tau=0.004514) and
provides the finite-grid diagnostic, the per-fixture campaign-flag-probability truth, the finite-grid PC1
inference bounds, and Stage-A coverage / Stage-B power simulators. It reuses the frozen D5 mechanism
oracle/cost from src/opal/frontier_d5_common.

Primary estimand (finite registered mechanism grid with fresh campaign randomness):
  PC1_r = (1/|F_r|) sum_{f in F_r} P_C{ D_f(C) = 1 },  D_f(C) = 1{ greedy-delta(campaign C vs K0) > tau }.
Fixture is the cluster; campaigns are nested replicates. Targets unchanged: NULL upper<=0.05, POS lower>=0.90.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402  (frozen D5 mechanism/oracle/cost)

D5_DIR = ROOT / "outputs" / "opal_frontier_g3_d5_development_v3"
FIXTURE_ASSIGNMENT_D5 = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json"
MODEL_FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_MODEL_FREEZE.json"
BUNDLE_DIR = ROOT / "artifacts" / "opal_frontier_g3_d5b" / "frozen_policy_bundle"
UNUSED_POOL = ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_UNUSED_FIXTURE_POOL.json"
REPORTS = ROOT / "reports" / "opal_frontier_g3_d5b_design"

# ---- frozen scientific parameters (from D5; NEVER recomputed) ----
K0 = 1
TAU = 0.004514
TAU_PERCENTILE = 0.99
BANKS_PER_CAMPAIGN = 200
EPSILON, RHO_MIN, DELTA_F = FC.EPSILON, FC.RHO_MIN, FC.DELTA_F
NULL_FP_MAX, POS_SENS_MIN = FC.NULL_FP_MAX, FC.POSITIVE_SENS_MIN
# alpha ledger: PC1 block 0.01 split 0.005/0.005; PC2-4 value 0.035; PC5 boundary 0.005
ALPHA_PC1_NULL = 0.005
ALPHA_PC1_POS = 0.005
ALPHA_VALUE = 0.035
ALPHA_BOUNDARY = 0.005
ALPHA_TOTAL = ALPHA_PC1_NULL + ALPHA_PC1_POS + ALPHA_VALUE + ALPHA_BOUNDARY
POWER_TARGET = 0.80
POWER_POINT_BUFFER = 0.90
MC_HALFWIDTH_MAX = 0.015
Z_PC1_NULL = float(norm.isf(ALPHA_PC1_NULL))     # one-sided
Z_PC1_POS = float(norm.isf(ALPHA_PC1_POS))
LAMBDAS = FC.LAMBDAS

# candidate design grid (Sec. 10.1); census options included as the natural feasibility extension
F_NULL_GRID = [65, 90, 120, "CENSUS_NULL"]
F_POS_GRID = [44, 65, 90, 120, 180, 240, "CENSUS_POS"]
M_GRID = [1, 2, 4, 8, 16]              # M<=16 registered cap (pre-unblind expansion allows {12,16})


def load_bundle():
    """Frozen deployable model/policy bundle from D5 calibration-only ledgers (no validation outcomes)."""
    rows = FC.read_csv(D5_DIR / "raw" / "value_model_training_ledger.csv")
    gmap = np.full((3, 3), np.nan)
    for r in rows:
        if r["predicted_net_value"] not in ("", "None"):
            gmap[int(r["signal"]), int(r["action_K"])] = float(r["predicted_net_value"])
    man = FC.load_json(D5_DIR / "generation_manifest.json")
    return {"gmap": gmap, "gmap_mean": float(np.nanmean(gmap)), "K0": man["global_fixed_K"],
            "lambda_safe": man["lambda_safe"], "tau": man["diagnostic_tau"], "lambda_frontier": LAMBDAS,
            "moe_final_E": man["moe_final_E"]}


def _cfg_from_id(fid):
    if not hasattr(_cfg_from_id, "_m"):
        _cfg_from_id._m = {FC.fixture_id(c): c for c in FC.candidate_grid()}
    return _cfg_from_id._m[fid]


def used_fixture_ids():
    fa = FC.load_json(FIXTURE_ASSIGNMENT_D5)
    used = set(i for v in fa["formal"]["groups"].values() for i in v)
    used |= set(i for v in fa["smoke"]["groups"].values() for i in v)
    return used


def unused_pool(regime):
    used = used_fixture_ids()
    return [c for c in FC.binding_pool(regime) if c["fixture_id"] not in used]


def campaign_greedy_delta(c, bundle, seed_key):
    """One fresh campaign's mean greedy delta vs K0 (deployment-isomorphic: policy sees only the survey
    signal + the frozen global model; CRN potential outcomes)."""
    gm = np.where(np.isfinite(bundle["gmap"]), bundle["gmap"], bundle["gmap_mean"])
    nd = FC.need_dist(c); likc = FC.signal_lik(c).cumsum(1); ps = FC.psucc_table(c); oc = FC._opcost(c["routing_cost_multiplier"])
    rng = FC.rng_for(*seed_key)
    N = BANKS_PER_CAMPAIGN
    needs = rng.choice(3, size=N, p=nd); u = rng.random(N); sig = (u[:, None] > likc[needs]).sum(1)
    uo = rng.random(N); succ = (uo[:, None] <= ps[needs]).astype(float); truenet = FC.SV * succ - oc[None, :]
    est = gm[sig] + rng.normal(0, FC.SIGMA_PLAN, size=(N, 3)); chosen = est.argmax(1); ar = np.arange(N)
    return float((truenet[ar, chosen] - truenet[ar, K0]).mean())


def diagnostic_flag(c, bundle, seed_key):
    return 1 if campaign_greedy_delta(c, bundle, seed_key) > bundle["tau"] else 0


def fixture_flag_prob(c, bundle, n_campaigns, seed_tag):
    """Monte-Carlo estimate of p_f = P_C{ D_f(C)=1 } for one fixture."""
    return float(np.mean([diagnostic_flag(c, bundle, (seed_tag, c["fixture_id"], j)) for j in range(n_campaigns)]))


def finite_grid_truth(cfgs, bundle, n_campaigns, seed_tag):
    """Per-fixture campaign-flag-probability truth over a fixture set (design-stage DGP, not validation data)."""
    return np.array([fixture_flag_prob(c, bundle, n_campaigns, seed_tag) for c in cfgs])


# ------------------------------------------------------------------ PC1 finite-grid inference
def pc1_bound(phat, M, side):
    """Finite-grid census/cluster bound on the average campaign-flag probability.
    phat: per-fixture flag fractions (each from M campaigns) over the FROZEN fixture set (treated as the
    finite population, so only within-fixture campaign Monte-Carlo error contributes). Studentized normal
    bound; `side` in {'upper','lower'}; alpha per PC1 block member."""
    F = len(phat)
    mean = float(phat.mean())
    var = float(np.sum(phat * (1 - phat) / M)) / (F * F)      # census campaign-MC variance of the grand mean
    se = float(np.sqrt(max(var, 0.0)))
    if side == "upper":
        return mean + Z_PC1_NULL * se, mean, se
    return mean - Z_PC1_POS * se, mean, se


def pc1_null_certifies(phat, M):
    ub, _m, _se = pc1_bound(phat, M, "upper")
    return ub <= NULL_FP_MAX, ub


def pc1_pos_certifies(phat, M):
    lb, _m, _se = pc1_bound(phat, M, "lower")
    return lb >= POS_SENS_MIN, lb


# ------------------------------------------------------------------ Stage B power (given per-fixture truth)
def stage_b_pc1_power(truth, M, reps, seed, side):
    """Certification probability for one PC1 member given the finite-grid per-fixture truth, drawing M fresh
    campaign flags per fixture per outer rep."""
    rng = np.random.default_rng(seed); cert = 0
    for _ in range(reps):
        phat = rng.binomial(M, truth) / M
        ok = pc1_null_certifies(phat, M)[0] if side == "upper" else pc1_pos_certifies(phat, M)[0]
        cert += int(ok)
    return cert / reps


# ------------------------------------------------------------------ Stage A coverage (inference validity)
def stage_a_coverage(true_mean_grid, M, F, reps, seed, side, target):
    """Coverage / type-I validity of the finite-grid bound at a homogeneous truth zone `true_mean_grid`
    (each fixture flag prob = true_mean_grid). Returns the realised one-sided error rate."""
    rng = np.random.default_rng(seed)
    truth = np.full(F, true_mean_grid)
    err = 0
    for _ in range(reps):
        phat = rng.binomial(M, truth) / M
        if side == "upper":
            ub = pc1_bound(phat, M, "upper")[0]
            err += int(ub < true_mean_grid)          # bound below true (under-coverage of an UPPER bound)
        else:
            lb = pc1_bound(phat, M, "lower")[0]
            err += int(lb > true_mean_grid)           # bound above true (under-coverage of a LOWER bound)
    return err / reps
