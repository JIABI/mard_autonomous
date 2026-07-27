"""OPAL-FRONTIER G3-D6 CONSTRAINED-RISK DIAGNOSTIC — design engine (design-only; no experiment).

D6 keeps the frozen D5 opportunity SCORE (per-campaign greedy delta vs the deployed K0=1) but redesigns the
THRESHOLD-CALIBRATION rule as Neyman-Pearson / conformal risk control: choose the lowest tau that keeps the
NULL false-positive risk controlled,

    maximize  Sensitivity(tau)   s.t.   UCB_{1-alpha}( NULL FPR(tau) ) <= 0.05,

with a design-stage assurance margin so the INDEPENDENT-validation UCB(NULL FPR) <= 0.05 with high assurance
(no knife-edge). Sensitivity is an ESTIMATION target only — never a binding pass/fail. Validation fixtures are
drawn from a pre-registered CONTINUOUS mechanism population (measure-0 overlap with the exposed D5/D5B
lattice). This module samples that continuous population, evaluates the frozen diagnostic, and runs the
threshold-calibration coverage / assurance simulations. It never reads validation seeds and never generates
independent-validation data.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC          # noqa: E402  (frozen D5 mechanism/oracle/cost, read-only)

REPORTS = ROOT / "reports" / "opal_frontier_g3_d6_design"
D5_DIR = ROOT / "outputs" / "opal_frontier_g3_d5_development_v3"
CONT_POP = ROOT / "governance" / "OPAL_FRONTIER_G3_D6_CONTINUOUS_POPULATION_REGISTRY.json"
SEED_COMMIT = ROOT / "governance" / "OPAL_FRONTIER_G3_D6_SEED_COMMITMENT.json"

# ---- frozen (from D5; never re-tuned) ----
K0 = 1
BANKS_PER_CAMPAIGN = 200
EPSILON = FC.EPSILON                  # 0.0133 (Safe-K, if retained)
FPR_TARGET = 0.05                     # NULL risk limit (unchanged)
RISK_ALPHA = 0.005                    # PC1_D6_NULL_RISK_CONTROL component alpha (one-sided UCB)
ALPHA_MC = 0.01                       # registered MC confidence for coverage/assurance audits
ASSURANCE_TARGET = 0.80
POINT_SUCCESS_TARGET = 0.90
SENS_CI_HALFWIDTH_TARGET = 0.05       # sensitivity is estimation-only: precision, not a threshold
Z_RISK = float(norm.isf(RISK_ALPHA))

# ---- continuous mechanism population ranges (facility-grounded; from pre-D5 mechanism bounds) ----
CONT_AXES = {
    "p_match": {"low": 0.70, "high": 0.92, "unit": "probability", "dist": "uniform",
                "interpretation": "matched-capacity base success"},
    "under_penalty": {"low": 0.05, "high": 0.30, "unit": "prob/level", "dist": "uniform",
                      "interpretation": "under-provision loss per level"},
    "over_penalty": {"low": 0.05, "high": 0.30, "unit": "prob/level", "dist": "uniform",
                     "interpretation": "over-provision waste per level"},
    "signal_p": {"low": 0.34, "high": 0.97, "unit": "diagonal accuracy", "dist": "uniform",
                 "interpretation": "survey separability of latent demand"},
    "routing_cost_multiplier": {"low": 0.80, "high": 1.20, "unit": "dimensionless", "dist": "uniform",
                                "interpretation": "facility routing-cost multiplier"},
    "common_success_shift": {"low": -0.05, "high": 0.05, "unit": "probability", "dist": "uniform",
                             "interpretation": "K-invariant batch difficulty shift"},
}
NEED_DIST = {"dist": "Dirichlet(alpha=[2,2,2]) on the 3-capacity simplex", "unit": "categorical distribution",
             "interpretation": "continuous capacity-demand mix (AXIS-R)"}
DISCRETE_AXIS_VALUES = FC.AXIS_VALUES  # the exposed D5/D5B lattice values (for the independence audit)


def load_frozen_gmap():
    rows = FC.read_csv(D5_DIR / "raw" / "value_model_training_ledger.csv")
    gmap = np.full((3, 3), np.nan)
    for r in rows:
        if r["predicted_net_value"] not in ("", "None"):
            gmap[int(r["signal"]), int(r["action_K"])] = float(r["predicted_net_value"])
    return np.where(np.isfinite(gmap), gmap, np.nanmean(gmap))


# ------------------------------------------------------------------ continuous fixture sampling
def sample_fixture(rng):
    c = {a: float(rng.uniform(m["low"], m["high"])) for a, m in CONT_AXES.items()}
    nd = rng.dirichlet([2.0, 2.0, 2.0])
    c["need_dist"] = nd
    return c


def _value_table(c):
    pm, un, ov, shift, mult = c["p_match"], c["under_penalty"], c["over_penalty"], c["common_success_shift"], c["routing_cost_multiplier"]
    oc = FC._opcost(mult); v = np.zeros((3, 3))
    for n in range(3):
        for k in range(3):
            v[n, k] = FC.SV * FC.p_success(n, k, pm, un, ov, shift) - oc[k]
    return v


def oracle(c):
    v = _value_table(c); nd = np.asarray(c["need_dist"])
    fpop = nd @ v
    fixed_K = int(max(range(3), key=lambda k: (fpop[k], -k)))
    optK = [int(max(range(3), key=lambda k: (v[n, k], -k))) for n in range(3)]
    G_M = float(sum(nd[n] * (v[n, optK[n]] - v[n, fixed_K]) for n in range(3)))
    sp = c["signal_p"]; off = (1 - sp) / 2
    lik = np.array([[sp if s == n else off for s in range(3)] for n in range(3)])
    pS = nd @ lik; post = (nd[:, None] * lik) / pS[None, :]
    aS = [int(max(range(3), key=lambda k: (float((post[:, s] * v[:, k]).sum()), -k))) for s in range(3)]
    G_XZ = float(sum(nd[n] * lik[n, s] * (v[n, aS[s]] - v[n, fixed_K]) for n in range(3) for s in range(3)))
    eta = (G_XZ / G_M) if G_M > 1e-12 else 0.0
    opt_mass = {k: float(sum(nd[n] for n in range(3) if optK[n] == k)) for k in range(3)}
    present = [m for m in opt_mass.values() if m > 1e-9]
    ncls15 = sum(1 for m in opt_mass.values() if m >= 0.15)
    gaps = [float(v[n, optK[n]] - sorted(v[n].tolist())[-2]) for n in range(3)]
    return {"G_M": G_M, "eta": eta, "fixed_K": fixed_K,
            "min_present_mass": (min(present) if present else 0.0), "n_classes_ge_0p15": ncls15,
            "min_gap": min(gaps)}


def classify(oq):
    if oq["G_M"] <= FC.G0:
        return "NULL_OPPORTUNITY"
    if (oq["G_M"] >= FC.G1 and oq["eta"] >= FC.ETA_MIN and oq["min_present_mass"] >= FC.MIN_KCLASS_MASS
            and oq["n_classes_ge_0p15"] >= FC.MIN_KCLASSES_015 and oq["min_gap"] >= FC.MIN_GAP):
        return "POSITIVE_ACTIONABLE_OPPORTUNITY"
    return "WEAK_AMBIGUOUS_OPPORTUNITY"


def fixture_id(c):
    key = {a: round(c[a], 12) for a in CONT_AXES}
    key["need_dist"] = [round(float(x), 12) for x in c["need_dist"]]
    return "FXD6_" + hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]


def sample_population(n, regime, rng, fixed_K_baseline=1, max_tries=200000):
    """Sample n continuous fixtures of a given regime with oracle fixed_K == baseline (deployment coherence)."""
    out = []
    tries = 0
    while len(out) < n and tries < max_tries:
        tries += 1
        c = sample_fixture(rng); oq = oracle(c)
        if oq["fixed_K"] == fixed_K_baseline and classify(oq) == regime:
            c["fixture_id"] = fixture_id(c); c["G_M"] = oq["G_M"]
            out.append(c)
    return out


# ------------------------------------------------------------------ frozen diagnostic score
def campaign_score(c, gmap, seed_key):
    """One fresh campaign's frozen opportunity score = mean greedy delta vs K0 over N banks (deployment-
    isomorphic: policy sees only the survey signal + frozen global model)."""
    nd = np.asarray(c["need_dist"]); sp = c["signal_p"]; off = (1 - sp) / 2
    lik = np.array([[sp if s == n else off for s in range(3)] for n in range(3)])
    likc = lik.cumsum(1)
    ps = np.array([[FC.p_success(n, k, c["p_match"], c["under_penalty"], c["over_penalty"], c["common_success_shift"]) for k in range(3)] for n in range(3)])
    oc = FC._opcost(c["routing_cost_multiplier"])
    rng = FC.rng_for(*seed_key)
    N = BANKS_PER_CAMPAIGN
    needs = rng.choice(3, size=N, p=nd); u = rng.random(N); sig = (u[:, None] > likc[needs]).sum(1)
    uo = rng.random(N); succ = (uo[:, None] <= ps[needs]).astype(float); truenet = FC.SV * succ - oc[None, :]
    est = gmap[sig] + rng.normal(0, FC.SIGMA_PLAN, size=(N, 3)); chosen = est.argmax(1); ar = np.arange(N)
    return float((truenet[ar, chosen] - truenet[ar, K0]).mean())


def flag_prob(c, gmap, tau, n_campaigns, seed_tag):
    return float(np.mean([1 if campaign_score(c, gmap, (seed_tag, c["fixture_id"], j)) > tau else 0
                          for j in range(n_campaigns)]))


# ------------------------------------------------------------------ inference helpers
def fpr_ucb(k, n, alpha=RISK_ALPHA):
    return FC.cp_upper(k, n, alpha)


def sens_ci(k, n, alpha=RISK_ALPHA):
    lo = FC.cp_lower(k, n, alpha); hi = FC.cp_upper(k, n, alpha)
    return lo, hi, (hi - lo) / 2.0


def exact_mc_error_ucb(error_count, R, alpha=ALPHA_MC):
    return FC.cp_upper(error_count, R, alpha)
