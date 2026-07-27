"""OPAL-FRONTIER G3-D6 DESIGN CORRIGENDUM V1 — corrected design engine (design-only; no experiment).

Fixes the ten defects that revoked the old D6 readiness:

  * PRIMARY inference is now FIXTURE-LEVEL with M_primary = 1 fresh campaign per DISTINCT fixture, so the flag
    count is a genuine iid Bernoulli sample (Binomial(n_fixtures, R0(tau))) and exact Clopper-Pearson is valid;
    within-fixture replication (M>1) is only a SECONDARY variance-decomposition, never pooled into the CP n.
  * tuning / risk-lock / validation fixtures are drawn WITHOUT replacement into DISJOINT partitions (audited).
  * the continuous conditional sampler returns EXACTLY n distinct fixtures or raises (never silently short).
  * seeds are derived with SHA-256(canonical-json) (FC.seed_hex / FC.rng_for) — deterministic across processes;
    no Python hash().
  * no plaintext validation seed anywhere in this module.
  * the frozen mechanism (oracle / classify / campaign score) is reused unchanged from the old d6_common; a
    vectorised oracle here is verified to reproduce the scalar classification exactly (see verify_vectorised()).

This module never reads a validation seed and never generates independent-validation data.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent                 # design/frontier_d6
ROOT = HERE.parents[2]
sys.path.insert(0, str(OLD))
sys.path.insert(0, str(ROOT / "src"))
import d6_common as M6                # noqa: E402  (frozen mechanism: CONT_AXES, oracle, classify, campaign_score)
from opal import frontier_d5_common as FC   # noqa: E402

# ---- reused frozen definitions (read-only) ----
CONT_AXES = M6.CONT_AXES
NEED_DIST = M6.NEED_DIST
DISCRETE_AXIS_VALUES = M6.DISCRETE_AXIS_VALUES
sample_fixture = M6.sample_fixture
oracle = M6.oracle
classify = M6.classify
fixture_id = M6.fixture_id
campaign_score = M6.campaign_score
load_frozen_gmap = M6.load_frozen_gmap
AXIS_ORDER = list(CONT_AXES.keys())

# ---- frozen constants (never re-tuned) ----
K0 = 1
BANKS_PER_CAMPAIGN = 200
M_PRIMARY = 1                         # one fresh campaign per distinct fixture (makes the CP sample iid)
EPSILON = FC.EPSILON                  # 0.0133
FPR_TARGET = 0.05                     # NULL risk limit (unchanged)
RISK_ALPHA = 0.005                    # PC1_D6_NULL_RISK_CONTROL component alpha (one-sided UCB)
ALPHA_MC = 0.01                       # MC confidence for coverage AND assurance lower bounds
ASSURANCE_TARGET = 0.80               # required MC CP-LCB on the assurance (authoritative)
POINT_SUCCESS_TARGET = 0.90           # required MC point success probability
SENS_CI_HALFWIDTH_TARGET = 0.05       # sensitivity is estimation-only: precision, not a threshold
FALLBACK_TARGET = 0.10

REPORTS = ROOT / "reports" / "opal_frontier_g3_d6_design_corrigendum_v1"
GOV = ROOT / "governance"
CONT_POP = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_CONTINUOUS_POPULATION_REGISTRY.json"
SEED_REGISTRY = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_SEED_REGISTRY.json"
LIB_CACHE = REPORTS / "_cache"

# frozen opcost base [k=0,1,2] at multiplier 1.0 (vectorised oracle uses oc = mult * base)
_OC_BASE = FC._opcost(1.0)
_UNDER = np.maximum(np.arange(3)[:, None] - np.arange(3)[None, :], 0)   # under[n,k]=max(n-k,0)
_OVER = np.maximum(np.arange(3)[None, :] - np.arange(3)[:, None], 0)    # over[n,k]=max(k-n,0)
_KARR = np.arange(3)


# ============================================================ deterministic SHA-256 seeds (no python hash)
def seed_int(namespace: str, *keys) -> int:
    """Deterministic 63-bit seed from SHA-256 of a canonical key tuple (stable across processes)."""
    return int(FC.seed_hex(namespace, *keys)[:16], 16)


def rng(namespace: str, *keys) -> np.random.Generator:
    return np.random.default_rng(seed_int(namespace, *keys))


# ============================================================ vectorised oracle (verified == scalar)
def oracle_batch(pm, un, ov, shift, mult, sp, nd):
    """Vectorised oracle over a batch. Inputs are 1-D arrays (B,) except nd (B,3). Returns dict of (B,) arrays.
    Reproduces d6_common.oracle exactly (verified by verify_vectorised)."""
    B = pm.shape[0]
    psucc = np.clip(pm[:, None, None] - un[:, None, None] * _UNDER[None] - ov[:, None, None] * _OVER[None]
                    + shift[:, None, None], 0.02, 1.0)                       # (B,3,3)
    oc = mult[:, None] * _OC_BASE[None, :]                                   # (B,3)
    v = FC.SV * psucc - oc[:, None, :]                                       # (B,3,3)  v[b,n,k]
    tie = 1e-9 * _KARR                                                       # tie-break -> lower k
    fpop = np.einsum("bn,bnk->bk", nd, v)                                    # (B,3)
    fixed_K = np.argmax(fpop - tie[None], axis=1)                           # (B,)
    optK = np.argmax(v - tie[None, None], axis=2)                           # (B,3)
    br = np.arange(B)
    v_opt = v[br[:, None], np.arange(3)[None, :], optK]                     # (B,3) v[b,n,optK]
    v_fix = v[br[:, None], np.arange(3)[None, :], fixed_K[:, None]]         # (B,3) v[b,n,fixed_K]
    G_M = (nd * (v_opt - v_fix)).sum(1)                                     # (B,)
    off = (1 - sp) / 2
    lik = np.where(np.eye(3, dtype=bool)[None], sp[:, None, None], off[:, None, None])  # (B,3,3) lik[b,n,s]
    pS = np.einsum("bn,bns->bs", nd, lik)                                   # (B,3)
    post = (nd[:, :, None] * lik) / pS[:, None, :]                          # (B,3,3) post[b,n,s]
    Msk = np.einsum("bns,bnk->bsk", post, v)                                # (B,3,3) sum_n post*v
    aS = np.argmax(Msk - tie[None, None], axis=2)                          # (B,3)
    v_aS = v[br[:, None], :, aS[:, :]]                                      # careful indexing below
    # v[b,n,aS[b,s]] -> shape (B,3_s,3_n); reorganise to sum over n and s
    v_a = np.take_along_axis(v[:, None, :, :], aS[:, :, None, None], axis=3)[:, :, :, 0]  # (B,3_s,3_n)
    term = nd[:, None, :] * lik.transpose(0, 2, 1) * (v_a - v_fix[:, None, :])            # (B,3_s,3_n)
    G_XZ = term.sum((1, 2))                                                 # (B,)
    eta = np.where(G_M > 1e-12, G_XZ / np.where(G_M > 1e-12, G_M, 1.0), 0.0)
    opt_mass = np.zeros((B, 3))
    for k in range(3):
        opt_mass[:, k] = (nd * (optK == k)).sum(1)
    present = np.where(opt_mass > 1e-9, opt_mass, np.inf)
    min_present_mass = present.min(1)
    n_classes_ge_0p15 = (opt_mass >= 0.15).sum(1)
    v_sorted = np.sort(v, axis=2)                                           # (B,3,3)
    gap_n = v_opt - v_sorted[:, :, -2]                                      # (B,3) top - second
    min_gap = gap_n.min(1)
    return {"G_M": G_M, "eta": eta, "fixed_K": fixed_K, "min_present_mass": min_present_mass,
            "n_classes_ge_0p15": n_classes_ge_0p15, "min_gap": min_gap}


def classify_batch(oq):
    """Vectorised classify -> array of regime codes: 0=NULL, 1=POSITIVE, 2=WEAK."""
    G_M, eta = oq["G_M"], oq["eta"]
    null = G_M <= FC.G0
    pos = ((G_M >= FC.G1) & (eta >= FC.ETA_MIN) & (oq["min_present_mass"] >= FC.MIN_KCLASS_MASS)
           & (oq["n_classes_ge_0p15"] >= FC.MIN_KCLASSES_015) & (oq["min_gap"] >= FC.MIN_GAP))
    code = np.full(G_M.shape[0], 2, dtype=int)
    code[pos] = 1
    code[null] = 0                                                          # NULL precedence matches scalar
    return code


def _draw_params(g: np.random.Generator, B: int):
    cols = {a: g.uniform(CONT_AXES[a]["low"], CONT_AXES[a]["high"], size=B) for a in AXIS_ORDER}
    nd = g.dirichlet([2.0, 2.0, 2.0], size=B)
    return cols, nd


def verify_vectorised(n=20000, seed_namespace="D6C_VERIFY"):
    """Confirm the vectorised oracle/classify reproduce the scalar frozen mechanism exactly."""
    g = rng(seed_namespace)
    cols, nd = _draw_params(g, n)
    oqb = oracle_batch(cols["p_match"], cols["under_penalty"], cols["over_penalty"],
                       cols["common_success_shift"], cols["routing_cost_multiplier"], cols["signal_p"], nd)
    codeb = classify_batch(oqb)
    mism_cls = 0; mism_fk = 0; mism_gm = 0.0
    codes = {"NULL_OPPORTUNITY": 0, "POSITIVE_ACTIONABLE_OPPORTUNITY": 1, "WEAK_AMBIGUOUS_OPPORTUNITY": 2}
    for i in range(n):
        c = {a: float(cols[a][i]) for a in AXIS_ORDER}; c["need_dist"] = nd[i]
        oq = oracle(c)
        if codes[classify(oq)] != codeb[i]:
            mism_cls += 1
        if oq["fixed_K"] != int(oqb["fixed_K"][i]):
            mism_fk += 1
        mism_gm = max(mism_gm, abs(oq["G_M"] - float(oqb["G_M"][i])))
    return {"n": n, "class_mismatches": mism_cls, "fixed_K_mismatches": mism_fk, "max_abs_G_M_diff": mism_gm,
            "exact_match": (mism_cls == 0 and mism_fk == 0 and mism_gm < 1e-9)}


# ============================================================ exact-n conditional sampler (or fail)
_REGIME_CODE = {"NULL_OPPORTUNITY": 0, "POSITIVE_ACTIONABLE_OPPORTUNITY": 1, "WEAK_AMBIGUOUS_OPPORTUNITY": 2}


def sample_population_exact(n, regime, namespace, fixed_K_baseline=1, batch=500_000,
                            max_draws=400_000_000):
    """Return EXACTLY n DISTINCT continuous fixtures of `regime` with oracle fixed_K == baseline, or raise
    RuntimeError. Uses the vectorised oracle for speed. Records requested/returned/attempts/acceptance/unique.
    """
    want = _REGIME_CODE[regime]
    g = rng(namespace, regime, n)
    out = []
    ids = set()
    attempts = 0
    accepted_raw = 0
    while len(out) < n and attempts < max_draws:
        this_batch = min(batch, max_draws - attempts)   # max_draws is a TRUE total draw budget
        if this_batch <= 0:
            break
        cols, nd = _draw_params(g, this_batch)
        attempts += this_batch
        oqb = oracle_batch(cols["p_match"], cols["under_penalty"], cols["over_penalty"],
                           cols["common_success_shift"], cols["routing_cost_multiplier"], cols["signal_p"], nd)
        code = classify_batch(oqb)
        sel = np.where((code == want) & (oqb["fixed_K"] == fixed_K_baseline))[0]
        accepted_raw += len(sel)
        for i in sel:
            c = {a: float(cols[a][i]) for a in AXIS_ORDER}
            c["need_dist"] = nd[i]
            fid = fixture_id(c)
            if fid in ids:                       # reject duplicate parameter hash; keep distinct
                continue
            ids.add(fid)
            c["fixture_id"] = fid
            c["G_M"] = float(oqb["G_M"][i])
            out.append(c)
            if len(out) >= n:
                break
    if len(out) < n:
        raise RuntimeError(f"D6_CONTINUOUS_{regime}_POPULATION_SAMPLING_NOT_FEASIBLE: requested {n}, "
                           f"returned {len(out)} after {attempts} draws (acceptance "
                           f"{accepted_raw / max(1, attempts):.3e})")
    audit = {"regime": regime, "requested_n": n, "returned_n": len(out), "attempts": attempts,
             "raw_accepted": accepted_raw, "acceptance_rate": accepted_raw / max(1, attempts),
             "unique_parameter_hashes": len(ids), "oracle_fixed_K": fixed_K_baseline,
             "all_distinct": len(ids) == len(out), "quantised_to_old_lattice": False}
    return out, audit


# ============================================================ campaign score realisations (fresh campaigns)
def score_matrix(fixtures, gmap, tag, C):
    """C fresh campaign-score realisations per fixture (each realisation is a genuine fresh campaign, so the
    within-fixture campaign MC uncertainty is propagated — no plug-in p_f-as-truth)."""
    return np.array([[campaign_score(c, gmap, (tag, c["fixture_id"], j)) for j in range(C)] for c in fixtures])


# ============================================================ order-statistic threshold class
NEG_INF = -1e18
POS_INF = 1e18


def threshold_class(tuning_scores):
    """Pre-registered threshold-class RULE: candidate thresholds are the sorted unique tuning scores plus
    {-inf, +inf}. The rule is fixed before any calibration; the concrete values are a mechanical function of the
    tuning scores (analyst never eyeballs a curve)."""
    uniq = np.unique(np.asarray(tuning_scores, dtype=float))
    return np.concatenate(([NEG_INF], uniq, [POS_INF]))


# ============================================================ inference helpers (all fixture-level)
def fpr_ucb(k, n, alpha=RISK_ALPHA):
    return FC.cp_upper(int(k), int(n), alpha)


def sens_ci(k, n, alpha=RISK_ALPHA):
    lo = FC.cp_lower(int(k), int(n), alpha)
    hi = FC.cp_upper(int(k), int(n), alpha)
    return lo, hi, (hi - lo) / 2.0


def assurance_lcb(success_count, R, alpha=ALPHA_MC):
    """Exact one-sided MC lower confidence bound on the assurance (authoritative assurance value)."""
    return FC.cp_lower(int(success_count), int(R), alpha)


def assurance_ucb(success_count, R, alpha=ALPHA_MC):
    return FC.cp_upper(int(success_count), int(R), alpha)


def mc_halfwidth(success_count, R, alpha=ALPHA_MC):
    return (assurance_ucb(success_count, R, alpha) - assurance_lcb(success_count, R, alpha)) / 2.0
