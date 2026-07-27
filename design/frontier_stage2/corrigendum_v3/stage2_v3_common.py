"""OPAL-FRONTIER G3-D5 Stage-2 V3 corrigendum — corrected outer-MC / fixture-split inference core.

Fixes the three audited v2 defects:
  1. outer power PSEUDO-replication (v2 built one stochastic fixture pool and reused it across all outer
     reps) -> every outer study here re-samples fixtures and REGENERATES stochastic outcomes;
  2. sample-size identity error (v2 labelled fixtures_per_stratum=40 while fixtures_null=12) -> F_pos and
     F_null (and M_cal/M_val) are recorded separately;
  3. campaign undercount (v2 said campaigns_per_fixture=1 but ran a calibration + a validation cohort) ->
     calibration and validation campaigns are counted explicitly.

Estimand: MECHANISM_GRID_REGIME_GENERALIZATION on a frozen facility-grounded EXPANDED mechanism grid;
the fixture is the independent cluster; calibration and validation fixtures are DISJOINT.

The simulator is numpy-vectorized (no per-bank Python loop) so >=1000 fully-independent outer studies
are tractable. Frozen scientific parameters (g0,g1,eta_min,lambda grid,epsilon,rho_min,delta_F,H,cost)
are carried over unchanged from v1/v2.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import frontier_stage2_common as F1        # noqa: E402  (frozen v1: constants only, read-only)

REPORTS = ROOT / "reports" / "opal_frontier_g3_d5_stage2_v3"
CONFIG_FROZEN = ROOT / "config" / "opal_frontier_g3_d5_stage2_v3_frozen.json"
AXIS_REGISTRY = HERE / "expanded_fixture_axis_registry.json"          # frozen BEFORE classification
GRID_FREEZE = HERE / "EXPANDED_FIXTURE_GRID_FREEZE.json"
V2_READINESS = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_READINESS.json"
V2_FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST.json"
V2_AUDIT = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_OUTER_MC_AUDIT.json"
FREEZE_V3 = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V3_FREEZE_MANIFEST.json"
READINESS_V3 = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V3_READINESS.json"

# ---- frozen scientific parameters (UNCHANGED) ----
SV, RC, DC, SU = F1.SV, F1.RC, F1.DC, F1.SU
K = 3
G0, G1, ETA_MIN = F1.G0, F1.G1, F1.ETA_MIN
MIN_KCLASS_MASS, MIN_KCLASSES_015, MIN_GAP = F1.MIN_KCLASS_MASS, F1.MIN_KCLASSES_AT_0P15, F1.MIN_UTILITY_GAP
EPSILON, H_MAX = F1.EPSILON, F1.H_MAX
RHO_MIN, DELTA_F = F1.RHO_MIN, F1.DELTA_F
NULL_FP_MAX, POSITIVE_SENS_MIN, POWER_TARGET = F1.NULL_FP_MAX, F1.POSITIVE_SENS_MIN, F1.POWER_TARGET
SIGMA_PLAN = F1.SIGMA_PLAN
LAMBDAS = [(g["lambda"], g["gated"]) for g in F1.CORE_LAMBDA_GRID]
H_SCENARIOS = F1.H_SCENARIOS
C_INCREMENTAL_ENDPOINTS = F1.C_INCREMENTAL_ENDPOINTS

# ---- frozen alpha-spending ledger (sums to 0.05) ----
ALPHA_TOTAL = 0.05
ALPHA_RATE = 0.01        # PC1 diagnostic OC block
ALPHA_VALUE = 0.035      # PC2-PC4 value max-t block
ALPHA_BOUNDARY = 0.005   # PC5 boundary block
assert abs(ALPHA_RATE + ALPHA_VALUE + ALPHA_BOUNDARY - ALPHA_TOTAL) < 1e-12

MIN_POOL = 160           # >= 2*max(F) so calibration/validation are disjoint without replacement
MIN_OUTER_REPS = 1000
MC_HALFWIDTH_MAX = 0.025
STABILITY_MARGIN = 0.90  # chosen design point-power buffer above the 0.80 boundary
DIAG_TAU_PCTL = 1.0 - ALPHA_RATE     # 0.99: diagnostic tau at (1 - alpha_rate) NULL calibration percentile
ALPHA_MC = 0.05          # Monte-Carlo (meta) certainty level for the outer-study CP bounds
PC5_REL_HALFWIDTH_TARGET = 0.5       # PC5 boundary-estimation precision (relative CI half-width)

# ---- common facility reservation baseline (oracle optimal-K support) ----
# Sec. 7.1 fixes ONE global fixed-K fallback and applies it to ALL validation fixtures. For the
# regime-generalization estimand to be coherent, the binding strata must share that baseline: a fixture
# whose oracle-optimal fixed-K != the deployed K cannot be labelled NULL relative to the deployed K.
# BASELINE_K is what the pooled calibration cohort provably learns (every binding fixture has
# V(BASELINE_K) >= V(k) for all k), so the deployment baseline coincides with each fixture's own oracle
# fixed-K. This filter uses ORACLE optimal-K support only (never any selector/OPAL value).
BASELINE_K = 1

# ---- frozen sample-size search grid (Sec. 10) ----
F_GRID = [24, 40, 60, 80]            # F_cal = F_val per stratum (symmetric equal split)
M_GRID = [1, 2]                      # M_cal, M_val
N_GRID = [200, 400, 800]
R_COARSE = 200                       # screening reps per candidate design
MASTER_SEED = 20260724               # deterministic master seed for the outer Monte Carlo

# z for a two-sided alpha_boundary interval (PC5)
Z_BOUNDARY = float(-__import__("scipy.stats", fromlist=["norm"]).norm.ppf(ALPHA_BOUNDARY / 2.0))


# ------------------------------------------------------------------ hashing / io
def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text())


def cp_lower(k, n, alpha=0.05):
    return 0.0 if (n <= 0 or k <= 0) else float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k, n, alpha=0.05):
    if n <= 0:
        return 1.0
    return 1.0 if k >= n else float(beta.isf(alpha, k + 1, n - k))


def cp_halfwidth(k, n, alpha=0.05):
    return (cp_upper(k, n, alpha) - cp_lower(k, n, alpha)) / 2.0


# ------------------------------------------------------------------ frozen expanded mechanism axes
# Facility-grounded axes registered BEFORE any oracle/OPAL computation. Each has an interpretation,
# unit, frozen values and a scale rationale; none encodes OPAL success directly.
NEED_SPREADS = {
    "conc_mid": {0: 0.05, 1: 0.90, 2: 0.05}, "conc_low": {0: 0.90, 1: 0.05, 2: 0.05},
    "conc_high": {0: 0.05, 1: 0.05, 2: 0.90}, "mild": {0: 0.25, 1: 0.50, 2: 0.25},
    "wide": {0: 0.40, 1: 0.20, 2: 0.40}, "balanced": {0: 0.34, 1: 0.33, 2: 0.33},
    "skew_low": {0: 0.50, 1: 0.30, 2: 0.20}, "skew_high": {0: 0.20, 1: 0.30, 2: 0.50},
}
AXES = {
    "need_spread": {"interpretation": "capacity-requirement heterogeneity across banks (AXIS-R)",
                    "unit": "categorical distribution over required capacity", "values": list(NEED_SPREADS)},
    "p_match": {"interpretation": "matched-capacity success probability (baseline difficulty)",
                "unit": "probability", "values": [0.70, 0.78, 0.85, 0.92]},
    "under_penalty": {"interpretation": "per-level under-provisioning success loss (AXIS-R)",
                      "unit": "probability per capacity level", "values": [0.05, 0.15, 0.30]},
    "over_penalty": {"interpretation": "per-level over-provisioning success loss / waste (AXIS-R)",
                     "unit": "probability per capacity level", "values": [0.05, 0.15, 0.30]},
    "signal_p": {"interpretation": "survey separability of the latent required capacity (AXIS-I)",
                 "unit": "diagonal categorical accuracy", "values": [0.34, 0.50, 0.70, 0.85, 0.97]},
    "routing_cost_multiplier": {"interpretation": "facility action-resource cost multiplier (AXIS-R)",
                                "unit": "dimensionless, symmetric +/-20% around 1", "values": [0.8, 1.0, 1.2]},
    "common_success_shift": {"interpretation": "common baseline success shift (batch difficulty; K-invariant)",
                             "unit": "probability, symmetric +/-0.05 around 0", "values": [-0.05, 0.0, 0.05]},
}


def candidate_grid():
    cols = ["need_spread", "p_match", "under_penalty", "over_penalty", "signal_p",
            "routing_cost_multiplier", "common_success_shift"]
    for combo in itertools.product(*[AXES[c]["values"] for c in cols]):
        yield dict(zip(cols, combo))


def fixture_id(c):
    return "FXV3_" + sha_obj({k: c[k] for k in c})[:16]


# ------------------------------------------------------------------ oracle (analytic; no OPAL/selector)
def _opcost(mult):
    return np.array([mult * DC, mult * (SU + RC + DC), mult * (SU + RC * 2 + DC)])


def value_table(c):
    pm, un, ov, shift, mult = c["p_match"], c["under_penalty"], c["over_penalty"], c["common_success_shift"], c["routing_cost_multiplier"]
    oc = _opcost(mult); v = np.zeros((3, 3))
    for n in range(3):
        for k in range(3):
            p = pm if k == n else (pm - un * (n - k) if k < n else pm - ov * (k - n))
            v[n, k] = SV * max(0.02, min(1.0, p + shift)) - oc[k]
    return v


def oracle(c):
    v = value_table(c)
    nd = np.array([NEED_SPREADS[c["need_spread"]][i] for i in range(3)])
    fpop = nd @ v
    fixed_K = int(np.lexsort(([-k for k in range(3)], -fpop))[0]) if False else int(max(range(3), key=lambda k: (fpop[k], -k)))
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
    return {"G_M": G_M, "G_XZ": G_XZ, "eta": eta, "fixed_K": fixed_K, "opt_mass": opt_mass,
            "n_classes_ge_0p15": ncls15, "min_present_mass": (min(present) if present else 0.0),
            "min_gap": min(gaps)}


def classify(oq):
    if oq["G_M"] <= G0:
        return "NULL_OPPORTUNITY"
    if (oq["G_M"] >= G1 and oq["eta"] >= ETA_MIN and oq["min_present_mass"] >= MIN_KCLASS_MASS
            and oq["n_classes_ge_0p15"] >= MIN_KCLASSES_015 and oq["min_gap"] >= MIN_GAP):
        return "POSITIVE_ACTIONABLE_OPPORTUNITY"
    return "WEAK_AMBIGUOUS_OPPORTUNITY"


# ------------------------------------------------------------------ vectorized simulator
def fixture_arrays(c):
    """Immutable per-fixture arrays for fast simulation (deterministic; cacheable)."""
    v = value_table(c); nd = np.array([NEED_SPREADS[c["need_spread"]][i] for i in range(3)])
    sp = c["signal_p"]; off = (1 - sp) / 2
    lik = np.array([[sp if s == n else off for s in range(3)] for n in range(3)])
    pS = nd @ lik; post = (nd[:, None] * lik) / pS[None, :]
    postval = np.array([[float((post[:, s] * v[:, k]).sum()) for k in range(3)] for s in range(3)])
    return {"v": v, "nd": nd, "likc": lik.cumsum(1), "postval": postval}


def simulate_campaign(fa, N, rng):
    """Draw one campaign of N banks (fully vectorized). Returns needs, true value (N,3), est-basis
    posterior value (N,3). Stochastic outcomes are FRESH per call (never cached)."""
    nd = fa["nd"]; needs = rng.choice(3, size=N, p=nd)
    u = rng.random(N); sig = (u[:, None] > fa["likc"][needs]).sum(1)
    return needs, fa["v"][needs], fa["postval"][sig]


def selector_delta(true, pv, rng, lam, gated, K_base):
    """Per-bank realized (delta, switched) of a lambda-policy vs the fixture's own fixed-K fallback.
    est = posterior-mean value + contrast noise (decision scale). Delta is relative to K_base, which
    is ALWAYS the fixture's own fallback (never a shared global K), so NULL fixtures stay null."""
    N = true.shape[0]; ar = np.arange(N)
    est = pv + rng.normal(0, SIGMA_PLAN, size=(N, 3))
    if not gated:
        chosen = est.argmax(1)
    else:
        cand = est.copy(); cand[:, K_base] = -1e18; bk = cand.argmax(1)
        dhat = est[ar, bk] - est[:, K_base]; s = dhat / SIGMA_PLAN
        chosen = np.where((s > lam) & (dhat > 0), bk, K_base)
    return true[ar, chosen] - true[ar, K_base], chosen != K_base


def draw_campaigns(fa, N, M, rng):
    """Draw M FRESH campaigns from one fixture; each is an independent (needs, true, pv) triple."""
    return [simulate_campaign(fa, N, rng) for _ in range(M)]


def fixedK_from_campaigns(camps):
    """Learn a fixture's fixed-K fallback = argmax_K mean true V(K) over its own calibration campaigns.
    Honest (no oracle): with N banks this recovers the population-optimal K used in the regime definition."""
    tot = np.zeros(3); n = 0
    for _needs, true, _pv in camps:
        tot += true.sum(0); n += true.shape[0]
    m = tot / max(n, 1)
    return int(max(range(3), key=lambda k: (m[k], -k)))


def calibrate_lambda_safe(cal_entries, rng):
    """Global cohort-safe lambda on the POOLED calibration cohort (frozen rule): smallest lambda with
    LCB95(mean delta) >= -EPSILON AND UCB95(conditional per-deviation harm) <= H_MAX; else fixed-K
    fallback (None). cal_entries: list of (campaigns, K_base) where K_base is that fixture's learned
    fallback. Every bank's delta is taken against its own fixture's K_base."""
    best = None
    for (lam, gated) in sorted(LAMBDAS, key=lambda t: t[0]):
        dl = []; harm = []
        for camps, Kb in cal_entries:
            for _needs, true, pv in camps:
                d, sw = selector_delta(true, pv, rng, lam, gated, Kb)
                dl.append(d); harm.append(np.maximum(0.0, -d[sw]))
        d = np.concatenate(dl); h = np.concatenate(harm) if any(x.size for x in harm) else np.array([])
        m = d.mean(); se = d.std(ddof=1) / math.sqrt(d.size)
        hm = h.mean() if h.size else 0.0
        hse = h.std(ddof=1) / math.sqrt(h.size) if h.size > 1 else 0.0
        if (m - F1.Z95 * se >= -EPSILON) and (hm + F1.Z95 * hse <= H_MAX):
            best = (lam, gated); break
    return best


def validation_cluster_stats(camps, K_base, lam_safe, rng):
    """Per-fixture (cluster) validation statistics over its M_val held-out campaigns, all relative to
    that fixture's own learned K_base. lam_safe None -> fixed-K fallback (delta_safe == 0)."""
    ds = []; hd = []; gr = []; Fv = []
    for _needs, true, pv in camps:
        ar = np.arange(true.shape[0])
        hd.append(float((true.max(1) - true[ar, K_base]).mean()))
        if lam_safe is None:
            ds.append(0.0)
        else:
            d, _ = selector_delta(true, pv, rng, lam_safe[0], lam_safe[1], K_base); ds.append(float(d.mean()))
        g, _ = selector_delta(true, pv, rng, 0.0, False, K_base); gr.append(float(g.mean()))
        Fv.append(float(np.mean([selector_delta(true, pv, rng, L, gt, K_base)[0].mean() for (L, gt) in LAMBDAS])))
    return {"delta_safe": float(np.mean(ds)), "headroom": float(np.mean(hd)),
            "greedy": float(np.mean(gr)), "F": float(np.mean(Fv))}


def diagnostic_greedy_stat(camps, K_base, rng):
    """PC1 diagnostic operating statistic on one fixture: mean greedy delta vs its own fallback."""
    gs = []
    for _needs, true, pv in camps:
        g, _ = selector_delta(true, pv, rng, 0.0, False, K_base); gs.append(float(g.mean()))
    return float(np.mean(gs))


def learn_global_fixed_K(cal_campaign_lists):
    """Sec. 7.1 global fixed-K = argmax_K mean true V(K) over ALL pooled calibration banks
    (NULL_cal + POS_cal). Applied unchanged to every validation fixture; never re-selected per regime
    or fixture. On the baseline-coherent binding pool this provably equals BASELINE_K."""
    tot = np.zeros(3); n = 0
    for camps in cal_campaign_lists:
        for _needs, true, _pv in camps:
            tot += true.sum(0); n += true.shape[0]
    m = tot / max(n, 1)
    return int(max(range(3), key=lambda k: (m[k], -k)))


def learn_tau(null_cal_campaign_lists, K_base, rng, pctl=DIAG_TAU_PCTL):
    """Sec. 7.3 diagnostic threshold: (1 - alpha_rate) percentile of the greedy diagnostic statistic
    over the NULL calibration fixtures/campaigns. Never uses validation outcomes."""
    gs = np.sort([diagnostic_greedy_stat(camps, K_base, rng) for camps in null_cal_campaign_lists])
    if gs.size == 0:
        return 0.0
    return float(gs[min(gs.size - 1, int(pctl * gs.size))])


# ------------------------------------------------------------------ unified fixture-cluster max-t
def cluster_maxt(members, block_sizes, rng, reps=400, alpha=ALPHA_VALUE):
    """Unified max-t across the value family with FIXTURE-cluster resampling (shared indices per block).
    members: {name:{kind,...}}; kinds mean/ratio/diff as in v2. Returns per-member simultaneous LCB + crit."""
    def point(s):
        if s["kind"] == "mean":
            return float(np.mean(s["clusters"]))
        if s["kind"] == "ratio":
            den = float(np.sum(s["den"])); return (float(np.sum(s["num"])) / den) if den > 1e-12 else 0.0
        return float(np.mean(s["a"]) - np.mean(s["b"]))
    pts = {m: point(s) for m, s in members.items()}
    boot = {m: np.empty(reps) for m in members}
    for j in range(reps):
        idx = {b: rng.integers(0, n, size=n) for b, n in block_sizes.items()}
        for m, s in members.items():
            if s["kind"] == "mean":
                ii = idx[s["block"]]; boot[m][j] = np.mean(np.asarray(s["clusters"])[ii])
            elif s["kind"] == "ratio":
                ii = idx[s["block"]]; den = np.sum(np.asarray(s["den"])[ii])
                boot[m][j] = (np.sum(np.asarray(s["num"])[ii]) / den) if den > 1e-12 else 0.0
            else:
                ia = idx[s["block_a"]]; ib = idx[s["block_b"]]
                boot[m][j] = np.mean(np.asarray(s["a"])[ia]) - np.mean(np.asarray(s["b"])[ib])
    se = {m: float(boot[m].std(ddof=0)) for m in members}
    tmax = np.zeros(reps)
    for m in members:
        if se[m] > 0:
            tmax = np.maximum(tmax, np.abs(boot[m] - pts[m]) / se[m])
    crit = float(np.sort(tmax)[min(reps - 1, max(0, int((1 - alpha) * reps) - 1))])
    return {m: {"point": pts[m], "se": se[m], "lcb": pts[m] - crit * se[m], "ucb": pts[m] + crit * se[m]}
            for m in members}, crit


# ------------------------------------------------------------------ regime registry + binding pools
_REGISTRY = None


def regime_registry():
    """Deterministic oracle classification of the full expanded grid (cacheable; no stochastic content).
    Returns list of dicts {fixture_id, need_spread,...axes, G_M, G_XZ, eta, fixed_K, regime}."""
    global _REGISTRY
    if _REGISTRY is None:
        rows = []
        for c in candidate_grid():
            oq = oracle(c); reg = classify(oq)
            rows.append({"fixture_id": fixture_id(c), **{k: c[k] for k in c}, "G_M": oq["G_M"],
                         "G_XZ": oq["G_XZ"], "eta": oq["eta"], "fixed_K": oq["fixed_K"], "regime": reg})
        rows.sort(key=lambda r: r["fixture_id"])
        _REGISTRY = rows
    return _REGISTRY


def binding_pool(regime):
    """Deployment-coherent fixture pool for a stratum: oracle regime AND oracle fixed_K == BASELINE_K.
    The fixed_K filter is oracle optimal-K support only (never a selector/OPAL value); it is REQUIRED so
    the single global deployed fixed-K (Sec. 7.1) is each fixture's own oracle baseline."""
    cols = list(AXES)
    return [{k: r[k] for k in cols} for r in regime_registry()
            if r["regime"] == regime and r["fixed_K"] == BASELINE_K]


def pool_fixture_ids(regime):
    return [r["fixture_id"] for r in regime_registry()
            if r["regime"] == regime and r["fixed_K"] == BASELINE_K]


# ------------------------------------------------------------------ budget / seed / digest
def design_campaigns(F_cal, F_val, M_cal, M_val):
    """Real total campaigns per outer study (Sec. 5.2): both strata, calibration AND validation.
    = (F_null_cal + F_pos_cal)*M_cal + (F_null_val + F_pos_val)*M_val, symmetric F per stratum."""
    return 2 * F_cal * M_cal + 2 * F_val * M_val


def design_banks(F_cal, F_val, M_cal, M_val, N):
    return design_campaigns(F_cal, F_val, M_cal, M_val) * N


def derive_seed(master, r):
    """Deterministic per-outer-repetition seed (never a global RNG). Returns (seed_int, seed_hash)."""
    h = hashlib.sha256(f"{master}:{r}".encode()).hexdigest()
    return int(h[:16], 16), h


def digest_floats(xs):
    """Stable digest of a study's stochastic outcomes (rounded) to prove cross-rep uniqueness."""
    arr = np.round(np.asarray(xs, dtype=float).ravel(), 10)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def id_set_hash(ids):
    return hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()


def reps_for_halfwidth(point, halfwidth_max=MC_HALFWIDTH_MAX, alpha=ALPHA_MC, floor=MIN_OUTER_REPS, nmax=20000):
    """Smallest R >= floor whose two-sided CP interval half-width at the assumed point rate <= halfwidth_max."""
    for R in range(floor, nmax + 1, 250):
        k = round(point * R)
        if cp_halfwidth(k, R, alpha / 2.0) <= halfwidth_max:
            return R
    return nmax


def write_csv(path, rows):
    F1.write_csv(path, rows)
