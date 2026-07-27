"""OPAL-FRONTIER G3-D5 Stage-2 design/power — shared simulator + estimand + policy + inference core.

DESIGN ONLY. This module is a self-contained power/design simulator. It does NOT import or run any
OPAL generator/reducer/selector, does NOT read the frozen D2 raw as evidence (only the Stage-1 v2
freeze manifest is referenced, read-only, for variance/effect-size PLANNING), and produces no
experiment output. The facility-grounded bank model, oracle opportunity quantities and the lambda
policy family are defined here so every design module shares one contract.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGE1_V2_FREEZE = ROOT / "governance" / "D2_V4_FRONTIER_STAGE1_V2_FREEZE_MANIFEST.json"
STAGE1_V2_OUT = ROOT / "outputs" / "d2_v4_selector_frontier_stage1_v2_corrected"
D2_FREEZE = ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json"
AMORT = ROOT / "governance" / "DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"
CONFIG_FROZEN = ROOT / "config" / "opal_frontier_g3_d5_frozen.json"
CONFIG_TEMPLATE = ROOT / "config" / "opal_frontier_g3_d5.template.json"
PLAN_FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST.json"
LINEAGE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_DESIGN_LINEAGE.json"
READINESS = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_READINESS.json"
PROTOCOL = ROOT / "protocol" / "OPAL_FRONTIER_G3_D5_PREREGISTRATION.md"
REPORTS = ROOT / "reports" / "opal_frontier_g3_d5_design"

# ---- frozen cost contract (reused from D2 friction.contract_components; recorded, not re-derived) ----
SV, RC, DC, SU = 1.0, 0.0099, 0.0033, 0.0099
K_LEVELS = (0, 1, 2)

# ---- frozen lambda family (Stage-1 core_lambda_grid_v1; not extended) ----
CORE_LAMBDA_GRID = [
    {"policy_id": "greedy", "lambda": 0.0, "gated": False},
    {"policy_id": "legacy_lambda_0p25", "lambda": 0.25, "gated": True},
    {"policy_id": "lambda_alpha_0p20", "lambda": 0.8416212335729143, "gated": True},
    {"policy_id": "lambda_alpha_0p10", "lambda": 1.2815515655446004, "gated": True},
    {"policy_id": "lambda_alpha_0p05", "lambda": 1.6448536269514722, "gated": True},
    {"policy_id": "lambda_alpha_0p003", "lambda": 2.7477813854449926, "gated": True},
]

# ---- frozen truth-regime boundaries & targets (facility-grounded; independent of any OPAL result) ----
G0 = 0.01           # NULL upper boundary on oracle G_M  (~1x routing cost unit RC, ~1% of success value)
G1 = 0.03           # POSITIVE lower boundary on oracle G_M (~3x routing cost unit)
ETA_MIN = 0.50      # deployable observability: G_XZ/G_M >= this in POSITIVE
MIN_KCLASS_MASS = 0.10          # each present optimal-K class carries >= this mass
MIN_KCLASSES_AT_0P15 = 2        # at least two optimal-K classes carry >= 0.15 mass
MIN_UTILITY_GAP = 0.005         # min value gap between the top-2 optimal-K classes (clears decision cost)

# ---- frozen safety budget (explicit function; each term independently sourced) ----
R_SWITCH_MAX = 0.20             # max cohort switch rate charged in the safety budget (governance convention)
DELTA_HARM_MAX = 0.05           # per-deviation downside tolerance = 5% of success value (facility risk appetite)
C_PROBE_PRIMARY = 0.0           # primary is NO_RUNTIME_PROBE
EPSILON = R_SWITCH_MAX * DELTA_HARM_MAX + DC + C_PROBE_PRIMARY     # = 0.20*0.05 + 0.0033 + 0 = 0.0133
H_MAX = DELTA_HARM_MAX          # per-deviation conditional-harm cap for the lambda_safe selection rule

# ---- frozen claim targets ----
RHO_MIN = 0.25                  # PC3: recover >= 25% of oracle G_M in POSITIVE
DELTA_F = 0.01                  # PC4: F_POSITIVE - F_NULL > this (scientific relevance, NOT Stage-1 observed)
NULL_FP_MAX = 0.05              # PC1 diagnostic NULL false-positive ceiling
POSITIVE_SENS_MIN = 0.90        # PC1 diagnostic POSITIVE sensitivity floor
ALPHA_FWER = 0.05
POWER_TARGET = 0.80

# ---- frozen planning noise (from D2 paired-contrast residual SD x registered inflation) ----
SIGMA_C_D2 = 0.06515            # D2 paired-contrast residual SD (planning input, Stage-1 variance)
INFLATION = 1.25                # dev->validation degradation + cross-fitting loss (variance inflation 1.5625)
SIGMA_PLAN = SIGMA_C_D2 * INFLATION     # 0.0814...

# ---- frozen H scenarios & cost partial-identification ----
H_SCENARIOS = [250, 1000, 3000, 10000, 100000]
H_REFERENCE = 1000
H_STRESS_ONLY = [100000]
C_INCREMENTAL_ENDPOINTS = [2737.152, 2845.152]     # partial-identification interval (Stage-1 v2)

# ---- frozen compute/design budget ----
CANDIDATE_CAMPAIGN_SIZES = [400, 800, 1600, 3200]   # banks per stratum cohort (frozen candidate grid)
SIM_REPS = 300
BOOTSTRAP_REPS = 1000
N_FIXTURES_PER_STRATUM = 3                          # hash-selected, fixed count
MAX_DEVELOPMENT_ITERATIONS = 2

Z95 = 1.6448536269514722        # one-sided 95%
Z975 = 1.959963984540054


# ------------------------------------------------------------------ hashing / io
def sha256_file(p):
    p = Path(p)
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def stable_hash(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True).encode())


def load_json(p):
    return json.loads(Path(p).read_text())


def write_csv(path, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({c: r.get(c, "") for c in cols})


def read_csv(path):
    import csv
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ cost / value
def opcost(K):
    K = int(K)
    return (SU + RC * K + DC) if K > 0 else DC


def _p_success(need, k, p_match, under, over, floor=0.05):
    if k == need:
        p = p_match
    elif k < need:
        p = p_match - under * (need - k)
    else:
        p = p_match - over * (k - need)
    return max(floor, min(1.0, p))


def value_table(p_match, under, over):
    """v[need][K] = success_value * P(success | need, K) - opcost(K)."""
    return {n: {k: SV * _p_success(n, k, p_match, under, over) - opcost(k) for k in K_LEVELS} for n in K_LEVELS}


# ------------------------------------------------------------------ AXIS-R / AXIS-I fixture
def signal_likelihood(signal_p):
    """AXIS-I observability: P(survey signal S | need); diagonal signal_p, off-diagonal split."""
    off = (1 - signal_p) / 2
    return {n: {s: (signal_p if s == n else off) for s in K_LEVELS} for n in K_LEVELS}


def _argmax(d, tol=1e-12):
    best = None
    for k in sorted(d):
        if best is None or d[k] > d[best] + tol:
            best = k
    return best


def oracle_quantities(need_dist, p_match, under, over, signal_p):
    """Exact oracle opportunity decomposition for one fixture (no Monte Carlo)."""
    v = value_table(p_match, under, over)
    fixed_pop = {k: sum(need_dist[n] * v[n][k] for n in K_LEVELS) for k in K_LEVELS}
    fixed_K = _argmax(fixed_pop)
    # oracle policy: per-need argmax
    opt_K = {n: _argmax(v[n]) for n in K_LEVELS}
    G_M = sum(need_dist[n] * (v[n][opt_K[n]] - v[n][fixed_K]) for n in K_LEVELS)
    # deployable Bayes policy given the survey signal
    lik = signal_likelihood(signal_p)
    pS = {s: sum(need_dist[n] * lik[n][s] for n in K_LEVELS) for s in K_LEVELS}
    post = {s: {n: (need_dist[n] * lik[n][s] / pS[s] if pS[s] > 0 else 0.0) for n in K_LEVELS} for s in K_LEVELS}
    aS = {s: _argmax({k: sum(post[s][n] * v[n][k] for n in K_LEVELS) for k in K_LEVELS}) for s in K_LEVELS}
    G_XZ = sum(need_dist[n] * lik[n][s] * (v[n][aS[s]] - v[n][fixed_K]) for n in K_LEVELS for s in K_LEVELS)
    eta = (G_XZ / G_M) if G_M > 1e-12 else None
    # optimal-K class support + utility gap
    opt_mass = {k: sum(need_dist[n] for n in K_LEVELS if opt_K[n] == k) for k in K_LEVELS}
    present = {k: m for k, m in opt_mass.items() if m > 1e-9}
    gaps = sorted((v[n][opt_K[n]] - sorted(v[n].values())[-2]) for n in K_LEVELS)   # per-need top1-top2 gap
    min_gap = min(gaps) if gaps else 0.0
    return {"v": v, "fixed_K": fixed_K, "G_M": G_M, "G_XZ": G_XZ, "eta": eta,
            "opt_K": opt_K, "opt_mass": opt_mass, "n_present_classes": len(present),
            "n_classes_ge_0p15": sum(1 for m in opt_mass.values() if m >= 0.15),
            "min_present_mass": min(present.values()) if present else 0.0,
            "min_utility_gap": min_gap, "post": post, "lik": lik, "pS": pS, "aS": aS,
            "need_dist": need_dist}


def classify_regime(oq):
    """NULL / WEAK / POSITIVE from ORACLE quantities only (never OPAL/selector performance)."""
    G_M = oq["G_M"]
    if G_M <= G0:
        return "NULL_OPPORTUNITY"
    if G_M >= G1 and (oq["eta"] or 0.0) >= ETA_MIN and oq["min_present_mass"] >= MIN_KCLASS_MASS \
            and oq["n_classes_ge_0p15"] >= MIN_KCLASSES_AT_0P15 and oq["min_utility_gap"] >= MIN_UTILITY_GAP:
        return "POSITIVE_ACTIONABLE_OPPORTUNITY"
    return "WEAK_AMBIGUOUS_OPPORTUNITY"


# ------------------------------------------------------------------ candidate mechanism grid (frozen)
NEED_SPREADS = {
    "concentrated": {0: 0.05, 1: 0.90, 2: 0.05},
    "mild": {0: 0.25, 1: 0.50, 2: 0.25},
    "wide": {0: 0.40, 1: 0.20, 2: 0.40},
    "balanced": {0: 0.34, 1: 0.33, 2: 0.33},
}
P_MATCH_GRID = [0.75, 0.85, 0.92]
UNDER_GRID = [0.05, 0.15, 0.30]
OVER_GRID = [0.05, 0.15, 0.30]
SIGNAL_GRID = [0.34, 0.60, 0.85, 0.97]


def candidate_grid():
    grid = []
    for nm, nd in NEED_SPREADS.items():
        for pm in P_MATCH_GRID:
            for un in UNDER_GRID:
                for ov in OVER_GRID:
                    for sp in SIGNAL_GRID:
                        grid.append({"need_spread": nm, "need_dist": nd, "p_match": pm,
                                     "under_penalty": un, "over_penalty": ov, "signal_p": sp})
    return grid


def fixture_id(c):
    return "FX_" + stable_hash({k: c[k] for k in ("need_spread", "p_match", "under_penalty",
                                                  "over_penalty", "signal_p")})[:16]


# ------------------------------------------------------------------ selector simulation
def _draw(rng, dist):
    u = rng.random(); cum = 0.0
    for k in sorted(dist):
        cum += dist[k]
        if u <= cum:
            return k
    return sorted(dist)[-1]


def _bank_from(oq, rng):
    need = _draw(rng, oq["need_dist"])
    S = _draw(rng, oq["lik"][need])
    post_val = {k: sum(oq["post"][S][n] * oq["v"][n][k] for n in K_LEVELS) for k in K_LEVELS}
    true = oq["v"][need]
    kb = oq["fixed_K"]
    return {"need": need, "S": S, "post_val": post_val, "true": true, "K_base": kb,
            "headroom": max(true.values()) - true[kb]}


def simulate_cohort(oq, N, rng):
    """Draw N banks (need, signal) from a single fixture."""
    return [_bank_from(oq, rng) for _ in range(N)]


def simulate_stratum_cohort(oqs, N, rng):
    """Draw N banks from a stratum: each bank picks a fixture uniformly, carrying that fixture's
    fixed-K baseline and posterior. This is the validation cohort spanning the stratum."""
    banks = []
    for _ in range(N):
        oq = oqs[rng.randrange(len(oqs))]
        banks.append(_bank_from(oq, rng))
    return banks


def selector_choice(post_val, sigma, lam, gated, K_base, rng, tol=1e-12):
    """Per-bank K choice. Value estimate = posterior-mean value + contrast noise (common part cancels
    in a contrast, so noise is applied on the decision scale). Greedy=argmax; gated gates by lambda*sigma."""
    est = {k: post_val[k] + rng.gauss(0, sigma) for k in K_LEVELS}
    if not gated:
        return _argmax_prefer_base(est, K_base, tol)
    best_K = best_s = best_d = None
    for k in K_LEVELS:
        if k == K_base:
            continue
        d = est[k] - est[K_base]
        s = d / sigma if sigma > 1e-12 else (float("inf") if d > 0 else float("-inf"))
        if best_s is None or s > best_s:
            best_s, best_K, best_d = s, k, d
    if best_K is not None and best_s > lam and best_d > 0:
        return best_K
    return K_base


def _argmax_prefer_base(d, K_base, tol=1e-12):
    mx = max(d.values())
    tie = [k for k in d if d[k] >= mx - tol]
    if len(tie) == 1:
        return tie[0]
    return K_base if K_base in tie else min(tie)


def cohort_realized_delta(banks, sigma, lam, gated, K_base, rng):
    """Per-bank realized (selector value - baseline value). K_base is ignored per-bank when the bank
    carries its own baseline (stratum cohort); pass None to use each bank's own K_base."""
    out = []
    for b in banks:
        kb = b["K_base"] if K_base is None else K_base
        ch = selector_choice(b["post_val"], sigma, lam, gated, kb, rng)
        out.append(b["true"][ch] - b["true"][kb])
    return out


def cohort_realized_and_headroom(banks, sigma, lam, gated, rng):
    """Return (per-bank realized delta list, per-bank oracle headroom list) using each bank's baseline."""
    deltas = []; head = []
    for b in banks:
        kb = b["K_base"]
        ch = selector_choice(b["post_val"], sigma, lam, gated, kb, rng)
        deltas.append(b["true"][ch] - b["true"][kb]); head.append(b["headroom"])
    return deltas, head


def cohort_delta_switch(banks, sigma, lam, gated, rng):
    """Per-bank (delta, switched) using each bank's own baseline."""
    out = []
    for b in banks:
        kb = b["K_base"]
        ch = selector_choice(b["post_val"], sigma, lam, gated, kb, rng)
        out.append((b["true"][ch] - b["true"][kb], ch != kb))
    return out


def switch_rate(banks, sigma, lam, gated, K_base, rng):
    sw = 0
    for b in banks:
        kb = b["K_base"] if K_base is None else K_base
        if selector_choice(b["post_val"], sigma, lam, gated, kb, rng) != kb:
            sw += 1
    return sw / len(banks)


# ------------------------------------------------------------------ inference
def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def boot_ci(xs, reps, rng, two_sided=True):
    """Cluster-agnostic bank bootstrap CI of the mean (design-stage; banks are the unit)."""
    n = len(xs)
    ms = []
    for _ in range(reps):
        s = 0.0
        for _i in range(n):
            s += xs[rng.randrange(n)]
        ms.append(s / n)
    ms.sort()
    m = mean(xs)
    se = statistics.pstdev(ms) if len(ms) > 1 else 0.0
    return {"mean": m, "se": se, "lcb95": m - Z95 * se, "ucb95": m + Z95 * se,
            "lcb_pctl": ms[max(0, int(0.05 * reps) - 1)], "ucb_pctl": ms[min(reps - 1, int(0.95 * reps))]}


def cp_lower(successes, n, alpha):
    from scipy.stats import beta
    if n <= 0:
        return 0.0
    return 0.0 if successes == 0 else float(beta.ppf(alpha, successes, n - successes + 1))


def is_finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------ selected fixtures
def load_selected_oq():
    """Rebuild oracle-quantity objects for the hash-selected fixtures (from the truth-regime build)."""
    build = load_json(REPORTS / "truth_regime_build.json")
    grid = {fixture_id(c): c for c in candidate_grid()}
    out = {}
    for regime, fids in build["selected_fixture_ids"].items():
        out[regime] = []
        for fid in fids:
            c = grid[fid]
            oq = oracle_quantities(c["need_dist"], c["p_match"], c["under_penalty"],
                                   c["over_penalty"], c["signal_p"])
            oq["fixture_id"] = fid
            out[regime].append(oq)
    return out


def calibrate_lambda_safe(oqs, N, rng):
    """Cohort-safe rule on a CALIBRATION stratum cohort: smallest lambda whose LCB95[V(pi)-V(fixed)]
    >= -EPSILON AND UCB95(harm) <= H_MAX; none -> fixed-K fallback. Returns (policy or None)."""
    banks = simulate_stratum_cohort(oqs, N, rng)
    eligible = []
    for g in sorted(CORE_LAMBDA_GRID, key=lambda x: x["lambda"]):
        ds = cohort_delta_switch(banks, SIGMA_PLAN, g["lambda"], g["gated"], rng)
        d = [x for x, _s in ds]
        m = mean(d); se = (statistics.pstdev(d) / math.sqrt(len(d))) if len(d) > 1 else 0.0
        # per-deviation CONDITIONAL harm among switched banks (D3 Safe-K convention), capped at H_MAX
        harm = [max(0.0, -x) for x, s in ds if s]
        hm = mean(harm) if harm else 0.0
        hse = (statistics.pstdev(harm) / math.sqrt(len(harm))) if len(harm) > 1 else 0.0
        if (m - Z95 * se >= -EPSILON) and (hm + Z95 * hse <= H_MAX):     # cohort net-safe + per-deviation harm cap
            eligible.append(g)
    if not eligible:
        return None
    return min(eligible, key=lambda g: g["lambda"])


def safe_selector_campaign(oqs, N, rng, calib_policy):
    """Validation stratum cohort under the calibrated safe policy: (delta list, headroom list)."""
    banks = simulate_stratum_cohort(oqs, N, rng)
    if calib_policy is None:
        return [0.0 for _ in banks], [b["headroom"] for b in banks]
    return cohort_realized_and_headroom(banks, SIGMA_PLAN, calib_policy["lambda"], calib_policy["gated"], rng)


def frontier_functional(oqs, N, rng):
    """F_r = (1/|Lambda|) sum_lambda mean Delta_r(lambda) on a stratum cohort (equal-weight; no best-lambda)."""
    banks = simulate_stratum_cohort(oqs, N, rng)
    return mean([mean(cohort_realized_delta(banks, SIGMA_PLAN, g["lambda"], g["gated"], None, rng))
                 for g in CORE_LAMBDA_GRID])
