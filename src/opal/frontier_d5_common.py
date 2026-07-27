"""OPAL-FRONTIER G3-D5 Stage-2 v3 — production scientific engine (self-contained).

Implements the frozen v3 deployment model directly (NOT by importing the design-stage analysis scripts;
those are used only for parity tests). Faithful to config/opal_frontier_g3_d5_stage2_v3_frozen.json and
protocol/OPAL_FRONTIER_G3_D5_PREREGISTRATION.md:

  * MECHANISM_GRID_REGIME_GENERALIZATION estimand; fixture is the independent cluster.
  * a SINGLE global fixed-K = argmax_K V_cal(K) on the pooled calibration population, applied to every
    validation fixture (never fixture-specific, never re-selected on validation);
  * a SINGLE global cohort-safe lambda_safe selected only on NULL calibration fixtures;
  * a diagnostic tau at the (1-alpha_rate) NULL-calibration percentile;
  * the full frozen lambda frontier sharing one value estimator / score / cost / SE / tie-break;
  * CRN potential outcomes (K=0/1/2 coupled per bank); deployment-isomorphic decision info (survey only);
  * fixture-cluster bootstrap, unified max-t, Clopper-Pearson, operational/lifecycle dual cost, H*.

Fixture identity (FXV3_ + sha256[:16] of the sorted 7-axis dict) reproduces the frozen binding pools.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import beta, norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG_FROZEN = ROOT / "config" / "opal_frontier_g3_d5_stage2_v3_frozen.json"
PROTOCOL = ROOT / "protocol" / "OPAL_FRONTIER_G3_D5_PREREGISTRATION.md"
V3_READINESS = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V3_READINESS.json"
V3_FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V3_FREEZE_MANIFEST.json"
GRID_FREEZE = ROOT / "design" / "frontier_stage2" / "corrigendum_v3" / "EXPANDED_FIXTURE_GRID_FREEZE.json"
FIXTURE_ASSIGNMENT = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json"
SEED_REGISTRY = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_SEED_REGISTRY_V3.json"
BASELINE_HASHES = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_IMPLEMENTATION_BASELINE_HASHES.json"

# ---------------------------------------------------------------- frozen constants (verbatim)
SV, RC, DC, SU = 1.0, 0.0099, 0.0033, 0.0099
K_LEVELS = (0, 1, 2)
SIGMA_PLAN = 0.0814375                 # frozen planning contrast SD (D2 paired residual x1.25)
SE_FLOOR = 1e-6                        # degenerate-SE guard; below the frozen SIGMA_PLAN so it never binds
Z95, Z975 = 1.6448536269514722, 1.959963984540054
G0, G1, ETA_MIN = 0.01, 0.03, 0.5
MIN_KCLASS_MASS, MIN_KCLASSES_015, MIN_GAP = 0.1, 2, 0.005
EPSILON, H_MAX, RHO_MIN, DELTA_F = 0.013300000000000003, 0.05, 0.25, 0.01
NULL_FP_MAX, POSITIVE_SENS_MIN, POWER_TARGET = 0.05, 0.90, 0.80
BASELINE_K = 1
ALPHA_RATE, ALPHA_VALUE, ALPHA_BOUNDARY = 0.01, 0.035, 0.005
DIAG_TAU_PCTL = 1.0 - ALPHA_RATE       # 0.99
H_SCENARIOS = [250, 1000, 3000, 10000, 100000]
H_REFERENCE, H_STRESS_ONLY = 1000, [100000]
C_INCREMENTAL_ENDPOINTS = [2737.152, 2845.152]
Z_BOUNDARY = float(-norm.ppf(ALPHA_BOUNDARY / 2.0))

# cost contract components (protocol Sec. 8; per-K operating cost from D2)
LEARNED_K_TRAINING_COST = 2737.152
FIXED_K_CHARACTERIZATION_COST = 108.0
RUNTIME_PROBE_COST = 0.12
LATENCY_COST = 0.02
SOFT_EXPERT_INCREMENTAL_COST = 41.0    # nested-CV training add-on (registered, charged to MoE arms only)
PROBE_TRAINING_COST = 63.0             # action-change model training (charged to probe arms only)
FORCED_EXPLORATION_PROPENSITY = 0.21   # required 0.21 <= cap 0.25 (calibration only)
FORCED_EXPLORATION_CAP = 0.25
PROBE_NET_EVOI_THRESHOLD = 0.0         # buy iff net EVOI > 0
PROBE_CAP = 1                          # at most one runtime probe per bank

# lambda frontier (frozen core_lambda_grid_v1): (policy_id, lambda, gated)
CORE_LAMBDA_GRID = [
    ("greedy", 0.0, False),
    ("legacy_lambda_0p25", 0.25, True),
    ("lambda_alpha_0p20", 0.8416212335729143, True),
    ("lambda_alpha_0p10", 1.2815515655446004, True),
    ("lambda_alpha_0p05", 1.6448536269514722, True),
    ("lambda_alpha_0p003", 2.7477813854449926, True),
]
LAMBDAS = [(lam, gated) for _pid, lam, gated in CORE_LAMBDA_GRID]

# ---------------------------------------------------------------- frozen mechanism axes
NEED_SPREADS = {
    "conc_mid": {0: 0.05, 1: 0.90, 2: 0.05}, "conc_low": {0: 0.90, 1: 0.05, 2: 0.05},
    "conc_high": {0: 0.05, 1: 0.05, 2: 0.90}, "mild": {0: 0.25, 1: 0.50, 2: 0.25},
    "wide": {0: 0.40, 1: 0.20, 2: 0.40}, "balanced": {0: 0.34, 1: 0.33, 2: 0.33},
    "skew_low": {0: 0.50, 1: 0.30, 2: 0.20}, "skew_high": {0: 0.20, 1: 0.30, 2: 0.50},
}
AXIS_ORDER = ["need_spread", "p_match", "under_penalty", "over_penalty", "signal_p",
              "routing_cost_multiplier", "common_success_shift"]
AXIS_VALUES = {
    "need_spread": list(NEED_SPREADS), "p_match": [0.70, 0.78, 0.85, 0.92],
    "under_penalty": [0.05, 0.15, 0.30], "over_penalty": [0.05, 0.15, 0.30],
    "signal_p": [0.34, 0.50, 0.70, 0.85, 0.97], "routing_cost_multiplier": [0.8, 1.0, 1.2],
    "common_success_shift": [-0.05, 0.0, 0.05],
}


# ---------------------------------------------------------------- hashing / io
def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def load_json(p):
    return json.loads(Path(p).read_text())


def _json_default(x):
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.ndarray,)):
        return x.tolist()
    raise TypeError(f"not serializable: {type(x)}")


def write_json(p, o):
    Path(p).write_text(json.dumps(o, indent=2, sort_keys=True, default=_json_default))


def write_csv(path, rows):
    import csv
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:                       # union of keys, preserving first-seen order
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def read_csv(path):
    import csv
    with Path(path).open() as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- CRN / seed governance
def seed_hex(*key):
    """Stable hash of a random-unit key tuple (no implicit global RNG anywhere)."""
    return hashlib.sha256("|".join(str(x) for x in key).encode()).hexdigest()


def rng_for(*key):
    return np.random.default_rng(int(seed_hex(*key)[:16], 16))


# ---------------------------------------------------------------- mechanism (oracle; EVALUATION-ONLY)
def _opcost(mult):
    return np.array([mult * DC, mult * (SU + RC + DC), mult * (SU + RC * 2 + DC)])


def p_success(need, k, pm, un, ov, shift):
    if k == need:
        p = pm
    elif k < need:
        p = pm - un * (need - k)
    else:
        p = pm - ov * (k - need)
    return max(0.02, min(1.0, p + shift))


def value_table(c):
    """v[need][k] = SV * P(success|need,k) - opcost(k). Expected net value (evaluation-only truth)."""
    pm, un, ov, shift, mult = (c["p_match"], c["under_penalty"], c["over_penalty"],
                               c["common_success_shift"], c["routing_cost_multiplier"])
    oc = _opcost(mult)
    v = np.zeros((3, 3))
    for n in range(3):
        for k in range(3):
            v[n, k] = SV * p_success(n, k, pm, un, ov, shift) - oc[k]
    return v


def psucc_table(c):
    pm, un, ov, shift = c["p_match"], c["under_penalty"], c["over_penalty"], c["common_success_shift"]
    return np.array([[p_success(n, k, pm, un, ov, shift) for k in range(3)] for n in range(3)])


def need_dist(c):
    return np.array([NEED_SPREADS[c["need_spread"]][i] for i in range(3)])


def signal_lik(c):
    sp = c["signal_p"]; off = (1 - sp) / 2
    return np.array([[sp if s == n else off for s in range(3)] for n in range(3)])


def posterior_value(c):
    """Bayes posterior net value per (signal, k): the population-optimal signal->value map."""
    v = value_table(c); nd = need_dist(c); lik = signal_lik(c)
    pS = nd @ lik
    post = (nd[:, None] * lik) / pS[None, :]
    return np.array([[float((post[:, s] * v[:, k]).sum()) for k in range(3)] for s in range(3)])


def oracle(c):
    v = value_table(c); nd = need_dist(c)
    fpop = nd @ v
    fixed_K = int(max(range(3), key=lambda k: (fpop[k], -k)))
    optK = [int(max(range(3), key=lambda k: (v[n, k], -k))) for n in range(3)]
    G_M = float(sum(nd[n] * (v[n, optK[n]] - v[n, fixed_K]) for n in range(3)))
    lik = signal_lik(c); pS = nd @ lik; post = (nd[:, None] * lik) / pS[None, :]
    aS = [int(max(range(3), key=lambda k: (float((post[:, s] * v[:, k]).sum()), -k))) for s in range(3)]
    G_XZ = float(sum(nd[n] * lik[n, s] * (v[n, aS[s]] - v[n, fixed_K]) for n in range(3) for s in range(3)))
    eta = (G_XZ / G_M) if G_M > 1e-12 else 0.0
    opt_mass = {k: float(sum(nd[n] for n in range(3) if optK[n] == k)) for k in range(3)}
    present = [m for m in opt_mass.values() if m > 1e-9]
    ncls15 = sum(1 for m in opt_mass.values() if m >= 0.15)
    gaps = [float(v[n, optK[n]] - sorted(v[n].tolist())[-2]) for n in range(3)]
    return {"G_M": G_M, "G_XZ": G_XZ, "eta": eta, "fixed_K": fixed_K, "optK": optK,
            "min_present_mass": (min(present) if present else 0.0), "n_classes_ge_0p15": ncls15,
            "min_gap": min(gaps)}


def classify(oq):
    if oq["G_M"] <= G0:
        return "NULL_OPPORTUNITY"
    if (oq["G_M"] >= G1 and oq["eta"] >= ETA_MIN and oq["min_present_mass"] >= MIN_KCLASS_MASS
            and oq["n_classes_ge_0p15"] >= MIN_KCLASSES_015 and oq["min_gap"] >= MIN_GAP):
        return "POSITIVE_ACTIONABLE_OPPORTUNITY"
    return "WEAK_AMBIGUOUS_OPPORTUNITY"


def candidate_grid():
    for combo in itertools.product(*[AXIS_VALUES[a] for a in AXIS_ORDER]):
        yield dict(zip(AXIS_ORDER, combo))


def fixture_id(c):
    return "FXV3_" + sha_obj({k: c[k] for k in AXIS_ORDER})[:16]


_POOLS = {}


def binding_pool(regime):
    """Deployment-coherent stratum pool: oracle regime AND oracle fixed_K == BASELINE_K (oracle support only)."""
    if regime not in _POOLS:
        out = []
        for c in candidate_grid():
            oq = oracle(c)
            if classify(oq) == regime and oq["fixed_K"] == BASELINE_K:
                out.append(dict(c, fixture_id=fixture_id(c)))
        out.sort(key=lambda r: r["fixture_id"])
        _POOLS[regime] = out
    return _POOLS[regime]


# ---------------------------------------------------------------- learned global value model
def fit_global_model(cal_banks):
    """Deployment-isomorphic global model: empirical mean realized net value per (signal, K) over the
    pooled calibration banks. Uses ONLY observable signal + realized net value (no oracle/latent truth).
    Returns (3,3) table with NaN where a (signal,K) cell was never observed."""
    tab = np.full((3, 3), np.nan); cnt = np.zeros((3, 3))
    acc = np.zeros((3, 3))
    for b in cal_banks:
        s, k = b["signal"], b["action_K"]
        acc[s, k] += b["realized_net_value"]; cnt[s, k] += 1
    for s in range(3):
        for k in range(3):
            if cnt[s, k] > 0:
                tab[s, k] = acc[s, k] / cnt[s, k]
    return tab, cnt


def analytic_global_model(c):
    """Parity reference: the analytic Bayes posterior-value map (used by the design-stage engine)."""
    return posterior_value(c)


# ---------------------------------------------------------------- selector (frozen score + gate)
def selector_choice(vhat_row, noise_row, lam, gated, K0):
    """One bank's K choice from predicted per-K value + decision noise (frozen gate). vhat_row/noise_row
    are length-3. Degenerate predictions fall back to K0. Returns (chosen_K, dhat_best, score_best)."""
    est = np.asarray(vhat_row, dtype=float) + np.asarray(noise_row, dtype=float)
    if not np.all(np.isfinite(est)):
        return K0, 0.0, 0.0
    if not gated:                                   # greedy: argmax est, prefer K0 on tie
        mx = est.max(); tie = [k for k in range(3) if est[k] >= mx - 1e-12]
        return (K0 if K0 in tie else min(tie)), float(est[max(tie, key=lambda k: est[k])] - est[K0]), 0.0
    best_k, best_s, best_d = K0, None, 0.0
    for k in range(3):
        if k == K0:
            continue
        d = float(est[k] - est[K0])
        se = max(SIGMA_PLAN, SE_FLOOR)
        s = d / se
        if best_s is None or s > best_s:
            best_s, best_k, best_d = s, k, d
    if best_s is not None and best_s > lam and best_d > 0:
        return best_k, best_d, best_s
    return K0, best_d, (best_s or 0.0)


def selector_choice_vec(vhat, noise, lam, gated, K0):
    """Vectorized selector over N banks. vhat/noise: (N,3). Returns chosen (N,), switched (N,)."""
    est = vhat + noise
    N = est.shape[0]; ar = np.arange(N)
    finite = np.all(np.isfinite(est), axis=1)
    if not gated:
        chosen = est.argmax(1)
    else:
        cand = est.copy(); cand[:, K0] = -1e18; bk = cand.argmax(1)
        dhat = est[ar, bk] - est[:, K0]
        s = dhat / max(SIGMA_PLAN, SE_FLOOR)
        chosen = np.where((s > lam) & (dhat > 0), bk, K0)
    chosen = np.where(finite, chosen, K0)
    return chosen, (chosen != K0)


# ---------------------------------------------------------------- global fixed-K / lambda_safe / tau
def learn_global_fixed_K(cal_banks):
    """Single global K0 = argmax_K mean realized net value over ALL pooled calibration banks (calibration
    only, deployment-isomorphic). Cluster-aware tie-break prefers the smaller K. Returns (K0, per-K means, SE)."""
    per = {k: [] for k in range(3)}
    for b in cal_banks:
        per[b["action_K"]].append(b["realized_net_value"])
    means = {k: (float(np.mean(per[k])) if per[k] else -np.inf) for k in range(3)}
    ses = {k: (float(np.std(per[k], ddof=1) / math.sqrt(len(per[k]))) if len(per[k]) > 1 else float("nan")) for k in range(3)}
    K0 = int(max(range(3), key=lambda k: (means[k], -k)))
    return K0, means, ses


def cohort_safe_lambda(null_cal_clusters):
    """Single global lambda_safe on NULL calibration fixture-clusters (frozen cohort rule; tie->larger lambda).
    null_cal_clusters: list of dicts per fixture with per-lambda {delta_mean, delta_se, harm_mean, harm_se}
    aggregated at cluster level. Returns (policy or None, ledger rows)."""
    rows = []
    admissible = []
    for (lam, gated) in LAMBDAS:
        d = np.array([cl[lam]["delta"] for cl in null_cal_clusters])
        h = np.array([cl[lam]["harm"] for cl in null_cal_clusters])
        m = float(d.mean()); se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 0.0
        hm = float(h.mean()); hse = float(h.std(ddof=1) / math.sqrt(len(h))) if len(h) > 1 else 0.0
        sw = float(np.mean([cl[lam]["switch"] for cl in null_cal_clusters]))
        lcb = m - Z95 * se; ucb_harm = hm + Z95 * hse
        ok = (lcb >= -EPSILON) and (ucb_harm <= H_MAX)
        rows.append({"lambda": lam, "gated": gated, "switch_rate": sw, "cohort_delta": m,
                     "cohort_delta_lcb": lcb, "cohort_harm": hm, "cohort_harm_ucb": ucb_harm,
                     "epsilon": EPSILON, "h_max": H_MAX, "admissible": ok})
        if ok:
            admissible.append((lam, gated))
    if not admissible:
        for r in rows:
            r["rejection_reason"] = ("cohort_delta_lcb<-eps" if r["cohort_delta_lcb"] < -EPSILON
                                     else "cohort_harm_ucb>h_max" if r["cohort_harm_ucb"] > H_MAX else "")
        return None, rows, "NO_NONTRIVIAL_SAFE_LAMBDA"
    # least conservative admissible = smallest lambda that is still safe (recovers most); tie handled by grid order
    chosen = min(admissible, key=lambda t: t[0])
    for r in rows:
        r["selected"] = (r["lambda"] == chosen[0])
        r["rejection_reason"] = "" if r["admissible"] else (
            "cohort_delta_lcb<-eps" if r["cohort_delta_lcb"] < -EPSILON else "cohort_harm_ucb>h_max")
    return chosen, rows, "SELECTED"


def greedy_diagnostic_stat(cluster_greedy_deltas):
    """Per-fixture greedy opportunity statistic = mean greedy delta vs K0 over the fixture's campaigns."""
    return float(np.mean(cluster_greedy_deltas))


def calibrate_tau(null_cal_stats, pctl=DIAG_TAU_PCTL):
    """Diagnostic tau = (1-alpha_rate) percentile of the NULL-calibration greedy statistic."""
    gs = np.sort(np.asarray(null_cal_stats, dtype=float))
    if gs.size == 0:
        return 0.0
    return float(gs[min(gs.size - 1, int(pctl * gs.size))])


# ---------------------------------------------------------------- inference primitives
def cp_lower(k, n, alpha=0.05):
    return 0.0 if (n <= 0 or k <= 0) else float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k, n, alpha=0.05):
    if n <= 0:
        return 1.0
    return 1.0 if k >= n else float(beta.isf(alpha, k + 1, n - k))


def cp_halfwidth(k, n, alpha=0.05):
    return (cp_upper(k, n, alpha) - cp_lower(k, n, alpha)) / 2.0


def bootstrap_plan(block_sizes, reps, seed_key):
    """Fixture-cluster resample plan with ONE shared canonical index per block per replicate."""
    rng = rng_for(*seed_key, "bootstrap_plan")
    plan = []
    for j in range(reps):
        idx = {b: rng.integers(0, n, size=n).tolist() for b, n in block_sizes.items()}
        plan.append({"replicate": j, "index": idx,
                     "index_hash": sha_obj(idx), "seed": seed_hex(*seed_key, "bootstrap_plan", j)[:16]})
    return plan


def cluster_maxt(members, block_sizes, plan, alpha=ALPHA_VALUE):
    """Unified max-t over a value family with SHARED fixture-cluster resamples (from `plan`).
    members: {name:{kind:mean|ratio|diff, ...}}. Returns (band, crit)."""
    def point(s):
        if s["kind"] == "mean":
            return float(np.mean(s["clusters"]))
        if s["kind"] == "ratio":
            den = float(np.sum(s["den"])); return (float(np.sum(s["num"])) / den) if den > 1e-12 else 0.0
        return float(np.mean(s["a"]) - np.mean(s["b"]))
    pts = {m: point(s) for m, s in members.items()}
    reps = len(plan)
    boot = {m: np.empty(reps) for m in members}
    for j, pl in enumerate(plan):
        idx = pl["index"]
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
    band = {m: {"point": pts[m], "se": se[m], "lcb": pts[m] - crit * se[m], "ucb": pts[m] + crit * se[m]}
            for m in members}
    return band, crit


def cluster_ci(values, plan, block, z=Z975):
    """Fixture-cluster bootstrap CI (mean) using the shared plan for one block."""
    v = np.asarray(values, dtype=float); m = float(v.mean())
    boot = np.array([np.mean(v[pl["index"][block]]) for pl in plan])
    se = float(boot.std(ddof=0))
    return {"point": m, "se": se, "lcb": m - z * se, "ucb": m + z * se}


def hstar(delta_op, delta_lcb, c_low=C_INCREMENTAL_ENDPOINTS[0], c_high=C_INCREMENTAL_ENDPOINTS[1]):
    """Adoption boundary H* over the incremental-cost interval, with frozen censoring states."""
    if delta_op <= 0:
        state, point = "NO_FINITE_BREAK_EVEN", None
    else:
        state, point = "FINITE", [c_low / delta_op, c_high / delta_op]
    upper = "RIGHT_CENSORED_INF" if delta_lcb <= 0 else [c_low / delta_lcb, c_high / delta_lcb]
    return {"state": state, "hstar_interval": point, "hstar_upper_ci": upper,
            "lifecycle_positive_at_H1000_possible": (min(C_INCREMENTAL_ENDPOINTS) / H_REFERENCE) <= SV}


# ---------------------------------------------------------------- baseline immutability
def verify_baseline():
    """Recompute protected-history hashes and compare to the recorded baseline. Returns (ok, drift_list)."""
    if not BASELINE_HASHES.is_file():
        return False, ["baseline_missing"]
    base = load_json(BASELINE_HASHES)
    drift = []
    for rel, h in base.get("files", {}).items():
        p = ROOT / rel
        if not p.is_file() or sha_file(p) != h:
            drift.append(rel)
    for rel, fp in base.get("output_fingerprints", {}).items():
        d = ROOT / rel
        if not d.is_dir():
            drift.append(rel); continue
        fs = sorted(d.rglob("*"))
        ff = [[str(p.relative_to(ROOT)), p.stat().st_size] for p in fs if p.is_file()]
        if sha_bytes(json.dumps(ff).encode()) != fp["fingerprint"]:
            drift.append(rel)
    return (len(drift) == 0), drift
