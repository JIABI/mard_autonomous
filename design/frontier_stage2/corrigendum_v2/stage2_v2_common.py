"""OPAL-FRONTIER G3-D5 Stage-2 POWER/INFERENCE CORRIGENDUM V2 — corrected inference core.

Fixes the four audited defects of Stage-2 v1:
  1. real unified max-t critical value across the primary family (v1 used pointwise 1.645*SE; PC4 had no CI);
  2. Monte-Carlo power certified with Clopper-Pearson intervals (cp_lower/cp_upper), not point proportions;
  3. CLUSTER bootstrap at the fixture level for regime-generalization (v1 treated banks as independent);
  4. sample size re-defined as fixtures/stratum x campaigns/fixture x banks/campaign and re-selected.

Reuses the frozen Stage-2 v1 simulator (oracle_quantities / simulate / selector / calibrate) read-only.
"""
from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1 = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(V1))
import frontier_stage2_common as F1      # noqa: E402  (frozen v1 simulator; read-only)

from scipy.stats import beta             # noqa: E402

REPORTS = ROOT / "reports" / "opal_frontier_g3_d5_stage2_v2"
CONFIG_FROZEN = ROOT / "config" / "opal_frontier_g3_d5_stage2_v2_frozen.json"
V1_READINESS = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_READINESS.json"
V1_FREEZE = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FREEZE_MANIFEST.json"
AUDIT = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V1_POWER_INFERENCE_AUDIT.json"
READINESS_V2 = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_READINESS.json"
FREEZE_V2 = ROOT / "governance" / "OPAL_FRONTIER_G3_D5_STAGE2_V2_FREEZE_MANIFEST.json"

# frozen targets carried over from the retained v1 design structure (regimes/lambda/epsilon unchanged)
EPSILON = F1.EPSILON
RHO_MIN = F1.RHO_MIN
DELTA_F = F1.DELTA_F
NULL_FP_MAX = F1.NULL_FP_MAX
POSITIVE_SENS_MIN = F1.POSITIVE_SENS_MIN
POWER_TARGET = F1.POWER_TARGET
ALPHA_FWER = F1.ALPHA_FWER
SIGMA_PLAN = F1.SIGMA_PLAN

# --- corrected sample-size structure (fixtures x campaigns x banks); re-selected here ---
CANDIDATE_DESIGNS = [
    {"fixtures_per_stratum": 12, "campaigns_per_fixture": 1, "banks_per_campaign": 400},
    {"fixtures_per_stratum": 24, "campaigns_per_fixture": 1, "banks_per_campaign": 400},
    {"fixtures_per_stratum": 40, "campaigns_per_fixture": 1, "banks_per_campaign": 400},
    {"fixtures_per_stratum": 60, "campaigns_per_fixture": 2, "banks_per_campaign": 400},
]
# NULL regime has a limited fixture population; F_null is capped at what the mechanism grid yields.
DIAGNOSTIC_TAU_PCTL = 0.99           # conservative diagnostic calibration so CP-UCB(FP) clears 0.05 (12-fixture NULL pop)
CLUSTER_BOOT_REPS = 400              # within-study cluster (fixture) bootstrap
STUDY_REPS = 400                     # Monte-Carlo studies for power (raised from 300; precision-driven below)
DIAG_COHORTS = 1000                  # NULL/POSITIVE cohorts for the diagnostic OC certification


# ------------------------------------------------------------------ CP intervals
def cp_lower(k, n, alpha=0.05):
    return 0.0 if (n <= 0 or k <= 0) else float(beta.ppf(alpha, k, n - k + 1))


def cp_upper(k, n, alpha=0.05):
    if n <= 0:
        return 1.0
    return 1.0 if k >= n else float(beta.isf(alpha, k + 1, n - k))


def reps_to_certify_fp(target_fp=0.03, ceiling=NULL_FP_MAX, alpha=0.05, nmax=5000):
    """Smallest cohort count n so that CP-UCB(round(target_fp*n), n) <= ceiling (precision rule)."""
    for n in range(200, nmax + 1, 50):
        k = round(target_fp * n)
        if cp_upper(k, n, alpha) <= ceiling:
            return n
    return nmax


def reps_to_certify_power(assumed_power=0.95, target=POWER_TARGET, alpha=0.05, nmax=5000):
    """Smallest study count R so CP-LCB(round(assumed_power*R), R) >= target."""
    for r in range(100, nmax + 1, 50):
        k = round(assumed_power * r)
        if cp_lower(k, r, alpha) >= target:
            return r
    return nmax


# ------------------------------------------------------------------ regime fixture populations
_POP = {}


def regime_populations():
    if _POP:
        return _POP
    byreg = {"NULL_OPPORTUNITY": [], "WEAK_AMBIGUOUS_OPPORTUNITY": [], "POSITIVE_ACTIONABLE_OPPORTUNITY": []}
    for cand in F1.candidate_grid():
        oq = F1.oracle_quantities(cand["need_dist"], cand["p_match"], cand["under_penalty"],
                                  cand["over_penalty"], cand["signal_p"])
        r = F1.classify_regime(oq)
        oq["fixture_id"] = F1.fixture_id(cand)
        byreg[r].append(oq)
    for r in byreg:
        byreg[r].sort(key=lambda o: o["fixture_id"])
    _POP.update(byreg)
    return _POP


# ------------------------------------------------------------------ per-fixture statistics
def fixture_stats(oq, N, M, rng):
    """Per-fixture cluster statistic over M independent campaigns of N banks each. Uses the FROZEN
    cohort-safe rule (calibrate on one campaign, evaluate on another); the frontier functional and
    greedy diagnostic are averaged over campaigns."""
    d_safe, head, Fvals, greedy = [], [], [], []
    for _ in range(M):
        calib = F1.calibrate_lambda_safe([oq], N, rng)
        banks = F1.simulate_cohort(oq, N, rng)
        if calib is None:
            dd = [0.0] * len(banks); hh = [b["headroom"] for b in banks]
        else:
            dd, hh = F1.cohort_realized_and_headroom(banks, SIGMA_PLAN, calib["lambda"], calib["gated"], rng)
        d_safe.append(F1.mean(dd)); head.append(F1.mean(hh))
        Fvals.append(F1.mean([F1.mean(F1.cohort_realized_delta(banks, SIGMA_PLAN, g["lambda"], g["gated"], None, rng))
                              for g in F1.CORE_LAMBDA_GRID]))
        greedy.append(F1.mean(F1.cohort_realized_delta(banks, SIGMA_PLAN, 0.0, False, None, rng)))
    return {"delta_safe": F1.mean(d_safe), "headroom": F1.mean(head), "F": F1.mean(Fvals),
            "greedy": F1.mean(greedy)}


# ------------------------------------------------------------------ unified max-t (cluster)
def cluster_maxt(members, block_sizes, rng, reps=CLUSTER_BOOT_REPS):
    """Unified max-t over the primary family with FIXTURE-LEVEL cluster resampling.
    members: {name: spec}. Each spec is one of
      {"kind":"mean","block":B,"clusters":[...]}                     (mean over block B's clusters)
      {"kind":"ratio","block":B,"num":[...],"den":[...]}             (sum(num)/sum(den) over block B)
      {"kind":"diff","block_a":A,"block_b":B,"a":[...],"b":[...]}    (mean_a - mean_b)
    block_sizes: {block_name: n_clusters}. One shared resample index vector is drawn per block per rep,
    so members sharing a block use identical draws. Returns per-member simultaneous LCB/UCB + max-t crit."""
    point = {m: _mpoint(s) for m, s in members.items()}
    boot = {m: [] for m in members}
    for _ in range(reps):
        idx = {b: [rng.randrange(n) for _ in range(n)] for b, n in block_sizes.items()}
        for m, s in members.items():
            boot[m].append(_mresample(s, idx))
    se = {m: (statistics.pstdev(boot[m]) if len(boot[m]) > 1 else 0.0) for m in members}
    tstats = []
    for j in range(reps):
        t = 0.0
        for m in members:
            if se[m] > 0:
                t = max(t, abs(boot[m][j] - point[m]) / se[m])
        tstats.append(t)
    tstats.sort()
    crit = tstats[min(reps - 1, max(0, int((1 - ALPHA_FWER) * reps) - 1))]
    out = {m: {"point": point[m], "se": se[m], "lcb": point[m] - crit * se[m], "ucb": point[m] + crit * se[m]}
           for m in members}
    return out, crit


def _mpoint(s):
    if s["kind"] == "mean":
        return F1.mean(s["clusters"])
    if s["kind"] == "ratio":
        den = sum(s["den"]); return (sum(s["num"]) / den) if den > 1e-12 else 0.0
    if s["kind"] == "diff":
        return F1.mean(s["a"]) - F1.mean(s["b"])
    raise ValueError(s["kind"])


def _mresample(s, idx):
    if s["kind"] == "mean":
        ii = idx[s["block"]]; c = s["clusters"]; return F1.mean([c[i] for i in ii])
    if s["kind"] == "ratio":
        ii = idx[s["block"]]; den = sum(s["den"][i] for i in ii)
        return (sum(s["num"][i] for i in ii) / den) if den > 1e-12 else 0.0
    if s["kind"] == "diff":
        ia = idx[s["block_a"]]; ib = idx[s["block_b"]]
        return F1.mean([s["a"][i] for i in ia]) - F1.mean([s["b"][i] for i in ib])
    raise ValueError(s["kind"])


def is_finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
