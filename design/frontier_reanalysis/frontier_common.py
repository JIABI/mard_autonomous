"""Stage-1 D2-v4 selector-aggressiveness frontier — shared READ-ONLY helpers.

Governance:
  * imports NO existing OPAL deployment selector / probe / MoE / policy-decision module;
  * reads only the frozen D2-v4 source + frozen contracts (paths + SHA-256 recorded);
  * never writes into the frozen source, never mutates config/governance, never runs a generator.

All cost/value formulas are read from the frozen D2 config constants (not re-hardcoded silently); the
constants and their source paths/hashes are recorded so the reducer/contract are not copied-and-changed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000"
RAW = SRC / "raw"
ART = SRC / "artifacts"
FREEZE_MANIFEST = ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json"
D2_CONFIG = ROOT / "config" / "opal_g3_d2_adoption_v4_development.json"
AMORT_CONTRACT = ROOT / "governance" / "DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"
OUT = ROOT / "outputs" / "d2_v4_selector_frontier_stage1_v1"
STAGE1_CONFIG = HERE / "stage1_frontier_config.json"
PLAN_MD = HERE / "STAGE1_ANALYSIS_PLAN.md"
PLAN_FREEZE = HERE / "STAGE1_PLAN_FREEZE_MANIFEST.json"

FORBIDDEN_SOURCE = ROOT / "output_sythetic"

# Stage-1 code files bound by the plan freeze manifest (initial-version hash lineage)
CODE_FILES = [
    "design/frontier_reanalysis/frontier_common.py",
    "design/frontier_reanalysis/audit_frontier_inputs.py",
    "design/frontier_reanalysis/run_frontier_scan.py",
    "design/frontier_reanalysis/validate_frontier_stage1.py",
    "design/frontier_reanalysis/freeze_stage1.py",
    "design/frontier_reanalysis/run_stage1_frontier.sh",
]

# frozen selector uncertainty forbids the independent-variance contrast; we use paired residual SD
K_LEVELS = (0, 1, 2)


# ------------------------------------------------------------------ hashing / io
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_csv(p: Path):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def load_json(p: Path):
    return json.loads(Path(p).read_text())


def stage1_config():
    return load_json(STAGE1_CONFIG)


def source_tree_hash():
    """Deterministic (relpath, size, sha256) digest over the whole frozen source tree."""
    files = sorted((p for p in SRC.rglob("*") if p.is_file()), key=lambda p: str(p.relative_to(SRC)))
    entries = [[str(p.relative_to(SRC)), p.stat().st_size, sha256_file(p)] for p in files]
    return sha256_bytes(json.dumps(entries, sort_keys=True).encode()), entries


# ------------------------------------------------------------------ frozen constants
def cost_constants():
    cfg = load_json(D2_CONFIG)
    cc = cfg["friction"]["contract_components"]
    amort = load_json(AMORT_CONTRACT)
    return {
        "success_value": float(cc["success_value"]),
        "reservation_cost_per_unit": float(cc["reservation_cost_per_unit"]),
        "adaptive_decision_cost": float(cc["adaptive_decision_cost"]),
        "setup_cost_per_block": float(cc["setup_cost_per_block"]),
        "shared_model_cost_per_deployment": float(amort["shared_model_cost_per_deployment_at_reference_H"]),
        "primary_reference_H": int(amort["primary_reference_H"]),
    }


def opcost(K, cc):
    K = int(K)
    dc = cc["adaptive_decision_cost"]
    if K > 0:
        return cc["setup_cost_per_block"] + cc["reservation_cost_per_unit"] * K + dc
    return dc


# ------------------------------------------------------------------ frozen data loaders
def load_oof():
    return read_csv(RAW / "k_selector_oof_predictions.csv")


def load_fold_of():
    return {r["bank_id"]: int(r["outer_fold"]) for r in read_csv(RAW / "k_selector_fold_assignments.csv")}


def load_cell_of():
    return {r["bank_id"]: r["cell"] for r in read_csv(RAW / "k_selector_oof_predictions.csv")}


def value_by_bank_k():
    """V_op(i,K) = actual_value_K{K} from the frozen OOF file (== success_value*p_i(K)-opcost(K))."""
    out = {}
    for r in load_oof():
        out[r["bank_id"]] = {k: float(r[f"actual_value_K{k}"]) for k in K_LEVELS}
    return out


def vhat_by_bank_k():
    return {r["bank_id"]: {k: float(r[f"Vhat_K{k}"]) for k in K_LEVELS} for r in load_oof()}


def se_marginal_by_bank_k():
    return {r["bank_id"]: {k: float(r[f"SE_K{k}"]) for k in K_LEVELS} for r in load_oof()}


def reconstruct_check_actual_value(tol=1e-9):
    """Cross-verify actual_value_K0/K2 against underwriter_crossfit_predictions.csv label_p0/label_p2
    through the frozen cost contract. Returns (ok, max_err0, max_err2, n)."""
    cc = cost_constants()
    oof = {r["bank_id"]: r for r in load_oof()}
    uw = {r["bank_id"]: r for r in read_csv(RAW / "underwriter_crossfit_predictions.csv")}
    e0 = e2 = 0.0
    n = 0
    for b, r in oof.items():
        if b not in uw:
            continue
        p0 = float(r["actual_value_K0"]) + opcost(0, cc)
        p2 = float(r["actual_value_K2"]) + opcost(2, cc)
        e0 = max(e0, abs(p0 - float(uw[b]["label_p0"])))
        e2 = max(e2, abs(p2 - float(uw[b]["label_p2"])))
        n += 1
    return (e0 < tol and e2 < tol), e0, e2, n


# ------------------------------------------------------------------ feature replay (A4 fixture)
def load_survey_obs():
    return {r["bank_id"]: r for r in read_csv(RAW / "survey_observation_events.csv")}


def load_survey_belief():
    """The TRAINING belief = survey posterior (acq_strategy='survey', phi='NA'). Never the true_coord
    (oracle) posterior."""
    bel = defaultdict(dict)
    for r in read_csv(RAW / "coordinate_posterior_events.csv"):
        if r["acq_strategy"] == "survey" and r["phi"] == "NA":
            bel[r["bank_id"]][r["coord"]] = (float(r["post_mean"]), float(r["post_var"]))
    return bel


def _belief_feats(d):
    return {"post_mean_r": d["r"][0], "post_mean_d": d["d"][0], "post_mean_s": d["s"][0],
            "post_var_r": d["r"][1], "post_var_d": d["d"][1], "post_var_s": d["s"][1]}


def _ridge_pred(m, x):
    """Minimal read-only ridge prediction (no import of k_selector_v4)."""
    mu = m["mu"]; sd = m["sd"]; beta = m["beta"]
    z = [1.0] + [(float(x[i]) - float(mu[i])) / float(sd[i]) for i in range(len(x))]
    return sum(z[i] * float(beta[i]) for i in range(len(z)))


def replay_vhat_fixture(n_banks=None):
    """Reproduce OOF Vhat_K from the frozen serialized fold models for a fixture of banks.
    Returns (max_abs_err_vhat, max_abs_err_se, n_pred, n_banks)."""
    bundle = load_json(ART / "k_selector_oof_policy_manifest.json")
    obs_f = bundle["obs_features"]; bel_f = bundle["belief_features"]; ks = bundle["k_levels"]
    fold_of = bundle["fold_of"]
    sobs = load_survey_obs(); belief = load_survey_belief()
    oof = {r["bank_id"]: r for r in load_oof()}
    banks = sorted(oof) if n_banks is None else sorted(oof)[:n_banks]
    me = mse = 0.0; npred = 0
    for b in banks:
        f = str(fold_of[b]); fm = bundle["fold_models"][f]
        bf = _belief_feats(belief[b])
        x = [float(sobs[b][k]) for k in obs_f] + [bf[k] for k in bel_f]
        for k in ks:
            m = fm[str(k)]
            me = max(me, abs(_ridge_pred(m, x) - float(oof[b][f"Vhat_K{k}"])))
            mse = max(mse, abs(float(m["resid_sd"]) - float(oof[b][f"SE_K{k}"])))
            npred += 1
    return me, mse, npred, len(banks)


# ------------------------------------------------------------------ K_base (audited provenance)
def kbase_per_fold(tie_smaller_K=True):
    """OUTER_FOLD_LEARNED baseline: per fold f, argmax_K mean_{fold!=f} V_op; tie -> smaller K.
    Returns {fold: {"K_base":k, "n_train":n, "train_means":{k:mean}}}."""
    V = value_by_bank_k(); fold_of = load_fold_of()
    folds = sorted(set(fold_of.values()))
    out = {}
    for f in folds:
        tr = [b for b in V if fold_of[b] != f]
        means = {k: (sum(V[b][k] for b in tr) / len(tr)) for k in K_LEVELS}
        kb = _argmax_tie_smaller(means)
        out[f] = {"K_base": kb, "n_train": len(tr), "train_means": means}
    return out


def kbase_global_descriptive():
    """The original D2 all-banks fixed-K (descriptive reproduction; NOT the fold-learned baseline)."""
    V = value_by_bank_k()
    means = {k: (sum(V[b][k] for b in V) / len(V)) for k in K_LEVELS}
    return _argmax_tie_smaller(means), means


def _argmax_tie_smaller(d, tol=1e-12):
    best = None
    for k in sorted(d):                      # ascending K, so ties keep the smaller K
        if best is None or d[k] > d[best] + tol:
            best = k
    return best


def _argmax_prefer_base_then_smaller(scores, K_base, tol=1e-12):
    """Tie-break: prefer K_base, then smaller K. Returns (chosen, reason)."""
    mx = max(scores.values())
    tie = [k for k in scores if scores[k] >= mx - tol]
    if len(tie) == 1:
        return tie[0], "unique_max"
    if K_base in tie:
        return K_base, "tie_prefer_K_base"
    return min(tie), "tie_smaller_K"


# ------------------------------------------------------------------ paired contrast SE
def paired_contrast_se(K, K_base, fold, V, Vhat, fold_of, ddof=1):
    """SE of the paired K vs K_base contrast for a test bank in `fold`, from calibration banks
    j (fold(j)!=fold): sample SD of r_j = (Y_jK-Vhat_jK)-(Y_jKbase-Vhat_jKbase).
    Returns (se, n_support). Captures the K/Kbase covariance via the paired difference."""
    rj = []
    for b in V:
        if fold_of[b] == fold:
            continue
        e_k = V[b][K] - Vhat[b][K]
        e_kb = V[b][K_base] - Vhat[b][K_base]
        rj.append(e_k - e_kb)
    n = len(rj)
    if n <= ddof:
        return float("nan"), n
    m = sum(rj) / n
    var = sum((x - m) ** 2 for x in rj) / (n - ddof)
    return math.sqrt(var), n


# ------------------------------------------------------------------ policies
def greedy_choice(vhat_row, K_base, tol=1e-12):
    """chosen = argmax_K Vhat; tie-break prefer K_base then smaller K. No SE, no SE fallback."""
    return _argmax_prefer_base_then_smaller(dict(vhat_row), K_base, tol)


def gated_choice(vhat_row, K_base, lam, se_of_K, epsilon_se, min_support, support_of_K, tol=1e-12):
    """Gated paired-contrast policy. se_of_K[K], support_of_K[K] precomputed per (fold,K).
    Returns (chosen_K, switched, degenerate, tie_reason, best_K, best_score, best_delta)."""
    best_K = None; best_score = None; best_delta = None
    degenerate_any = False
    cand = {}
    for K in K_LEVELS:
        if K == K_base:
            continue
        dhat = vhat_row[K] - vhat_row[K_base]
        se = se_of_K[K]; sup = support_of_K[K]
        degen = (not math.isfinite(se)) or (se <= epsilon_se) or (sup < min_support)
        if degen:
            degenerate_any = True
            continue
        s = dhat / se
        cand[K] = (s, dhat)
        if best_score is None or s > best_score:
            best_score = s; best_K = K; best_delta = dhat
    if best_K is None:
        # every non-base K degenerate -> forced fallback
        return K_base, False, degenerate_any, "degenerate_se_fallback", None, None, None
    if best_score > lam and best_delta > 0.0:
        # among gate-passers, pick max score; tie-break prefer smaller K (K_base excluded here)
        mx = max(v[0] for v in cand.values())
        tie = [k for k in cand if cand[k][0] >= mx - tol]
        chosen = min(tie) if len(tie) > 1 else tie[0]
        reason = "tie_smaller_K" if len(tie) > 1 else "unique_max_score"
        return chosen, True, degenerate_any, reason, best_K, best_score, best_delta
    return K_base, False, degenerate_any, "gate_not_passed", best_K, best_score, best_delta


def legacy_replay():
    """Reproduce the frozen D2 learned-K decision: argmax_K (LCB_K, -K) with LCB_K frozen in the OOF
    file. Returns list of dicts and a mismatch count vs chosen_K."""
    rows = []; mism = 0
    for r in load_oof():
        lcb = {k: float(r[f"LCB_K{k}"]) for k in K_LEVELS}
        replay = max(K_LEVELS, key=lambda k: (lcb[k], -k))
        orig = int(r["chosen_K"])
        match = replay == orig
        if not match:
            mism += 1
        rows.append({"bank_id": r["bank_id"], "selected_lambda": r["selected_lambda"],
                     "original_chosen_K": orig, "replayed_chosen_K": replay, "match": match,
                     "mismatch_reason": "" if match else "argmax_frozen_LCB_differs"})
    return rows, mism


# ------------------------------------------------------------------ bootstrap (reuse frozen plan)
def load_bootstrap_plan():
    """Return (reps, {rep: {cell: [banks...]}}, plan_hash, manifest_rows)."""
    man = read_csv(RAW / "primary_bootstrap_plan_manifest.csv")
    plan = defaultdict(lambda: defaultdict(list))
    for r in read_csv(RAW / "primary_bootstrap_resample_plan.csv"):
        plan[int(r["replicate"])][r["cell"]].append(r["sampled_bank_id"])
    reps = sorted(plan)
    return reps, plan, man


def maxt_simultaneous(per_member_rep_means, point, two_sided=0.95):
    """Unified max-t band over the family.
    per_member_rep_means: {member: [rep0_mean, rep1_mean, ...]} sharing the SAME resamples.
    point: {member: point_estimate}. Returns per-member dict + shared critical value."""
    members = list(per_member_rep_means)
    reps = len(next(iter(per_member_rep_means.values())))
    # per-member bootstrap SE
    se = {}
    for m in members:
        xs = per_member_rep_means[m]
        mu = sum(xs) / reps
        se[m] = math.sqrt(sum((x - mu) ** 2 for x in xs) / (reps - 1)) if reps > 1 else 0.0
    # max-t statistic per rep across the family (studentized), critical value at the two-sided level
    tstats = []
    for i in range(reps):
        t = 0.0
        for m in members:
            s = se[m]
            if s > 0:
                t = max(t, abs(per_member_rep_means[m][i] - point[m]) / s)
        tstats.append(t)
    tstats.sort()
    q = two_sided + (1 - two_sided) / 2.0    # e.g. 0.975 for 95%
    idx = min(reps - 1, max(0, int(math.ceil(q * reps)) - 1))
    crit = tstats[idx]
    out = {}
    for m in members:
        s = se[m]
        # pointwise (per-member) 95% two-sided
        z = 1.959963984540054
        pw_lo = point[m] - z * s
        pw_hi = point[m] + z * s
        out[m] = {"point": point[m], "se": s, "pointwise_lcb": pw_lo, "pointwise_ucb": pw_hi,
                  "simultaneous_lcb": point[m] - crit * s, "simultaneous_ucb": point[m] + crit * s}
    return out, crit, se


def is_finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
