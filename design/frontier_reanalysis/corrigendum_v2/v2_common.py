"""Stage-1 v2 baseline-cost-estimand corrigendum — shared READ-ONLY helpers.

Governance:
  * imports NO existing OPAL deployment selector / probe / MoE / policy-decision module;
  * the ONLY reused code contract is `opal.cost_contract` (the frozen utility/cost contract), used
    read-only to reconstruct EXECUTED operational utility from the frozen counterfactual ledger with
    the frozen phi/mode/executor/exercise semantics -- never copied-and-changed;
  * never writes into any frozen source or the Stage-1 v1 tree; never runs a generator.

Three estimands are kept strictly separate:
  E1  K_ONLY_EQUAL_INFRASTRUCTURE_VALUE   (label V_obs, fold-learned K_base -- the v1 surrogate)
  E2  FULL_EXECUTED_POLICY_OPERATIONAL_VALUE (factorial executed utility; CF-reconstructed per K)
  E3  FULL_POLICY_ADOPTION_VALUE          (E2 operational + Scenario A/B lifecycle cost)
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from opal import cost_contract as CC      # noqa: E402  (frozen utility/cost contract; read-only)

SRC = ROOT / "outputs" / "opal_g3_d2_adoption_v4_development_HREF1000"
RAW = SRC / "raw"
D2_FREEZE = ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json"
D2_CONFIG = ROOT / "config" / "opal_g3_d2_adoption_v4_development.json"
AMORT = ROOT / "governance" / "DEPLOYMENT_AMORTIZATION_CONTRACT_V2.json"
V1_DIR = ROOT / "design" / "frontier_reanalysis"
V1_OUT = ROOT / "outputs" / "d2_v4_selector_frontier_stage1_v1"
OUT = ROOT / "outputs" / "d2_v4_selector_frontier_stage1_v2_corrected"
CONFIG = HERE / "v2_config.json"
PLAN_MD = HERE / "V2_CORRIGENDUM_PLAN.md"
PLAN_FREEZE = HERE / "V2_PLAN_FREEZE_MANIFEST.json"
FORBIDDEN = ROOT / "output_sythetic"

K_LEVELS = (0, 1, 2)
# frozen executed-path semantics (verified: reproduces the factorial endpoints to 0.0 error)
EXEC_EXECUTOR = "MRAD"
EXEC_MODE = "fully_reversible"
EXEC_EXERCISE = "microgate"

CODE_FILES = [
    "design/frontier_reanalysis/corrigendum_v2/v2_common.py",
    "design/frontier_reanalysis/corrigendum_v2/freeze_v2.py",
    "design/frontier_reanalysis/corrigendum_v2/audit_baseline_cost_estimand.py",
    "design/frontier_reanalysis/corrigendum_v2/reanalyze_v2.py",
    "design/frontier_reanalysis/corrigendum_v2/validate_stage1_v2.py",
    "design/frontier_reanalysis/corrigendum_v2/run_stage1_v2_corrigendum.sh",
]


# ------------------------------------------------------------------ io / hashing
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def load_json(p):
    return json.loads(Path(p).read_text())


def config():
    return load_json(CONFIG)


def tree_hash(root: Path, exclude=()):
    """Deterministic (relpath, size, sha256) digest, skipping caches and any excluded subpath."""
    skip = ("__pycache__", ".pytest_cache") + tuple(exclude)
    files = sorted((p for p in root.rglob("*") if p.is_file()
                    and not any(s in str(p.relative_to(root)) for s in skip)),
                   key=lambda p: str(p.relative_to(root)))
    entries = [[str(p.relative_to(root)), p.stat().st_size, sha256_file(p)] for p in files]
    return sha256_bytes(json.dumps(entries, sort_keys=True).encode())


def v1_code_tree_hash():
    """v1 code tree EXCLUDING the corrigendum_v2 subtree (new code lives there per governance)."""
    return tree_hash(V1_DIR, exclude=("corrigendum_v2",))


# ------------------------------------------------------------------ frozen constants
def cost_constants():
    cfg = load_json(D2_CONFIG)
    cc = cfg["friction"]["contract_components"]
    am = load_json(AMORT)
    dac = cfg.get("deployment_amortization_contract", {})
    h_scen = list(dac.get("h_scenarios") or am.get("h_scenarios") or [250, 1000, 3000, 10000, 100000])
    return {
        "success_value": float(cc["success_value"]),
        "reservation_cost_per_unit": float(cc["reservation_cost_per_unit"]),
        "adaptive_decision_cost": float(cc["adaptive_decision_cost"]),
        "setup_cost_per_block": float(cc["setup_cost_per_block"]),
        "primary_phi": float(cfg["friction"]["primary_phi"]),
        "shared_training_cost_total": float(am["shared_training_cost_total"]),
        "shared_characterization_cost_total": float(am["shared_characterization_cost_total"]),
        "shared_model_cost_total": float(am["shared_model_cost_total"]),
        "primary_reference_H": int(am["primary_reference_H"]),
        "h_scenarios": h_scen,
    }


def opcost(K, cc):
    K = int(K)
    dc = cc["adaptive_decision_cost"]
    return (cc["setup_cost_per_block"] + cc["reservation_cost_per_unit"] * K + dc) if K > 0 else dc


# ------------------------------------------------------------------ OOF / K-only (E1)
def load_oof():
    return read_csv(RAW / "k_selector_oof_predictions.csv")


def fold_of():
    return {r["bank_id"]: int(r["fold"]) for r in load_oof()}


def cell_of():
    return {r["bank_id"]: r["cell"] for r in load_oof()}


def V_obs():
    return {r["bank_id"]: {k: float(r[f"actual_value_K{k}"]) for k in K_LEVELS} for r in load_oof()}


def Vhat():
    return {r["bank_id"]: {k: float(r[f"Vhat_K{k}"]) for k in K_LEVELS} for r in load_oof()}


def chosen_K_selector():
    return {r["bank_id"]: int(r["chosen_K"]) for r in load_oof()}


def _argmax_tie_smaller(d, tol=1e-12):
    best = None
    for k in sorted(d):
        if best is None or d[k] > d[best] + tol:
            best = k
    return best


def kbase_per_fold():
    V = V_obs(); fo = fold_of(); banks = list(V)
    out = {}
    for f in sorted(set(fo.values())):
        tr = [b for b in banks if fo[b] != f]
        m = {k: statistics.fmean(V[b][k] for b in tr) for k in K_LEVELS}
        out[f] = {"K_base": _argmax_tie_smaller(m), "n_train": len(tr), "train_means": m}
    return out


def kbase_global_descriptive():
    V = V_obs()
    m = {k: statistics.fmean(V[b][k] for b in V) for k in K_LEVELS}
    return _argmax_tie_smaller(m), m


def paired_contrast_se(K, K_base, fold, V, Vh, fo, ddof=1):
    r = [(V[b][K] - Vh[b][K]) - (V[b][K_base] - Vh[b][K_base]) for b in V if fo[b] != fold]
    n = len(r)
    if n <= ddof:
        return float("nan"), n
    return statistics.stdev(r), n


# ------------------------------------------------------------------ executed utility (E2)
def factorial_survey_belief_digest():
    """The no_probe_survey belief digest per bank (fixed & learned share it)."""
    fa = read_csv(RAW / "factorial_assignment_ledger.csv")
    return {r["bank_id"]: r["belief_digest"] for r in fa
            if r["policy_id"] == "global_fixed_K__no_probe_survey"}


def factorial_endpoints():
    """Executed operational utility per (policy, bank) from the frozen factorial ledger (E2 source)."""
    fr = read_csv(RAW / "factorial_resource_ledger.csv")
    fa = read_csv(RAW / "factorial_assignment_ledger.csv")
    util = {(r["policy_id"], r["bank_id"]): float(r["operational_utility"]) for r in fr}
    kres = {(r["policy_id"], r["bank_id"]): int(r["k_reserved"]) for r in fr}
    mdep = {(r["policy_id"], r["bank_id"]): (r["learned_model_dependent"] == "True") for r in fr}
    kchoice = {(r["policy_id"], r["bank_id"]): int(r["k_reserved"]) for r in fa}
    return util, kres, mdep, kchoice


def reconstruct_executed_utility(progress=False):
    """U_exec(b,K) for K in {0,1,2}: mean over the CF microgate episodes at (b, K, survey belief
    digest, MRAD, fully_reversible, microgate) of v*success - operational_resource_cost, using the
    FROZEN cost contract at the frozen primary_phi. Verified to reproduce the factorial endpoints
    to 0.0 error. Returns {(bank,K): utility}."""
    cc = load_json(D2_CONFIG)
    contract = cc["friction"]["contract_components"]
    v = float(contract["success_value"]); phi = float(cc["friction"]["primary_phi"])
    pd_of = factorial_survey_belief_digest()
    banks = list(pd_of)
    need = {(b, pd_of[b]) for b in banks}
    acc = defaultdict(lambda: [0.0, 0])
    with open(RAW / "counterfactual_episode_outcomes.csv", newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            if r["executor"] != EXEC_EXECUTOR or r["commitment_mode"] != EXEC_MODE \
                    or r["exercise_mode"] != EXEC_EXERCISE:
                continue
            if (r["bank_id"], r["posterior_digest"]) not in need:
                continue
            led = CC.episode_ledger(mode=EXEC_MODE, phi=phi, contract=contract,
                                    k_reserved=int(float(r["k_reserved"])),
                                    k_exercised=int(float(r["k_exercised"])),
                                    k_spot=int(float(r["k_spot"])), information_cost=0.0)
            a = acc[(r["bank_id"], r["k_reserved"])]
            a[0] += v * float(r["success"]) - CC.operational_resource_cost(led)
            a[1] += 1
    U = {}
    missing = []
    for b in banks:
        for K in K_LEVELS:
            a = acc.get((b, str(K)))
            if a and a[1]:
                U[(b, K)] = a[0] / a[1]
            else:
                missing.append((b, K))
    return U, missing


def load_cached_executed_utility():
    """Load U_exec from the v2 raw cache (written by the reanalysis)."""
    p = OUT / "raw" / "executed_utility_by_bank_K.csv"
    if not p.is_file():
        return None
    U = {}
    for r in read_csv(p):
        U[(r["bank_id"], int(r["K"]))] = float(r["executed_operational_utility"])
    return U


# ------------------------------------------------------------------ policies (shared with v1 rules)
def greedy_choice(vh_row, K_base, tol=1e-12):
    mx = max(vh_row.values())
    tie = [k for k in vh_row if vh_row[k] >= mx - tol]
    if len(tie) == 1:
        return tie[0]
    return K_base if K_base in tie else min(tie)


def gated_choice(vh_row, K_base, lam, se_of_K, eps, min_sup, sup_of_K, tol=1e-12):
    best_K = best_s = best_d = None
    for K in K_LEVELS:
        if K == K_base:
            continue
        se = se_of_K[K]; sup = sup_of_K[K]
        if (not math.isfinite(se)) or se <= eps or sup < min_sup:
            continue
        d = vh_row[K] - vh_row[K_base]
        s = d / se
        if best_s is None or s > best_s:
            best_s, best_K, best_d = s, K, d
    if best_K is None:
        return K_base, False
    if best_s > lam and best_d > 0:
        return best_K, True
    return K_base, False


def lambda_grid():
    return config()["core_lambda_grid_v1"]


def policy_choice_map():
    """bank -> chosen K for each policy_id, using frozen Vhat + fold K_base (E1/E2 share the K choices)."""
    cfg = config()
    Vh = Vhat(); fo = fold_of(); V = V_obs()
    kbf = kbase_per_fold(); KB = {f: kbf[f]["K_base"] for f in kbf}
    eps = cfg["epsilon_se"]; ms = cfg["min_calibration_support"]; tol = cfg["tie_tolerance"]
    se_tab = {}
    for f in sorted(set(fo.values())):
        for k in K_LEVELS:
            if k != KB[f]:
                se_tab[(f, k)] = paired_contrast_se(k, KB[f], f, V, Vh, fo)
    out = {}
    for g in cfg["core_lambda_grid_v1"]:
        pid = g["policy_id"]; lam = float(g["lambda"]); gated = bool(g["gated"])
        m = {}
        for b in Vh:
            f = fo[b]; kb = KB[f]
            if not gated:
                m[b] = greedy_choice(Vh[b], kb, tol)
            else:
                se_of = {k: (se_tab[(f, k)][0] if k != kb else float("nan")) for k in K_LEVELS}
                sup_of = {k: (se_tab[(f, k)][1] if k != kb else 0) for k in K_LEVELS}
                m[b] = gated_choice(Vh[b], kb, lam, se_of, eps, ms, sup_of, tol)[0]
        out[pid] = m
    return out, KB


# ------------------------------------------------------------------ bootstrap (reuse frozen plan)
def load_bootstrap_plan():
    man = read_csv(RAW / "primary_bootstrap_plan_manifest.csv")
    plan = defaultdict(lambda: defaultdict(list))
    for r in read_csv(RAW / "primary_bootstrap_resample_plan.csv"):
        plan[int(r["replicate"])][r["cell"]].append(r["sampled_bank_id"])
    return sorted(plan), plan, man


def maxt_family(rep_means, point, two_sided=0.95):
    members = list(rep_means)
    reps = len(next(iter(rep_means.values())))
    se = {}
    for m in members:
        xs = rep_means[m]; mu = sum(xs) / reps
        se[m] = math.sqrt(sum((x - mu) ** 2 for x in xs) / (reps - 1)) if reps > 1 else 0.0
    tstats = []
    for i in range(reps):
        t = 0.0
        for m in members:
            if se[m] > 0:
                t = max(t, abs(rep_means[m][i] - point[m]) / se[m])
        tstats.append(t)
    tstats.sort()
    q = two_sided + (1 - two_sided) / 2.0
    crit = tstats[min(reps - 1, max(0, int(math.ceil(q * reps)) - 1))]
    z = 1.959963984540054
    out = {}
    for m in members:
        s = se[m]
        out[m] = {"point": point[m], "se": s, "pointwise_lcb": point[m] - z * s,
                  "pointwise_ucb": point[m] + z * s,
                  "simultaneous_lcb": point[m] - crit * s, "simultaneous_ucb": point[m] + crit * s}
    return out, crit


def bootstrap_member(delta_by_bank, reps_list, plan):
    point = sum(delta_by_bank.values()) / len(delta_by_bank)
    rm = []
    for rep in reps_list:
        sampled = []
        for cell, blist in plan[rep].items():
            sampled.extend(blist)
        rm.append(sum(delta_by_bank[b] for b in sampled) / len(sampled))
    return point, rm


def is_finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
