"""Option A Gate-A pre-probe (belief-fixed).

Fixes vs the artifact version:
  * action window restricted to the INFORMATIVE S(q) band q < 0.09 (excludes the
    sphere form-factor minimum ~0.112, which carries no structure information and
    caused the spurious-identification artifact);
  * the non-interacting twin scale is fit ONCE, globally, from a mandatory t=0
    broad survey (mirrors the F-check twin construction) — no per-window LSQ;
  * ALL policies share the same restricted action space and the same t=0 survey
    (calibrates the twin + seeds the q* posterior; does NOT identify, since the
    sharp peak is smeared below noise under the survey).

Truth = interacting with hidden, drifting q*(t); confuser = the same sphere,
non-interacting. Identification = belief concludes 'interacting' (p_int>0.9) by
DETECTING the peak — only a narrow high-res scan at q*(t) can earn it.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_fcheck as fc

H = 20
BUDGET = 8.0
SURVEY_COST = 0.3; RESOLVE_COST = 1.0
DRIFT_FRAC = 0.5
DECAY = 0.6
D_PRIOR = (80.0, 600.0)                       # q* in [0.0105, 0.0785], all < 0.09
QC_LO, QC_HI = 0.011, 0.075                   # action band (window qc*1.15 stays < 0.09)
QSTAR_GRID = np.linspace(fc.qstar_of(D_PRIOR[1]), fc.qstar_of(D_PRIOR[0]), 50)


def true_qstar_path(seed):
    rng = np.random.default_rng(seed)
    q0 = fc.qstar_of(rng.uniform(*D_PRIOR))
    sign = rng.choice([-1, 1])
    return np.clip(q0 * (1 + sign * DRIFT_FRAC * np.arange(H) / (H - 1)), QC_LO, QC_HI)


def observe(qc, res, count, qstar_now, rng):
    q = np.linspace(max(1e-3, qc * 0.85), qc * 1.15, fc.NQ)
    I = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qstar_now, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    var = fc.counting_var(I, count)
    return q, I + rng.normal(size=I.shape) * np.sqrt(var), var


def twin_model(q, res, twin_scale):
    base = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, 1.0, 0.0), res)
    return twin_scale * base + fc.BKG


def fit_twin_scale(q, y, res):
    base = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, 1.0, 0.0), res)
    return max(((y - fc.BKG) * base).sum() / max((base * base).sum(), 1e-30), 1e-9)


def loglik(q, y, var, res, twin_scale):
    lls_int = np.empty(len(QSTAR_GRID))
    for i, qs in enumerate(QSTAR_GRID):
        m = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)
        lls_int[i] = -0.5 * (((y - m) ** 2) / var).sum()
    ll_ni = -0.5 * (((y - twin_model(q, res, twin_scale)) ** 2) / var).sum()
    return lls_int, ll_ni


def run_episode(policy, seed, noise_seed, want_margin=False):
    qpath = true_qstar_path(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(QSTAR_GRID), -np.log(len(QSTAR_GRID)))
    logw_ni = -np.log(2.0)
    # mandatory t=0 broad survey (shared by all policies)
    q, y, var = observe(0.04, 0.5, 20.0, qpath[0], rng)
    twin_scale = fit_twin_scale(q, y, 0.5)
    li, ln = loglik(q, y, var, 0.5, twin_scale)
    logw_int += li; logw_ni += ln
    surv_qstar = float(QSTAR_GRID[np.argmax(logw_int)])
    spent = SURVEY_COST; modes = []
    for t in range(1, H):
        qc = policy(t, logw_int, logw_ni, surv_qstar)
        qc = float(np.clip(qc, QC_LO, QC_HI))
        if spent + RESOLVE_COST > BUDGET:
            break
        q, y, var = observe(qc, fc.RESOLVE_RES, fc.RESOLVE_COUNT, qpath[t], rng)
        li, ln = loglik(q, y, var, fc.RESOLVE_RES, twin_scale)
        logw_int = DECAY * logw_int + li
        logw_ni = DECAY * logw_ni + ln
        allmax = max(logw_int.max(), logw_ni); logw_int -= allmax; logw_ni -= allmax
        spent += RESOLVE_COST
        modes.append(float(np.exp(logsumexp(logw_int) - logsumexp(np.append(logw_int, logw_ni)))))
    identified = len(modes) > 0 and modes[-1] > 0.9
    btid = next((i for i in range(len(modes)) if all(m > 0.9 for m in modes[i:])), None)
    r = dict(identified=identified, btid=btid, n=len(modes))
    if want_margin:
        r["final_p"] = modes[-1] if modes else 0.0
        r["mean_qstar"] = float(np.mean(qpath))
    return r


# ---- policies (all in the restricted band) ---------------------------------
def pol_oracle(t, logw_int, logw_ni, surv):  return float(QSTAR_GRID[np.argmax(logw_int)])
def make_const(qc0):                          return lambda t, i, n, s: qc0
def pol_first_obs(t, logw_int, logw_ni, surv): return surv        # infer once, then park
def pol_survey_park(t, logw_int, logw_ni, surv): return surv
def make_random(rng):                         return lambda t, i, n, s: rng.uniform(QC_LO, QC_HI)
def make_kswitch(levels, switches):
    def _p(t, i, n, s):
        k = sum(t >= sw for sw in switches)
        return levels[min(k, len(levels) - 1)]
    return _p


def score(policy_factory, n_ep=20, n_noise=2, per_noise_policy=False):
    ids = []; regrets = []
    for s in range(n_ep):
        for ns in range(n_noise):
            pol = policy_factory(np.random.default_rng(ns)) if per_noise_policy else policy_factory
            out = run_episode(pol, s, ns)
            ids.append(out["identified"])
            regrets.append(float(out["btid"]) if out["identified"] and out["btid"] is not None
                           else (H + H if not out["identified"] else H))
    return float(np.mean(ids)), float(np.mean(regrets))


def main():
    print("=== Option A Gate-A pre-probe (belief-fixed, restricted band, drift on) ===")
    orc_id, orc_r = score(pol_oracle)
    best_c = (-1, None, None)
    for qc0 in np.linspace(QC_LO + 0.002, QC_HI - 0.002, 10):
        cid, cr = score(make_const(float(qc0)))
        if cid > best_c[0]: best_c = (cid, cr, float(qc0))
    fo_id, fo_r = score(pol_first_obs)
    sp_id, sp_r = score(pol_survey_park)
    rnd_id, rnd_r = score(make_random, per_noise_policy=True)
    # 2-switch open-loop: levels at low/high band, switch mid-episode (optimized coarsely)
    ks = (-1, None)
    for lv in [(0.02, 0.05), (0.03, 0.06), (0.02, 0.07)]:
        kid, kr = score(make_kswitch(lv, [7, 13]))
        if kid > ks[0]: ks = (kid, kr, lv)
    print(f"  oracle          : id={orc_id:.2f} regret={orc_r:.1f}")
    print(f"  best constant   : id={best_c[0]:.2f} regret={best_c[1]:.1f} (qc={best_c[2]:.3f})")
    print(f"  best 2-switch   : id={ks[0]:.2f} regret={ks[1]:.1f} (levels={ks[2]})")
    print(f"  first-obs       : id={fo_id:.2f} regret={fo_r:.1f}")
    print(f"  survey-then-park: id={sp_id:.2f} regret={sp_r:.1f}")
    print(f"  random          : id={rnd_id:.2f} regret={rnd_r:.1f}")
    best_hi = max(best_c[0], ks[0], fo_id, sp_id, rnd_id)
    gap = orc_id - best_hi
    verdict = "CONTINUE" if (orc_id >= 0.7 and gap >= 0.25) else "STOP"
    print(f"\n  oracle - best history-independent = {gap:+.2f} (need oracle>=0.7 AND gap>=0.25)")

    # ---- fairness guard 2: constant fails for the RIGHT reason ----
    print("\n=== Guard 2: does the constant's error grow with |qc - q*(d)|? ===")
    qc_fixed = best_c[2]
    rows = []
    for s in range(30):
        out = run_episode(make_const(qc_fixed), s, 0, want_margin=True)
        rows.append((abs(qc_fixed - out["mean_qstar"]), out["final_p"], out["identified"]))
    rows.sort()
    dist = np.array([r[0] for r in rows]); pint = np.array([r[1] for r in rows])
    corr = float(np.corrcoef(dist, pint)[0, 1])
    near = pint[dist < np.median(dist)].mean(); far = pint[dist >= np.median(dist)].mean()
    print(f"  corr(|qc-q*|, p_interacting) = {corr:+.2f} (want clearly negative)")
    print(f"  mean p_int: near-q* episodes={near:.2f}  far-q* episodes={far:.2f} "
          f"(near should be >> far => constant fails for the RIGHT reason)")
    guard2_ok = corr < -0.3 and near > far + 0.2

    out = dict(oracle=dict(id=orc_id, regret=orc_r),
               best_constant=dict(id=best_c[0], regret=best_c[1], qc=best_c[2]),
               best_2switch=dict(id=ks[0], regret=ks[1]),
               first_obs=dict(id=fo_id, regret=fo_r), survey_park=dict(id=sp_id, regret=sp_r),
               random=dict(id=rnd_id, regret=rnd_r), gap=gap, verdict=verdict,
               guard2=dict(corr_dist_pint=corr, near=near, far=far, ok=guard2_ok))
    Path("results/optionA").mkdir(parents=True, exist_ok=True)
    Path("results/optionA/pre_probe_fixed.json").write_text(json.dumps(out, indent=2))
    print(f"\n  === PRE-PROBE VERDICT: {verdict}  (guard2 right-reason={guard2_ok}) ===")


if __name__ == "__main__":
    main()
