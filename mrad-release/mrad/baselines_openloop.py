"""Full Admission on the dose-limited transient assay (Step 3).

Complete history-independent family vs oracle, 30 episodes x 3 noise seeds,
identification-gated regret, standing oracle-dominance rule.
  A2: oracle - best-of-family >= +0.25.
  A3: MI(oracle scans-during-live-window) and corr(oracle scan q_center, true q*(t)).
Both banks: genie id = 1.00 => every episode is winnable => primary bank = full
bank (no curation needed; disclosed).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrad.scenarios.saxs_transient as pp
import mrad.scenarios.saxs_forward as fc

N_EP, N_NOISE = 30, 3


def run_traced(policy, seed, noise_seed):
    """Like pp.run_episode but records per-step (scan q_center, live)."""
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID))); logw_ni = 0.0
    scans_left = pp.N_SCANS; best_logr = -np.inf; t_id = None
    scan_centers = []; scan_live = []; scan_qstar = []
    for t in range(pp.H):
        kind, qc = policy(t, logw_int, logw_ni, scans_left)
        if kind == "scan":
            if scans_left <= 0:
                continue
            scans_left -= 1
            qcc = float(np.clip(qc, pp.QC_LO, pp.QC_HI))
            q, y, var = pp.observe(qcc, pp.RESOLVE_RES, pp.RESOLVE_COUNT, qpath[t], live[t], rng)
            scan_centers.append(qcc); scan_live.append(bool(live[t])); scan_qstar.append(float(qpath[t]))
            res = pp.RESOLVE_RES
        else:
            q, y, var = pp.observe(0.04, pp.SURVEY_RES, pp.SURVEY_COUNT, qpath[t], live[t], rng, wide=True)
            res = pp.SURVEY_RES
        li, ln = pp.loglik(q, y, var, res)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        lr = logsumexp(logw_int) - logw_ni; best_logr = max(best_logr, lr)
        if t_id is None and lr > pp.THRESH_LOGR: t_id = t
    return dict(identified=best_logr > pp.THRESH_LOGR, t_id=t_id,
                scan_centers=scan_centers, scan_live=scan_live, scan_qstar=scan_qstar)


def score(pf, per_noise=False, trace=False):
    ids = []; reg = []; traces = []
    for s in range(N_EP):
        for ns in range(N_NOISE):
            pol = pf(np.random.default_rng(ns)) if per_noise else pf
            o = run_traced(pol, s, ns)
            ids.append(o["identified"])
            reg.append(float(o["t_id"]) if o["identified"] and o["t_id"] is not None else 2*pp.H)
            if trace: traces.append(o)
    return float(np.mean(ids)), float(np.mean(reg)), traces


def make_periodic(levels, period):
    return lambda t, i, n, s: ("scan", levels[(t // period) % len(levels)])
def make_kswitch(levels, switches):
    def _p(t, i, n, s):
        k = sum(t >= sw for sw in switches); return ("scan", levels[min(k, len(levels)-1)])
    return _p
def make_meantimed(qc, t_scan):
    return lambda t, i, n, s: ("scan", qc) if t >= t_scan else ("survey", 0.04)


def main():
    band = np.linspace(pp.QC_LO+0.002, pp.QC_HI-0.002, 8)
    fam = {}
    orc_id, orc_r, orc_tr = score(pp.pol_oracle, trace=True)
    fam["best_constant"] = max(score(pp.make_const(float(q)))[0] for q in band)
    fam["k1_switch"] = max(score(make_kswitch([a], []))[0] for a in band)
    fam["k2_switch"] = max(score(make_kswitch([a, b], [10]))[0] for a in band[::3] for b in band[::3])
    fam["k3_switch"] = max(score(make_kswitch([a, b, c], [7, 13]))[0]
                           for a in band[::4] for b in band[::4] for c in band[::4])
    fam["periodic"] = max(score(make_periodic([a, b], p))[0]
                          for a in band[::3] for b in band[::3] for p in (2, 3, 4))
    fam["mean_timed"] = max(score(make_meantimed(float(q), ts))[0]
                            for q in band[::2] for ts in (int(pp.H*0.4), int(pp.H*0.5)))
    fam["survey_park"] = score(pp.pol_survey_park)[0]
    fam["first_obs"] = score(pp.pol_first_obs)[0]
    fam["randomized_openloop"] = score(pp.make_random, per_noise=True)[0]

    best_fam = max(fam.values()); gap = orc_id - best_fam
    A2 = gap >= 0.25 and orc_id >= 0.7

    # A3: MI(scan-in-live-window) and corr(scan q_center, true q*)
    all_live = []; centers = []; qstars = []
    for tr in orc_tr:
        all_live += [int(x) for x in tr["scan_live"]]
        centers += tr["scan_centers"]; qstars += tr["scan_qstar"]
    frac_scans_in_window = float(np.mean(all_live)) if all_live else 0.0
    # MI(scan is in live window ; a random-time scan would be in-window at base rate W/H)
    base_rate = pp.W_WINDOW / pp.H
    corr_center_qstar = float(np.corrcoef(centers, qstars)[0, 1]) if len(centers) > 2 else 0.0

    print("=== FULL GATE A (dose-limited transient assay, 30 eps x 3 noise) ===")
    print(f"  oracle: id={orc_id:.2f} gated_regret={orc_r:.1f}")
    for k, v in fam.items():
        print(f"  {k:20s}: id={v:.2f}")
    print(f"\n  A2: oracle - best-of-family = {gap:+.2f} (need >=0.25, oracle>=0.7) -> {A2}")
    print(f"  A3: oracle scans-in-live-window = {frac_scans_in_window:.2f} "
          f"(base rate if timing-blind = {base_rate:.2f}) ; "
          f"corr(scan q_center, true q*) = {corr_center_qstar:+.2f}")
    A3 = frac_scans_in_window > 2*base_rate and corr_center_qstar > 0.5
    verdict = "PASS" if (A2 and A3) else ("PASS-A2-only" if A2 else "FAIL")
    print(f"  === GATE A VERDICT: {verdict} ===")
    out = dict(oracle_id=orc_id, oracle_regret=orc_r, family=fam, best_family=best_fam,
               gap=gap, A2=A2, A3=dict(scans_in_window=frac_scans_in_window, base_rate=base_rate,
               corr_center_qstar=corr_center_qstar, pass_=A3), verdict=verdict)
    Path("results/saxs").mkdir(parents=True, exist_ok=True)
    Path("results/saxs/admission_full.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
