"""Step 1 — genie decomposition of the oracle's 0.55 ceiling.

Genie = full knowledge of the true q*(t) trajectory AND window timing (simulator
truth, not the belief), playing optimally within the SAME dose budget and action
band: it waits (cheap surveys) until the window opens, then spends its scans
on-peak at the true q*(t).

  * genie ~ oracle  => the missing episodes are intrinsically unwinnable
    (window/drift/dose too tight even with perfect knowledge) -> curate/tune.
  * genie >> oracle => the oracle's INFERENCE (finding q*, detecting the window)
    is the limiter -> report where, tune so the ceiling rises.

Per-episode autopsy: was the window catchable (fits dose within horizon)? did the
genie win? did the oracle win?
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp
import scripts.optionA_fcheck as fc


def run_genie(seed, noise_seed):
    onset, qpath, live = pp.episode_state(seed)
    rng = np.random.default_rng(noise_seed * 7919 + seed + 1)
    logw_int = np.full(len(pp.QSTAR_GRID), -np.log(len(pp.QSTAR_GRID)))
    logw_ni = 0.0
    scans_left = pp.N_SCANS; best_logr = -np.inf; scans_on_peak = 0
    for t in range(pp.H):
        if live[t] and scans_left > 0:
            q, y, var = pp.observe(float(np.clip(qpath[t], pp.QC_LO, pp.QC_HI)),
                                   pp.RESOLVE_RES, pp.RESOLVE_COUNT, qpath[t], live[t], rng)
            scans_left -= 1; scans_on_peak += 1
            res = pp.RESOLVE_RES
        else:
            q, y, var = pp.observe(0.04, pp.SURVEY_RES, pp.SURVEY_COUNT, qpath[t], live[t], rng)
            res = pp.SURVEY_RES
        li, ln = pp.loglik(q, y, var, res)
        logw_int = pp.DECAY * logw_int + li; logw_ni = pp.DECAY * logw_ni + ln
        m = max(logw_int.max(), logw_ni); logw_int -= m; logw_ni -= m
        best_logr = max(best_logr, logsumexp(logw_int) - logw_ni)
    return dict(identified=best_logr > pp.THRESH_LOGR, onset=onset,
                window_catchable=bool(onset + 1 <= pp.H and pp.W_WINDOW >= 1),
                scans_on_peak=scans_on_peak, live_steps=int(live.sum()))


def main():
    n_ep, n_noise = 20, 2
    gen_ids, orc_ids, rows = [], [], []
    for s in range(n_ep):
        for ns in range(n_noise):
            g = run_genie(s, ns)
            o = pp.run_episode(pp.pol_oracle, s, ns)
            gen_ids.append(g["identified"]); orc_ids.append(o["identified"])
            rows.append(dict(seed=s, noise=ns, onset=g["onset"], live_steps=g["live_steps"],
                             genie=int(g["identified"]), oracle=int(o["identified"]),
                             scans_on_peak_genie=g["scans_on_peak"]))
    genie_id = float(np.mean(gen_ids)); oracle_id = float(np.mean(orc_ids))
    print("=== Step 1: genie decomposition ===")
    print(f"  genie id-rate  = {genie_id:.2f}  (perfect q*/window knowledge, same dose)")
    print(f"  oracle id-rate = {oracle_id:.2f}")
    gap = genie_id - oracle_id
    if gap < 0.1:
        interp = ("genie ~ oracle => missing episodes INTRINSICALLY UNWINNABLE "
                  "(dose/window/drift too tight even with perfect knowledge) -> "
                  "curate genie-unwinnable episodes out of primary bank and/or tune physics")
    else:
        interp = (f"genie ({genie_id:.2f}) >> oracle ({oracle_id:.2f}): the ORACLE'S "
                  "INFERENCE is the limiter (searching for q*/window under the "
                  "non-localizing survey costs scans). genie-oracle gap is a "
                  "permanent reported quantity bounding achievable inference.")
    print(f"  genie - oracle = {gap:+.2f}")
    print(f"  => {interp}")
    # autopsy: among genie-unwinnable episodes, characterize
    unwin = [r for r in rows if not r["genie"]]
    print(f"\n  genie-unwinnable episodes: {len(unwin)}/{len(rows)}")
    if unwin:
        print(f"    their onsets: {sorted(r['onset'] for r in unwin)}")
        print(f"    late-onset fraction (onset > H-W-1={pp.H-pp.W_WINDOW-1}): "
              f"{np.mean([r['onset'] > pp.H-pp.W_WINDOW-1 for r in unwin]):.2f}")
    # oracle-lost-but-genie-won (pure inference losses)
    inf_loss = [r for r in rows if r["genie"] and not r["oracle"]]
    print(f"  oracle-lost-but-genie-won (pure inference losses): {len(inf_loss)}/{len(rows)}")
    Path("results/optionA").mkdir(parents=True, exist_ok=True)
    Path("results/optionA/genie_decomp.json").write_text(json.dumps(
        dict(genie_id=genie_id, oracle_id=oracle_id, gap=gap, rows=rows), indent=2))


if __name__ == "__main__":
    main()
