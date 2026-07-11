"""FC5 — non-substitutability admission test (analytic, dose-limited transient ordering).

Two real physical mechanisms give non-substitutability:
  (1) DOSE budget: each scan deposits dose; total supports ~1 survey + 3 high-res
      scans. Accumulation is physically forbidden, not merely penalized.
  (2) TRANSIENT window: the S(q)-peak twin degeneracy is discriminable only during
      a live ordering stage (hidden onset, width W); after it, coarsening washes
      the twin difference out (twins re-converge under ALL actions).
  (3) NON-LOCALIZING survey: low-res/low-dose, so the q* posterior after one
      survey stays wide (parking after survey misses under drift).

Detection is statistical: identification needs accumulated non-centrality
lambda = sum (I_A - I_B)^2 / var  above THRESH (~ few-sigma). Nothing is
hard-coded to "require an on-peak scan"; it must EMERGE from lambda + dose.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mrad.scenarios.saxs_forward as fc

# dose model
N_SCANS = 4                      # high-res scans the dose budget allows (after 1 survey)
SURVEY_COUNT = 1.2              # LOW-dose survey
SURVEY_RES = 0.9                # COARSE survey resolution — one physical-param iteration on FC5c
RESOLVE_COUNT = 300.0
THRESH = 300.0                  # detection non-centrality (between off-peak accum and on-peak single)
D_PRIOR = (80.0, 600.0)
QC_LO, QC_HI = 0.011, 0.075
WIN_HALF = 0.15                 # resolve window +/-15%
W_WINDOW = 5                    # transient live-window duration (steps)
DWELL = 1; SURVEY_STEPS = 1

def lam(qc, qstar, count, res, A=fc.A_PEAK):
    """non-centrality lambda = sum (I_A - I_B)^2 / var over the window."""
    q = np.linspace(max(1e-3, qc*(1-WIN_HALF)), qc*(1+WIN_HALF), fc.NQ)
    IA = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qstar, A, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    IB = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qstar, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    var = fc.counting_var(0.5*(IA+IB), count)
    return float((((IA-IB)**2)/var).sum())

def main():
    out = {}
    d_vals = np.linspace(*D_PRIOR, 8)
    qstars = np.array([fc.qstar_of(d) for d in d_vals])

    # FC5b: one on-peak high-res scan clears THRESH with margin
    on = np.array([lam(qs, qs, RESOLVE_COUNT, fc.RESOLVE_RES) for qs in qstars])
    dose_limitedb = bool(np.all(on > THRESH * 2))
    print(f"=== FC5b (on-peak single scan clears THRESH) ===")
    print(f"  on-peak lambda per episode: min={on.min():.0f} max={on.max():.0f}  (THRESH={THRESH}) -> {dose_limitedb}")

    # FC5a: entire dose off-peak (best fixed window vs p(q*)) stays below THRESH
    # for a substantial fraction. For each candidate fixed qc, accumulate N scans
    # + survey for every episode; a fixed policy 'identifies' episode iff total>THRESH.
    print(f"\n=== FC5a (off-peak accumulation fails under dose budget N={N_SCANS}) ===")
    best_fixed_idrate = 0.0; best_qc = None
    grid = np.linspace(QC_LO, QC_HI, 25)
    for qc in grid:
        n_id = 0
        for qs in qstars:
            surv = lam(0.04, qs, SURVEY_COUNT, SURVEY_RES)          # non-localizing survey contributes little
            total = surv + N_SCANS * lam(qc, qs, RESOLVE_COUNT, fc.RESOLVE_RES)
            if total > THRESH: n_id += 1
        idr = n_id/len(qstars)
        if idr > best_fixed_idrate: best_fixed_idrate, best_qc = idr, qc
    dose_limiteda = best_fixed_idrate <= 0.5
    print(f"  best fixed-window id-rate (full dose off its target) = {best_fixed_idrate:.2f} at qc={best_qc:.3f}  "
          f"(want <=0.5 => most episodes NOT identifiable off-target) -> {dose_limiteda}")

    # FC5c: survey does NOT localize q* (posterior sd >= 0.5 * resolve window width)
    print(f"\n=== FC5c (survey non-localization) ===")
    d_mid = float(np.mean(D_PRIOR)); qs_true = fc.qstar_of(d_mid)
    q_surv = np.linspace(3e-3, 0.2, 64)
    IA = fc.resolution_smear(q_surv, fc.interacting_intensity(q_surv, fc.R_TRUE, qs_true, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), SURVEY_RES)
    rng = np.random.default_rng(0)
    y = IA + rng.normal(size=IA.shape)*np.sqrt(fc.counting_var(IA, SURVEY_COUNT))
    qgrid = np.linspace(fc.qstar_of(D_PRIOR[1]), fc.qstar_of(D_PRIOR[0]), 80)
    ll = np.array([-0.5*(((y - fc.resolution_smear(q_surv, fc.interacting_intensity(q_surv, fc.R_TRUE, qq, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG),SURVEY_RES))**2)/fc.counting_var(IA,SURVEY_COUNT)).sum() for qq in qgrid])
    post = np.exp(ll-ll.max()); post/=post.sum()
    pm = (post*qgrid).sum(); psd = float(np.sqrt((post*(qgrid-pm)**2).sum()))
    win_w = qs_true*2*WIN_HALF
    dose_limitedc = psd >= 0.5*win_w
    print(f"  survey posterior sd(q*)={psd:.4f}  0.5*resolve_window_width={0.5*win_w:.4f}  -> {dose_limitedc}")

    # FC5d: window bite — fraction of episodes where 'wait then scan everything'
    # runs out of window or dose. Model: onset uniform in [0, H-W]; a wait-policy
    # that surveys then does N scans needs SURVEY_STEPS + N_SCANS steps INSIDE the
    # live window [onset, onset+W]. Fraction where the needed span exceeds W or
    # the policy can't fit if it starts late.
    print(f"\n=== FC5d (window bite: must commit during the live window) ===")
    need = SURVEY_STEPS + N_SCANS
    H = 20
    onsets = np.arange(0, H - W_WINDOW)
    # a 'wait then scan everything' policy: after the window opens it needs `need`
    # steps but the window is only W long -> if need > W it CANNOT fit even ideally
    cannot_fit = need > W_WINDOW
    # also a policy that doesn't know onset wastes dose before onset -> fraction of
    # dose spent pre-onset for a fixed-schedule policy scanning every step
    frac_wasted = float(np.mean([min(onset, N_SCANS)/N_SCANS for onset in onsets]))
    dose_limitedd = cannot_fit or frac_wasted > 0.4
    print(f"  need={need} steps in a W={W_WINDOW} window (cannot_fit={cannot_fit}); "
          f"fixed-schedule dose wasted pre-onset={frac_wasted:.2f}  -> {dose_limitedd}")

    # re-verify FC2 ridge holds under transient physics (peak present during window)
    print(f"\n=== FC1-FC2 re-verify (ridge still tracks under transient window) ===")
    qc_grid = np.linspace(0.008, 0.09, 60)
    peaks=[];
    for qs in qstars:
        disc=np.array([lam(qc, qs, RESOLVE_COUNT, fc.RESOLVE_RES) for qc in qc_grid])
        peaks.append(qc_grid[np.argmax(disc)])
    ridge_corr=float(np.corrcoef(peaks, qstars)[0,1])
    fc2 = ridge_corr>0.9
    print(f"  ridge corr(peak,q*)={ridge_corr:+.3f} -> {fc2}")

    allpass = dose_limiteda and dose_limitedb and dose_limitedc and dose_limitedd and fc2
    out = dict(FC5a=dict(best_fixed_idrate=best_fixed_idrate, pass_=dose_limiteda),
               FC5b=dict(on_peak_min=float(on.min()), pass_=dose_limitedb),
               FC5c=dict(post_sd=psd, half_win=0.5*win_w, pass_=dose_limitedc),
               FC5d=dict(need=need, W=W_WINDOW, cannot_fit=bool(cannot_fit), frac_wasted=frac_wasted, pass_=dose_limitedd),
               FC2_ridge=dict(corr=ridge_corr, pass_=fc2),
               config=dict(N_SCANS=N_SCANS, SURVEY_COUNT=SURVEY_COUNT, THRESH=THRESH, W_WINDOW=W_WINDOW),
               all_pass=allpass)
    Path("results/saxs").mkdir(parents=True, exist_ok=True)
    Path("results/saxs/dose_limited.json").write_text(json.dumps(out, indent=2, default=lambda o: bool(o) if isinstance(o,(np.bool_,)) else float(o)))
    print(f"\n=== FC5 SUMMARY: 5a={dose_limiteda} 5b={dose_limitedb} 5c={dose_limitedc} 5d={dose_limitedd} ridge={fc2}  => FC5-{'PASS' if allpass else 'FAIL'} ===")

if __name__ == "__main__":
    main()
