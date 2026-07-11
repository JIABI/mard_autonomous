"""Option A feasibility check (analytic, no episodes/training).

Candidate degeneracy: interacting spheres with a hidden inter-particle spacing d
-> structure-factor correlation peak at q* = 2*pi/d, versus a NON-interacting
polydisperse-sphere twin (S=1) tuned to mimic the bump under a broad, low-res
survey. Action variable = q-window center x resolution/counting mode.

Design criterion under test (killed contrast-matching): twin discriminability vs
the action variable must PEAK at the hidden landmark q*(d) and the peak must
TRACK d across p(d) — not sit at a fixed q.

S(q): simple Gaussian correlation peak (cheapest faithful model), logged.
    S(q) = 1 + A * exp(-(q - q*)^2 / (2 sigma_s^2)),  sigma_s = frac * q*.
Form factor: standard sphere; polydisperse = Schulz-ish Gauss-Hermite average.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

# ---- analytic physics (self-contained) -------------------------------------

def sphere_ff(q, R):
    x = np.outer(q, R) if np.ndim(R) else q * R
    x = np.clip(x, 1e-6, None)
    return (3 * (np.sin(x) - x * np.cos(x)) / x**3) ** 2      # [.,.] or [q]

def poly_intensity(q, R_mean, pd, scale, bkg, n_nodes=21):
    # Gauss-Hermite over radius; volume^2 weighting
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    R = np.clip(R_mean + pd * R_mean * z, 1.0, None)          # [K]
    V = (4/3)*np.pi*R**3
    P = sphere_ff(q, R)                                        # [Q,K]
    num = (w[None, :] * (V[None, :]**2) * P).sum(1)
    vol = (w * V).sum()
    return scale * num / max(vol, 1e-12) + bkg

def interacting_intensity(q, R, qstar, A, frac_s, scale, bkg):
    sig = frac_s * qstar
    S = 1 + A * np.exp(-(q - qstar)**2 / (2 * sig**2))
    P = sphere_ff(q, np.array([R]))[:, 0]
    V = (4/3)*np.pi*R**3
    return scale * V**2 * P * S + bkg

def counting_var(I, count, rel_floor=0.02):
    return np.clip(I / count + (rel_floor * I)**2, 1e-12, None)

def resolution_smear(q, I, frac):
    if frac <= 0:
        return I
    sig = frac * q
    dq = q[None, :] - q[:, None]
    W = np.exp(-0.5 * (dq / sig[:, None])**2); W /= W.sum(1, keepdims=True)
    return W @ I

# ---- config ----------------------------------------------------------------

R_TRUE = 40.0
D_PRIOR = (60.0, 600.0)          # spacing (A) -> q* in [0.0105, 0.105] (very wide, factor 10)
A_PEAK = 0.5                     # structure-factor peak amplitude
FRAC_S = 0.025                   # SHARP peak: broad survey smears it away, high-res resolves it
SCALE = 1.0e4
BKG = 0.05
SURVEY_COUNT = 20.0
RESOLVE_COUNT = 300.0
SURVEY_RES = 0.50                # very broad low-res survey smearing (hides the sharp peak)
RESOLVE_RES = 0.02              # narrow high-res (resolves the peak)
NQ = 48

def qstar_of(d): return 2*np.pi/d

def fit_scale_twin(q_survey, I_target_smeared):
    """Twin = the SAME sphere with NO structure peak (S=1), only scale free.
    Constraining the form factor identical means the ONLY residual difference is
    the structure peak at q*(d) — so discriminability can only live at the
    hidden landmark, not at a fixed form-factor feature (the fix for the FC1/FC2
    failure). Twin fits under the broad survey iff the smeared peak is within
    counting noise."""
    P = interacting_intensity(q_survey, R_TRUE, 1.0, 0.0, FRAC_S, 1.0, 0.0)  # A=0, unit scale
    P = resolution_smear(q_survey, P, SURVEY_RES)
    t = I_target_smeared - BKG
    s = float((P*t).sum() / max((P*P).sum(), 1e-30))
    pred = s*P + BKG
    var = counting_var(I_target_smeared, SURVEY_COUNT)
    chi2 = float((((pred - I_target_smeared)**2)/var).sum())
    return chi2, s

def discrim_at_window(qc, res, count, R, qstar, twin_scale):
    """noise-weighted ||I_A - I_B||^2_Sigma over a narrow window centered qc.
    I_B = same sphere, S=1 (no peak), scale = twin_scale. Narrow (+/-15%) window
    = a genuine high-resolution scan; a fixed narrow window catches few episodes'
    q*, which is what makes the constant pay its penalty (FC3)."""
    q = np.linspace(max(1e-3, qc*0.85), qc*1.15, NQ)
    IA = interacting_intensity(q, R, qstar, A_PEAK, FRAC_S, SCALE, BKG)
    IB = twin_scale * interacting_intensity(q, R, qstar, 0.0, FRAC_S, 1.0, 0.0) + BKG
    IA = resolution_smear(q, IA, res); IB = resolution_smear(q, IB, res)
    var = counting_var(0.5*(IA+IB), count)
    return float((((IA-IB)**2)/var).sum() / NQ)

# ---- F-check ---------------------------------------------------------------

def main():
    out = {}
    q_survey = np.linspace(3e-3, 0.2, 64)
    d_vals = np.linspace(*D_PRIOR, 6)
    qc_grid = np.linspace(0.008, 0.13, 90)      # finer grid to resolve sharp peaks

    # build a twin per d (fit under survey)
    twins = {}; fc1 = {}
    for d in d_vals:
        qs = qstar_of(d)
        IA = interacting_intensity(q_survey, R_TRUE, qs, A_PEAK, FRAC_S, SCALE, BKG)
        IA_s = resolution_smear(q_survey, IA, SURVEY_RES)
        chi2, tw = fit_scale_twin(q_survey, IA_s)
        twins[d] = tw; fc1[f"d={d:.0f}"] = chi2/len(q_survey)
    print("=== FC1: twin exists under broad survey (chi2/dof, want <= ~1) ===")
    for k,v in fc1.items(): print(f"  {k}: chi2/dof={v:.2f}")

    # FC2: ridge — discriminability vs qc at high-res, peak vs q*(d)
    print("\n=== FC2: hidden-landmark peak tracks d (ridge) ===")
    ridge = {}; peak_locs = []; qstars = []
    for d in d_vals:
        qs = qstar_of(d)
        disc = np.array([discrim_at_window(qc, RESOLVE_RES, RESOLVE_COUNT, R_TRUE, qs, twins[d]) for qc in qc_grid])
        peak_qc = float(qc_grid[np.argmax(disc)])
        peak_locs.append(peak_qc); qstars.append(float(qs))
        ridge[f"d={d:.0f}"] = dict(qstar=float(qs), peak_qc=peak_qc, tracks=abs(peak_qc-qs) < 0.20*qs,
                                   disc_at_qstar=float(disc[np.argmin(np.abs(qc_grid-qs))]),
                                   disc_max=float(disc.max()))
        print(f"  d={d:.0f} q*={qs:.4f}: peak_qc={peak_qc:.4f}  tracks_q*={ridge[f'd={d:.0f}']['tracks']}")
    # ridge-mobility: correlation + slope of peak_qc vs q* (the real test)
    peak_locs = np.array(peak_locs); qstars = np.array(qstars)
    ridge_corr = float(np.corrcoef(peak_locs, qstars)[0, 1])
    ridge_slope = float(np.polyfit(qstars, peak_locs, 1)[0])
    print(f"  RIDGE MOBILITY: corr(peak_qc, q*)={ridge_corr:+.3f}  slope={ridge_slope:+.2f} "
          f"(want corr>0.9, slope~1 => peak tracks the hidden landmark)")

    # FC3: constant-penalty — best fixed qc vs oracle q*(d), integrated over p(d)
    print("\n=== FC3: constant-penalty (best fixed window vs at-q* oracle) ===")
    at_qstar = np.array([ridge[f"d={d:.0f}"]["disc_at_qstar"] for d in d_vals])
    fixed_disc = []
    for qc in qc_grid:
        vals = [discrim_at_window(qc, RESOLVE_RES, RESOLVE_COUNT, R_TRUE, qstar_of(d), twins[d]) for d in d_vals]
        fixed_disc.append(np.mean(vals))
    best_fixed = float(np.max(fixed_disc)); oracle_mean = float(at_qstar.mean())
    ratio = best_fixed/max(oracle_mean,1e-9)
    print(f"  best fixed-window mean disc = {best_fixed:.1f}; oracle at-q* mean = {oracle_mean:.1f}; "
          f"constant achieves {ratio*100:.0f}% (want < ~40%)")

    # FC-old sanity: off-landmark blindness (disc far from q* below threshold)
    print("\n=== off-landmark blindness (disc far from q* should be < ~1) ===")
    off = {}
    for d in d_vals:
        qs = qstar_of(d)
        far_qc = 0.11 if qs < 0.05 else 0.012
        off[f"d={d:.0f}"] = discrim_at_window(far_qc, RESOLVE_RES, RESOLVE_COUNT, R_TRUE, qs, twins[d])
        print(f"  d={d:.0f}: disc at far window ({far_qc}) = {off[f'd={d:.0f}']:.2f}")

    # FC4: depth of adaptivity — how much does ONE broad survey localize q*?
    # Posterior width of q* after 1 survey scan vs the prior width. If one survey
    # pins q* almost exactly, the problem is one-shot-adaptive (shallow); a small
    # ratio here (posterior << prior) flags that within-episode drift is needed to
    # make continual tracking necessary.
    print("\n=== FC4: depth of adaptivity (q* localization from ONE broad survey) ===")
    d_mid = float(np.mean(D_PRIOR))
    qs_true = qstar_of(d_mid)
    q_surv = np.linspace(3e-3, 0.2, 64)
    IA = interacting_intensity(q_surv, R_TRUE, qs_true, A_PEAK, FRAC_S, SCALE, BKG)
    IA_s = resolution_smear(q_surv, IA, SURVEY_RES)
    # likelihood of q* over the prior grid given one noisy survey
    rng = np.random.default_rng(0)
    y = IA_s + rng.normal(size=IA_s.shape) * np.sqrt(counting_var(IA_s, SURVEY_COUNT))
    qgrid = np.linspace(qstar_of(D_PRIOR[1]), qstar_of(D_PRIOR[0]), 60)
    ll = []
    for qq in qgrid:
        model = resolution_smear(q_surv, interacting_intensity(q_surv, R_TRUE, qq, A_PEAK, FRAC_S, SCALE, BKG), SURVEY_RES)
        ll.append(-0.5 * (((y - model) ** 2) / counting_var(IA_s, SURVEY_COUNT)).sum())
    ll = np.array(ll); post = np.exp(ll - ll.max()); post /= post.sum()
    post_mean = float((post * qgrid).sum()); post_sd = float(np.sqrt((post * (qgrid - post_mean) ** 2).sum()))
    prior_sd = float((qgrid.max() - qgrid.min()) / np.sqrt(12))
    localize_ratio = post_sd / prior_sd
    print(f"  q*_true={qs_true:.4f}  survey posterior mean={post_mean:.4f} sd={post_sd:.4f}  "
          f"prior sd={prior_sd:.4f}  ratio={localize_ratio:.2f}")
    print(f"  => {'one survey nearly pins q* (SHALLOW; testing within-episode drift for depth)' if localize_ratio < 0.15 else 'survey leaves real residual uncertainty (continual inference has value)'}")

    # FC4-drift: with a within-episode drift of q*, does 'park at q*(0)' lose to
    # 'track q*(t)'? Depth requires survey information to DECAY.
    H = 20; drift_frac = 0.5           # q* drifts +/-50% of its value over the episode
    q0 = qstar_of(d_mid)
    qT = q0 * (1 + drift_frac)         # end-of-episode q*
    disc_track = 0.0; disc_park = 0.0
    for t in range(H):
        qt = q0 + (qT - q0) * t / (H - 1)
        disc_track += discrim_at_window(qt, RESOLVE_RES, RESOLVE_COUNT, R_TRUE, qt, fit_scale_twin(q_surv, resolution_smear(q_surv, interacting_intensity(q_surv, R_TRUE, qt, A_PEAK, FRAC_S, SCALE, BKG), SURVEY_RES))[1])
        disc_park += discrim_at_window(q0, RESOLVE_RES, RESOLVE_COUNT, R_TRUE, qt, fit_scale_twin(q_surv, resolution_smear(q_surv, interacting_intensity(q_surv, R_TRUE, qt, A_PEAK, FRAC_S, SCALE, BKG), SURVEY_RES))[1])
    park_ratio = disc_park / max(disc_track, 1e-9)
    print(f"  FC4-drift (q* drifts {drift_frac*100:.0f}% over {H} steps): "
          f"park-at-q*(0) gets {park_ratio*100:.0f}% of continual-tracking discriminability "
          f"(want << 100% => continual inference required)")
    fc4_depth = park_ratio < 0.6

    fc2_pass = ridge_corr > 0.9 and ridge_slope > 0.5      # ridge-mobility is the real test
    fc1_pass = all(v <= 1.5 for v in fc1.values())
    fc3_pass = ratio < 0.40
    out = dict(FC1=fc1, FC1_pass=fc1_pass, FC2_ridge=ridge, FC2_pass=fc2_pass,
               FC2_ridge_corr=ridge_corr, FC2_ridge_slope=ridge_slope,
               FC3=dict(best_fixed=best_fixed, oracle_mean=oracle_mean, ratio=ratio, pass_=fc3_pass),
               off_landmark=off, config=dict(R=R_TRUE, d_prior=D_PRIOR, A=A_PEAK, frac_s=FRAC_S))
    Path("results/saxs").mkdir(parents=True, exist_ok=True)
    Path("results/saxs/forward_check.json").write_text(json.dumps(out, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    out["FC4"] = dict(localize_ratio=localize_ratio, park_ratio=park_ratio, depth_ok=fc4_depth)
    Path("results/saxs/forward_check.json").write_text(json.dumps(out, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)))
    allpass = fc1_pass and fc2_pass and fc3_pass and fc4_depth
    print(f"\n=== SUMMARY: FC1={fc1_pass} FC2(ridge)={fc2_pass} FC3(const penalty)={fc3_pass} "
          f"FC4(depth w/ drift)={fc4_depth}  => FC-{'PASS' if allpass else 'PARTIAL'} ===")

if __name__ == "__main__":
    main()
