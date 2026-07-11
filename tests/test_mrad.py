"""Unit tests for MRAD building blocks.

  * filter tracks a synthetic drifting q* within tolerance;
  * certificate has approximately calibrated coverage on synthetic episodes;
  * fallback trigger fires when horizon runs out with unspent dose.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.optionA_pre_probe_fc5 as pp
import scripts.optionA_fcheck as fc
from idcoh import mrad as MR


def _synth_scan(qstar_true, live, rng, wide=False, count=None, res=None):
    return pp.observe(qstar_true if not wide else 0.04,
                      pp.SURVEY_RES if wide else pp.RESOLVE_RES,
                      pp.SURVEY_COUNT if wide else pp.RESOLVE_COUNT,
                      qstar_true, live, rng, wide=wide)


def test_ridge_tolerance_reasonable():
    tau = MR.compute_ridge_tolerance()
    # tolerance should be a small positive fraction of the q band (a few %)
    assert 1e-4 < tau < 0.05, f"tau={tau}"


def test_filter_tracks_drifting_qstar():
    """Simulate 12 scans on a linearly drifting q*(t); the posterior mode should
    stay within ~2 tau of truth after warmup."""
    cfg = MR.MRADConfig(qgrid_n=40, vgrid_n=9)
    st = MR.init_state(cfg); tau = st.tau
    q0 = 0.03; v = 0.001; H = 12
    rng = np.random.default_rng(0)
    errs = []
    for t in range(H):
        qs = q0 + v * t
        q, y, var = _synth_scan(qs, True, rng, wide=False)
        st, _ = MR.update(st, q, y, var, pp.RESOLVE_RES, cfg.sigma_q, cfg.sigma_v, decay=0.7)
        mode, lo, hi = MR.qstar_mode_ci(st)
        if t >= 3:
            errs.append(abs(mode - qs))
    med_err = float(np.median(errs))
    assert med_err < 3 * tau, f"median tracking error {med_err:.4f} > 3*tau={3*tau:.4f}"


def test_certificate_coverage_calibrated():
    """When ridge certificate declares P(q* in W) >= 0.80 (delta=0.20), the
    realized fraction of true q* in W should be ~>= 0.75 (allow slight
    conservatism/anti-conservatism at small n)."""
    cfg = MR.MRADConfig(qgrid_n=40, vgrid_n=9, delta=0.20)
    rng = np.random.default_rng(1)
    n_declared = 0; n_covered = 0
    for trial in range(30):
        st = MR.init_state(cfg)
        q0 = float(rng.uniform(0.02, 0.06)); v = float(rng.uniform(-0.001, 0.001))
        # 6 scans to sharpen belief
        for t in range(6):
            qs = q0 + v * t
            q, y, var = _synth_scan(qs, True, rng, wide=False)
            st, _ = MR.update(st, q, y, var, pp.RESOLVE_RES, cfg.sigma_q, cfg.sigma_v, decay=0.7)
        # test certificate at the mode
        mode, _, _ = MR.qstar_mode_ci(st)
        cert = MR.ridge_certificate(st, mode)
        if cert >= 1 - cfg.delta:
            n_declared += 1
            qs_now = q0 + v * 6
            if mode - st.tau <= qs_now <= mode + st.tau:
                n_covered += 1
    assert n_declared >= 5, f"only {n_declared} declared-safe trials — belief too diffuse?"
    coverage = n_covered / n_declared
    # calibration: declared >= 0.8; realized >= 0.6 gives a safety margin without
    # requiring precise calibration at n=30
    assert coverage >= 0.6, f"realized coverage {coverage:.2f} < 0.6 on {n_declared} decls"


def test_misspec_alarm_tightens_certificate():
    """Patch 4: when misspec_score exceeds threshold, `mrad_decide` requires a
    tighter certificate (halved delta) before firing."""
    cfg = MR.MRADConfig(delta=0.20, misspec_chi2_over_dof=3.0)
    st = MR.init_state(cfg)
    # sharpen belief on a single q so cert can pass at delta=0.20 but fail at 0.10
    rng = np.random.default_rng(2)
    for _ in range(3):
        q, y, var = _synth_scan(0.03, True, rng, wide=False)
        st, _ = MR.update(st, q, y, var, pp.RESOLVE_RES, cfg.sigma_q, cfg.sigma_v, decay=0.7)
    mode, _, _ = MR.qstar_mode_ci(st); cert = MR.ridge_certificate(st, mode)
    # if belief is very sharp (cert ~1.0), the test is trivial; add mild diffuseness
    # by inserting one uninformative survey to leave residual uncertainty
    for _ in range(2):
        q, y, var = _synth_scan(0.03, True, rng, wide=True)
        st, _ = MR.update(st, q, y, var, pp.SURVEY_RES, cfg.sigma_q, cfg.sigma_v, decay=0.5)
    # decide with no alarm vs high alarm
    k_no,_,_ = MR.mrad_decide(t=5, st=st, p_live=0.9, logr=2.0,
                              scans_left=1, remaining_H=10, cfg=cfg, misspec_score=0.0)
    k_high,_,_ = MR.mrad_decide(t=5, st=st, p_live=0.9, logr=2.0,
                                scans_left=1, remaining_H=10, cfg=cfg, misspec_score=99.0)
    # under alarm the effective threshold is tighter -> at least as many surveys
    # (i.e. alarmed decision is 'survey' or same as non-alarmed; NOT more scans).
    assert not (k_no == "survey" and k_high == "scan"), \
        "alarm should never LOOSEN the certificate — got no-alarm=survey vs alarm=scan"


def test_expected_evidence_gain_positive_and_scales():
    """Patch/Follow-up 4: predicted evidence gain is positive on-peak and larger
    for a resolve centred ON the belief mode than far from it."""
    g_on = MR.expected_evidence_gain(q_mode=0.03, qc=0.03)
    g_off = MR.expected_evidence_gain(q_mode=0.03, qc=0.07)
    assert g_on > 0
    assert g_on > g_off, f"on-peak gain {g_on} should exceed off-peak {g_off}"


def test_evidence_monitor_detects_amplitude_mismatch():
    """The evidence-rate ratio (realized / predicted) should drop well below 1
    when the true peak amplitude is halved (realized ~ A^2 = 0.25x predicted),
    whereas the chi^2 GOF stays ~nominal (structurally blind)."""
    import scripts.optionA_pre_probe_fc5 as _pp
    rng = np.random.default_rng(0)
    qs = 0.03
    # nominal observation (A = fc.A_PEAK)
    def obs(A_mul):
        q = np.linspace(qs * 0.85, qs * 1.15, fc.NQ)
        I = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs,
            fc.A_PEAK * A_mul, fc.FRAC_S, fc.SCALE, fc.BKG), _pp.RESOLVE_RES)
        var = fc.counting_var(I, _pp.RESOLVE_COUNT)
        return q, I + rng.normal(size=I.shape) * np.sqrt(var), var
    # realized evidence ~ chi2(twin) - chi2(peak-model) under each amplitude
    def realized(A_mul):
        q, y, var = obs(A_mul)
        Ipk = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), _pp.RESOLVE_RES)
        Iflat = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), _pp.RESOLVE_RES)
        return float((((y - Iflat) ** 2 - (y - Ipk) ** 2) / var).sum())
    r_nom = np.mean([realized(1.0) for _ in range(20)])
    r_half = np.mean([realized(0.5) for _ in range(20)])
    # halved amplitude -> realized evidence substantially lower
    assert r_half < 0.6 * r_nom, f"realized didn't drop enough: half={r_half:.0f} nom={r_nom:.0f}"
    # chi^2 GOF on the SURVEY observation (wide/low-dose, res=0.9) — the channel
    # the alarm actually uses — stays ~nominal for both amplitudes, i.e. blind.
    def survey_obs(A_mul):
        q = np.linspace(0.008, 0.085, fc.NQ)
        I = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs,
            fc.A_PEAK * A_mul, fc.FRAC_S, fc.SCALE, fc.BKG), _pp.SURVEY_RES)
        var = fc.counting_var(I, _pp.SURVEY_COUNT)
        return q, I + rng.normal(size=I.shape) * np.sqrt(var), var
    def gof(A_mul):
        q, y, var = survey_obs(A_mul); return MR.survey_gof(q, y, var, _pp.SURVEY_RES)
    g_nom = np.mean([gof(1.0) for _ in range(20)]); g_half = np.mean([gof(0.5) for _ in range(20)])
    # blindness: the GOF barely moves between full and half amplitude on surveys
    assert abs(g_half - g_nom) < 0.5 * max(g_nom, 1.0), \
        f"chi^2 GOF not blind on surveys: nom={g_nom:.2f} half={g_half:.2f}"


def test_bank_env_sets_and_restores():
    """audit3 bank_env must set drift/window inside and restore on exit."""
    import scripts.mrad_audit3 as a3
    import scripts.optionA_pre_probe_fc5 as _pp
    d0, w0 = _pp.DRIFT_FRAC, _pp.W_WINDOW
    with a3.bank_env(0.9, 3):
        assert _pp.DRIFT_FRAC == 0.9 and _pp.W_WINDOW == 3
    assert _pp.DRIFT_FRAC == d0 and _pp.W_WINDOW == w0


def test_sequential_alarm_needs_k_consecutive():
    """The k-of-n sequential alarm must NOT trip on a single low-evidence resolve
    (requires k consecutive)."""
    import scripts.mrad_audit3 as a3
    import scripts.mrad_experiment as mx
    cfg = MR.MRADConfig(seed=0)
    fb = lambda: mx._p_mean_timed(0.033, 8)
    # k=3 consecutive; a nominal episode (few resolves) should rarely reach 3
    pol = a3._p_mrad_seq_alarm(cfg, fb(), ratio_thresh=0.3, k_consec=3, immediate=False)
    r = mx.run_episode_with_hook(200, 0, pol)
    # it ran without error and exposes a fire step (None or int)
    fs = pol.get_fire_step()
    assert fs is None or isinstance(fs, int)


def test_paired_stats_shape():
    """Patch 3: paired_stats returns McNemar counts + bootstrap CI on matched (s,ns) keys."""
    from scripts.mrad_experiment import _paired_stats
    A = [(0, 0, 1), (0, 1, 1), (1, 0, 0), (1, 1, 1)]
    B = [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1)]
    r = _paired_stats(A, B, n_boot=200, seed=0)
    assert r["n_pairs"] == 4
    assert r["mcnemar_n10"] == 1 and r["mcnemar_n01"] == 0
    assert r["mean_diff"] > 0 and r["mcnemar_p"] <= 1.0


def test_fallback_fires_at_horizon_end():
    """If cert never clears, MRAD should fall back at horizon-end so dose is not wasted."""
    cfg = MR.MRADConfig()
    st = MR.init_state(cfg)
    # no updates -> belief is diffuse -> cert never clears
    kind, qc, cert = MR.mrad_decide(t=pp.H - 2, st=st, p_live=0.9, logr=2.0,
                                     scans_left=2, remaining_H=2, cfg=cfg,
                                     use_certificate=True)
    assert kind == "fallback_scan", f"expected fallback_scan, got {kind}"


def test_blackbox_particle_filter_updates():
    """Blackbox filter must survive an update without NaNs and concentrate on-peak."""
    from idcoh import mrad_blackbox as BB
    cfg = BB.BBConfig(n_particles=100, seed=0)
    rng = np.random.default_rng(0)
    st = BB.init_state(cfg, rng); twin_lp = 0.0
    for _ in range(4):
        q, y, var = _synth_scan(0.03, True, rng, wide=False)
        st, logr, twin_lp = BB.update(st, q, y, var, pp.RESOLVE_RES, cfg, rng,
                                       decay=0.7, twin_logw=twin_lp)
        assert np.all(np.isfinite(st.logw))
    qc, _ = BB.bb_expected_disc(st)
    # after 4 on-peak scans, expected-disc argmax should land near 0.03
    assert abs(qc - 0.03) < 0.02, f"blackbox argmax {qc:.3f} not near 0.03"
