"""MRAD — Mobile-Ridge Adaptive Design (minimal, manual eta).

State x_t = (q*_t, v_t, A_t, w_t).  Manual eta: for this minimal version the
landmark (q*, v) is a fixed decision-sufficient coordinate; (A, w) enter as
point-estimated nuisances. AUTO-DISCOVERY of eta is a later stage and is called
out in the REPORT header.

Tracker: joint grid over (q*, v). At each step the belief is updated by the
per-step LLR of an interacting peak at each candidate q* vs the non-interacting
twin (same forward as the oracle). Motion model = coarsening drift with
mismatch-tolerant process noise: q*_{t+1} = q*_t + v*dt + eps_q, v_{t+1} = v_t
+ eps_v (Gaussian, sigmas configurable).

Policy: ridge-cert survey/resolve.
  * tolerance tau = half-width of the discriminability ridge Delta(a; q*) around
    its peak, computed once via the F-check machinery (logged);
  * survey (dose-free) while CI(q*) not inside a tolerance window;
  * resolve at r(E[q*]) when window-live evidence fires AND
    RidgeCert = P(q*_t in W(argmax kappa) | D_t) >= 1 - delta;
  * fallback: if certificate never clears within budget/window, execute the
    mean-timed schedule with remaining dose (logged).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from scipy.special import logsumexp
import mrad.scenarios.saxs_transient as pp
import mrad.scenarios.saxs_forward as fc


# ---- ridge tolerance from F-check --------------------------------------------

def compute_ridge_tolerance(target_frac: float = 0.5) -> float:
    """Half-width (in q-space) at which discriminability drops to target_frac of
    its peak, averaged over the d prior. Logged into the report."""
    d_vals = np.linspace(*pp.QC_LO * 200, 6) if False else np.linspace(80.0, 600.0, 6)
    qc_grid = np.linspace(pp.QC_LO, pp.QC_HI, 60)
    hws = []
    from mrad.scenarios.saxs_dose_limited import lam as fc_lam  # per-scan lambda helper
    for d in d_vals:
        qs = fc.qstar_of(d)
        disc = np.array([fc_lam(qc, qs, pp.RESOLVE_COUNT, pp.RESOLVE_RES) for qc in qc_grid])
        peak = disc.max(); half = target_frac * peak
        # left half-width
        left = np.where(disc[:np.argmax(disc)] < half)[0]
        right = np.where(disc[np.argmax(disc):] < half)[0]
        l = qc_grid[left[-1]] if len(left) else qc_grid[0]
        r = qc_grid[np.argmax(disc) + right[0]] if len(right) else qc_grid[-1]
        hws.append((r - l) / 2.0)
    return float(np.median(hws))


# ---- state + filter ---------------------------------------------------------

@dataclass
class MRADConfig:
    qgrid_n: int = 40
    vgrid_n: int = 9
    v_max: float = 0.005            # per-step drift (~50% over 20 steps of q_min)
    sigma_q: float = 0.003
    sigma_v: float = 0.001
    delta: float = 0.20             # certificate: require P(q* in W) >= 1-delta
    tau_frac: float = 0.5           # tolerance defined at 50% of ridge peak
    p_live_fire: float = 0.5
    seed: int = 0
    # Patch 4 — misspecification alarm (survey residual GOF)
    misspec_chi2_over_dof: float = 3.0   # threshold: running survey chi2/dof
    misspec_ema: float = 0.5             # EMA smoothing on the running GOF

    def as_dict(self):
        return dict(qgrid_n=self.qgrid_n, vgrid_n=self.vgrid_n, v_max=self.v_max,
                    sigma_q=self.sigma_q, sigma_v=self.sigma_v, delta=self.delta,
                    tau_frac=self.tau_frac, p_live_fire=self.p_live_fire, seed=self.seed)


@dataclass
class MRADState:
    qgrid: np.ndarray
    vgrid: np.ndarray
    logp: np.ndarray                # [Q,V] log posterior
    tau: float                      # ridge tolerance (half-width in q-units)


def init_state(cfg: MRADConfig) -> MRADState:
    qg = np.linspace(pp.QC_LO, pp.QC_HI, cfg.qgrid_n)
    vg = np.linspace(-cfg.v_max, cfg.v_max, cfg.vgrid_n)
    logp = -np.log(cfg.qgrid_n * cfg.vgrid_n) * np.ones((cfg.qgrid_n, cfg.vgrid_n))
    tau = compute_ridge_tolerance(cfg.tau_frac)
    return MRADState(qgrid=qg, vgrid=vg, logp=logp, tau=tau)


def _peak_ll_per_qcand(q, y, var, res, qgrid):
    """LLR of an interacting peak at each candidate q* on qgrid, given obs (q,y,var)."""
    lls = np.empty(len(qgrid))
    flat = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    ll_flat = -0.5 * (((y - flat) ** 2) / var).sum()
    for i, qs in enumerate(qgrid):
        I = fc.resolution_smear(q, fc.interacting_intensity(q, fc.R_TRUE, qs, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)
        lls[i] = -0.5 * (((y - I) ** 2) / var).sum() - ll_flat
    return lls, ll_flat


def _predict(st: MRADState, sigma_q: float, sigma_v: float) -> np.ndarray:
    """Motion step: q_{t+1} = q_t + v + eps_q, v_{t+1} = v + eps_v.
    Implement as a 1-step Gaussian convolution over q per v-slice + a small
    v-diffusion (v is small, cheap)."""
    Q, V = st.logp.shape
    p = np.exp(st.logp - st.logp.max())
    # marginal per (q,v): shift q by v (nearest-cell) then blur with sigma_q
    dq = st.qgrid[1] - st.qgrid[0]
    p_new = np.zeros_like(p)
    for j, v in enumerate(st.vgrid):
        shift = int(round(v / dq))
        col = np.roll(p[:, j], shift)
        if shift > 0: col[:shift] = 0.0
        elif shift < 0: col[shift:] = 0.0
        # gaussian blur along q
        kern_r = max(1, int(round(3 * sigma_q / dq)))
        xs = np.arange(-kern_r, kern_r + 1) * dq
        kern = np.exp(-0.5 * (xs / max(sigma_q, 1e-9)) ** 2); kern /= kern.sum()
        p_new[:, j] = np.convolve(col, kern, mode="same")
    # tiny v-diffusion (nearest-neighbor mixing)
    if V >= 3 and sigma_v > 0:
        mix = min(0.4, sigma_v / (st.vgrid[1] - st.vgrid[0]))
        p_new = (1 - mix) * p_new + 0.5 * mix * (np.roll(p_new, 1, axis=1) + np.roll(p_new, -1, axis=1))
    p_new = np.clip(p_new, 1e-40, None); p_new /= p_new.sum()
    return np.log(p_new)


def update(st: MRADState, q_obs, y_obs, var_obs, res: float,
           sigma_q: float, sigma_v: float, decay: float) -> Tuple[MRADState, float]:
    """Predict then measure. Returns new state and log-odds interacting-vs-twin."""
    logp = _predict(st, sigma_q, sigma_v)
    lls_int, ll_ni = _peak_ll_per_qcand(q_obs, y_obs, var_obs, res, st.qgrid)
    # add measurement LL: interacting hypothesis at q* has LL lls_int[i]; broadcast over v
    logp = decay * logp + lls_int[:, None]
    m = logp.max(); logp -= m
    st2 = MRADState(qgrid=st.qgrid, vgrid=st.vgrid, logp=logp, tau=st.tau)
    # log-odds interacting-vs-twin = logsumexp(peak-LL) - twin-LL, factoring the prior
    logr = float(logsumexp(lls_int + (np.log(len(st.qgrid))) * 0.0) - ll_ni) - np.log(len(st.qgrid))
    return st2, logr


# ---- policy: ridge-cert survey/resolve ---------------------------------------

@dataclass
class MRADStepLog:
    t: int
    kind: str                       # "survey"|"scan"|"fallback_scan"
    qc: float
    p_live: float
    logr: float
    cert: float                     # P(q* in W(argmax kappa) | D_t)
    resolved: bool
    scans_left: int
    q_mode: float
    q_ci_lo: float
    q_ci_hi: float


def qstar_mode_ci(st: MRADState) -> Tuple[float, float, float]:
    """Marginal over q; return (mode, 10%, 90% quantiles)."""
    p = np.exp(st.logp - st.logp.max()); p = p.sum(axis=1); p /= p.sum()
    mode = float(st.qgrid[np.argmax(p)])
    cdf = np.cumsum(p)
    lo = float(st.qgrid[np.searchsorted(cdf, 0.1)])
    hi = float(st.qgrid[np.searchsorted(cdf, 0.9)])
    return mode, lo, hi


def ridge_certificate(st: MRADState, action_qc: float) -> float:
    """P(q*_t in W(action_qc) | D_t), W = [qc-tau, qc+tau]."""
    p = np.exp(st.logp - st.logp.max()); p = p.sum(axis=1); p /= p.sum()
    mask = (st.qgrid >= action_qc - st.tau) & (st.qgrid <= action_qc + st.tau)
    return float(p[mask].sum())


def expected_evidence_gain(q_mode: float, qc: float) -> float:
    """Model-PREDICTED evidence gain from a resolve at `qc` given belief mode
    `q_mode`, under the INTERNAL forward: ~ half the non-centrality lambda of an
    interacting peak at q_mode measured at qc. (Follow-up 4 certificate redesign.)
    Amplitude mismatch (true A halved) makes the REALIZED gain ~ A_true^2/A_model^2
    of this — the chi^2 GOF cannot see that because a global scale fit absorbs it,
    but the evidence-rate ratio does."""
    from mrad.scenarios.saxs_dose_limited import lam as fc_lam
    return 0.5 * float(fc_lam(float(qc), float(q_mode), pp.RESOLVE_COUNT, pp.RESOLVE_RES))


def survey_gof(q_obs, y_obs, var_obs, res: float) -> float:
    """Goodness-of-fit chi^2/dof of a survey observation against the best fit of
    the model family {interacting peak at any q*, non-interacting twin}. High
    values -> data does not look like anything the internal model can produce
    (mismatched amplitude/width/background/drift-law)."""
    from scipy.special import logsumexp
    import mrad.scenarios.saxs_forward as fc
    # non-interacting best fit
    base_flat = fc.resolution_smear(q_obs, fc.interacting_intensity(q_obs, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    chi2_flat = float((((y_obs - base_flat) ** 2) / var_obs).sum())
    # interacting hypothesis: min over q* on a coarse grid (belief-agnostic GOF)
    import numpy as _np
    qgrid = _np.linspace(y_obs.shape[0] and 0.012 or 0.012, 0.09, 24)
    chi2_int = min(float((((y_obs - fc.resolution_smear(q_obs, fc.interacting_intensity(
        q_obs, fc.R_TRUE, qq, fc.A_PEAK, fc.FRAC_S, fc.SCALE, fc.BKG), res)) ** 2) / var_obs).sum())
        for qq in qgrid)
    best_chi2 = min(chi2_flat, chi2_int)
    return best_chi2 / max(1, len(y_obs))


def mrad_decide(t: int, st: MRADState, p_live: float, logr: float, scans_left: int,
                remaining_H: int, cfg: MRADConfig, use_certificate: bool = True,
                misspec_score: float = 0.0
                ) -> Tuple[str, float, float]:
    """Return (kind, qc, cert). Kinds: 'survey' | 'scan' | 'fallback_scan'.

    Patch 4 — if `misspec_score` (EMA of survey chi^2/dof) exceeds
    cfg.misspec_chi2_over_dof, the internal model is not fitting the data and the
    certificate is unreliable. The alarm INFLATES delta (widen the required
    posterior coverage -> harder to fire) and FORCES fallback when horizon runs
    out — reducing unsafe resolves at the cost of more surveys.
    """
    mode, lo, hi = qstar_mode_ci(st)
    if scans_left <= 0:
        return "survey", 0.04, 0.0
    fire = (p_live > cfg.p_live_fire) or (logr > 1.5)
    cert = ridge_certificate(st, mode)
    alarmed = misspec_score > cfg.misspec_chi2_over_dof
    # fallback: not enough horizon to be picky about certificate
    if remaining_H <= scans_left:
        return "fallback_scan", mode, cert
    if fire:
        # tighten the certificate threshold under alarm
        eff_delta = cfg.delta * (0.5 if alarmed else 1.0)
        if (not use_certificate) or cert >= 1 - eff_delta:
            return "scan", mode, cert
    return "survey", 0.04, cert
