"""MRAD-blackbox ablation: same filter machinery + forward likelihood, but the
state is the RAW physical latent (q*, amplitude A, width sigma_frac fraction,
background) WITHOUT the (q*, v) decision-sufficient landmark bottleneck. Policy
resolves at argmax expected discriminability under the particle cloud (no ridge
tolerance / certificate, since there is no landmark coordinate to certify).

The whole point: isolate whether MRAD's win comes from the STRUCTURED
decision-sufficient coordinate. If MRAD ≈ blackbox, the win is generic
model-based filtering.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
from scipy.special import logsumexp
import mrad.scenarios.saxs_transient as pp
import mrad.scenarios.saxs_forward as fc


@dataclass
class BBConfig:
    n_particles: int = 400
    sigma_q_drift: float = 0.003    # process noise on q per step
    seed: int = 0


@dataclass
class BBState:
    particles: np.ndarray           # [N, 4] = (q*, A_frac, sigma_frac_of_ref, log_bkg_offset)
    logw: np.ndarray                # [N]


def init_state(cfg: BBConfig, rng: np.random.Generator) -> BBState:
    N = cfg.n_particles
    part = np.column_stack([
        rng.uniform(pp.QC_LO, pp.QC_HI, N),
        rng.uniform(0.4, 1.4, N),                  # A relative to fc.A_PEAK
        rng.uniform(0.7, 1.4, N),                  # sigma_s relative to fc.FRAC_S
        rng.uniform(-0.2, 0.2, N),                 # log offset on background
    ])
    return BBState(particles=part, logw=-np.log(N) * np.ones(N))


def _predict(st: BBState, sigma: float, rng: np.random.Generator) -> BBState:
    st.particles[:, 0] = np.clip(st.particles[:, 0] + rng.normal(0, sigma, len(st.particles)),
                                 pp.QC_LO, pp.QC_HI)
    return st


def _ll(q_obs, y_obs, var_obs, res, part) -> np.ndarray:
    """Interacting-hypothesis log-likelihoods across particles."""
    N = part.shape[0]; lls = np.empty(N)
    for i in range(N):
        qs, Ar, sr, bo = part[i]
        I = fc.resolution_smear(q_obs,
            fc.interacting_intensity(q_obs, fc.R_TRUE, qs, fc.A_PEAK * Ar,
                                     fc.FRAC_S * sr, fc.SCALE, fc.BKG + bo), res)
        lls[i] = -0.5 * (((y_obs - I) ** 2) / var_obs).sum()
    return lls


def _ll_twin(q_obs, y_obs, var_obs, res) -> float:
    I = fc.resolution_smear(q_obs,
        fc.interacting_intensity(q_obs, fc.R_TRUE, 0.05, 0.0, fc.FRAC_S, fc.SCALE, fc.BKG), res)
    return float(-0.5 * (((y_obs - I) ** 2) / var_obs).sum())


def update(st: BBState, q_obs, y_obs, var_obs, res: float, cfg: BBConfig,
           rng: np.random.Generator, decay: float, twin_logw: float
           ) -> Tuple[BBState, float, float]:
    st = _predict(st, cfg.sigma_q_drift, rng)
    lls = _ll(q_obs, y_obs, var_obs, res, st.particles)
    st.logw = decay * st.logw + lls
    # renormalize
    m = st.logw.max(); st.logw -= m
    logZ_int = float(logsumexp(st.logw))
    twin_logw = decay * twin_logw + _ll_twin(q_obs, y_obs, var_obs, res) - m
    logr = logZ_int - twin_logw
    # optional resample if ESS drops (kept simple: skip for now, small H)
    return st, logr, twin_logw


def bb_expected_disc(st: BBState) -> Tuple[float, float]:
    """argmax over qc of E[Delta(qc; q*_i)] under the particle cloud. Returns
    (chosen qc, expected discriminability)."""
    from mrad.scenarios.saxs_dose_limited import lam as fc_lam
    p = np.exp(st.logw - st.logw.max()); p /= p.sum()
    grid = np.linspace(pp.QC_LO, pp.QC_HI, 24)
    ed = np.zeros(len(grid))
    for i, qc in enumerate(grid):
        # E[disc | qc] = sum p_i * lam(qc, q*_i)
        vals = np.array([fc_lam(qc, float(qi), pp.RESOLVE_COUNT, pp.RESOLVE_RES)
                        for qi in st.particles[:, 0]])
        ed[i] = float((p * vals).sum())
    j = int(np.argmax(ed))
    return float(grid[j]), float(ed[j])


def bb_decide(t: int, st: BBState, p_live: float, logr: float, scans_left: int,
              remaining_H: int) -> Tuple[str, float]:
    if scans_left <= 0:
        return "survey", 0.04
    fire = (p_live > 0.5) or (logr > 1.5)
    if fire or remaining_H <= scans_left:
        qc, _ = bb_expected_disc(st)
        return "scan", qc
    return "survey", 0.04
