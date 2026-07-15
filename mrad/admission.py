"""N1 Stage B — automated substitutability probe.

Stage A (mrad/discovery.py) certifies the ridge is MOBILE and decision-sufficient.
That is necessary but NOT sufficient for admitting adaptivity: a ridge that moves
ACROSS episodes but is STATIC WITHIN an episode can be captured by a non-adaptive
'survey-once-then-park' schedule — adaptivity then buys nothing (SUBSTITUTABLE).

This module implements the same criterion evaluation uses for MRAD admission — headroom
of the oracle adaptive policy over the best open-loop family (including
survey-then-park) — generalized to an arbitrary within-episode landmark trajectory
eta_t so it applies to every assay (the S(q)-specific blackbox_filter simulator cannot
host the R-tracking form-factor distractor).

  headroom = id(oracle) - max( id(survey_then_park), id(best_fixed_open_loop) )
  NON-SUBSTITUTABLE  <=>  headroom >= TAU_B   (oracle strictly beats open-loop)
  SUBSTITUTABLE      <=>  headroom <  TAU_B

Full admission = Stage A (mobile + sufficient) AND Stage B (non-substitutable).

Batched / fp64 / device-parameterized. Randomness from seeded CPU generators.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
import torch

TAU_B = 0.15          # min oracle-over-open-loop id-rate headroom to be non-substitutable
DEFAULT_T = 8         # episode budget (measurement steps)
DEFAULT_E = 400       # episodes


@dataclass
class EpisodeSpec:
    name: str
    sample: Callable      # (rng, E, T, device, dtype) -> dict(eta[E,T], amp[E,T], eta0[E])
    action_coords: np.ndarray
    sigma_res: float      # localized resolve-gain width (action window half-power)
    survey_sigma: float   # survey localization noise on eta0
    tau_id: float         # cumulative-gain identification threshold
    dynamics: str         # 'static' | 'transient' (documentation)


# ---------------------------------------------------------------------------
# resolve-gain decision model
# ---------------------------------------------------------------------------

def _gain(a, eta, amp, sigma_res):
    """Localized resolve gain: peaks when action a sits on the landmark eta.
    a, eta, amp broadcast to [E,T]. Returns [E,T]."""
    return amp * torch.exp(-0.5 * ((a - eta) / sigma_res) ** 2)


def _snap(coords_t, x):
    """Snap continuous target x[...] to nearest action-grid coord."""
    d = (x.unsqueeze(-1) - coords_t) ** 2         # [..., G]
    return coords_t[d.argmin(dim=-1)]


def _id_rate(cum_gain, tau_id):
    return float((cum_gain >= tau_id).float().mean())


def run_probe(spec: EpisodeSpec, rng, *, E=DEFAULT_E, T=DEFAULT_T,
              device="cpu", dtype=torch.float64):
    dev = device if isinstance(device, torch.device) else torch.device(device)
    coords = torch.as_tensor(spec.action_coords, device=dev, dtype=dtype)
    ep = spec.sample(rng, E, T, dev, dtype)
    eta, amp, eta0 = ep["eta"], ep["amp"], ep["eta0"]          # [E,T],[E,T],[E]
    tsteps = torch.arange(T, device=dev, dtype=dtype)

    # --- oracle: measure at nearest grid coord to the CURRENT landmark each step ---
    a_oracle = _snap(coords, eta)                              # [E,T]
    g_oracle = _gain(a_oracle, eta, amp, spec.sigma_res).sum(dim=1)

    # --- survey-then-park: step0 localizes eta0 (noisy), park there for t>=1 ---
    survey_noise = torch.as_tensor(
        rng.normal(0.0, spec.survey_sigma, size=E), device=dev, dtype=dtype)
    eta0_hat = _snap(coords, eta0 + survey_noise)              # [E]
    a_park = eta0_hat.unsqueeze(1).expand(E, T)
    g_park = _gain(a_park, eta, amp, spec.sigma_res).sum(dim=1)

    # --- best fixed open-loop: single grid action, chosen to maximize id-rate ---
    best_fixed_id, best_fixed_coord = -1.0, None
    for c in coords:
        a_fix = c.expand(E, T)
        g_fix = _gain(a_fix, eta, amp, spec.sigma_res).sum(dim=1)
        idr = _id_rate(g_fix, spec.tau_id)
        if idr > best_fixed_id:
            best_fixed_id, best_fixed_coord = idr, float(c)

    id_oracle = _id_rate(g_oracle, spec.tau_id)
    id_park = _id_rate(g_park, spec.tau_id)
    id_best_ol = max(id_park, best_fixed_id)
    headroom = id_oracle - id_best_ol
    return dict(
        dynamics=spec.dynamics, T=T, E=E, tau_id=spec.tau_id, tau_B=TAU_B,
        id_oracle=id_oracle, id_survey_park=id_park, id_best_fixed=best_fixed_id,
        best_fixed_coord=best_fixed_coord, id_best_open_loop=id_best_ol,
        headroom=headroom, non_substitutable=bool(headroom >= TAU_B),
        verdict=("NON_SUBSTITUTABLE" if headroom >= TAU_B else "SUBSTITUTABLE"))


# ---------------------------------------------------------------------------
# per-assay within-episode dynamics
# ---------------------------------------------------------------------------

import mrad.scenarios.saxs_transient as pp
_GRID = np.linspace(pp.QC_LO, pp.QC_HI, 24)
_SPACING = (pp.QC_HI - pp.QC_LO) / 24.0
_SIG = 1.5 * _SPACING            # resolve width ~1.5 grid cells
_SURVEY = 0.3 * _SIG             # survey localizes to <1/3 of a resolve width
FF_MIN = 4.493409


def _dose_limited_sample(rng, E, T, dev, dtype):
    """TRANSIENT: peak location drifts at a per-episode STOCHASTIC rate (dose budget
    forbids re-surveying). Must be tracked online; survey-then-park at eta0 fails."""
    eta0 = rng.uniform(pp.QC_LO + 0.002, 0.030, size=E)
    v = rng.uniform(0.6, 1.4, size=E) * _SPACING     # per-step drift, 0.6-1.4 cells
    t = np.arange(T)[None, :]
    eta = eta0[:, None] + v[:, None] * t             # [E,T] drifts up
    eta = np.clip(eta, pp.QC_LO, pp.QC_HI)
    amp = np.ones((E, T))
    return dict(eta=torch.as_tensor(eta, device=dev, dtype=dtype),
                amp=torch.as_tensor(amp, device=dev, dtype=dtype),
                eta0=torch.as_tensor(eta0, device=dev, dtype=dtype))


def _accumulation_sample(rng, E, T, dev, dtype):
    """STATIC location: the peak grows in AMPLITUDE at a FIXED q* (signal accumulates
    in place). A single survey localizes q*; parking there captures everything."""
    eta0 = rng.uniform(pp.QC_LO + 0.002, pp.QC_HI - 0.002, size=E)
    eta = np.repeat(eta0[:, None], T, axis=1)
    amp = (0.5 + 0.5 * np.arange(T)[None, :] / max(T - 1, 1)) * np.ones((E, 1))  # grows
    return dict(eta=torch.as_tensor(eta, device=dev, dtype=dtype),
                amp=torch.as_tensor(amp, device=dev, dtype=dtype),
                eta0=torch.as_tensor(eta0, device=dev, dtype=dtype))


def _distractor_sample(rng, E, T, dev, dtype):
    """STATIC: R is fixed within an episode, so eta=4.49/R is static; survey-then-park
    suffices. (R drawn from the survey-indistinguishable/resolvable accepted range,
    matching the Stage-A assay R in [25,55].)"""
    R = rng.uniform(25.0, 55.0, size=E)
    eta0 = FF_MIN / R
    eta = np.repeat(eta0[:, None], T, axis=1)
    amp = np.ones((E, T))
    return dict(eta=torch.as_tensor(eta, device=dev, dtype=dtype),
                amp=torch.as_tensor(amp, device=dev, dtype=dtype),
                eta0=torch.as_tensor(eta0, device=dev, dtype=dtype))


# ff-min distractor landmark lives on a DIFFERENT grid (4.49/R for R in [25,55])
_FF_GRID = np.linspace(FF_MIN / 55.0, FF_MIN / 25.0, 24)
_FF_SPACING = (_FF_GRID[-1] - _FF_GRID[0]) / 24.0

STAGE_B_SPECS = {
    "dose_limited_transient": lambda: EpisodeSpec(
        "dose_limited_transient", _dose_limited_sample, _GRID, _SIG, _SURVEY,
        tau_id=0.6 * DEFAULT_T, dynamics="transient"),
    "hidden_qstar_accumulation": lambda: EpisodeSpec(
        "hidden_qstar_accumulation", _accumulation_sample, _GRID, _SIG, _SURVEY,
        tau_id=0.6 * DEFAULT_T, dynamics="static"),
    "distractor_ffmin": lambda: EpisodeSpec(
        "distractor_ffmin", _distractor_sample, _FF_GRID, 1.5 * _FF_SPACING,
        0.3 * 1.5 * _FF_SPACING, tau_id=0.6 * DEFAULT_T, dynamics="static"),
}


def stage_b(assay_name, seed=0, smoke=False, device="cpu", dtype=torch.float64):
    if assay_name not in STAGE_B_SPECS:
        return None
    spec = STAGE_B_SPECS[assay_name]()
    rng = np.random.default_rng(seed + 777)
    E = 40 if smoke else DEFAULT_E
    return run_probe(spec, rng, E=E, device=device, dtype=dtype)
