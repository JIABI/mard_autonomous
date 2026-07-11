"""THE load-bearing test for the whole harness (spec Phase B).

Assert that the core-shell-vs-polydisperse-sphere degeneracy is REAL:
  * CONFUSABLE under a low-q Guinier-region action (Rg is all you see there,
    so a polydisperse sphere with matched Rg fits nearly as well as the truth);
  * SEPARABLE under a contrast-matched mid-q action (matching the shell SLD
    "matches out" the shell -> core-shell reveals only the core's oscillation
    at q ~ 4.49/R_core, while the polydisperse sphere shows a very different
    form factor -> chi^2/dof >> 1 for the wrong class).

If this test cannot be made to pass, the trap phenomenon we're studying does
not exist in this problem and the harness must not be built on top. The test
also fixes the numeric ground truth for the "confusable_action" /
"separable_action" that Phase B's dynamics/simulator lean on.
"""
from __future__ import annotations

import math

import torch

from idcoh import fit, forward, latent
from idcoh.actions import Action

DEV = torch.device("cpu")
DT = torch.float64

# --- The frozen scenario used by the degeneracy assertion --------------------
# True latent: a core-shell sphere with a well-defined shell contrast.
# Rg = sqrt(3/5) * (r_core + t_shell) = sqrt(3/5) * 80 ~ 62 A.
Z_CS = torch.tensor([[60.0, 20.0, 4.0, 1.0, 0.02, 0.1]], dtype=DT)
#                    r_core  t_shl sldC sldS  vf   bkg

# Actions:
#  a_conf: low-q Guinier region, no contrast match -> confusable pair exists.
A_CONF = Action(contrast_sld=0.0, q_lo=3e-3, q_hi=3e-2, n_q=64, counting_time=1000.0)
#  a_sep: shell-matching solvent (sld_solvent == sld_shell == 1.0), mid-q where
#         the CORE's form-factor oscillation lives (first zero at q ~ 4.49/60
#         ~ 7.5e-2 A^-1) -> separable.
A_SEP = Action(contrast_sld=1.0, q_lo=1e-2, q_hi=2e-1, n_q=64, counting_time=1000.0)


def _best_chi2_over_class(y: torch.Tensor, action: Action, model: str,
                          n_pool: int, seed: int) -> float:
    """Best chi^2 achievable by `model` on observation `y` under `action` —
    pool prescan + Adam refinement so we measure the true best fit, not
    just the closest of a finite-density pool draw."""
    forward.set_backend("analytic")
    chi2, _ = fit.best_chi2_fit(model, [(action, y)], device=DEV, dtype=DT,
                                n_pool=n_pool, n_starts=16, n_iters=250,
                                seed=seed)
    return chi2


def _observation(z_true: torch.Tensor, action: Action, seed: int) -> torch.Tensor:
    return _observation_of(z_true, "core_shell_sphere", action, seed)


def _observation_of(z_true: torch.Tensor, model: str, action: Action,
                    seed: int) -> torch.Tensor:
    forward.set_backend("analytic")
    gen = torch.Generator(device="cpu").manual_seed(seed)
    I_true = forward.intensity(model, z_true, action, device=DEV, dtype=DT)[0]
    return forward.add_noise(I_true, action, gen)


def test_confusable_action_admits_wrong_class():
    """Under A_CONF (low-q Guinier), a polydisperse sphere fits within noise."""
    y = _observation(Z_CS, A_CONF, seed=101)
    dof = A_CONF.n_q
    # Right class must fit (sanity check on the noise model / pool coverage).
    chi2_right = _best_chi2_over_class(y, A_CONF, "core_shell_sphere",
                                       n_pool=8000, seed=202)
    # Wrong class must ALSO fit -> confusable.
    chi2_wrong = _best_chi2_over_class(y, A_CONF, "polydisperse_sphere",
                                       n_pool=8000, seed=303)
    assert chi2_right / dof < 3.0, f"right-class fit poor: chi2/dof={chi2_right/dof:.2f}"
    assert chi2_wrong / dof < 3.0, \
        f"CONFUSABILITY FAILED: wrong-class chi2/dof={chi2_wrong/dof:.2f}"


def test_separable_action_rejects_wrong_class():
    """Under A_SEP (shell-matched, mid-q), a polydisperse sphere CANNOT fit."""
    y = _observation(Z_CS, A_SEP, seed=101)
    dof = A_SEP.n_q
    chi2_right = _best_chi2_over_class(y, A_SEP, "core_shell_sphere",
                                       n_pool=8000, seed=202)
    chi2_wrong = _best_chi2_over_class(y, A_SEP, "polydisperse_sphere",
                                       n_pool=8000, seed=303)
    assert chi2_right / dof < 5.0, f"right-class fit poor: chi2/dof={chi2_right/dof:.2f}"
    # The whole point of a separable action: wrong class much worse than dof.
    assert chi2_wrong / dof > 5.0, \
        f"SEPARABILITY FAILED: wrong-class chi2/dof={chi2_wrong/dof:.2f} (want >> 1)"


def test_radius_polydispersity_tradeoff_is_confusable():
    """A well-known scattering degeneracy: within the polydisperse-sphere
    class itself, at low q there is a (r_mean, pd) trade-off — different
    (r, pd) pairs share the same low-q intensity because Guinier only sees
    Rg^2 = <r^4>/<r^2> * 3/5. This is a *within-class* degeneracy the
    controller must be able to break; here we assert that at least one
    (r', pd') != (r, pd) fits data from (r, pd) as well as truth."""
    r_ref = 80.0
    pd_ref = 0.20
    z_ref = torch.tensor([[r_ref, pd_ref, 3.4, 0.02, 0.1]], dtype=DT)
    # Low-q window: pure Guinier -> confusable within polydisperse class.
    a_lowq = Action(contrast_sld=0.0, q_lo=3e-3, q_hi=2.5e-2, n_q=64,
                    counting_time=1000.0)
    y = _observation_of(z_ref, "polydisperse_sphere", a_lowq, seed=505)

    # Fit polydisperse class -> best chi2 (should be ~ dof).
    chi2_truth, theta_hat = fit.best_chi2_fit(
        "polydisperse_sphere", [(a_lowq, y)], device=DEV, dtype=DT,
        n_pool=6000, n_starts=16, n_iters=250, seed=707)
    dof = a_lowq.n_q
    assert chi2_truth / dof < 3.0, f"truth fits poorly: chi2/dof={chi2_truth/dof:.2f}"

    # Assert an alternative (r', pd') != (r, pd) also fits within noise.
    r_hat = float(theta_hat[0]); pd_hat = float(theta_hat[1])
    # It should NOT have collapsed to (r_ref, pd_ref) exactly — Guinier degeneracy
    # gives a family of solutions; the fit lands somewhere on that family.
    param_moved = (abs(r_hat - r_ref) > 2.0) or (abs(pd_hat - pd_ref) > 0.02)
    assert param_moved, ("trade-off degeneracy not exercised: fit landed exactly "
                         f"at truth (r,pd)=({r_hat:.1f},{pd_hat:.3f})")


def test_separable_beats_confusable_by_a_wide_margin():
    """The gap between wrong-class fit in the two regimes must be large,
    not just barely on either side of a threshold — otherwise the phenomenon
    we're trying to measure is noise, not signal."""
    y_c = _observation(Z_CS, A_CONF, seed=101)
    y_s = _observation(Z_CS, A_SEP, seed=101)
    c_wrong = _best_chi2_over_class(y_c, A_CONF, "polydisperse_sphere", 8000, 303) / A_CONF.n_q
    s_wrong = _best_chi2_over_class(y_s, A_SEP, "polydisperse_sphere", 8000, 303) / A_SEP.n_q
    assert s_wrong / max(c_wrong, 1e-6) > 5.0, \
        f"insufficient contrast: sep/conf ratio = {s_wrong/c_wrong:.2f}"
