"""Physics-correctness tests for the torch forward (validates the sasmodels
fallback against known analytic limits: sphere zeros, Guinier, noise scaling)."""
import math

import torch

from idcoh import forward
from idcoh.actions import Action

DT = torch.float64
DEV = torch.device("cpu")


def _uniform_sphere_theta(R, sld=4.0):
    # core-shell with equal core/shell SLD == uniform sphere of radius R
    return torch.tensor([[R - 0.001, 0.001, sld, sld, 0.02, 0.0]], dtype=DT)


def test_sphere_first_zero():
    R = 100.0
    theta = _uniform_sphere_theta(R)
    a = Action(contrast_sld=0.0, q_lo=0.02, q_hi=0.08, n_q=2000, counting_time=100.0)
    I = forward.intensity("core_shell_sphere", theta, a, device=DEV, dtype=DT,
                          resolution=0.0, background=torch.zeros(1, dtype=DT))[0]
    q = a.q_grid(device=DEV, dtype=DT)
    qmin = q[torch.argmin(I)].item()
    # first minimum of the sphere form factor at qR ~ 4.4934
    assert abs(qmin * R - 4.4934) < 0.15, (qmin * R)


def test_guinier_slope():
    R = 60.0
    theta = _uniform_sphere_theta(R)
    a = Action(contrast_sld=0.0, q_lo=1e-4, q_hi=8e-3, n_q=400, counting_time=100.0)
    q = a.q_grid(device=DEV, dtype=DT)
    I = forward.intensity("core_shell_sphere", theta, a, device=DEV, dtype=DT,
                          resolution=0.0, background=torch.zeros(1, dtype=DT))[0]
    # ln I ~ ln I0 - Rg^2/3 q^2 ; fit slope vs q^2
    x = (q ** 2)
    y = torch.log(I)
    mask = q < 1.0 / R  # Guinier region qRg < 1
    A = torch.stack([x[mask], torch.ones_like(x[mask])], dim=1)
    sol = torch.linalg.lstsq(A, y[mask]).solution
    rg2 = -3.0 * sol[0].item()
    rg_expected = math.sqrt(3.0 / 5.0) * R
    assert abs(math.sqrt(rg2) - rg_expected) / rg_expected < 0.05, (math.sqrt(rg2), rg_expected)


def test_noise_decreases_with_counting_time():
    theta = _uniform_sphere_theta(80.0)
    a_short = Action(0.0, 1e-2, 1e-1, 64, counting_time=10.0)
    a_long = Action(0.0, 1e-2, 1e-1, 64, counting_time=1000.0)
    I_s = forward.intensity("core_shell_sphere", theta, a_short, device=DEV, dtype=DT)[0]
    I_l = forward.intensity("core_shell_sphere", theta, a_long, device=DEV, dtype=DT)[0]
    v_s = forward.noise_cov(I_s, a_short)
    v_l = forward.noise_cov(I_l, a_long)
    assert (v_l.mean() < v_s.mean())


def test_batch_matches_rows():
    from idcoh import latent
    g = torch.Generator().manual_seed(1)
    theta = latent.sample("polydisperse_sphere", 8, g, DEV, DT)
    a = Action(0.0, 5e-3, 3e-1, 64, counting_time=100.0)
    I_batch = forward.intensity("polydisperse_sphere", theta, a, device=DEV, dtype=DT)
    for k in range(8):
        I_k = forward.intensity("polydisperse_sphere", theta[k:k+1], a, device=DEV, dtype=DT)
        assert torch.allclose(I_batch[k], I_k[0], atol=1e-8)
