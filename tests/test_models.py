"""End-to-end smoke test for Phase-C0 backbones.

Doesn't check learning — checks that:
  1. NPE + ensemble forward without shape errors on a synthetic history.
  2. log_posterior_on_pool returns finite values.
  3. ModelBelief plugs into oracle.compute_interface unchanged.
  4. Temperature affects the class-log-probs monotonically.
"""
from __future__ import annotations

import torch

from idcoh import actions as A
from idcoh import forward, latent, oracle
from idcoh.model_belief import ModelBelief
from idcoh.models import DeepEnsembleGaussian, NPEGaussian


def test_npe_forward_and_log_posterior_on_pool():
    torch.manual_seed(0)
    dev = torch.device("cpu"); dt = torch.float32
    y_dim = 64
    model = NPEGaussian(y_dim=y_dim, hidden=32, device=dev, dtype=dt).to(dt)
    # fake history of 3 steps
    B = 1; T = 3
    act = torch.randn(B, T, 4, dtype=dt)
    ys = torch.randn(B, T, y_dim, dtype=dt)
    lengths = torch.tensor([T])
    gen = torch.Generator("cpu").manual_seed(0)
    pool = {m: latent.sample(m, 200, gen, dev, dt) for m in latent.MODEL_CLASSES}
    lps = model.log_posterior_on_pool(pool, act, ys, lengths, T - 1)
    for m in latent.MODEL_CLASSES:
        assert torch.isfinite(lps[m]).all()
        assert lps[m].numel() == 200


def test_ensemble_forward():
    dev = torch.device("cpu"); dt = torch.float32
    y_dim = 64
    ens = DeepEnsembleGaussian.build(y_dim=y_dim, hidden=32, n_members=3,
                                     base_seed=0, device=dev, dtype=dt).to(dt)
    B = 1; T = 4
    act = torch.randn(B, T, 4, dtype=dt)
    ys = torch.randn(B, T, y_dim, dtype=dt)
    lengths = torch.tensor([T])
    gen = torch.Generator("cpu").manual_seed(0)
    pool = {m: latent.sample(m, 100, gen, dev, dt) for m in latent.MODEL_CLASSES}
    lps = ens.log_posterior_on_pool(pool, act, ys, lengths, T - 1)
    for m in latent.MODEL_CLASSES:
        assert torch.isfinite(lps[m]).all()
    ens_var = ens.ensemble_variance(act, ys, lengths, T - 1)
    assert ens_var >= 0.0


def test_model_belief_plugs_into_oracle_interface():
    """Canonical extraction: I[b_hat] via the same oracle.compute_interface path."""
    forward.set_backend("analytic")
    dev = torch.device("cpu"); dt = torch.float32
    y_dim = 64
    model = NPEGaussian(y_dim=y_dim, hidden=32, device=dev, dtype=dt).to(dt)
    gen = torch.Generator("cpu").manual_seed(0)
    bel = ModelBelief.from_prior_with_model(200, gen, dev, dt, model, y_dim)
    actions = A.default_action_grid(n_q=y_dim)
    iface = oracle.compute_interface(bel, actions, tau_n_sigma=3.0, min_consistent=20)
    # descriptor is finite; witness spans a non-degenerate pair
    s = iface.descriptor()
    assert torch.isfinite(s).all()
    assert iface.rho > 0.0
    assert iface.kappa.numel() == len(actions)


def test_temperature_affects_class_probs():
    dev = torch.device("cpu"); dt = torch.float32
    model = NPEGaussian(y_dim=32, hidden=16, device=dev, dtype=dt).to(dt)
    B = 2; T = 3
    act = torch.randn(B, T, 4, dtype=dt)
    ys = torch.randn(B, T, 32, dtype=dt)
    lengths = torch.tensor([T, T])
    model.temperature.data.fill_(1.0)
    lp1 = model.class_log_probs(act, ys, lengths, T - 1)
    model.temperature.data.fill_(2.0)
    lp2 = model.class_log_probs(act, ys, lengths, T - 1)
    # higher T -> more uniform (entropy goes up)
    ent1 = -(lp1.exp() * lp1).sum(dim=-1).mean()
    ent2 = -(lp2.exp() * lp2).sum(dim=-1).mean()
    assert ent2 >= ent1 - 1e-6
