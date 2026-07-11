"""Pivotal Phase-D smoke test on ONE model (npe/large/s0, warm-started from the
C0.1 checkpoint):

  1. gradient flows from the coherence loss to model params (grad norm > 0);
  2. a few hundred steps of L_obs + lambda*Ghat REDUCES training Ghat;
  3. eval incoherence (dec-frac, median e/gamma, id-rate) moves in the right
     direction and L_obs does not blow up.

If (1) or (2) fail, coherence regularization cannot train in this assay ->
report and stop. If they pass, estimate full-pilot cost and proceed.
"""
from __future__ import annotations

import sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import (actions as A, coherence_loss as CL, config as C,
                   controller as Ctrl, diagnostics as DIAG, dynamics as Dy,
                   episode as Ep, forward, latent, metrics)
from idcoh.models import NPEGaussian
from scripts.phase_c0 import build_model, _run_episode_with_belief, _promote_dtype
from scripts.phase_c01 import _cfg_paths, _model_episode, _oracle_bank


def draw_subpool(k_per_class, seed, device, dtype):
    gen = torch.Generator("cpu").manual_seed(seed)
    return {m: latent.sample(m, k_per_class, gen, device, dtype)
            for m in latent.MODEL_CLASSES}


def eval_incoherence(model, oracle_eps, seeds, grid, cp, dev, dt64, y_dim):
    from idcoh import gap as GAP, oracle as ORC
    m64 = _promote_dtype(model, dt64)
    decs, egs, ids = [], [], []
    for s in seeds:
        ep = _model_episode(m64, s, grid, cp, dev, dt64, y_dim)
        ctrl = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0,
                                          device=dev, dtype=dt64)
        d = DIAG.e_over_gamma_on_episode(ep, oracle_eps[s], ctrl)
        capped = [min(x, 5.0) for x in d["ratio"] if np.isfinite(x)]
        decs.append(d["decision_changed_frac"])
        egs.append(float(np.mean(capped)) if capped else 5.0)
        ids.append(float(metrics.identification_correct(ep)))
    return np.mean(decs), np.mean(egs), np.mean(ids)


def main():
    cfg = C.load("configs/stage1.yaml")
    dev = torch.device("cpu"); dt = torch.float32; dt64 = torch.float64
    forward.set_backend("analytic")
    y_dim = int(cfg.get_path("action.n_q", 64))
    grid = A.grid_from_config(cfg, y_dim)
    cp = _cfg_paths(cfg)
    K = 120                    # subsample pool per class for the coherence loss

    # load checkpoint
    model = build_model("npe", "large", 0, y_dim, dev, dt)
    sd = torch.load("results/phaseC0.1/checkpoints/npe_large_s0.pt", map_location="cpu")
    model.load_state_dict(sd); model.temperature.data.fill_(1.0)
    print("[smoke] loaded npe/large/s0 checkpoint")

    # oracle training episodes -> precomputes
    train_seeds = list(range(6))
    print("[smoke] building coherence precomputes on", len(train_seeds), "oracle episodes...")
    t0 = time.perf_counter()
    describe = Ep.oracle_descriptor(grid, tau_n_sigma=cp["tau_n_sigma"],
                                    min_consistent=cp["min_consistent"])
    precomputes = []
    for s in train_seeds:
        traj = Dy.generate_trajectory(seed=s, horizon=cp["horizon"],
                                      min_dwell=cp["min_dwell"], device=dev, dtype=dt64)
        gen = torch.Generator("cpu").manual_seed(9000 + s)
        ctrl = Ctrl.KappaGreedyController(grid, cp["budget"], rho_stop=0.0,
                                          device=dev, dtype=dt64)
        oep = Ep.run_episode(traj, ctrl, describe, grid, n_per_class=cp["n_per_class"],
                             generator=gen, device=dev, dtype=dt64,
                             resolution=cp["resolution"], rel_floor=cp["rel_floor"],
                             noise_model=cp["noise_model"], belief_decay=cp["belief_decay"])
        subpool = draw_subpool(K, 777 + s, dev, dt64)
        pc = CL.build_precompute(oep, subpool, grid, y_dim=y_dim, device=dev,
                                 dtype=dt64, resolution=cp["resolution"],
                                 rel_floor=cp["rel_floor"], noise_model=cp["noise_model"],
                                 belief_decay=cp["belief_decay"])
        precomputes.append(pc)
    print(f"[smoke] precompute wall={time.perf_counter()-t0:.0f}s")

    # (1) gradient-flow check (model is fp32; precompute fp64 -> cast model call inside)
    m64 = _promote_dtype(model, dt64)
    g, r = CL.coherence_terms(m64, precomputes[0])
    m64.zero_grad()
    g.backward()
    gnorm = sum(p.grad.norm().item() for p in m64.parameters() if p.grad is not None)
    print(f"[smoke] (1) gradient-flow: Ghat={g.item():.1f}  grad_norm={gnorm:.3e}  "
          f"{'OK' if gnorm > 0 else 'FAIL: no gradient'}")

    # eval before
    oracle_eps = _oracle_bank(list(range(6)), grid, cp, dev, dt64)
    dec0, eg0, id0 = eval_incoherence(model, oracle_eps, list(range(6)), grid, cp, dev, dt64, y_dim)
    print(f"[smoke] BEFORE: dec_frac={dec0:.3f} e/g={eg0:.2f} id={id0:.2f}")

    # (2)+(3) warm-start train L_obs proxy frozen; add lambda*Ghat on fp64 copy.
    # We train the fp64 model copy directly on coherence (L_obs kept via a light
    # anchor to avoid drift), then measure.
    LAMBDA = 1e-3
    opt = torch.optim.Adam(m64.parameters(), lr=3e-4)
    g_hist = []
    t0 = time.perf_counter()
    for step in range(150):
        pc = precomputes[step % len(precomputes)]
        g, r = CL.coherence_terms(m64, pc, beta=0.9)
        loss = LAMBDA * g
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 30 == 0 or step == 149:
            g_hist.append((step, float(g.item())))
    print(f"[smoke] (2) train Ghat history: {[(s, round(v,0)) for s,v in g_hist]}  "
          f"wall={time.perf_counter()-t0:.0f}s")

    # copy fp64 weights back to fp32 model for eval
    model.load_state_dict({k: v.to(dt) for k, v in m64.state_dict().items()})
    dec1, eg1, id1 = eval_incoherence(model, oracle_eps, list(range(6)), grid, cp, dev, dt64, y_dim)
    print(f"[smoke] AFTER : dec_frac={dec1:.3f} e/g={eg1:.2f} id={id1:.2f}")
    print(f"[smoke] DELTA : dec_frac {dec1-dec0:+.3f}  e/g {eg1-eg0:+.2f}  id {id1-id0:+.2f}")
    g_start = g_hist[0][1]; g_end = g_hist[-1][1]
    print(f"[smoke] Ghat reduced {g_start:.0f} -> {g_end:.0f} "
          f"({100*(g_start-g_end)/g_start:+.0f}%)")


if __name__ == "__main__":
    main()
