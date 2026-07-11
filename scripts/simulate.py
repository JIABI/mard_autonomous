"""Phase-B smoke test: one closed-loop rollout with the oracle descriptor.

Prints trajectory summary, per-step decisions, remaining budget, and posterior
mode class at the end. This is the runnable proof that dynamics + controller +
belief + oracle interface fit together.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import actions as A
from idcoh import belief as B
from idcoh import config as C
from idcoh import controller as Ctrl
from idcoh import device as D
from idcoh import dynamics as Dy
from idcoh import episode as Ep
from idcoh import forward, latent, metrics


def run_simulate(config_path: str = "configs/stage1.yaml", seed: int | None = None,
                 controller: str = "kappa_greedy", verbose: bool = False) -> None:
    cfg = C.load(config_path)
    dev = D.select_device(cfg.get_path("device.prefer", "auto"))
    dt = D.default_dtype(dev, want_float64=cfg.get_path("device.float64", True))
    forward.set_backend(cfg.get_path("forward.backend", "analytic"))
    seed = int(seed if seed is not None else cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    action_grid = A.default_action_grid(n_q=int(cfg.get_path("action.n_q", 64)))
    horizon = int(cfg.get_path("dynamics.horizon", 24))
    min_dwell = int(cfg.get_path("dynamics.min_dwell", 4))
    budget = float(cfg.get_path("dynamics.budget", 4000.0))
    resolution = float(cfg.get_path("forward.resolution", 0.05))
    rel_floor = float(cfg.get_path("noise.rel_floor", 0.02))
    noise_model = cfg.get_path("noise.model", "poisson_gaussian")
    n_per_class = int(cfg.get_path("belief.n_per_class", 500))
    tau_n_sigma = float(cfg.get_path("oracle.tau_n_sigma", 3.0))
    rho_stop = float(cfg.get_path("controller.rho_stop", 0.0))
    belief_decay = float(cfg.get_path("belief.decay", 0.9))

    traj = Dy.generate_trajectory(seed=seed, horizon=horizon, min_dwell=min_dwell,
                                  device=dev, dtype=dt)

    if controller == "kappa_greedy":
        ctrl = Ctrl.KappaGreedyController(action_grid, budget, rho_stop=rho_stop,
                                          device=dev, dtype=dt)
    elif controller == "uniform":
        ctrl = Ctrl.UniformController(action_grid, budget, rho_stop=rho_stop)
    else:
        raise SystemExit(f"unknown controller {controller!r}")
    describe = Ep.oracle_descriptor(action_grid, tau_n_sigma=tau_n_sigma)

    print(f"[simulate] seed={seed} controller={controller} device={dev.type} "
          f"dtype={dt} H={horizon} t*={traj.t_transition} "
          f"{traj.initial_class} -> {traj.final_class}")

    rollout = Ep.run_episode(
        traj, ctrl, describe, action_grid, n_per_class=n_per_class,
        generator=gen, device=dev, dtype=dt, resolution=resolution,
        rel_floor=rel_floor, noise_model=noise_model, belief_decay=belief_decay,
    )

    if verbose:
        for s in rollout.steps:
            a = s.decision.action
            print(f"  t={s.t:2d}  class={s.true_class[:12]:12s}  "
                  f"a_idx={s.decision.action_index:2d}  gamma={s.decision.margin:6.2f}  "
                  f"cost={a.cost():5.1f}  rem={s.remaining_budget:7.1f}  "
                  f"mode={s.posterior_mode_class[:6]}")

    summ = metrics.summarize(rollout)
    print(f"[simulate] steps={summ.steps}/{horizon}  budget={summ.budget_used:.1f}/{budget}  "
          f"trunc={summ.truncated} stop={summ.stopped} identified={summ.identified} "
          f"btid={summ.budget_to_id} missed_transition={summ.missed_transition} "
          f"false_lock_in={summ.false_lock_in}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--controller", choices=("kappa_greedy", "uniform"),
                    default="kappa_greedy")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    run_simulate(args.config, args.seed, args.controller, args.verbose)
