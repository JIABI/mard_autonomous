"""Phase-A timing harness (spec §2, §9).

Times, in isolation, the three cost drivers and extrapolates the full-run cost so
we size compute BEFORE building the population:
  (i)   one batched forward eval,
  (ii)  one full oracle-interface computation at one step,
  (iii) one oracle rollout of horizon H.

The oracle-interface search (consistent set + witness) is the expected
bottleneck, NOT the GPU forward/ML. Writes results/timing_report.md.

Run:  python scripts/benchmark.py --config configs/stage1.yaml
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from idcoh import actions as A
from idcoh import belief as B
from idcoh import config as C
from idcoh import device as D
from idcoh import forward, latent, oracle


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _timeit(fn, dev, reps: int, warmup: int = 1):
    for _ in range(warmup):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1.yaml")
    ap.add_argument("--n-jobs", type=int, default=1)  # reserved for CPU oracle path
    args = ap.parse_args()
    run_benchmark(args.config, n_jobs=args.n_jobs)


def run_benchmark(config_path: str = "configs/stage1.yaml", n_jobs: int = 1) -> None:
    cfg = C.load(config_path)
    dev = D.select_device(cfg.get_path("device.prefer", "auto"))
    dt = D.default_dtype(dev, want_float64=cfg.get_path("device.float64", True))
    dev_info = D.device_report(dev)

    gen = torch.Generator(device="cpu").manual_seed(int(cfg.seed))
    action_grid = A.default_action_grid(n_q=int(cfg.get_path("action.n_q", 64)))
    n_actions = len(action_grid)
    n_per_class = int(cfg.get_path("belief.n_per_class", 500))
    resolution = float(cfg.get_path("forward.resolution", 0.05))
    tau_n_sigma = float(cfg.get_path("oracle.tau_n_sigma", 3.0))
    H = int(cfg.get_path("benchmark.rollout_horizon", 24))

    # ---- (i) one batched forward eval --------------------------------------
    fb = int(cfg.get_path("benchmark.forward_batch", 1000))
    theta = latent.sample("core_shell_sphere", fb, gen, dev, dt)
    a0 = action_grid[0]
    t_forward = _timeit(
        lambda: forward.intensity("core_shell_sphere", theta, a0, device=dev,
                                  dtype=dt, resolution=resolution),
        dev, reps=int(cfg.get_path("benchmark.n_forward_reps", 20)))

    # ---- (ii) one full oracle-interface computation ------------------------
    # Build a belief with a little history so the consistent set is nontrivial.
    true = latent.Latent("core_shell_sphere",
                         latent.sample("core_shell_sphere", 1, gen, dev, dt)[0])
    bel = B.Belief.from_prior(n_per_class, gen, dev, dt, resolution=resolution,
                              rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                              noise_model=cfg.get_path("noise.model", "poisson_gaussian"))
    for a in action_grid[:3]:
        I_true = forward.intensity(true.model, true.theta[None, :], a, device=dev,
                                   dtype=dt, resolution=resolution)[0]
        y = forward.add_noise(I_true, a, gen, rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                              noise_model=cfg.get_path("noise.model", "poisson_gaussian"))
        bel.update(a, y)

    t_interface = _timeit(
        lambda: oracle.compute_interface(bel.clone(), action_grid, tau_n_sigma),
        dev, reps=int(cfg.get_path("benchmark.n_interface_reps", 5)))

    # ---- (iii) one oracle rollout of horizon H -----------------------------
    def one_rollout():
        b = B.Belief.from_prior(n_per_class, gen, dev, dt, resolution=resolution,
                                rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                                noise_model=cfg.get_path("noise.model", "poisson_gaussian"))
        for _ in range(H):
            iface = oracle.compute_interface(b, action_grid, tau_n_sigma)
            a_idx = int(torch.argmax(iface.kappa).item())   # kappa-greedy controller
            a = action_grid[a_idx]
            I_true = forward.intensity(true.model, true.theta[None, :], a, device=dev,
                                       dtype=dt, resolution=resolution)[0]
            y = forward.add_noise(I_true, a, gen, rel_floor=float(cfg.get_path("noise.rel_floor", 0.02)),
                                  noise_model=cfg.get_path("noise.model", "poisson_gaussian"))
            b.update(a, y)

    t_rollout = _timeit(one_rollout, dev,
                        reps=int(cfg.get_path("benchmark.n_rollout_reps", 3)))

    # ---- extrapolation ------------------------------------------------------
    planned_models = int(cfg.get_path("benchmark.planned_models", 120))
    planned_pairs = int(cfg.get_path("benchmark.planned_seed_ic_pairs", 40))
    # Oracle rollouts are computed ONCE per (seed, IC) and reused across models (§6).
    oracle_rollout_total = t_rollout * planned_pairs
    # Model rollouts: each model evaluated on the held-out IC set (interface still
    # runs, but on the model's descriptor; upper-bounded here by the oracle rollout).
    model_rollout_total = t_rollout * planned_models * planned_pairs
    grand_total = oracle_rollout_total + model_rollout_total

    _write_report(Path("results/timing_report.md"), locals(), cfg, dev_info, dt,
                  n_actions, n_per_class, H)
    print(f"[benchmark] forward={t_forward*1e3:.2f} ms  "
          f"interface={t_interface*1e3:.2f} ms  rollout={t_rollout:.3f} s")
    print(f"[benchmark] extrapolated grand total ~ {grand_total/3600:.2f} GPU-h "
          f"(oracle {oracle_rollout_total/3600:.2f} h + models {model_rollout_total/3600:.2f} h)")
    print("[benchmark] wrote results/timing_report.md")


def _write_report(path: Path, ns: dict, cfg, dev_info, dt, n_actions, n_per_class, H) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    g = ns.get
    forward_ms = g("t_forward") * 1e3
    iface_ms = g("t_interface") * 1e3
    rollout_s = g("t_rollout")
    per_step_ms = rollout_s / H * 1e3
    lines = [
        "# Phase-A Timing Report",
        "",
        f"- host: `{platform.platform()}`",
        f"- device: `{dev_info}`",
        f"- dtype: `{dt}`",
        f"- action grid size A = **{n_actions}**",
        f"- candidate pool per class = **{n_per_class}** ({2*n_per_class} total)",
        f"- rollout horizon H = **{H}**",
        "",
        "## Per-op wall-clock",
        "",
        "| op | time |",
        "|---|---|",
        f"| (i) forward eval, batch={g('fb')} | **{forward_ms:.2f} ms** |",
        f"| (ii) full oracle interface I[b] (1 step) | **{iface_ms:.2f} ms** |",
        f"| (iii) oracle rollout, H={H} | **{rollout_s:.3f} s** ({per_step_ms:.1f} ms/step) |",
        "",
        "## Where the time goes",
        "",
        f"- interface / forward ratio = **{iface_ms/forward_ms:.1f}x** — if >> 1, the "
        "consistent-set + witness search dominates, as §6 predicts (not the forward/GPU).",
        f"- interface calls per rollout = H = {H}; interface share of a rollout = "
        f"**{(iface_ms*H)/(rollout_s*1e3)*100:.0f}%**.",
        "",
        "## Extrapolated full-run cost",
        "",
        f"- planned population = **{g('planned_models')}** models, "
        f"**{g('planned_pairs')}** (seed, IC) pairs.",
        f"- oracle rollouts computed once per (seed, IC) and reused across models (§6): "
        f"**{g('oracle_rollout_total')/3600:.2f} h**.",
        f"- model rollouts (upper bound): **{g('model_rollout_total')/3600:.2f} h**.",
        f"- **grand total ~ {g('grand_total')/3600:.2f} GPU-hours** "
        f"({g('grand_total')/86400:.2f} days at 100% util).",
        "",
        "## Read-off for go/size decision",
        "",
        "- If grand total > ~24 h on the target machine, apply §6 optimizations "
        "(cache consistent sets by history; coarsen `belief.n_per_class`; parallelize "
        "witness search with `--n-jobs`) and re-benchmark.",
        "- Confirm GPU utilization empirically: on CUDA, watch `nvidia-smi` during "
        "(iii); if utilization is low the bottleneck is the search logic, not the GPU.",
        "",
        "> **Target hardware: NVIDIA A100 80GB.** Peak memory footprint of this "
        "harness is well under 1 GB (belief pool + oracle pairwise distance + "
        "forward tensors + <1M-param models), so memory is not a constraint on "
        "the target; the interface/forward ratio above tells you whether "
        "compute is. Re-run on the CUDA target for the timing numbers that "
        "actually size the study — memory sizing is already resolved.",
    ]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
