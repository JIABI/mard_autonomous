# idcoh — Stage-1 Falsification Harness

Minimal, reproducible experiment to answer one question (see the spec):

> At matched held-out one-step observation error, does a decision-level coherence
> gap `G` separate closed-loop-coherent from -incoherent identifiability
> descriptors — and does it survive controlling for `E_cf` and trivial fixes?

## Status: Phase A + Phase B complete

Phase A (timing harness):
- **`idcoh/forward.py`** — torch-GPU analytic scattering forward `F_a` behind
  a backend seam (`--forward {analytic,sasmodels}`). Physics validated in
  `tests/test_forward.py`.
- **`idcoh/oracle.py`** — oracle identifiability interface `I[b]` (consistent
  set with **relative-χ² (LR) threshold**, physical witness pair, `rho`,
  sensitivity field `kappa(a)`, predictive `P[b]`).
- **`idcoh/belief.py`**, **`dphys.py`**, **`latent.py`**, **`actions.py`**,
  **`fit.py`** — belief pool, explicit physical distance, latent/action
  spaces, pool-plus-Adam best-χ² fit.
- **`scripts/benchmark.py`** — the Phase-A timing harness.

Phase B (simulator + closed loop + degeneracy proof):
- **`idcoh/dynamics.py`** — slow-drift + hidden-transition trajectory, min-dwell
  A2 enforced both sides of `t*`, Rg-preserving class flip.
- **`idcoh/controller.py`** — fixed κ-greedy controller with exact decision
  margin `γ` and the exact decision-pushforward seminorm `‖·‖_π(s)` (§4.5).
- **`idcoh/simulator.py`** — closed-loop rollout; descriptor is pluggable
  (oracle now; learned in Phase C).
- **`scripts/simulate.py`** — end-to-end smoke test.
- **Degeneracy verified** in `tests/test_degeneracy.py` — see below.

Phases C–D (population training, analysis/go-no-go) are stubbed behind the CLI.

## The degeneracy assertion (Phase B keystone)

`tests/test_degeneracy.py` proves the trap phenomenon is real *in this problem*:
- **Confusable** under a low-q Guinier action: wrong-class best-fit χ²/dof < 3.
- **Separable** under a shell-matched mid-q action: wrong-class best-fit χ²/dof > 5.
- Sep/conf ratio > 5× (i.e. the phenomenon is signal, not noise).

Getting these to pass revealed one design fix worth flagging: the
`polydisperse_sphere` class must have a **strictly positive minimum
polydispersity** (`pd_min = 0.15`), otherwise it nests the monodisperse limit
and shell-matched core-shell data is fittable by the wrong class. This is
enforced in `idcoh/latent.py`.

## Setup

```bash
# dev box (Mac/CPU/MPS):
pip install -r requirements.txt
# A100 target: install the CUDA torch build, then the rest:
#   conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia
```

## Run

```bash
pytest tests/ -q                                    # 17 tests: forward physics,
                                                    # degeneracy, dynamics, controller
python -m idcoh.run benchmark --config configs/stage1.yaml   # Phase-A timing
python -m idcoh.run simulate  --seed 3 --verbose             # Phase-B smoke rollout
```

`device.prefer: auto` picks CUDA > MPS > CPU. On the A100, watch `nvidia-smi`
during the rollout to confirm empirically that the *search*, not the GPU, is the
bottleneck (the report prints the interface/forward ratio).

## A100 benchmark report-back (needed before Phase C)

```bash
# On the A100 host, after installing the CUDA torch build:
python -m idcoh.run benchmark --config configs/stage1.yaml --forward analytic
# then in another shell during the same run:
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total \
           --format=csv -l 1 > gpu_util.log
```

Please paste back:
1. `results/timing_report.md` — the whole file.
2. `gpu_util.log` — a few sample lines during the rollout phase.
3. Peak `nvidia-smi` GPU utilization observed during the *rollout* section
   (the tail of the run). If utilization is low (< ~20%), that confirms the
   §6 story that the search dominates the GPU.

The go/no-go for building the 120-model population is **grand total < 24 h**
on the A100. MPS/float32 extrapolated 4.7 h; CUDA/float64 should be comparable
or faster on the forward and a modest constant-factor slower on kernel-launch
overhead in the interface, so the number should stay well under budget.

## Limitations (must be repaid before write-up)

- **The analytic torch forward is a Stage-1-only substitute for `sasmodels`.**
  Falsification only needs the trap phenomenon to exist, not physical fidelity,
  so a hand-coded analytic core-shell / polydisperse-sphere forward is fine here.
  But it does **not guarantee every candidate `z` is a physically realizable
  structure**; the automatic physical-validity property (spec §4.4) is
  **deferred to the `sasmodels` backend** ([idcoh/forward_sasmodels.py](idcoh/forward_sasmodels.py))
  which is currently a `NotImplementedError` stub. This debt must be repaid
  before any NMI-directed write-up.
- The seam is explicit: every callsite goes through `forward.intensity /
  noise_cov / add_noise`; select the backend with `--forward {analytic,sasmodels}`
  or `forward.backend:` in the config. Nothing in `oracle.py` / `belief.py` /
  `controller.py` needs to change when the sasmodels backend lands.

## What Phase A already tells you

On the dev host the oracle interface runs ~50× a forward eval and dominates a
rollout — exactly the §6 prediction that the consistent-set + witness search, not
the GPU, sizes the study. Re-run on the A100 for the numbers that actually
budget the full population; if the extrapolated total exceeds ~24 h, apply the
§6 knobs (cache consistent sets by history, coarsen `belief.n_per_class`,
`--n-jobs`) and re-benchmark before Phase B.
