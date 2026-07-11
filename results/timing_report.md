# Phase-A Timing Report

- host: `macOS-14.7.6-arm64-arm-64bit`
- device: `{'type': 'mps', 'name': 'Apple MPS'}`
- dtype: `torch.float32`
- action grid size A = **24**
- candidate pool per class = **500** (1000 total)
- rollout horizon H = **24**

## Per-op wall-clock

| op | time |
|---|---|
| (i) forward eval, batch=1000 | **2.44 ms** |
| (ii) full oracle interface I[b] (1 step) | **132.88 ms** |
| (iii) oracle rollout, H=24 | **3.393 s** (141.4 ms/step) |

## Where the time goes

- interface / forward ratio = **54.5x** — if >> 1, the consistent-set + witness search dominates, as §6 predicts (not the forward/GPU).
- interface calls per rollout = H = 24; interface share of a rollout = **94%**.

## Extrapolated full-run cost

- planned population = **120** models, **40** (seed, IC) pairs.
- oracle rollouts computed once per (seed, IC) and reused across models (§6): **0.04 h**.
- model rollouts (upper bound): **4.52 h**.
- **grand total ~ 4.56 GPU-hours** (0.19 days at 100% util).

## Read-off for go/size decision

- If grand total > ~24 h on the target machine, apply §6 optimizations (cache consistent sets by history; coarsen `belief.n_per_class`; parallelize witness search with `--n-jobs`) and re-benchmark.
- Confirm GPU utilization empirically: on CUDA, watch `nvidia-smi` during (iii); if utilization is low the bottleneck is the search logic, not the GPU.

> NOTE: on this dev host the device above may be CPU/MPS, not the A100. Re-run on the CUDA target for the numbers that actually size the study.
