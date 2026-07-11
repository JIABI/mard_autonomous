# C0.1 diagnostics — Step 1 (D1..D3)

Fast task-and-metric preconditions. No models involved.

## D1 — Oracle-interface ceiling on eval seeds 100..109

- **identification rate**: 0.30 (3/10)
- budget-to-identifiability per seed: [6, 18, None, None, None, None, 23, None, None, None]
- steps executed per seed: [24, 24, 24, 24, 24, 24, 24, 24, 24, 24]
- **VERDICT: task is broken.** Oracle-interface controller should sit at ≥ 0.8. Below 0.5 = the episode setup or the belief/oracle plumbing is not resolving the phenomenon.

## D2 — Random-action floor on the same seeds

- **identification rate**: 0.30 (3/10)
- regret vs oracle (per seed): ['0.0', '0.0', '0.0', '0.0', '0.0', '0.0', '0.0', '0.0', '0.0', '0.0']
- unique regret values: [0.0]
- **VERDICT: oracle and random are indistinguishable** — the task or metric is fundamentally broken. STOP before fixing training.

## D3 — Regret-metric autopsy

`closed_loop_regret(ep, ref)` components (per random-vs-oracle pair):

| seed | init | t* | θdim0 | bt_ref | bt_ep | lock_ep | lock_penalty | base | total |
|------|------|----|-------|--------|-------|---------|--------------|------|-------|
| 100 | polydi | 6 | 5 | 6 | 2 | 0 | 0 | 0.0 | 0.0 |
| 101 | polydi | 17 | 5 | 18 | 17 | 0 | 0 | 0.0 | 0.0 |
| 102 | polydi | 17 | 5 | None | None | 1 | 0 | 0.0 | 0.0 |
| 103 | polydi | 11 | 5 | None | None | 1 | 0 | 0.0 | 0.0 |
| 104 | polydi | 4 | 5 | None | None | 0 | 0 | 0.0 | 0.0 |
| 105 | polydi | 17 | 5 | None | None | 1 | 0 | 0.0 | 0.0 |
| 106 | polydi | 9 | 5 | 23 | 23 | 0 | 0 | 0.0 | 0.0 |
| 107 | polydi | 19 | 5 | None | None | 0 | 0 | 0.0 | 0.0 |
| 108 | polydi | 9 | 5 | None | None | 1 | 0 | 0.0 | 0.0 |
| 109 | polydi | 14 | 5 | None | None | 0 | 0 | 0.0 | 0.0 |

- unique totals across pairs: [0.0]
- starting theta.numel() observed: [5]

**Diagnosis of the '300 for all C0 models' saturation** — the current formula (`metrics.py::closed_loop_regret`) returns:
- If ref solved but we didn't: `theta_numel_at_start * 100 + lock_penalty(if applicable)`.
- Since every C0 model failed identification on every seed while the oracle mostly succeeded, EVERY model landed in that branch. That branch has NO continuous component — regret becomes a constant per (start-class) which is why C0's regret was ~identically 300.
- **Fix (F3)**: add a graded terminal component — final residual radius rho_H — so regret has resolution even when identification fails. Also change the failure penalty to a fixed cap (not theta-numel-dependent) so pre-transition class doesn't confound.

