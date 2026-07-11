# Provenance: internal codenames → paper sections

The development history used working codenames. This maps them to the public,
paper-facing structure under `experiments/`. Full method modules live in `idcoh/`.

| internal codename / module                     | paper section        | experiments/ dir            |
|------------------------------------------------|----------------------|-----------------------------|
| Rv2, `rv2.py`, `rv2_p0p2.py`                    | Fig 1 conditional value | `fig1_conditional_value/` |
| N1v2, `discovery.py`, `discovery_stageB.py`, `discovery_run.py` | Fig 2 discovery + two-stage admission | `fig2_discovery/` |
| N23, `n23.py` (anchor/n2/n3a)                  | Fig 3 certificate    | `fig3_certificate/`         |
| N23c, `n23.py` (n3c/n3b), `gate_b.py`          | Fig 4 dominance + observability | `fig4_dominance/`  |
| MRAD, `mrad.py`, `mrad_audit2/3.py` (audit2/audit3/gateA) | Fig 3/4 (estimator + gated eval) | (library + fig3/fig4) |
| N4a, `xrd_assay.py`                            | Fig 5 generality (XRD assay) | `fig5_generality/`   |
| N4b, `danoise.py`, `real_replay.py`            | Fig 5 generality (DANOISE replay) | `fig5_generality/` |
| Gate-A / Option A, `optionA_*.py`             | SI (analytic admission, value decomposition) | `si/` (+ library) |
| Gate-B, `gate_b.py`, `optionA_gateB.py`        | Fig 4 observability panels | `fig4_dominance/`    |
| Phase C0/C0.1, D-pilot, rethink2               | SI S1 failure ledger (historical negatives) | `si/` (reproductions) |

Notes:
- `experiments/figX/run.py` are thin orchestrators; the science is in `idcoh/`.
- The SI failure ledger depends on the historical physics paths (contrast-matching,
  accumulation variant), reproduced minimally under `experiments/si/`.
