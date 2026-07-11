# Auto-MRAD — decision-sufficient landmark discovery, admission, certification, and tracking for adaptive scattering measurement

Public companion to the paper. It provides the method library and one runnable
experiment per figure: each reproduces that figure's numbers **and** plot
end-to-end from code — no screenshots, no hand-typed values.

**Summary.** Adaptive measurement is only worth its overhead when a mobile,
decision-relevant landmark exists *and* tracking it cannot be replaced by a fixed
schedule. We (1) automatically **discover** a decision-sufficient coordinate from a
generic descriptor library, (2) **admit** a scenario through a two-stage gate (the
coordinate must be *mobile* and *non-substitutable*), (3) issue a statistically
**certified** bank-level admission (the per-episode certificate is demoted to a
diagnostic because 3–4 events cannot support a calibrated test), and (4) **track**
the landmark with a filter-based policy that dominates the open-loop family. The
pipeline is validated on a small-angle S(q) simulator, transfers to a second assay
(XRD moving Bragg peak) with the discovery library unchanged, and runs end-to-end
on real operando XAS data.

## Figure ↔ code map

| figure | claim | command | runtime (full / smoke) | artifact |
|---|---|---|---|---|
| **Fig 1** | adaptive value is *conditional*: immobile-ridge & substitutable counterexamples | `./scripts/run_fig1.sh` | ~1 min / ~30 s | `paper/figures/fig1_conditional_value.png` |
| **Fig 2** | auto-discovery recovers the landmark (generic library) + two-stage admission on 5 controls | `./scripts/run_fig2.sh` | ~20 min / ~1 min | `paper/figures/fig2_discovery_suff_vs_dim.png` |
| **Fig 3** | bank-level admission **certificate**: estimator quality + calibration | `./scripts/run_fig3.sh` | ~40 min / ~2 min | `paper/figures/fig3_certificate_{frontier,calibration}.png` |
| **Fig 4** | **conditional dominance** under the certified gate + observability | `./scripts/run_fig4.sh` | ~30 min / ~2 min | `paper/figures/fig4_observability_monitor_oc.png` |
| **Fig 5** | **generality**: XRD second assay + real operando-XAS replay | `./scripts/run_fig5.sh [--real]` | ~30 min / ~3 min | `paper/figures/fig5_{xrd_discovery,xrd_dominance,real_replay_windows}.png` |
| SI | failure ledger, monitor OC, calibration | `./scripts/run_si.sh` | ~5 min / ~1 min | `paper/extended_data/S*.png` |
| Theory | Lipschitz constants + Proposition-1 capture bound | `python -m scripts.theory_constants` | ~1 min | `results/theory/constants.json` |

Add `--smoke` to any command for a fast wiring run (tiny configs). Every headline
number is recorded in `paper/numbers.json` with its source artifact and generating
command.

## Install

```bash
conda env create -f environment.yml     # creates the `idcoh` env (Python 3.11)
conda activate idcoh
pip install -e .                         # install the idcoh package (editable)
```
Verified with Python 3.11 and PyTorch ≥ 2.2. **GPU is optional**: the batched
forward/discovery (Fig 2) benefits from CUDA (fp64); the episode simulators
(Fig 3/4) and the real-data replay (Fig 5b) are CPU-bound. Everything runs on CPU.

> All runtime dependencies are pinned in `environment.yml` / `pyproject.toml`,
> including `openpyxl` (Fig 5b reads `.xlsx` sheets). Missing dependencies error
> **hard** — there are no silent fallbacks.

## Quickstart (10-minute demo)

```bash
./scripts/run_fig2.sh --smoke     # discovery five-control suite, ~1 min
# -> paper/figures/fig2_discovery_suff_vs_dim.png
#    prints: admitted 1/5, corr(discovered η, q*) ≈ 0.99
```
Then reproduce everything:
```bash
./scripts/run_all.sh --smoke      # every figure path, ~8-10 min
./scripts/run_all.sh              # full paper numbers (hours; see per-fig ETAs)
./scripts/run_all.sh --real       # + DANOISE download for the real N4b replay
```

## Data

Fig 5b uses the **DANOISE operando XAS** dataset, auto-downloaded (6.8 MB) and
**md5-verified** on first `--real` run:
- Dataset DOI **10.5281/zenodo.14922524** — CC-BY 4.0
- Originating paper DOI **10.1039/D5JA00155B**

Cite **both** DOIs when using the real-data results. The dataset is **not**
redistributed here; it is downloaded to `data/real/danoise/` and md5-checked. Its
CC-BY 4.0 license is separate from this repository's MIT code license.

## Reproducibility

- **Seeds** are fixed (episode/discovery seeds deterministic; each stage's `_config`
  block is written into its result JSON).
- **Frozen configs**: every stage embeds its config in its JSON output; the Fig 3/4
  report refuses to render if a stage's config disagrees with the registered
  full-run config (guards against mixing smoke/full runs).
- **Provenance spine**: `paper/numbers.json` maps each figure's headline numbers to
  `{value, source artifact path, generating command}`.
- **Verify one number end-to-end** (Fig 2's `corr(η, q*)`):
  ```bash
  ./scripts/run_fig2.sh --smoke
  python -c "import json;print(json.load(open('paper/numbers.json'))['fig2']['headline'])"
  ```

## Repository structure

```
idcoh/                 method library (forward models, latents, twins, discovery,
                       admission, certificate, MRAD tracker, XRD assay, DANOISE replay)
experiments/
  fig1_conditional_value/   counterexample curves + adaptive-value profile
  fig2_discovery/           five-control discovery + two-stage admission suite
  fig3_certificate/         estimator quality + certified-gate calibration
  fig4_dominance/           gated evaluation + observability / monitor OC
  fig5_generality/          XRD assay (N4a) + DANOISE real-data replay (N4b)
  si/                       failure ledger, monitor OC, calibration reproductions
scripts/               thin entry points: run_fig1..5.sh, run_si.sh, run_all.sh,
                       theory_constants.py  (+ underlying pipelines)
paper/                 figures/, extended_data/, numbers.json (regenerated by code)
tests/                 unit tests (pytest)
data/                  empty; DANOISE auto-downloader lives in idcoh/danoise.py
results/               stage outputs (gitignored; regenerated by the run scripts)
docs/HISTORY.md        internal codename -> paper-section provenance map
```

## Citation

```bibtex
@article{idcoh2026,
  title   = {PLACEHOLDER — paper title},
  author  = {PLACEHOLDER},
  year    = {2026},
  doi     = {PLACEHOLDER}
}
```
See `CITATION.cff`. Also cite the DANOISE dataset (10.5281/zenodo.14922524) and its
originating paper (10.1039/D5JA00155B) if you use the Fig 5b real-data results.

## License

Code: **MIT** (see `LICENSE`). The DANOISE dataset used by Fig 5b is **CC-BY 4.0**,
licensed separately (not redistributed here). We thank the DANOISE dataset authors
for making the operando XAS time series publicly available.

---
*The pre-paper Stage-1 falsification-harness README is preserved at
`docs/README_stage1_legacy.md`.*
