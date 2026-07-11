# N4B_REPORT — operando XAS real-data replay (DANOISE)

> ONE command: download → preprocess → validate → admit → replay → report. OPEN-LOOP replay of recorded operando XAS frames (energy-window acquisition emulated counterfactually — scanning-mode XAS really does choose energy points, so window choice is a genuine acquisition decision; no beamline was steered).

## Pre-registered verdict: **PASS**

- Validation gate (≥3× mobility, ≥50 frames, ≥8-frame static block): **True**
- Admission (dynamic ADMIT / static REJECT): **True**
- Tracker dominance (coverage + event capture, CI>0): **True**

## Provenance

- Dataset DOI: `10.5281/zenodo.14922524` (CC-BY 4.0); related paper DOI: `10.1039/D5JA00155B` — cite both.
- Source: `https://zenodo.org/records/14922524/files/data.zip?download=1` — md5 `d944463bb9aefb253459126aa012da0d` (verified on download).
- Parser version: `danoise-1.0`; preprocessing params logged in `results/n4/.../provenance.json`.

## Source JSON timestamps

- `results/n4/real_preprocess.json` — 2026-07-08T13:58:46
- `results/n4/real_validate.json` — 2026-07-08T13:58:46
- `results/n4/real_admit.json` — 2026-07-08T13:58:46
- `results/n4/real_replay.json` — 2026-07-08T13:58:47

## Validation table (all candidate series)

| series | mobility ratio | #frames | static block | qualified |
|---|---|---|---|---|
| LFP_unbinned | 5.3 | 194 | True | True |
| LFP_3xBin | 9.7 | 65 | True | True |
| FMT_3xBin | 0.0 | 25 | True | False |

- Primary series: **LFP_3xBin** (highest qualifying mobility ratio). Others are robustness appendices.
- The marginal-mobility risk (Fe K-edge shift ~4–5 eV vs per-frame E₀ localization σ) is ADJUDICATED here, not assumed: qualification requires the drift to clear 3× σ.

## Admission (emulated energy-window acquisition)

| segment | drift [eV] | mobility (drift/σ) | verdict |
|---|---|---|---|
| dynamic (charge/discharge) | 2.91 | 6.5 | ADMIT |
| static (rest) | 0.13 | 0.3 | REJECT |

- Median per-frame E₀ localization σ = 0.446 eV; emulated window half-width = 1.00 eV.
- Figure: `figs/danoise_e0_trajectory.png`.

## Tracking replay (open-loop, counterfactual)

| policy | coverage | event capture | track err [eV] |
|---|---|---|---|
| mrad | 0.97 | 1 | 0.399 |
| best_fixed | 0.72 | 0 | 0.959 |
| mean_timed | 0.72 | 0 | 0.959 |
| periodic | 0.72 | 0 | 0.959 |
| random | 0.42 | 1 | 1.447 |

- MRAD coverage margin over best open-loop (best_fixed) = **+0.244** [+0.025, +0.525] (bootstrap over time-blocks). beats-all coverage=True, event-capture=True. **Tracker dominance = True**.
- Centerpiece figure: `figs/real_replay_windows.png` (E₀(t) + policy windows + charge/rest/discharge shading).
- Honesty: OPEN-LOOP replay of recorded operando XAS frames; energy-window acquisition is emulated counterfactually. No beamline was steered.

## Honesty block

- OPEN-LOOP replay ≠ closed loop: recorded full spectra scored counterfactually under emulated energy-window acquisition; no beamline steered.
- Acquisition emulation assumptions (window half-width, dose budget) are in the stage config blocks; preprocessing (parse, XANES normalization, E₀ extraction, segment labeling) is fully scripted in `idcoh/danoise.py`.
- Marginal-mobility risk adjudicated by the validation gate (drift must clear 3× E₀ localization σ), not assumed away.
- If the primary series is a SMOKE synthetic fixture, the real-data claim is NOT asserted (verdict capped at PARTIAL).

