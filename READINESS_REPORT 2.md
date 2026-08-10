# OPAL-G3 D2 Readiness Report (three independent states)

| State | Status | Basis |
|---|---|---|
| **Engineering-complete** | ✅ COMPLETE | 107 tests pass; production integration guard PASS; authoritative cost identity (0 violations); order-invariant; posterior→exercise; disk-backed validator; freeze-bundle mutation gate; deterministic; D1 byte-identical. |
| **D2 scientific-run-ready** | 🟡 `READY_FOR_AUTHOR_D2_FREEZE_REVIEW` | Engineering complete AND all re-verified integrity checks pass. **Pending author:** confirm sizes + `d2_inference` margins (`margin_status=AUTHOR_CONFIRMED`), review the direction-neutral cancellation interpretation and the degenerate single-expert MoE, then run the independent `freeze_opal_g3_d2_development.sh`. |
| **NMI submission-package-complete** | ❌ NOT COMPLETE | External public-data evaluation is fail-closed: Causal Chambers C4–C6 require the measurement download; Olympus has 0 provenance-verified families (`OPTIONAL_DESCRIPTIVE`). This state cannot pass until external provenance/licence/support checks pass; it does **not** block simulator development. |

## What "engineering-complete" verified
- One authoritative cost contract (`cost_contract.py`) used by generation, reservation, exercise, reduction, validation, oracle.
- Episode-level integer accounting (never `cost(round(mean))`); spot, cancellation, delay, information and amortized
  training/characterization all in `total_resource_cost`; φ scales only commitment; success never scaled by φ.
- Order invariance (canonical vs permuted iteration → byte-identical sorted scientific outputs).
- Probe-updated posterior flows into exercise (action paths keyed by posterior digest).
- Freeze bundle over 26 protected files with aggregate hash + env lock; any mutation refuses the run.
- Disk-backed SQLite validator (bounded memory; temp DB deleted).

## What "scientific-run-ready" still needs from the author
Author confirmation of margins/sizes and an explicit, acknowledged, per-phase freeze. Claude has **not** frozen any phase,
has **not** set `AUTHOR_CONFIRMED`, and has generated **no** development/IV/confirmatory/external evidentiary data.

## What "submission-package-complete" still needs
A licence- and provenance-passing external public-data evaluation, or an explicit author decision to submit on the
simulator-only evidence with the external layer documented as blocked.
