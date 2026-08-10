# OPAL-G3 D2 Changelog / Version Lineage

## D2 production integration (2026-07-20)

State: `DRAFT_D2_FREEZE_CANDIDATE` (unchanged — no author freeze; no formal cohort run). The
previously-isolated method modules are now the production path.

- `generate_d2.py` fully rewritten to consume `mechbelief` (3-coordinate posterior, heterogeneous
  probes, cross-fitted `CoordinateValueModel`, posterior-predictive decision-focused EVOI) and
  `exercise.evaluate_capacity_policy` (real reserve/exercise/idle/spot, separated K-independent CRN).
  Emits 20+ normalized raw tables (survey/prior/probe/posterior events, reservation/exercise/spot
  events, cost & propensity ledgers, CRN + model-artifact manifests). 15-arm comparator family, each
  operational (acquisition arms genuinely acquire; oracles descriptive-only).
- `exercise.py` corrected: microgate is observable-only (no `bank.tracker_ratio`/`process_sd` leakage),
  probability-scale incremental-value model, `policy_seed` consumed, commitment permissions derived
  from the contract (hard mode cannot spot even if a caller asks).
- `mechbelief.CoordinateValueModel`: grouped cross-fitting/OOF, save/load + SHA-256 artifact hash,
  delta-method uncertainty that shrinks as the coordinate posterior tightens.
- `reduce_d2.py` rewritten: 25 numbered summaries, join-reconstruction, CRN-replay audit, integrity
  separated from scientific support. `validate_d2.py`: chunked, new schema, all raw tables checked.
- `d2_integration_check.py`: PRODUCTION guard (imports + calls + no scalar/forced-use + raw tables +
  3 coordinates). `figures_d2.py`: deterministic PDF+PNG from summaries only.
- Phase architecture: `phase_control.py` + IV/confirmatory config templates + 17 scripts; each phase
  freezes independently (a development lock never authorizes IV/confirmatory).
- Verified: 93 tests pass; CRN replay 300/300 exact; OOD excluded from folds; reconstruction exact;
  decision-focused EVOI buys few probes while uncertainty/info-gain over-acquire; D1 0/37 changed.


## D2 freeze candidate — corrective integration pass (2026-07-20)

State: `DRAFT_D2_FREEZE_CANDIDATE` (unchanged — no author freeze performed; no formal cohort run).

Turned a disconnected D2 scaffold into an integrated, executable, test-verified freeze
candidate. No mechanism parameter, threshold, cost, probe noise, sample size or claim
criterion was tuned from smoke outcomes.

### Added (production)
- `src/opal/generate_d2.py` — normalized, mode- and probe-integrated CPU generator. Consumes
  `d2_commitment_modes` (via `commitment_ledger`/`reservation_can_use`) and `d2_probe_contract`
  (via `registered_probes`/`observe`/`posterior_update`); post-probe posterior feeds the
  reservation K-decision (`opal_choose_K`). 810 banks (720 in-support + 90 OOD).
- `src/opal/reduce_d2.py` — mode-stratified reductions; value table by JOIN (no binary
  duplication); cell-balanced bootstrap with SHA-256 seeds; config-driven margins;
  reconstruction / timing / propensity audits.
- `src/opal/validate_d2.py` — chunked/streaming validator, memory bounded by key set (no pandas
  full-file read).
- `src/opal/d2_integration_check.py` — dead-config-field guard (fails closed if a registered D2
  field is unused by production, or if the D1 `probe_menu` leaks into D2).
- Scripts: `smoke_opal_g3_d2_corrective.sh`, `preflight_opal_g3_d2_freeze_candidate.sh`,
  `freeze_opal_g3_d2.sh` (guarded; requires author/date/ack).
- Docs: `protocol/OPAL_D2_POWER_AND_FEASIBILITY_REPORT.md` (supersedes `..._POWER_PLAN_DRAFT.md`).

### Fixed (defects from the prior scaffold)
- Commitment/probe modules were unit-tested only, **not** consumed by production → now consumed.
- Probe posterior computed but unused in the K decision → now drives `opal_choose_K`.
- Duplicated per-arm binary event design → normalized (counterfactuals once + assignment ledger).
- Misleading `episodes_per_cell` → operative `episodes_per_bank_seed` (legacy kept as recorded alias).
- OOD banks not separated → 90-bank OOD stratum, excluded from training / primary / thresholds.
- Fabricated uniform 1/3 propensity → true constrained-allocator Monte-Carlo propensities.
- Python `hash()` bootstrap seeding + hard-coded `0.0075` → SHA-256 seeds + `d2_inference` margins.
- Full-file pandas validation → chunked/streaming.

### Findings surfaced (author decisions, NOT auto-fixed)
- **Probes inert at registered cost**: decision-focused EVOI ≤ 0.008 ≪ probe cost 0.12 ⇒ probes
  never purchased in the smoke. Genuine "information not worth its cost"; author accepts a
  descriptive probe layer or re-registers a cheaper probe.
- **Commitment modes partially collapse**: the executor uses all reserved K (no idle) ⇒
  {reversible, soft, strong} coincide; only `hard` differs (over-reserves). Distinguishing the
  first three needs an idle-capacity or spot scenario — an author design choice.
- **Fine margins not powerable**: 16 banks/cell (and any feasible cohort) cannot certify
  0.0075–0.01 margins under worst-case Bernoulli ⇒ cell-level descriptive, pooled primary; the
  development run's inferential job is phase-map recovery + variance estimation for confirmatory
  sizing.

### Unchanged
- D1 outputs byte-identical (0/37 tracked files changed).
- No D2 development cohort, IV, external evaluation or confirmatory simulation run.
- External layers fail-closed: Causal Chambers pending C4–C6 download; Olympus `OPTIONAL_DESCRIPTIVE`.
