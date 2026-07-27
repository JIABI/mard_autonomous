# OPAL-G3 D2 Run Commands

Current state: **`READY_FOR_AUTHOR_DECISIONS`** — the scientific implementation and all semantic
audit checks pass, but formal freeze/run is PROHIBITED until the author resolves the pending
decisions and signs `governance/OPAL_D2_AUTHOR_DECISIONS.md`.

## Safe now (no evidentiary data, no freeze)
```bash
cd /path/to/opal
./final_pre_run_audit.sh          # tests + semantic checks + negative fixtures + PYTHONHASHSEED determinism
```

## Full-size exploratory results (no signature; explicitly non-evidentiary)
```bash
cd /path/to/opal
PYTHON_BIN=/path/to/python3.11 \
  ./run_opal_g3_d2_exploratory_full.sh \
  config/opal_g3_d2_exploratory_full.json \
  outputs/opal_g3_d2_exploratory_full
```

This path uses all 45 cells, 16 banks/cell, 90 OOD banks, 96 episodes and 8 seeds, but uses a
separate exploratory seed and watermarks every figure. It cannot create a freeze manifest and its
claim states are prefixed `EXPLORATORY_`. The estimands and thresholds are documented in
`protocol/OPAL_D2_EXPLORATORY_ESTIMANDS.md`.

## Author steps (only the author may do these)
1. Resolve every `AUTHOR_PENDING` in `config/opal_g3_d2.json` `d2_inference` with outcome-independent,
   pre-registered values (probe cost, commitment contrast, phase-boundary-shift estimand + min shift,
   min oracle-recovery fraction, max information cost, equal-resource target budget + resource
   definition), and set `d2_inference.margin_status = AUTHOR_CONFIRMED`.
2. Sign the table in `governance/OPAL_D2_AUTHOR_DECISIONS.md` (literal value + author + date + sha256).
3. Re-run `./final_pre_run_audit.sh`; it should reach `READY_FOR_AUTHOR_FREEZE`.

## Freeze (only after READY_FOR_AUTHOR_FREEZE)
```bash
./freeze_opal_g3_d2_development.sh --author "You <email>" --date <YYYY-MM-DD> \
    --ack I_HAVE_REVIEWED_AND_AUTHORIZE_THIS_PHASE_FREEZE
```

## Formal development run (only after FROZEN_READY_FOR_DEVELOPMENT_RUN)
```bash
./run_opal_g3_d2_development.sh config/opal_g3_d2.json outputs/opal_g3_d2_development
```

## Subsequent phases (each independently author-frozen)
```bash
./prepare_opal_g3_d2_internal_validation.sh outputs/opal_g3_d2_development   # power proposal only
./freeze_opal_g3_d2_internal_validation.sh ... ; ./run_opal_g3_d2_internal_validation.sh
./prepare_opal_g3_d2_confirmatory.sh ; ./freeze_opal_g3_d2_confirmatory.sh ... ; ./run_opal_g3_d2_confirmatory.sh
./run_opal_g3_d2_all_guarded.sh    # runs only already-authorized phases; stops at the first missing freeze
```

All scripts resolve the repository root from their own location and refuse to run a formal phase
until its independent freeze bundle, signed author decisions and dependency chain are valid.
