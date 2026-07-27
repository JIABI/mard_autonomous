# OPAL Study 4P — Implementation Corrigendum V1

**Status marker (current authoritative):** `STUDY4P_GOVERNANCE_CORRIGENDUM_COMPLETE`
**Corrected evidence role:** `DESCRIPTIVE_POST_SELECTION_PHYSICAL_CONSTRUCTIBILITY`
**Created:** 2026-07-26T03:20:21Z

This corrigendum publicly corrects the freeze-timing provenance of the sealed Study 4P
descriptive run. It does **not** delete or alter any sealed numeric output; it downgrades the
evidence role and records the true execution order for the historical record.

## 1. What actually happened (execution order)
Per the preserved execution transcript
(`governance/evidence/STUDY4P_EXECUTION_TRANSCRIPT_20260726.txt`) and
`governance/evidence/STUDY4P_EXECUTION_ORDER_AUDIT_V1.json`:

1. A **full descriptive run on real DS03 data was executed to a temporary directory**, and
2. its **results — including the locked-suffix comparators** (K0 ≈ 0.348, fixed_K1/K2 ≈ 0.343–0.344,
   greedy/one-SE ≈ 0.344, and the NON-DEPLOYABLE archival oracle ≈ 0.343, with fully overlapping
   session-bootstrap CIs) — **were inspected**, *before*
3. the **protocol was written**, the validator implemented, and
4. the **design freeze** was recorded (`frozen_before_locked_evaluation=true`), followed by
5. the **official full descriptive run** and results seal.

Because the NON-DEPLOYABLE archival oracle is defined on the **locked suffix**, locked-evaluation
performance was observed **before** the freeze.

## 2. Consequence for the governance claims
- The original `frozen_before_locked_evaluation=true` claim **cannot be treated as valid evidence**.
- The run is therefore **not specification-locked, not prospective, not confirmatory, not causal, and
  not an independent risk-control validation**.
- The **original sealed output is preserved** and is **not** deleted; its numbers remain valid strictly
  as **post-selection descriptive** evidence.
- The same DS03 data has already been unblinded; **re-running cannot restore independence**, and no
  "new independent run" may be manufactured by changing seed, split, mapping, pilot length, ridge
  penalty, normalization, fallback rule, bootstrap, comparator family, or threshold.
- Study 4P remains valid **only** as a *post-selection descriptive physical-constructibility analysis*.
- **Study 4A remains not started.**
- **Causal policy value, independent physical risk control, facility deployment, and lifecycle
  economics remain NOT supported.**

## 3. Corrected status flags
```
specification_locked              = false
frozen_before_locked_evaluation   = false
post_selection_contamination      = true
confirmatory_eligible             = false
causal_policy_value_eligible      = false
risk_control_claim_eligible       = false
formal_study4a_started            = false
scientific_rerun_performed        = false
manuscript_modified               = false
```

## 4. Mapping provenance (summary)
The 13 K mappings were audited against the pinned repositories
(`causal-chamber-package@9fb5d82e391bb91a89a64f2e1c9b6ae8e7aed6d6`, `causal-chamber-metadata@6da4e646cf62bc902f87911c866298a8c98ad2eb`). Individual
columns are **schema-verified** (present, with documented latex symbols), but the **probe-family
groupings and the K0/K1/K2 measurement-capacity levels are author-constructed** for Study 4P — the
grouping names and "measurement capacity" appear in **zero** pinned files, and the pinned prose roles
are delegated to the external paper appendix. The mapping may be described as an *author-constructed,
archive-backed predictive measurement-capacity proxy* — **not** a metadata-backed physical-action
mapping. See `governance/OPAL_STUDY4P_MAPPING_PROVENANCE_AUDIT_V1.csv`.

## 5. Authoritative pointers
- Current status: `governance/OPAL_STUDY4P_CURRENT_STATUS_V2.json`
- Supersession (immutable): `governance/OPAL_STUDY4P_EVIDENCE_ROLE_SUPERSESSION_V1.json`
- Corrected authoritative memo: `outputs/opal_study4p_governance_corrigendum_v1/reports/STUDY4P_CORRECTED_MANUSCRIPT_INTEGRATION_MEMO.md`

No manuscript file (v3/v4) was modified by this corrigendum.
