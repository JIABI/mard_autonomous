# LINCS–LJP Gate 1 V2 safe-return contract

Status: `PRIMARY_COMPLETE_CASE_V2_IMPLEMENTED_PENDING_FULL_PACKAGE_AUDIT`

Protocol: `LINCS_LJP_GATE1_SAFE_RETURN_V2_20260820`

This directory defines the only outward Gate 1 return format. The code is
standard-library-only and does not open an official scientific payload.

## Exact packable set

A return directory and its ZIP contain exactly four regular, non-linked files
at the archive root:

1. `RETURN_STATUS.json`
2. `SAFE_AGGREGATES.json`
3. `CUSTODY_SUMMARY.json`
4. `RETURN_MANIFEST.json`

No directory, link, duplicate, path prefix, comment, free-form note or extra
member is permitted. The manifest binds the exact bytes and SHA-256 of the
other three documents. A ZIP sidecar and `VALIDATION_REPORT.json` remain
outside the four-member archive.

All documents are canonical sorted-key compact JSON with one trailing newline.
Duplicate keys, non-finite values, unknown fields and V1 protocol/schema values
are rejected.

## V2 complete-case boundary

The estimand is fixed to the complete-XZM primary frame: 105 components, 105
direct IDs and 4,049 episodes. The four component partitions remain
42/21/21/21 and expose only component, primary-episode and nonpositive-dose
counts.

The 70 XZ-without-M episodes from two disjoint missing-only components are
outside the estimand. They receive no partition, action, registry, FDP/value
calculation or sensitivity analysis. Structural output may expose their fixed,
identifier-free limitation aggregate only after mapping passes:

- 2 direct IDs, 2 components and 70 episodes;
- zero primary direct-ID and component overlap;
- one cross-source candidate-inventory direct ID and one signature-only direct
  ID;
- role `DESCRIPTIVE_OUT_OF_ESTIMAND_LIMITATION`;
- identifiers, partitioning, actions, registries and sensitivity all forbidden;
- missing-only generalization `NOT_CLAIMED`.

Before mapping PASS, every numeric primary/exclusion count is `null`; the fixed
role and false authorization flags remain visible.

## Closed stages and routes

| Closed stage | Recomputed routes |
|---|---|
| `STRUCTURAL` | `HOLD_STRUCTURAL_PREFLIGHT`, `STOP_STRUCTURAL_CONTRACT`, `GO_STRUCTURAL_PREFLIGHT` |
| `DEVELOPMENT_RULE_FROZEN_OR_STOP` | ordered implementation/frame stops, `STOP_CALIBRATION_NO_RULE`, or `GO_DEVELOPMENT_RULE_FROZEN` |
| `SUPPORT_STOP` | `STOP_PREOUTCOME_SUPPORT` |
| `CERT_STOP` | primary FDP stop, primary value stop or technical-influence HOLD; final remains unopened |
| `FINAL_TERMINAL` | primary failure, technical HOLD or `FINAL_PASS_COMPLETE_CASE_ONLY` |

The removed V1 route
`PASS_CONDITIONAL_OBSERVED_M_ROBUSTNESS_HOLD` is never valid under V2. The
validator derives the legal route and exact detail from `SAFE_AGGREGATES.json`;
a caller cannot select one.

## Value-safe binding

- Development retains ordered checks, screen booleans, artifact commitments
  and the descriptive comparator registry.
- SUPPORT contains primary-only aggregate counts and two distinct primary
  action-registry leaves, one each for CERTIFICATION and FINAL_LOCK. Two
  recomputed primary-only roots bind the leaf pair itself and bind the pair to
  the calibration rule and model pair. The former known-missing root is absent.
- Certification and final contain primary-only component FDP/value bounds,
  selected and selected-unevaluable primary counts, and 12-group technical
  diagnostics. There is no missing-only outcome or sensitivity block.
- Selected primary episodes that become unevaluable remain in the frozen
  primary evaluation and are governed by the least-favourable E0 rule. The
  return validator rejects impossible selected/unevaluable or FDP/value states.
- Comparator interpretation remains
  `DESCRIPTIVE_ONLY_NO_ALGORITHMIC_SUPERIORITY_CERTIFIED`.
- Final status states `estimand_scope`, `claim_ceiling=COMPLETE_CASE_ONLY`, and
  `missing_only_generalization=NOT_CLAIMED` exactly.

## Custody invariants

The custody document enforces opened-once outcome access, final unopened after
any certification stop, the atomic certification-to-final transition, no final
rerun, no human pause, no manual value preview, no returned scientific row or
identifier, no source mutation, and exactly four outward regular files.

## Validation

The issued `RETURN_CONTRACT/` directory contains exactly the following three
static files:

- `README.md`
- `safe_return_contract.py`
- `validate_return_archive.py`

Custodian validation targets the exact-four-member ZIP. Use an isolated
standard-library launch so global site packages, `.pth` files, `PYTHONPATH`
and `sitecustomize` cannot run before the validator. Set the two absolute paths
for the fresh V1.5 environment and issued directory, then run:

```bash
gate1_python="/absolute/path/to/fresh_v1_5_venv/bin/python"
gate1_return_contract_dir="/absolute/path/to/issued/package/RETURN_CONTRACT"

"$gate1_python" -I -S -B -X pycache_prefix=/dev/null -c '
import runpy
import sys
from pathlib import Path
script = Path(sys.argv[1]).resolve(strict=True)
sys.argv = [str(script), *sys.argv[2:]]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
' "$gate1_return_contract_dir/validate_return_archive.py" \
  /path/to/return.zip \
  --report /outside/VALIDATION_REPORT.json
```

The command emits closed PASS/FAIL JSON and exits `0` for PASS or `2` for
FAIL. The authoritative custodian command and return-selection rules are in
[`RETURN_CHECKLIST.md`](../RETURN_CHECKLIST.md).
