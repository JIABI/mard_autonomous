# V1.6.15 authorized final value-mean continuation report

Date: 2026-08-29 (Asia/Shanghai)

## Terminal result

```json
{"certification_outcome_reaccessed":false,"code":"V1615_AUTHORIZED_FINAL_VALUE_MEAN_CONTINUATION_PASS","final_lock_accessed":true,"original_gate1_result_unchanged":"STOP_CALIBRATION_NO_RULE","prior_continuation_result_unchanged":"STOP_AUTHORIZED_CERTIFICATION_POINT_FDP_OR_UNCHANGED_GATE","result":"PASS","stage":"FINAL_LOCK"}
```

Process exit code: `0`

This is an authorized continuation PASS under the final point-FDP/value-mean rules. It does not relabel or supersede either the original `STOP_CALIBRATION_NO_RULE` result or the prior certification-continuation STOP.

## Final decision rules

- FDP acceptance: component-equal FDP point estimate `<= 0.45`.
- Value acceptance: component-equal aggregate value mean `> 0`.
- FDP UCB and value LCB: computed and reported as uncertainty measures only.
- Support and twelve-group technical gates: unchanged.
- The issued package remained byte-for-byte unchanged; the decision rule was installed in a separately labelled continuation copy.

Applied-file SHA-256 values:

- `AUTHORIZED_FINAL_RULE_CHANGE.diff`: `21ea6c8c5b6e4131250dc3dd912652f5e74164bd500aaf31c23bed7f41e85c7c`
- `final_decision_rule.py`: `e5cb4d14c64b505252be001c18f443ce2920b9a1545a042d7ba6026e87512cf8`
- Original executed runner (not the sanitized publication copy),
  `run_authorized_final_continuation.py`:
  `ca37afe9b4d90db3ad1b7d1c272e038d8b95db8bc7287997f5e73d50312d2d8e`
- Sanitized publication-copy runner:
  `ea0f12ec8147d5e2e25100e6b10216f2b3a4f876c61be34283d525e231564c96`

## Calibration reconstitution

- Candidate count: `29`
- Candidates eligible under the point-FDP rule: `14`
- Candidate ordering unchanged: `true`
- Other four screens unchanged and regression-matched: `true`
- Selected zero-based threshold index: `11`
- Threshold: `-0.06`
- FDP point estimate: `0.4266581771190066`
- FDP UCB, uncertainty only: `0.6860570165285889`
- Acquisitions: `706`
- Activated components: `21`
- Component-equal activation fraction: `0.9407096171802054`
- Aggregate value: `0.037037097215745766`

## Preserved certification decision

The certification outcome was not reread. Its hash-bound preserved aggregate and receipt were validated and accepted under the final rules:

- FDP point estimate: `0.3554799697656841` (PASS; limit `0.45`)
- FDP UCB, uncertainty only: `0.6198820346824694`
- Value mean: `0.04358055513178289` (PASS; required `> 0`)
- Value LCB, uncertainty only: `-1.0247037433142263`
- Leave-one-group-out value minimum: `0.0398121802795784`
- Maximum absolute contribution share: `0.15094907234305532`
- Technical gate: PASS
- Support gate: PASS
- Certification evaluation artifact SHA-256: `4ac82fd18b0f77c0719b3c3d40a367787a46288156ecd2f79c74215de423e5a1`
- Preserved certification aggregate SHA-256: `f06b00b3cbe1b5b712d2afca0233f995dc8184ef5a7f5ca2b0de8a25f61713f7`
- Preserved certification receipts SHA-256: `22358d1cbdd7d19ba5883fea370aaae1804849cf52c04ab91f92267e48093a28`

## FINAL_LOCK aggregate

- Selected primary episodes: `860`
- Unevaluable selected primary episodes: `0`
- Evaluated/activated components: `21 / 21`
- Component-equal activation fraction: `1.0`
- FDP point estimate: `0.3991737098879956`
- FDP point limit: `0.45`
- FDP margin below limit: `0.0508262901120044`
- FDP point gate: PASS
- FDP UCB, uncertainty only: `0.6611058311227886`
- Aggregate value mean: `0.042949006074458625`
- Required value predicate: `value_mean > 0`
- Value mean gate: PASS
- Value LCB, uncertainty only: `-1.0253352923715506`
- Maximum absolute contribution share: `0.1646518060995966` (limit `0.50`)
- Minimum absolute contribution share: `0.0030011324642013524`
- Leave-one-group-out value range: `0.039675649528359565` to `0.04615069318540918`
- Groups evaluated: `12`
- Zero absolute-contribution denominator: `false`
- Zero remaining episode component: `false`
- Technical gate: PASS
- Support gate: PASS
- All accepted metrics finite: `true`
- All final gates: PASS
- Final evaluation artifact SHA-256: `8d2e4208eec43dfca4e948c161dd03267c152d57db3bb81ed79a7c67b51d66e3`
- Final outcome projection SHA-256: `0beaf99144e2d929b1d4f44ce58a06bbb49f9baf7c38f7ddae3584a345f2a9ba`

## Access boundary

The continuation reconstituted DEVELOPMENT and pre-outcome SUPPORT state. Before FINAL access, it asserted that no outcome evaluation had occurred. The FINAL receipt contains exactly:

- `FINAL_LOCK / Z_24H_OUTCOME`
- `FINAL_LOCK / M_72H_OUTCOME`

No certification outcome was reread. The persisted terminal record states `certification_outcome_reaccessed: false` and `final_lock_accessed: true`.

## Runtime warnings

The exact six captured NumPy RuntimeWarning records were:

- `RuntimeWarning`, `deterministic_ridge.py:267`, `divide by zero encountered in matmul` (1)
- `RuntimeWarning`, `deterministic_ridge.py:267`, `invalid value encountered in matmul` (1)
- `RuntimeWarning`, `deterministic_ridge.py:267`, `overflow encountered in matmul` (1)
- `RuntimeWarning`, `deterministic_ridge.py:299`, `divide by zero encountered in matmul` (1)
- `RuntimeWarning`, `deterministic_ridge.py:299`, `invalid value encountered in matmul` (1)
- `RuntimeWarning`, `deterministic_ridge.py:299`, `overflow encountered in matmul` (1)

All accepted calibration, certification, and final aggregate metrics were finite. These warnings did not change the validated final gate result.

## Binding hashes

- Original issued package SHA-256: `c925ba7a4ac180ecd2792d46661c54a000c8dcebbb1b45cb997a8968efddc7a4`
- Source manifest SHA-256: `7a75808b9dc27625e444e659690139a2a97a1d0b6d883f7450273073a0012acf`
- Preserved development GCTX SHA-256: `1f31891cc7138205688f9d1f2282004517c9e61a14c1c3d64a241b7582976a2e`

## Attempt ledger

Exactly one final value-mean continuation execution was made in the isolated CPython 3.12.0 virtual environment. It revalidated the preserved GCTX and prior certification artifacts, deterministically reconstituted DEVELOPMENT and SUPPORT, proved there had been no certification outcome reaccess, evaluated the previously unopened FINAL_LOCK partition, and terminated PASS with exit code 0. No retry was made.

The controlling PTY displayed only the terminal JSON line. Because the PTY combined output streams, a separate byte-exact stderr count was not captured; no stderr text was observed.
