# Study 4A public physical-system evaluation: frozen go/no-go rule V1

Status: `FROZEN_BEFORE_DS03_MEASUREMENT_INSPECTION`

Study 4A may start as a specification-locked physical-system evaluation only
if at least one task family satisfies every condition below:

1. DS03 criteria C1–C5 pass on downloaded, checksum-verified measurements.
2. A deployable score `S_dep` is computable using only a pilot window and
   declared scalar measurements available at activation time.
3. `K=0,1,2` have a physically meaningful, fixed mapping to measurement or
   control capacity before any task outcome is evaluated.
4. The candidate policy action has either randomized logged propensity support
   or is evaluated only for constructibility/fallback, not causal policy value.
5. Calibration, lock and validation use disjoint experiment sessions; timestamp
   blocks from the same experiment do not count as independent sessions.
6. The locked NULL validation partition contains at least 104 independent
   sessions, the minimum required for a one-sided 99.5% zero-event
   Clopper--Pearson upper bound below 0.05.
7. At least one positive/mechanism-shift validation partition remains after
   all training, calibration and NULL locking assignments.
8. No archive measurement outcome is used to choose the task, action mapping,
   score, threshold family or partition rule.

Decision:

- all eight pass: `START_STUDY_4A_LOCKED_PHYSICAL_EVALUATION`;
- C1–C5 and score constructibility pass but conditions 4–7 do not:
  `DESCRIPTIVE_PHYSICAL_CONSTRUCTIBILITY_ONLY`;
- otherwise: `DO_NOT_START_STUDY_4A`.

The threshold of 104 follows
`1 - 0.005^(1/n) < 0.05`, giving the smallest integer `n=104`. A no-go result
does not authorize treating timestamp rows as independent units or changing
the error level.

