# OPAL-G3 D2 Commitment Contract (freeze candidate)

Four executable decision-timing modes. Costs in resource units; success value never multiplied by friction. Reservation deadline enforces that later information cannot change earlier reservation decisions.

## fully_reversible
- reservation deadline: per_step
- spot capacity allowed: True (premium mult 0.0)
- idle refund: 1.0 | cancellation refund: 1.0
- reserve charges only used capacity: True

## soft_commitment
- reservation deadline: after_survey
- spot capacity allowed: True (premium mult 1.0)
- idle refund: 0.5 | cancellation refund: 0.5
- reserve charges only used capacity: False

## strong_commitment
- reservation deadline: before_probes
- spot capacity allowed: True (premium mult 2.0)
- idle refund: 0.0 | cancellation refund: 0.0
- reserve charges only used capacity: False

## hard_commitment
- reservation deadline: before_bank
- spot capacity allowed: False (premium mult 3.0)
- idle refund: 0.0 | cancellation refund: 0.0
- reserve charges only used capacity: False

Primary results use the equal-resource frontier; continuous phi curves are secondary sensitivity.
