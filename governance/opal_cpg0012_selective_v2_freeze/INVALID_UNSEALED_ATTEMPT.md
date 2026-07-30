# Invalid unsealed freeze attempt

This directory is not a v2 freeze. The pre-certification freeze command
stopped while serializing NumPy boolean values and did not create
`v2_freeze.json`. No certification profile or final outcome profile was
accessed. The incomplete model artifacts are retained only as an audit trail
and must not be used.
