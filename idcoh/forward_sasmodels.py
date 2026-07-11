"""sasmodels backend stub (deferred).

The Stage-1 harness uses the analytic torch forward. Before any NMI-directed
write-up this backend must be implemented so every candidate z is a physically
realizable structure per spec §4.4. Keep the public signatures identical to
`idcoh.forward.intensity/noise_cov/add_noise` so the switch is transparent.
"""
from __future__ import annotations


class SasmodelsNotAvailable(NotImplementedError):
    pass


_MSG = ("sasmodels backend is not implemented yet — Stage-1 uses the analytic "
        "torch fallback (see README §Limitations). Implement idcoh.forward_sasmodels "
        "and remove this stub before any NMI-directed write-up.")


def intensity(*a, **k):  raise SasmodelsNotAvailable(_MSG)
def noise_cov(*a, **k):  raise SasmodelsNotAvailable(_MSG)
def add_noise(*a, **k):  raise SasmodelsNotAvailable(_MSG)
