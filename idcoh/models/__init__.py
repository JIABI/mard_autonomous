"""Model backbones for Phase C0.

Every model implements the `PosteriorModel` contract: it maps a history D_t
to a log-posterior density over (M, z). The `ModelBelief` adapter converts
that into the same interface `oracle.compute_interface` consumes, so I[b_hat]
is computed by the exact same code path as I[b*] (spec: canonical extraction).
"""
from .base import PosteriorModel, HistoryEncoder, encode_action, encode_y
from .npe import NPEGaussian
from .ensemble import DeepEnsembleGaussian

__all__ = ["PosteriorModel", "HistoryEncoder", "encode_action", "encode_y",
           "NPEGaussian", "DeepEnsembleGaussian"]
