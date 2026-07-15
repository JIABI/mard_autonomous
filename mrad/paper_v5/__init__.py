"""Paper-facing MRAD v5.2 reproduction pipeline.

The historical modules in :mod:`mrad` are retained for auditability.  New
manuscript experiments import only from this package so that the paper objects
(three coordinates, three decisions, Stage A/B/C gate) cannot silently fall
back to the older scalar/H=20 experiment.
"""

from .config import PaperConfig, load_config

__all__ = ["PaperConfig", "load_config"]
__version__ = "5.2.0"
