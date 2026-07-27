"""OPAL-S / G3-D3B observable feature contract. Reuses the corrective-v2 observable key
(survey_vote, signal_context, freq_bucket) with registered-context OOD handling; no oracle/truth field
may enter a learned feature."""
from __future__ import annotations
from .d3_features import (survey_vote, observable_features, probe_reading, vote_frequency,  # noqa: F401
                          freq_bucket, OBSERVABLE_KEYS_V2 as OBSERVABLE_KEYS, normalize_context,
                          routing_key_v2 as routing_key, feature_key_v2 as feature_key)
