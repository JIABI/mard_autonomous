"""OPAL-G3 D2 frozen OOD / selective-risk abstention threshold artifact.

DEVELOPMENT creates a literal per-coverage uncertainty-threshold artifact from development
observables only. IV/CONFIRMATORY LOAD the frozen artifact, verify its hashes, and apply the
LITERAL thresholds — never reranking or recomputing quantiles on their own banks. Missing/non-finite
uncertainty is mapped to registered HIGH uncertainty (abstain first), never to zero.
"""
from __future__ import annotations

import json
import math

import numpy as np

from .governance import sha256_bytes, stable_hash

SCHEMA = "OPAL-D2-OOD-THRESHOLD-v1"


def clean_uncertainty(unc_by_bank, high_value):
    """Map missing/NaN/inf uncertainty to registered HIGH uncertainty; count them."""
    out = {}; missing = 0
    for b, u in unc_by_bank.items():
        if u is None or not math.isfinite(u):
            out[b] = high_value; missing += 1
        else:
            out[b] = float(u)
    return out, missing


def create_artifact(unc_by_bank, cov_grid, *, feature_contract, config_hash, model_hash, ledger_hash,
                    seed, high_value, score_definition="sum_coordinate_posterior_variance",
                    source_phase="development"):
    banks = sorted(unc_by_bank)                          # deterministic tie-break: bank_id ascending
    clean, missing = clean_uncertainty(unc_by_bank, high_value)
    vals = sorted(clean[b] for b in banks)               # sorted for deterministic quantiles
    # retain the fraction `c` MOST-CERTAIN banks -> threshold = c-quantile of uncertainty
    thresholds = {str(c): float(np.quantile(vals, c)) for c in cov_grid} if vals else {str(c): high_value for c in cov_grid}
    art = {"schema": SCHEMA, "method_version": "v1", "source_phase": source_phase,
           "uncertainty_score_definition": score_definition, "observable_feature_contract": list(feature_contract),
           "thresholds_by_coverage": thresholds, "tie_breaking_rule": "bank_id_ascending",
           "eligible_bank_count": len(banks), "missing_or_nonfinite_uncertainty_count": missing,
           "development_bank_ids_sha256": stable_hash(banks), "coordinate_model_sha256": model_hash,
           "config_sha256": config_hash, "source_ledger_sha256": ledger_hash, "creation_seed": int(seed),
           "high_uncertainty_value": high_value}
    art["artifact_sha256"] = sha256_bytes(json.dumps(art, sort_keys=True).encode())
    return art


def verify_artifact(art, *, config_hash, model_hash, phase_expected="development"):
    """Fail-closed verification for IV/confirmatory load."""
    b = []
    if art.get("schema") != SCHEMA:
        b.append("schema mismatch")
    if art.get("source_phase") != phase_expected:
        b.append(f"source_phase {art.get('source_phase')} != {phase_expected}")
    recomputed = dict(art); recomputed.pop("artifact_sha256", None)
    if sha256_bytes(json.dumps(recomputed, sort_keys=True).encode()) != art.get("artifact_sha256"):
        b.append("artifact self-hash mismatch (mutated)")
    if config_hash is not None and art.get("config_sha256") != config_hash:
        b.append("config hash mismatch")
    if model_hash is not None and art.get("coordinate_model_sha256") != model_hash:
        b.append("coordinate-model hash mismatch")
    return (not b), b


def apply_literal(unc_by_bank, threshold, high_value):
    """Retain banks with uncertainty <= the LITERAL threshold (no reranking). Returns retained banks."""
    clean, _ = clean_uncertainty(unc_by_bank, high_value)
    return sorted([b for b in clean if clean[b] <= threshold])
