"""OPAL-S / G3-D3 corrective observable features (deployable signal, NEVER the oracle).

Each bank emits an OBSERVABLE pre-commitment survey signal that is a NOISY view of the true optimum
k*: with probability signal_p (AXIS-T information timing) the survey reports k*, otherwise it reports
an uninformative random capacity vote. A learned policy may consume ONLY these observable features
(survey vote + information-timing context); it must never read k*, G_M, the oracle action, or any
evaluation outcome. A probe upgrades the survey toward a near-perfect reading of k*.
"""
from __future__ import annotations

from .governance import stable_seed

OBSERVABLE_KEYS = ("survey_vote", "signal_context")   # the ONLY fields a learned policy may read
_PROBE_REVEAL_P = 0.95   # a probe yields a near-perfect (but still stochastic) reading of k*


def survey_vote(kstar: int, signal_p: float, levels, seed: int) -> int:
    """Observable pre-commitment vote: reveals k* w.p. signal_p, else a random capacity level."""
    h = stable_seed(seed, "survey") % 1_000_000 / 1_000_000.0
    if h < signal_p:
        return int(kstar)
    return int(levels[stable_seed(seed, "survey_noise") % len(levels)])


def observable_features(kstar: int, signal_p: float, levels, seed: int) -> dict:
    """The deployable feature vector. `signal_context` is the KNOWN information-timing level (a design
    covariate), NOT the hidden margin; `survey_vote` is the noisy observation of the optimum."""
    return {"survey_vote": survey_vote(kstar, signal_p, levels, seed),
            "signal_context": round(float(signal_p), 4)}


def probe_reading(kstar: int, levels, seed: int) -> int:
    """Post-probe observation: a near-perfect (still stochastic) reading of k* used to update belief."""
    h = stable_seed(seed, "probe_read") % 1_000_000 / 1_000_000.0
    if h < _PROBE_REVEAL_P:
        return int(kstar)
    return int(levels[stable_seed(seed, "probe_noise") % len(levels)])


def vote_frequency(votes, v) -> float:
    """Observable frequency of capacity vote `v` among a cell's survey votes. A frequency well above
    the survey noise floor signals a GENUINE capacity mode in the cell; a frequency near the noise
    floor signals the vote is spurious. Computed from surveys only -> never reveals G_M or k*."""
    if not votes:
        return 0.0
    return sum(1 for x in votes if int(x) == int(v)) / len(votes)


def freq_bucket(freq: float, edges=(0.30,)) -> int:
    """Discretise the observable vote frequency: 0 = noise-level, 1 = a real capacity mode in the cell.
    The threshold sits well above the survey noise floor (~(1-signal_p)/|levels|) so finite-cell noise
    rarely promotes a spurious vote to a 'real mode'."""
    b = 0
    for e in edges:
        if freq >= e:
            b += 1
    return b


def routing_key(survey_vote: int, fbucket: int) -> tuple:
    """The discrete key the learned router conditions on: (own survey vote, whether that vote is a
    genuine cell capacity mode). Both components are OBSERVABLE; neither is k*, G_M, or the oracle."""
    return (int(survey_vote), int(fbucket))


def feature_key(feats: dict) -> tuple:
    """Discrete key a tabular learned policy conditions on (observable only): survey vote + whether
    that vote is a real cell mode (defaults to 0 when cell context is unavailable)."""
    return routing_key(int(feats["survey_vote"]), int(feats.get("freq_bucket", 0)))


# ---------------------------------------------------------------- corrective v2 observable contract
OBSERVABLE_KEYS_V2 = ("survey_vote", "signal_context", "freq_bucket")


def normalize_context(signal_context) -> str:
    """Canonical, deterministic representation of the KNOWN facility AXIS-T information-timing context
    (a registered discrete label such as 'T_EARLY'); avoids floating-point key drift."""
    return str(signal_context)


def routing_key_v2(survey_vote: int, signal_context, freq_bucket: int) -> tuple:
    """v2 deployable routing key: (own survey vote, KNOWN AXIS-T facility context, whether the vote is
    a real cell capacity mode). All three are OBSERVABLE; none is k*, G_M, stratum, R-label, the
    oracle action, or an evaluation outcome. Adding signal_context stops T-level pooling."""
    return (int(survey_vote), normalize_context(signal_context), int(freq_bucket))


def feature_key_v2(feats: dict, registered_contexts=None) -> tuple:
    """v2 key. If `registered_contexts` is given and the bank's context is not among them, returns
    None -> the caller must treat it as out-of-support and fall back to K0 (never guess)."""
    ctx = normalize_context(feats["signal_context"])
    if registered_contexts is not None and ctx not in {normalize_context(c) for c in registered_contexts}:
        return None
    return routing_key_v2(int(feats["survey_vote"]), ctx, int(feats.get("freq_bucket", 0)))
