"""N1 Stage-B substitutability probe unit tests."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import discovery_stageB as B


def test_transient_is_nonsubstitutable():
    """dose-limited transient: oracle must strictly beat survey-then-park."""
    r = B.stage_b("dose_limited_transient", seed=0, device="cpu")
    assert r["verdict"] == "NON_SUBSTITUTABLE"
    assert r["headroom"] >= B.TAU_B
    assert r["id_oracle"] > r["id_survey_park"]


def test_static_landmarks_are_substitutable():
    """accumulation (fixed q*) and ff-distractor (static R) must be substitutable:
    survey-then-park matches the oracle."""
    for name in ("hidden_qstar_accumulation", "distractor_ffmin"):
        r = B.stage_b(name, seed=0, device="cpu")
        assert r["verdict"] == "SUBSTITUTABLE", f"{name}: {r['verdict']}"
        assert r["headroom"] < B.TAU_B


def test_separation_is_wide():
    """The positive/negative headroom gap should dwarf TAU_B (not a knife-edge)."""
    pos = B.stage_b("dose_limited_transient", seed=0, device="cpu")["headroom"]
    neg = max(B.stage_b(n, seed=0, device="cpu")["headroom"]
              for n in ("hidden_qstar_accumulation", "distractor_ffmin"))
    assert pos - neg > 3 * B.TAU_B, f"separation too small: pos={pos} neg={neg}"


def test_no_stageB_for_stageA_rejects():
    """Controls rejected at Stage A have no Stage-B spec."""
    assert B.stage_b("contrast_matching", seed=0, device="cpu") is None
    assert B.stage_b("fixed_peak_distractor", seed=0, device="cpu") is None
