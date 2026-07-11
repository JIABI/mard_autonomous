"""N1 discovery unit tests (batched API; wiring + criteria, not the full suite).
These run on CPU-torch (fp64) and must pass on any box."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from idcoh import discovery as D

DEV = torch.device("cpu")
DT = torch.float64


def test_all_assays_forward_and_descriptors():
    rng = np.random.default_rng(0)
    for name in D.ASSAYS:
        a = D.ASSAYS[name]()
        z = a.propose_batch(rng, 8, DEV, DT)
        cs = D.chi2_survey_batch(a, z, z, DEV, DT)
        deltas = torch.stack([D.delta_batch(a, z, z, act, DEV, DT) for act in a.action_grid], dim=1)
        desc = D.descriptors_batch(a, z, z, DEV, DT)
        assert cs.shape == (8,) and torch.isfinite(cs).all()
        assert deltas.shape == (8, len(a.action_grid)) and torch.isfinite(deltas).all()
        assert desc.shape == (8, len(D.DESCRIPTOR_NAMES)) and np.isfinite(desc).all()


def test_landmark_assays_produce_survey_indistinguishable_twins():
    """S(q) assays must have a twin family (survey-indist + resolve-dist)."""
    a = D.make_sq_assay("dose_limited_transient")
    twins, stats = D.sample_twins_batched(
        a, n_target=10, tau_survey=3.0, tau_resolve=100.0,
        rng=np.random.default_rng(0), batch_pairs=512, max_rounds=40, device=DEV, dtype=DT)
    assert len(twins) >= 10, f"S(q) produced too few twins: {len(twins)}"
    assert stats["accept_rate"] > 0


def test_fixed_peak_distractor_is_stage_a_immobile():
    """The fixed-location-peak distractor must be a Stage-A immobile reject."""
    r = D.run_assay("fixed_peak_distractor", n_target=120, seed=0, device="cpu")
    assert r["admission"] == "NOT_ADMITTED_ridge_immobile", \
        f"fixed_peak wrong stage-A verdict: {r['admission']}"


def test_ffmin_distractor_is_stage_a_mobile():
    """The form-factor-min distractor IS a mobile R-tracker (adjudication finding)."""
    r = D.run_assay("distractor_ffmin", n_target=200, seed=0, device="cpu")
    disc = r["discovery"]
    assert r["admission"] == "ADMITTED_mobile_ridge", f"ff-distractor: {r['admission']}"
    assert abs(disc["corr_eta_landmark_d1"]) >= 0.85   # recovers R_bar


def test_positive_control_recovers_qstar_without_naming_it():
    """dose-limited: discovered eta (d=1) correlates with true q* — and q* is NOT
    a descriptor name in the library."""
    assert "qstar" not in D.DESCRIPTOR_NAMES
    assert not any("qstar" in n or "q_star" in n for n in D.DESCRIPTOR_NAMES)
    r = D.run_assay("dose_limited_transient", seed=0, smoke=True, device="cpu")
    disc = r["discovery"]
    assert r["admission"] == "ADMITTED_mobile_ridge"
    assert disc["corr_eta_landmark_d1"] is not None
    assert abs(disc["corr_eta_landmark_d1"]) >= 0.8   # strong even on the 30-twin smoke


def test_delta_positive_and_finite():
    """Delta = ||F+ - F-||^2_Sigma / cost; non-negative and finite, batched fp64."""
    a = D.make_sq_assay("t"); rng = np.random.default_rng(1)
    z = a.propose_batch(rng, 8, DEV, DT)
    for act in (a.action_grid[0], a.action_grid[10], a.action_grid[-1]):
        d = D.delta_batch(a, z, z, act, DEV, DT)
        assert d.shape == (8,) and (d >= 0).all() and torch.isfinite(d).all()


def test_fp64_enforced():
    a = D.make_sq_assay("t"); rng = np.random.default_rng(2)
    z = a.propose_batch(rng, 4, DEV, DT)
    F = a.forward_batch(z, "plus", a.survey_action, DEV, DT)
    assert F.dtype == torch.float64
