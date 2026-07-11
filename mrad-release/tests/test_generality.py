"""generality unit tests — XRD assay generality + real-data replay (fast, no full run)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrad import discovery as D
from mrad.scenarios import xrd_transient as X
from mrad.replay import windowed as RR

DEV = torch.device("cpu"); DT = torch.float64


def test_bragg_monotonic_and_batched():
    a = np.linspace(X.A_LO, X.A_HI, 10)
    tt = X.bragg_2theta(a)
    assert tt.shape == a.shape
    assert np.all(np.diff(tt) < 0)          # larger lattice -> smaller 2theta
    assert isinstance(X.bragg_2theta(4.0), float)


def test_xrd_twin_survey_indist_resolve_dist():
    a = X.make_xrd_transient_assay(); rng = np.random.default_rng(0)
    z = a.propose_batch(rng, 256, DEV, DT)
    cs = D.chi2_survey_batch(a, z, z, DEV, DT)
    deltas = torch.stack([D.delta_batch(a, z, z, act, DEV, DT) for act in a.action_grid], 1)
    mx = deltas.max(1).values
    assert float((cs <= 3.0).float().mean()) > 0.5       # survey cannot resolve split
    assert float((mx >= 100.0).float().mean()) > 0.5     # high-res can


def test_discovery_finds_landmark_with_generic_library():
    a = X.make_xrd_transient_assay(); rng = np.random.default_rng(0)
    twins, _ = D.sample_twins_batched(a, 200, 3.0, 100.0, rng, batch_pairs=2048,
                                      max_rounds=40, device=DEV, dtype=DT)
    disc = D.discover(a, twins, rng)
    assert all(f in D.DESCRIPTOR_NAMES for f in disc["d1"]["features"])   # unchanged library
    assert abs(disc["corr_eta_landmark_d1"]) >= 0.9
    assert D.admission_verdict(disc, len(twins)) == "ADMITTED_mobile_ridge"


def test_transient_admits_static_rejects():
    seeds = list(range(40))
    trans = X.run_xrd_bank(0.8, 4, seeds, static=False)
    stat = X.run_xrd_bank(0.0, 20, seeds, static=True)
    assert trans["_headroom"] >= 0.15         # non-substitutable -> admit
    assert stat["_headroom"] < 0.15           # substitutable -> reject
    # MRAD beats every open-loop family member on the transient bank
    for n in ("survey_park", "best_fixed", "mean_timed", "periodic", "random"):
        assert trans["mrad"]["identified"] >= trans[n]["identified"]


def test_real_replay_synthetic_pipeline(tmp_path):
    p = tmp_path / "d.npz"; RR.make_synthetic(p, T=120)
    ds = RR.load_npz(p)
    assert ds.T == 120
    qstar, _ = RR.extract_qstar(ds)
    mob = RR.mobility_stat(qstar, ds.q)
    assert mob["mobility"] > 3.0                          # a mobile ridge exists
    dlo, dhi = RR.segment(qstar, "dynamic"); slo, shi = RR.segment(qstar, "static")
    assert np.ptp(qstar[dlo:dhi]) > np.ptp(qstar[slo:shi])   # dynamic drifts more
    rep = RR.replay_segment(qstar, dlo, dhi, RR.ReplayConfig(), seed=0)
    assert rep["mrad_beats_all_coverage"]                 # tracker dominates coverage
    assert rep["mrad_coverage_margin"]["ci_lo"] > 0
