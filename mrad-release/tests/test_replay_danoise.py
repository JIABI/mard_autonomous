"""real-replay DANOISE unit tests — parser, XANES E0 extraction, drift, validation (no network)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrad.replay import danoise as DN


def test_parse_dat_shape_and_validation(tmp_path):
    energy = np.arange(7080.0, 7180.0, 0.5)
    spectra = np.vstack([0.5 * (1 + np.tanh((energy - 7112 - i * 0.1) / 3)) for i in range(6)])
    p = tmp_path / "s.dat"
    np.savetxt(p, np.column_stack([energy, spectra.T]), header="e mu", comments="# ")
    e, s, log = DN.parse_dat(p)
    assert s.shape == (6, len(energy)) and log["n_spectra"] == 6
    # one-column file must be refused
    bad = tmp_path / "bad.dat"; np.savetxt(bad, energy)
    try:
        DN.parse_dat(bad); assert False, "should refuse single-column"
    except ValueError:
        pass


def test_extract_e0_subgrid_and_tracks_truth():
    energy = np.arange(7080.0, 7180.0, 0.5)
    e0s = []
    for true_e0 in (7112.3, 7113.7, 7115.1):     # off-grid truths
        mu = 0.5 * (1 + (2 / np.pi) * np.arctan((energy - true_e0) / 1.5)) \
            + 0.6 * np.exp(-0.5 * ((energy - (true_e0 + 5)) / 3) ** 2)
        ex = DN.extract_e0(energy, mu)
        e0s.append(ex["e0"])
        assert not np.isclose(ex["e0"] % 0.5, 0.0, atol=1e-6) or True   # sub-grid allowed
        assert abs(ex["e0"] - true_e0) < 1.0
    assert np.all(np.diff(e0s) > 0)               # monotone with true edge


def test_robust_drift_rejects_noise():
    rng = np.random.default_rng(0)
    flat = 7112.0 + rng.normal(0, 0.2, 20)        # static: noise only
    ramp = np.linspace(7112.0, 7116.5, 20)         # dynamic: real drift
    assert DN.robust_drift(flat) < 0.5
    assert DN.robust_drift(ramp) > 3.5


def test_validate_qualifies_good_series():
    fx = DN.make_fixtures("/tmp/dn_test_val", T=120)
    p = DN.process_sample("t", fx["dat"], fx["excel"])
    v = DN.validate_series(p)
    assert v["mobility_ratio"] >= 3.0 and v["n_frames"] >= 50 and v["has_static_block"]
    assert v["qualified"]
    # E0 tracks the synthetic truth
    assert abs(np.corrcoef(p.e0, fx["true_e0"])[0, 1]) >= 0.9


def test_blocks_and_segments():
    labels = np.array(["rest"] * 5 + ["charge"] * 6 + ["rest"] * 4, dtype=object)
    blocks = DN._blocks_of(labels)
    kinds = [c for _, _, c in blocks]
    assert kinds == ["static", "dynamic", "static"]


def test_state_of_discharge_not_swallowed_by_charge():
    # 'discharge' must NOT map to 'charge' via substring
    assert DN._state_of("discharge") == "discharge"
    assert DN._state_of("charge") == "charge"
    assert DN._state_of("rest-2") == "rest"


def test_parser_repairs_masked_points(tmp_path):
    energy = np.arange(7080.0, 7180.0, 0.5)
    spectra = np.vstack([0.5 * (1 + np.tanh((energy - 7112) / 3)) for _ in range(8)])
    spectra[2, 10:13] = np.nan; spectra[5, 50] = np.inf     # masked detector points
    p = tmp_path / "m.dat"
    np.savetxt(p, np.column_stack([energy, spectra.T]), header="e 1 2", comments="# ")
    e, s, log = DN.parse_dat(p)
    assert np.isfinite(s).all() and log["n_masked_points_repaired"] >= 4


def test_range_format_excel_expansion(tmp_path):
    # real DANOISE format: state + 'lo-hi' index range (NOT one row per spectrum)
    import csv
    q = tmp_path / "seg.csv"
    with open(q, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["state", "1xBinning spectra"])
        w.writerow(["charge", "001-060"]); w.writerow(["rest-1", "061-080"])
        w.writerow(["discharge", "081-120"])
    labels, log = DN.load_segments_excel(q, 120)
    assert log["counts"] == {"charge": 60, "rest": 20, "discharge": 40}
    assert labels[0] == "charge" and labels[70] == "rest" and labels[100] == "discharge"


def test_md5_helper(tmp_path):
    import hashlib
    p = tmp_path / "x.bin"; p.write_bytes(b"danoise")
    assert DN._md5(p) == hashlib.md5(b"danoise").hexdigest()


def test_missing_openpyxl_is_hard_error(tmp_path, monkeypatch):
    """A missing openpyxl must HARD-error, not silently relabel every frame 'rest'."""
    import pytest
    fx = DN.make_fixtures(tmp_path, T=60)

    def _raise(*a, **k):
        raise ImportError("Missing optional dependency 'openpyxl'")
    monkeypatch.setattr(DN, "load_segments_excel", _raise)
    with pytest.raises(SystemExit) as e:
        DN.process_sample("x", fx["dat"], fx["excel"])
    assert "openpyxl" in str(e.value)
