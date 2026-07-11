"""Schema-drift regression: run report()/n4b_report() against fixture JSONs COPIED
FROM REAL RUNS (tests/fixtures/n4/), so that if real_admit()/real_replay() change
their emitted schema without updating the consumers, pytest fails here -- not in a
terminal on the A100.

The fixtures were captured from an actual `./scripts/run_n4.sh all` + `real-all`
(DANOISE, backend=danoise, is_synthetic=False)."""
from __future__ import annotations
import json
import shutil
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.n4 as N4

FIX = Path(__file__).parent / "fixtures" / "n4"
CANON_ADMIT = {"backend", "sample", "is_synthetic", "landmark", "n_frames",
               "localization_sigma", "dynamic_block", "static_block", "dynamic_drift",
               "static_drift", "dynamic_mobility", "static_mobility", "dynamic_admit",
               "static_reject", "landmark_track"}
CANON_REPLAY = {"backend", "sample", "is_synthetic", "segment", "replay",
                "tracker_dominates", "honesty"}


def _seed_out(tmp_path, monkeypatch):
    out = tmp_path / "n4"; figs = out / "figs"; figs.mkdir(parents=True)
    for j in FIX.glob("*.json"):
        shutil.copy(j, out / j.name)
    monkeypatch.setattr(N4, "OUT", out)
    monkeypatch.setattr(N4, "FIGS", figs)
    return out


def test_real_fixtures_match_canonical_schema():
    ra = json.loads((FIX / "real_admit.json").read_text())
    rr = json.loads((FIX / "real_replay.json").read_text())
    assert CANON_ADMIT <= set(ra), f"real_admit missing: {CANON_ADMIT - set(ra)}"
    assert CANON_REPLAY <= set(rr), f"real_replay missing: {CANON_REPLAY - set(rr)}"
    assert ra["backend"] == "danoise" and ra["is_synthetic"] is False


def test_combined_report_runs_on_real_schema(tmp_path, monkeypatch):
    """report() must render N4a + N4b against the REAL DANOISE schema (this is the
    exact path that crashed on is_synthetic then T)."""
    out = _seed_out(tmp_path, monkeypatch)
    verdict = N4.report(smoke=False)
    md = (out / "N4_REPORT.md").read_text()
    assert "## N4a-1 F-check" in md and "## N4b Real-data replay" in md
    assert "backend: **danoise**".lower() in md.lower() or "danoise" in md
    assert verdict in ("PASS", "PARTIAL", "FAIL")


def test_n4b_report_runs_on_real_schema(tmp_path, monkeypatch):
    out = _seed_out(tmp_path, monkeypatch)
    verdict = N4.n4b_report(smoke=False)
    md = (out / "N4B_REPORT.md").read_text()
    assert "Validation table" in md and "Tracking replay" in md
    assert "10.5281/zenodo.14922524" in md          # provenance DOI
    assert verdict.startswith(("PASS", "PARTIAL", "NOT_QUALIFIED"))


def test_real_replay_no_dynamic_segment_fails_loudly(monkeypatch):
    """real_replay must raise a clear SystemExit (not TypeError on None) when the
    primary series has no dynamic/charge/discharge segment."""
    import numpy as np, pytest
    from idcoh import danoise as DN
    T = 20
    p = DN.Processed(
        name="allrest", energy=np.arange(7080.0, 7180.0, 0.5),
        frames=np.zeros((T, 200)), e0=np.full(T, 7112.0), e0_sigma=np.full(T, 0.1),
        white_line=np.full(T, 7117.0),
        labels=np.array(["rest"] * T, dtype=object), provenance={})
    monkeypatch.setattr(N4, "_danoise_primary", lambda: p)
    with pytest.raises(SystemExit) as e:
        N4.real_replay(smoke=False)
    assert "dynamic" in str(e.value).lower()


def test_report_consumers_read_only_canonical_keys():
    """Guard: the report source must not reference removed generic-schema keys
    (ra['T'], ra['Q'], ra['mobility'], ra['qstar']) that the real stages never emit."""
    src = Path(N4.__file__).read_text()
    for dead in ('ra["T"]', 'ra["Q"]', 'ra["mobility"]', 'ra["qstar"]',
                 "ra['T']", "ra['Q']", "ra['mobility']", "ra['qstar']"):
        assert dead not in src, f"report still references removed key {dead}"
