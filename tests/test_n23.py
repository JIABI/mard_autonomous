"""N2+N3 unit tests — pure-statistics parts (fast; no simulator runs)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scripts.n23 as N


def test_make_banks_span_and_disjoint_seeds():
    banks = N.make_banks(smoke=False)
    assert 20 <= len(banks) <= 24
    # tune/pool/eval seed ranges disjoint within and across banks
    seen = set()
    for b in banks:
        s = set(b["tune"]) | set(b["pool"]) | set(b["eval"])
        assert not (s & seen), f"seed overlap at {b['name']}"
        seen |= s


def test_config_guard_refuses_smoke_artifact():
    """The provenance guard must reject a smoke-config stage against the full config."""
    reg = N._registered_config()
    smoke_blob = {"_config": N._cfg_block(smoke=True)}
    ok, why = N._validate_cfg("n3c", smoke_blob, reg)
    assert not ok and "smoke" in why
    full_blob = {"_config": N._cfg_block(smoke=False)}
    ok2, _ = N._validate_cfg("n3c", full_blob, reg)
    assert ok2
    # a pre-provenance artifact (no _config) is also refused
    ok3, why3 = N._validate_cfg("n3c", {}, reg)
    assert not ok3 and "_config" in why3


def test_lcb_monotonic_in_delta_and_below_mean():
    # higher delta -> higher (less conservative) LCB; all LCBs <= point est mean
    pool = np.random.default_rng(0).normal(0.3, 0.5, 200)
    ests, lcbs = N._resample_estimates(pool, budget=40, n_resample=20, n_boot=300, seed=1)
    m = ests.mean()
    lo = np.mean(lcbs[0.05]); mid = np.mean(lcbs[0.10]); hi = np.mean(lcbs[0.20])
    assert lo <= mid <= hi, "LCB must increase with delta"
    assert hi <= m + 1e-9, "LCB must sit below the point estimate mean"


def test_certificate_conservative_on_clear_negative_pool():
    """A pool with true headroom ~0 must (almost) never yield LCB >= TAU_B."""
    pool = np.random.default_rng(2).normal(0.0, 0.5, 300)   # true headroom 0
    _, lcbs = N._resample_estimates(pool, budget=40, n_resample=200, n_boot=400, seed=3)
    for d in N.DELTAS:
        fa = float(np.mean(lcbs[d] >= N.TAU_B))
        assert fa <= d + 0.02, f"clear-negative false-admit {fa} exceeds delta {d}"


def test_certificate_admits_clear_positive_pool():
    """A pool with true headroom well above TAU_B must be admitted often."""
    pool = np.random.default_rng(4).normal(0.35, 0.5, 300)
    _, lcbs = N._resample_estimates(pool, budget=40, n_resample=100, n_boot=400, seed=5)
    padm = float(np.mean(lcbs[0.10] >= N.TAU_B))
    assert padm >= 0.4, f"clear positive admitted only {padm} of the time"


def test_paired_headroom_signs():
    orc = {(0, 0): 1, (1, 0): 1, (2, 0): 0}
    ol = {(0, 0): 0, (1, 0): 1, (2, 0): 0}
    hp = N._paired_headroom(orc, ol, sorted(orc))
    assert hp.tolist() == [1, 0, 0] and hp.mean() == 1 / 3


def test_anchor_map_covers_stageB_controls():
    # every hostable anchor control has a real Stage-B spec
    for name, cfg in N.ANCHOR_MAP.items():
        if name != "fixed_peak_distractor":
            assert name in N.SB.STAGE_B_SPECS, f"{name} missing Stage-B spec"
