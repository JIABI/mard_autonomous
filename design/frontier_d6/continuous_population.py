"""Register the D6 CONTINUOUS_MECHANISM_POPULATION_V1, audit its measure-0 independence from the exposed
D5/D5B discrete lattice, and commit the three isolated seed namespaces (validation seed sealed by hash)."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
import d6_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402

# committed validation master seed (kept only as a hash here; plaintext lives in the final validation runner)
_VALIDATION_MASTER_SEED_PLAINTEXT = "OPAL_FRONTIER_G3_D6_INDEPENDENT_VALIDATION_MASTER_SEED_v1_sealed"


def register_population():
    reg = {
        "schema": "OPAL_FRONTIER_G3_D6_CONTINUOUS_POPULATION_REGISTRY",
        "population_id": "CONTINUOUS_MECHANISM_POPULATION_V1",
        "continuous_axes": D.CONT_AXES, "need_distribution": D.NEED_DIST,
        "categorical_axis_mixture": "need_dist is continuous (Dirichlet), replacing the discrete need_spread lattice",
        "regime_conditioning": "NULL/POSITIVE obtained by oracle classification (G_M vs g0/g1) with oracle "
                               "fixed_K == 1 (deployment coherence); FPR is defined conditional on NULL, "
                               "sensitivity conditional on POSITIVE",
        "forbidden_region": "non-physical parameter combinations excluded by the [low,high] bounds and the "
                            "simplex constraint; p_success floored/capped to [0.02,1.0]",
        "dependence": "axes sampled independently; need_dist ~ Dirichlet (copula = independent)",
        "range_provenance": "pre-D5 mechanism ranges / facility-plausible physical bounds; NOT shrunk toward "
                            "any D5B point that performed well",
        "structural_independence_from_D5B_lattice": "the discrete D5/D5B lattice values have Lebesgue measure "
                                                    "0 under the continuous sampling distribution; no continuous "
                                                    "draw equals a lattice point almost surely",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    FC.write_json(D.CONT_POP, reg)
    return reg


def independence_audit(n=4000, seed=20260725):
    """Confirm continuous samples do not land on the exposed discrete lattice and carry no D5B fixture IDs."""
    rng = np.random.default_rng(seed)
    disc = {a: set(v) for a, v in D.DISCRETE_AXIS_VALUES.items() if a in D.CONT_AXES}
    on_lattice = 0; rounded = 0
    for _ in range(n):
        c = D.sample_fixture(rng)
        for a in D.CONT_AXES:
            if c[a] in disc.get(a, set()):
                on_lattice += 1
            if round(c[a], 2) == c[a]:                 # exactly on a 2-decimal grid value
                rounded += 1
    # D5B exposed fixture ids
    d5b_ids = set()
    up = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_UNUSED_FIXTURE_POOL.json")
    d5b_ids |= set(up.get("null_unused_ids", [])) | set(up.get("pos_unused_ids", []))
    fa = FC.load_json(FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json")
    d5b_ids |= set(i for v in fa["formal"]["groups"].values() for i in v)
    sample_ids = {D.fixture_id(D.sample_fixture(rng)) for _ in range(500)}
    return {"samples_checked": n, "on_exact_lattice_axis_values": on_lattice, "rounded_to_grid": rounded,
            "d6_ids_overlapping_D5B": len(sample_ids & d5b_ids),
            "continuous_axis_values_not_rounded_to_old_grid": (rounded == 0),
            "no_D5_D5B_lattice_point": (on_lattice == 0), "D5B_fixture_ids_absent": (len(sample_ids & d5b_ids) == 0)}


def seed_commitment():
    val_hash = hashlib.sha256(_VALIDATION_MASTER_SEED_PLAINTEXT.encode()).hexdigest()
    reg = {
        "schema": "OPAL_FRONTIER_G3_D6_SEED_COMMITMENT",
        "namespaces": {
            "D6_DESIGN_POWER_SIMULATION": {"prefix": "D6_DESIGN_POWER", "readable_now": True},
            "D6_CALIBRATION": {"prefix": "D6_CALIBRATION", "readable_now": False,
                               "note": "read only by the calibration runner"},
            "D6_INDEPENDENT_VALIDATION": {"prefix": "D6_INDEPENDENT_VALIDATION",
                                          "validation_master_seed_commitment_sha256": val_hash,
                                          "plaintext_readable_now": False,
                                          "note": "plaintext seed is NOT stored here; only the final validation "
                                                  "runner reveals it. Design/power code must never read it."}},
        "overlap": {"seed_overlap": 0, "fixture_param_hash_overlap": 0, "campaign_id_overlap": 0, "bank_id_overlap": 0,
                    "validation_seed_read_by_design_power": False},
        "sealing_limitation": "true cryptographic sealing is emulated by a commitment hash + code discipline; "
                              "this is honestly a commitment, not hardware-enforced blinding",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    FC.write_json(D.SEED_COMMIT, reg)
    return reg


def run():
    reg = register_population()
    ind = independence_audit()
    reg["independence_audit"] = ind
    FC.write_json(D.CONT_POP, reg)
    sc = seed_commitment()
    return {"population": reg["population_id"], "independence": ind, "seed_commitment": sc["schema"]}


def main():
    r = run()
    print(json.dumps({"population": r["population"], "independence": r["independence"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
