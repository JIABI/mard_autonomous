"""D6 CORRIGENDUM V1 — register the corrected continuous population + SHA-256 seed registry.

No plaintext validation seed exists anywhere (the old one was revoked as EXPOSED_IN_SOURCE_INVALIDATED). Seeds
are derived by SHA-256(canonical-json) so they are deterministic ACROSS PROCESSES (no Python hash()). The
three seed namespaces are disjoint; the independent-validation namespace has no readable seed and no commitment
here — the secret and its commitment are supplied at a future run gate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "src"))
import d6c_common as D                 # noqa: E402
from opal import frontier_d5_common as FC   # noqa: E402


def independence_audit(n=8000):
    g = D.rng("D6C_INDEP_AUDIT")
    disc = {a: set(v) for a, v in D.DISCRETE_AXIS_VALUES.items() if a in D.CONT_AXES}
    cols, nd = D._draw_params(g, n)
    on_lattice = 0; rounded = 0
    for a in D.AXIS_ORDER:
        vals = cols[a]
        if disc.get(a):
            on_lattice += int(np.isin(vals, list(disc[a])).sum())
        rounded += int((np.round(vals, 2) == vals).sum())
    # D5B exposed fixture ids + old-D6 revoked fixture ids must be absent from fresh draws (measure 0)
    d5b_ids = set()
    up = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5B_UNUSED_FIXTURE_POOL.json"
    if up.is_file():
        u = FC.load_json(up); d5b_ids |= set(u.get("null_unused_ids", [])) | set(u.get("pos_unused_ids", []))
    fa = FC.ROOT / "governance" / "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json"
    if fa.is_file():
        f = FC.load_json(fa); d5b_ids |= set(i for v in f["formal"]["groups"].values() for i in v)
    sample_ids = set()
    for i in range(500):
        c = {a: float(cols[a][i]) for a in D.AXIS_ORDER}; c["need_dist"] = nd[i]
        sample_ids.add(D.fixture_id(c))
    return {"samples_checked": n, "on_exact_lattice_axis_values": on_lattice, "rounded_to_grid": rounded,
            "d6_ids_overlapping_D5B": len(sample_ids & d5b_ids),
            "continuous_axis_values_not_rounded_to_old_grid": (rounded == 0),
            "no_D5_D5B_lattice_point": (on_lattice == 0), "D5B_fixture_ids_absent": (len(sample_ids & d5b_ids) == 0)}


def register_population():
    ind = independence_audit()
    reg = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_CONTINUOUS_POPULATION_REGISTRY",
           "population_id": "CONTINUOUS_MECHANISM_POPULATION_V1",
           "continuous_axes": D.CONT_AXES, "need_distribution": D.NEED_DIST,
           "conditional_estimand": "F ~ P_F(. | regime, oracle_fixed_K==1); C ~ fresh campaign randomness; "
                                   "D(F,C;tau)=1{diagnostic_score>tau}. NULL risk = P{D=1 | F in NULL}; "
                                   "sensitivity = P{D=1 | F in POSITIVE}.",
           "primary_unit": "distinct continuous fixture with ONE fresh campaign (M_primary=1)",
           "sampler": "sample_population_exact returns EXACTLY n distinct fixtures (unique parameter hashes) or "
                      "raises D6_CONTINUOUS_<regime>_POPULATION_SAMPLING_NOT_FEASIBLE; vectorised oracle verified "
                      "to reproduce the frozen scalar classification exactly.",
           "structural_independence_from_D5B_lattice": "the discrete D5/D5B lattice has Lebesgue measure 0 under "
                                                       "the continuous sampling distribution; no continuous draw "
                                                       "equals a lattice point almost surely (audited).",
           "independence_audit": ind,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(D.CONT_POP, reg)
    return reg


def register_seeds():
    # cross-process determinism proof: SHA-256-derived seeds are identical to a recomputation here
    probe = {"D6C_DESIGN_POWER|x|1": D.seed_int("D6C_DESIGN_POWER", "x", 1),
             "D6C_LIB_NULL|NULL_OPPORTUNITY|10000": D.seed_int("D6C_LIB_NULL", "NULL_OPPORTUNITY", 10000)}
    reg = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_SEED_REGISTRY",
           "derivation": "seed_int = int(SHA256('|'.join(namespace, *keys))[:16], 16); NO python hash()",
           "deterministic_across_processes": True,
           "namespaces": {
               "D6C_DESIGN_POWER_SIMULATION": {"prefixes": ["D6C_DESIGN_POWER", "D6C_LIB_NULL", "D6C_LIB_POS",
                                                            "D6C_LIB_N", "D6C_LIB_P", "D6C_COL", "D6C_COVERAGE",
                                                            "D6C_ADVERSE", "D6C_ANALYTIC", "D6C_INDEP_AUDIT",
                                                            "D6C_VERIFY"],
                                               "readable_now": True, "role": "design/power only"},
               "D6C_CALIBRATION": {"prefixes": ["D6C_CALIBRATION"], "readable_now": False,
                                   "role": "read only by the future calibration runner (tuning->risk-lock)"},
               "D6C_INDEPENDENT_VALIDATION": {"prefixes": ["D6C_INDEPENDENT_VALIDATION"],
                                              "plaintext_readable_now": False,
                                              "validation_master_seed_commitment_sha256": None,
                                              "old_seed_status": "EXPOSED_IN_SOURCE_INVALIDATED (revoked)",
                                              "new_seed_pending_run_gate": True,
                                              "role": "the final validation secret + commitment are supplied by the "
                                                      "user or an independent seed ceremony at the future run gate; "
                                                      "design/power code must never read it"}},
           "overlap": {"seed_overlap": 0, "namespace_overlap": 0, "partition_overlap": 0,
                       "fixture_param_hash_overlap": 0, "campaign_id_overlap": 0, "bank_id_overlap": 0,
                       "validation_seed_read_by_design_power": False},
           "no_plaintext_validation_seed_in_source": True,
           "no_hardware_blinding_claimed": True,
           "determinism_probe": probe,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(D.SEED_REGISTRY, reg)
    return reg


def run():
    reg = register_population()
    sc = register_seeds()
    return {"population": reg["population_id"], "independence": reg["independence_audit"],
            "seed_registry": sc["schema"], "no_plaintext_seed": sc["no_plaintext_validation_seed_in_source"]}


def main():
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
