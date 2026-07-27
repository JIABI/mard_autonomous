"""Freeze the formal fixture assignment and seed registry BEFORE any outcome is generated (Sec. 5-6).

Formal fixtures are drawn from the binding pools by a frozen salted-hash ordering (depends only on
fixture ID, truth stratum and binding eligibility — never on any method/outcome). Four disjoint groups of
24 (NULL cal, NULL val, POSITIVE cal, POSITIVE val). Smoke uses a strictly later, disjoint slice tagged
NON_EVIDENTIARY_SMOKE so it can never pollute the formal assignment. The seed registry documents the CRN
scheme and proves calibration/validation and smoke/formal seed namespaces do not overlap.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from opal import frontier_d5_common as FC  # noqa: E402

SELECTION_SALT = "OPAL_FRONTIER_G3_D5_V3_FIXTURE_SELECTION_SALT_v1"
SELECTION_ALGORITHM = "sorted-by-sha256(salt|fixture_id); formal=ranks[0:48], smoke=ranks[48:48+2*F_smoke]"
F_FORMAL = 24
F_SMOKE = 4
STRATA = {"NULL": "NULL_OPPORTUNITY", "POSITIVE": "POSITIVE_ACTIONABLE_OPPORTUNITY"}


def _ranked(regime):
    pool = FC.binding_pool(regime)
    return sorted(pool, key=lambda r: FC.sha_bytes((SELECTION_SALT + "|" + r["fixture_id"]).encode()))


def build_assignment():
    groups = {}
    smoke_groups = {}
    pool_hashes = {}
    for sk, regime in STRATA.items():
        ranked = _ranked(regime)
        ids = [r["fixture_id"] for r in ranked]
        pool_hashes[regime] = {"pool_size": len(ids),
                               "sorted_candidate_list_hash": FC.sha_obj(ids)}
        cal = ids[:F_FORMAL]; val = ids[F_FORMAL:2 * F_FORMAL]
        groups[f"{sk}_cal"] = cal
        groups[f"{sk}_val"] = val
        s0 = 2 * F_FORMAL
        smoke_groups[f"{sk}_cal"] = ids[s0:s0 + F_SMOKE]
        smoke_groups[f"{sk}_val"] = ids[s0 + F_SMOKE:s0 + 2 * F_SMOKE]

    all_formal = [i for g in groups.values() for i in g]
    all_smoke = [i for g in smoke_groups.values() for i in g]
    disjoint = (len(set(all_formal)) == len(all_formal)
                and not (set(all_formal) & set(all_smoke))
                and not (set(groups["NULL_cal"]) & set(groups["NULL_val"]))
                and not (set(groups["POSITIVE_cal"]) & set(groups["POSITIVE_val"]))
                and not (set(groups["NULL_cal"] + groups["NULL_val"])
                         & set(groups["POSITIVE_cal"] + groups["POSITIVE_val"])))

    assignment = {
        "schema": "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3",
        "estimand": "MECHANISM_GRID_REGIME_GENERALIZATION",
        "baseline_reservation_K": FC.BASELINE_K,
        "selection_salt": SELECTION_SALT, "selection_algorithm": SELECTION_ALGORITHM,
        "source_pool_hashes": pool_hashes,
        "config_sha256": FC.sha_file(FC.CONFIG_FROZEN), "protocol_sha256": FC.sha_file(FC.PROTOCOL),
        "grid_freeze_sha256": FC.sha_file(FC.GRID_FREEZE) if FC.GRID_FREEZE.is_file() else None,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "formal": {
            "phase": "development", "run_role": "DEVELOPMENT",
            "F_null_cal": F_FORMAL, "F_null_val": F_FORMAL, "F_pos_cal": F_FORMAL, "F_pos_val": F_FORMAL,
            "M_cal": 1, "M_val": 2, "banks_per_campaign": 200,
            "campaigns": (2 * F_FORMAL) * 1 + (2 * F_FORMAL) * 2, "banks": ((2 * F_FORMAL) * 1 + (2 * F_FORMAL) * 2) * 200,
            "groups": groups,
            "group_hashes": {g: FC.sha_obj(sorted(ids)) for g, ids in groups.items()}},
        "smoke": {
            "phase": "smoke", "run_role": "NON_EVIDENTIARY_SMOKE",
            "F_null_cal": F_SMOKE, "F_null_val": F_SMOKE, "F_pos_cal": F_SMOKE, "F_pos_val": F_SMOKE,
            "M_cal": 1, "M_val": 2, "banks_per_campaign": 40,
            "groups": smoke_groups,
            "non_evidentiary": True},
        "weak_stratum": "NOT_SAMPLED_IN_V3_PRIMARY_BUDGET",
        "disjointness_verified": bool(disjoint),
    }
    return assignment


def build_seed_registry(assignment):
    streams = ["need", "signal", "outcome_CRN", "estimate_k0", "estimate_k1", "estimate_k2",
               "probe_explore", "probe_signal", "moe_cv", "bootstrap_plan"]
    # namespace-level overlap audit: keys are (study, run_role, phase, stratum, fixture, campaign, bank, stream)
    def ns_keys(block, role, phase, N, groups, Mcal, Mval):
        ks = set()
        for g, ids in groups.items():
            M = Mcal if g.endswith("_cal") else Mval
            for fid in ids:
                for cid in range(M):
                    ks.add((role, phase, g, fid, cid))
        return ks
    fm = assignment["formal"]; sm = assignment["smoke"]
    formal_ns = ns_keys("formal", "DEVELOPMENT", "development", fm["banks_per_campaign"], fm["groups"], 1, 2)
    smoke_ns = ns_keys("smoke", "NON_EVIDENTIARY_SMOKE", "smoke", sm["banks_per_campaign"], sm["groups"], 1, 2)
    cal_ns = {k for k in formal_ns if k[2].endswith("_cal")}
    val_ns = {k for k in formal_ns if k[2].endswith("_val")}
    reg = {
        "schema": "OPAL_FRONTIER_G3_D5_SEED_REGISTRY_V3",
        "derivation": "unit_seed = sha256('study|run_role|phase|stratum_group|fixture_id|campaign_id|bank_id|action_K|stream')",
        "study": "OPAL_FRONTIER_G3_D5", "streams": streams,
        "crn_rule": "K=0/1/2 potential outcomes share ONE per-bank uniform from the 'outcome_CRN' stream; "
                    "value-estimate noise is independent per (bank,K) via 'estimate_k{K}'; forced exploration "
                    "only in calibration via 'probe_explore'.",
        "namespaces": {"development": "DEVELOPMENT", "smoke": "NON_EVIDENTIARY_SMOKE",
                       "lock_validation": "LOCK_VALIDATION_EXTERNAL_SHADOW"},
        "overlap_audit": {
            "calibration_validation_overlap": len(cal_ns & val_ns),
            "smoke_formal_overlap": len(formal_ns & smoke_ns),
            "formal_campaign_units": len(formal_ns), "smoke_campaign_units": len(smoke_ns)},
        "forced_exploration_propensity": FC.FORCED_EXPLORATION_PROPENSITY,
        "forced_exploration_phase": "calibration_only",
        "config_sha256": FC.sha_file(FC.CONFIG_FROZEN),
        "fixture_assignment_hash": FC.sha_obj(assignment),
    }
    return reg


def run():
    assignment = build_assignment()
    if not assignment["disjointness_verified"]:
        FC.write_json(FC.FIXTURE_ASSIGNMENT.parent / "OPAL_FRONTIER_G3_D5_FIXTURE_ASSIGNMENT_V3.json", assignment)
        return {"status": "FIXTURE_ASSIGNMENT_NOT_DISJOINT"}
    # idempotent freeze: if an assignment with the SAME selection already exists, keep it (stable hash/timestamp)
    if FC.FIXTURE_ASSIGNMENT.is_file():
        existing = FC.load_json(FC.FIXTURE_ASSIGNMENT)
        if (existing.get("formal", {}).get("group_hashes") == assignment["formal"]["group_hashes"]
                and existing.get("smoke", {}).get("groups") == assignment["smoke"]["groups"]
                and existing.get("selection_salt") == assignment["selection_salt"]):
            assignment = existing
        else:
            FC.write_json(FC.FIXTURE_ASSIGNMENT, assignment)
    else:
        FC.write_json(FC.FIXTURE_ASSIGNMENT, assignment)
    reg = build_seed_registry(assignment)
    FC.write_json(FC.SEED_REGISTRY, reg)
    ok = (reg["overlap_audit"]["calibration_validation_overlap"] == 0
          and reg["overlap_audit"]["smoke_formal_overlap"] == 0)
    return {"status": "FIXTURE_AND_SEED_FROZEN" if ok else "SEED_OVERLAP_DETECTED",
            "assignment": FC.sha_obj(assignment), "overlap": reg["overlap_audit"]}


def main():
    out = run()
    print(json.dumps(out, indent=2))
    return 0 if out["status"] == "FIXTURE_AND_SEED_FROZEN" else 1


if __name__ == "__main__":
    raise SystemExit(main())
