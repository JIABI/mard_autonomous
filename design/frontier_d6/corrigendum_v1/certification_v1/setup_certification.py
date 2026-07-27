"""OPAL-FRONTIER G3-D6 Independent Design Certification V1 — setup (steps 3-5).

Writes, BEFORE any certification simulation runs:
  * governance/OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_PRESNAPSHOT.json  (SHA-256 of every relevant frozen file)
  * governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS_SUPERSESSION.json
  * config/opal_frontier_g3_d6_design_certification_v1.json           (the FROZEN certification contract)

The old corrigendum readiness is NOT overwritten (kept for audit); it is SUPERSEDED — it can no longer grant
implementation permission. Implementation is unlocked only if this independent certification PASSes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC   # noqa: E402

GOV = ROOT / "governance"
PRESNAP = GOV / "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_PRESNAPSHOT.json"
SUPERSESSION = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS_SUPERSESSION.json"
CONTRACT = ROOT / "config" / "opal_frontier_g3_d6_design_certification_v1.json"
OLD_READINESS = GOV / "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS.json"
SELECTED = ROOT / "reports" / "opal_frontier_g3_d6_design_corrigendum_v1" / "15_selected_design.csv"

# the FROZEN certification contract (written verbatim; sample sizes are NOT changed)
CONTRACT_DOC = {
    "study": "OPAL_FRONTIER_G3_D6",
    "task": "INDEPENDENT_DESIGN_CERTIFICATION_V1",
    "design_only": True,
    "selected_design_frozen": True,
    "candidate_reselection_permitted": False,
    "sample_size_change_permitted": False,
    "n_tune_campaigns": 140,
    "n_lock_campaigns": 500,
    "n_null_val_campaigns": 400,
    "n_pos_val_campaigns": 500,
    "n_pos_cal_campaigns": 0,
    "campaigns_per_fixture": 1,
    "banks_per_campaign": 200,
    "total_campaigns_per_outer_rep": 1540,
    "total_banks_per_outer_rep": 308000,
    "r_cert": 5000,
    "joint_assurance_min": 0.90,
    "joint_assurance_cp_lower_min": 0.80,
    "joint_assurance_cp_alpha_one_sided": 0.01,
    "joint_assurance_mc_ci_level": 0.99,
    "joint_assurance_mc_halfwidth_max": 0.03,
    "sensitivity_is_estimation_only": True,
    "sensitivity_minimum_binding_claim": None,
    "sensitivity_ci_level": 0.95,
    "sensitivity_ci_halfwidth_max": 0.05,
    "fallback_probability_max": 0.10,
    "fallback_cp_upper_alpha_one_sided": 0.01,
    "future_validation_seed_access_permitted": False,
    # implementation-detail parameters of the certification population (NOT part of the frozen scientific design;
    # they only control how the independent certification sample is drawn / how coverage OCs are simulated)
    "certification_namespace": "OPAL_FRONTIER_G3_D6_INDEPENDENT_DESIGN_CERTIFICATION_V1",
    "certification_library_null": 100000,
    "certification_library_pos": 40000,
    "coverage_oc_R": 40000,
    "adverse_oc_R": 40000,
    "empirical_coverage_error_threshold": 0.005,
    "checkpoint_batch": 250,
}


def _hash_dir(d: Path, pattern="*"):
    out = {}
    if d.is_dir():
        for p in sorted(d.glob(pattern)):
            if p.is_file():
                out[str(p.relative_to(ROOT))] = FC.sha_file(p)
    return out


def snapshot():
    files = {}
    # D6 corrigendum V1 design + reports + governance + config
    for rel in [
        "protocol/OPAL_FRONTIER_G3_D6_PREREGISTRATION_CORRIGENDUM_V1.md",
        "config/opal_frontier_g3_d6_corrigendum_v1.template.json",
        "config/opal_frontier_g3_d6_corrigendum_v1_frozen.json",
        "governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS.json",
        "governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_FREEZE_MANIFEST.json",
        "governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_SEED_REGISTRY.json",
        "governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_CONTINUOUS_POPULATION_REGISTRY.json",
        "governance/OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json",
        "governance/OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json",
        "governance/OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json",
    ]:
        p = ROOT / rel
        if p.is_file():
            files[rel] = FC.sha_file(p)
    files.update(_hash_dir(ROOT / "reports" / "opal_frontier_g3_d6_design_corrigendum_v1", "*"))
    files.update(_hash_dir(ROOT / "design" / "frontier_d6" / "corrigendum_v1", "*.py"))
    # the full governance frozen-evidence set (D1-D5, D3B, S2/D4, D5B, D6) — the immutability baseline
    files.update(_hash_dir(GOV, "*.json"))
    snap = {"schema": "OPAL_FRONTIER_G3_D6_CERTIFICATION_V1_PRESNAPSHOT",
            "purpose": "immutable pre-certification snapshot; certification writes only NEW paths",
            "selected_design_row_sha256": (FC.sha_file(SELECTED) if SELECTED.is_file() else None),
            "provisional_readiness_sha256": (FC.sha_file(OLD_READINESS) if OLD_READINESS.is_file() else None),
            "provisional_readiness_status": (FC.load_json(OLD_READINESS).get("status") if OLD_READINESS.is_file() else None),
            "n_files": len(files), "files": files,
            "governance_tree_hash": FC.sha_obj({k: v for k, v in files.items() if k.startswith("governance/")}),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(PRESNAP, snap)
    return snap


def supersession(snap):
    doc = {"schema": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS_SUPERSESSION",
           "superseded_readiness_path": "governance/OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS.json",
           "superseded_readiness_sha256": snap["provisional_readiness_sha256"],
           "superseded_readiness_status_was": snap["provisional_readiness_status"],
           "reason": "the corrigendum readiness assurance (point 0.934, exact CP lower 0.9176) was computed on the "
                     "SAME R_OUTER=1500 simulation used to search/rank the 24 candidate designs; that estimate is "
                     "selection-optimistic and cannot serve as the final power certification.",
           "authoritative_status_now": "D6_CORRIGENDUM_DESIGN_SELECTED / POWER_CERTIFICATION_PENDING",
           "implementation_permitted": False,
           "experiment_run_permitted": False,
           "implementation_unlocked_only_after": "OPAL_FRONTIER_G3_D6_DESIGN_CERTIFICATION_V1_STATUS.json == PASS",
           "old_readiness_deleted": False,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(SUPERSESSION, doc)
    return doc


def write_contract():
    doc = dict(CONTRACT_DOC)
    doc["contract_frozen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    FC.write_json(CONTRACT, doc)
    return doc, FC.sha_file(CONTRACT)


def run():
    snap = snapshot()
    doc = supersession(snap)
    contract, chash = write_contract()
    return {"snapshot_files": snap["n_files"], "governance_tree_hash": snap["governance_tree_hash"],
            "superseded": doc["authoritative_status_now"], "contract_sha256": chash,
            "r_cert": contract["r_cert"]}


def main():
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
