"""D6 DESIGN CORRIGENDUM V1 — step 1-3: pre-corrigendum immutability snapshot, readiness revocation, and
validation-seed revocation.

This writes (never overwrites the old D6 design):
  governance/OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json     (SHA-256 / size / mtime / CSV rows of ALL old D6 files)
  governance/OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json
  governance/OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json

The old READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6 readiness is INVALID; any future gate that sees the revocation
must refuse it. The old readiness file is kept (audit trail), not deleted.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from opal import frontier_d5_common as FC   # noqa: E402

GOV = ROOT / "governance"
SNAP = GOV / "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES.json"
READINESS_REVOCATION = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1.json"
SEED_REVOCATION = GOV / "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1.json"

OLD_READINESS = GOV / "OPAL_FRONTIER_G3_D6_DESIGN_READINESS.json"
OLD_FROZEN = ROOT / "config" / "opal_frontier_g3_d6_frozen.json"

# every artifact of the old (revoked) D6 design
OLD_FILES = [
    "protocol/OPAL_FRONTIER_G3_D6_PREREGISTRATION.md",
    "config/opal_frontier_g3_d6_frozen.json",
    "config/opal_frontier_g3_d6.template.json",
    "governance/OPAL_FRONTIER_G3_D6_DESIGN_READINESS.json",
    "governance/OPAL_FRONTIER_G3_D6_DESIGN_FREEZE_MANIFEST.json",
    "governance/OPAL_FRONTIER_G3_D6_CONTINUOUS_POPULATION_REGISTRY.json",
    "governance/OPAL_FRONTIER_G3_D6_SEED_COMMITMENT.json",
    "design/frontier_d6/d6_common.py",
    "design/frontier_d6/continuous_population.py",
    "design/frontier_d6/compute_d6_power.py",
    "design/frontier_d6/validate_d6_design.py",
    "design/frontier_d6/freeze_d6_design.py",
]

DEFECTS = [
    "CAMPAIGN_CLUSTER_TREATED_AS_IID",
    "TUNING_LOCK_VALIDATION_FIXTURE_OVERLAP",
    "WITH_REPLACEMENT_PARTITION_SAMPLING",
    "INSUFFICIENT_NULL_TRUTH_FIXTURE_POOL",
    "PLAINTEXT_VALIDATION_SEED_IN_SOURCE",
    "NONDETERMINISTIC_PYTHON_HASH_SEEDS",
    "ASSURANCE_LCB_NOT_COMPUTED",
    "UNUSED_POSITIVE_CALIBRATION_COUNT",
    "THRESHOLD_SUPPORT_NOT_JUSTIFIED",
    "VALIDATOR_CHECKED_LABEL_NOT_ASSUMPTIONS",
]


def _csv_rows(p: Path):
    if p.suffix != ".csv" or not p.is_file():
        return None
    try:
        return len(FC.read_csv(p))
    except Exception:
        return None


def snapshot():
    files = {}
    for rel in OLD_FILES:
        p = ROOT / rel
        if not p.is_file():
            files[rel] = {"present": False}
            continue
        st = p.stat()
        files[rel] = {"present": True, "sha256": FC.sha_file(p), "size": st.st_size,
                      "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                      "csv_rows": _csv_rows(p)}
    # whole old design-report directory (all files), and the design source tree
    for d, pat in ((ROOT / "reports" / "opal_frontier_g3_d6_design", "*"),):
        for p in sorted(d.glob(pat)):
            if p.is_file():
                rel = str(p.relative_to(ROOT))
                st = p.stat()
                files[rel] = {"present": True, "sha256": FC.sha_file(p), "size": st.st_size,
                              "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                              "csv_rows": _csv_rows(p)}
    code_tree_hash = FC.sha_obj({rel: v.get("sha256") for rel, v in sorted(files.items())
                                 if rel.endswith(".py")})
    snap = {"schema": "OPAL_FRONTIER_G3_D6_PRECORRIGENDUM_V1_HASHES",
            "purpose": "Immutable snapshot of the old (revoked) D6 design; the corrigendum writes only NEW paths.",
            "n_files": len(files), "files": files,
            "old_code_tree_hash": code_tree_hash,
            "old_readiness_sha256": (FC.sha_file(OLD_READINESS) if OLD_READINESS.is_file() else None),
            "old_readiness_status": (FC.load_json(OLD_READINESS).get("status") if OLD_READINESS.is_file() else None),
            "old_frozen_config_sha256": (FC.sha_file(OLD_FROZEN) if OLD_FROZEN.is_file() else None),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(SNAP, snap)
    return snap


def revoke_readiness(snap):
    rev = {"schema": "OPAL_FRONTIER_G3_D6_DESIGN_READINESS_REVOCATION_V1",
           "status": "D6_DESIGN_READINESS_REVOKED",
           "previous_status": "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6",
           "experiment_run_permitted": False, "implementation_permitted": False,
           "smoke_permitted": False, "validation_permitted": False,
           "revoked_readiness_file": "governance/OPAL_FRONTIER_G3_D6_DESIGN_READINESS.json",
           "revoked_readiness_sha256": snap["old_readiness_sha256"],
           "revoked_frozen_config": "config/opal_frontier_g3_d6_frozen.json",
           "revoked_frozen_config_sha256": snap["old_frozen_config_sha256"],
           "defects": DEFECTS,
           "defect_detail": {
               "CAMPAIGN_CLUSTER_TREATED_AS_IID": "the split-NP simulation pooled n_fixtures x M campaigns into a "
               "single Clopper-Pearson binomial (n = fixtures*M), i.e. treated correlated within-fixture campaigns "
               "as independent Bernoulli trials, understating the risk-bound width.",
               "TUNING_LOCK_VALIDATION_FIXTURE_OVERLAP": "tuning / risk-lock / validation index sets were drawn "
               "from the same pool and could overlap; no disjointness audit.",
               "WITH_REPLACEMENT_PARTITION_SAMPLING": "rng.choice(..., replace=True) (default) sampled fixtures "
               "with replacement within a study.",
               "INSUFFICIENT_NULL_TRUTH_FIXTURE_POOL": "the design DGP used ~90 requested NULL truth fixtures "
               "(and the rejection sampler could silently return fewer) while simulating studies that need >=120 "
               "distinct NULL fixtures.",
               "PLAINTEXT_VALIDATION_SEED_IN_SOURCE": "_VALIDATION_MASTER_SEED_PLAINTEXT is hard-coded in "
               "design/frontier_d6/continuous_population.py, so the 'sealed' commitment is not actually sealed.",
               "NONDETERMINISTIC_PYTHON_HASH_SEEDS": "seeds derived via Python hash(...) of strings/tuples are "
               "randomised per process (PYTHONHASHSEED), so the design is not reproducible across processes.",
               "ASSURANCE_LCB_NOT_COMPUTED": "risk_control_assurance and risk_control_point_success were the SAME "
               "Monte-Carlo point estimate; no exact MC lower confidence bound on the assurance was computed.",
               "UNUSED_POSITIVE_CALIBRATION_COUNT": "n_pos_cal=30 was added to the fixture/campaign/bank cost but "
               "never used by the threshold-selection algorithm.",
               "THRESHOLD_SUPPORT_NOT_JUSTIFIED": "the fixed grid [0,0.02] was asserted without proving it covers "
               "the feasible support of the frozen score.",
               "VALIDATOR_CHECKED_LABEL_NOT_ASSUMPTIONS": "the validator asserted the string "
               "bound_type=='exact_clopper_pearson...' instead of verifying the iid conditions CP requires.",
           },
           "instruction_to_future_gates": "Any gate that reads this revocation MUST reject the old "
                                          "READY_TO_IMPLEMENT_OPAL_FRONTIER_G3_D6 readiness. The old readiness "
                                          "file is retained only for audit; it is not authoritative.",
           "superseded_by": "OPAL_FRONTIER_G3_D6_CORRIGENDUM_V1_READINESS (produced only if the corrected design "
                            "is genuinely feasible)",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(READINESS_REVOCATION, rev)
    return rev


def revoke_validation_seed():
    old_sc = FC.load_json(GOV / "OPAL_FRONTIER_G3_D6_SEED_COMMITMENT.json")
    old_commit = (old_sc.get("namespaces", {}).get("D6_INDEPENDENT_VALIDATION", {})
                  .get("validation_master_seed_commitment_sha256"))
    rev = {"schema": "OPAL_FRONTIER_G3_D6_VALIDATION_SEED_REVOCATION_V1",
           "old_validation_seed_status": "EXPOSED_IN_SOURCE_INVALIDATED",
           "old_commitment_valid": False,
           "old_commitment_sha256": old_commit,
           "exposure_location": "design/frontier_d6/continuous_population.py:_VALIDATION_MASTER_SEED_PLAINTEXT",
           "new_validation_seed_not_yet_created": True,
           "design_task_creates_final_validation_seed": False,
           "future_run_gate_requirement": "the final validation seed (secret) and its commitment must be supplied "
                                          "by the user or an independent seed ceremony at the future run gate; it "
                                          "is NOT created in this design task.",
           "no_hardware_blinding_claimed": True,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    FC.write_json(SEED_REVOCATION, rev)
    return rev


def run():
    snap = snapshot()
    rr = revoke_readiness(snap)
    sr = revoke_validation_seed()
    return {"snapshot_files": snap["n_files"], "old_code_tree_hash": snap["old_code_tree_hash"],
            "readiness_revoked": rr["status"], "seed_revoked": sr["old_validation_seed_status"]}


def main():
    print(json.dumps(run(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
