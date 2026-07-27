"""OPAL-S / G3-D3: preserve + hash the first (invalid) development run; record supersession.

The first `--development` run executed the D3 pipeline WITHOUT the frozen sample-size, cell-level
fold isolation, learned policies, real paired CRN, or F1 inference contracts, so it is
D3_INVALID_IMPLEMENTATION_RUN_NOT_EVIDENTIARY. It is preserved byte-for-byte (never deleted or
overwritten) and hashed into an append-only manifest. The prior readiness file is left untouched but
marked superseded by this manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INVALID_DIR = ROOT / "outputs" / "opal_s_g3_d3_development"
MANIFEST = ROOT / "governance" / "D3_INVALID_IMPLEMENTATION_RUN_MANIFEST.json"
OLD_READINESS = ROOT / "governance" / "FINAL_READINESS_OPAL_S_G3_D3.json"

INVALIDITY_REASONS = [
    "frozen power-V3 sample size NOT executed: ran n_fleet_cells=72, n_replicates=8, banks_per_cell=16, "
    "episodes=64 (H1 n=24, H2 n=24) vs required H1=688 H2=938 H3=4866 H4=2034, binding_cells=4866, banks=79056",
    "independent statistical unit + fold contract violated: used index_mod_3 bank-level split WITHIN each "
    "cell (cluster leakage) instead of cell/fleet-replicate-level stage isolation",
    "K0 read directly from environment oracle truth per cell (oracle_best_fixed_k_cell) instead of a learned "
    "global baseline selected once on an independent K0-selection fold",
    "Safe-K used oracle kstar to compute target/tau_gain/tau_gain_lcb instead of a cross-fitted learned "
    "deployable policy on observable features only",
    "diagnostic calibration manufactured tau_low/tau_high from max(gap,1e-6) despite calibration_null_max_gx=0 "
    "and calibration_positive_min_gx=0 (no real separation)",
    "Safe-Probe gate fitted in development but probe outcomes never updated belief / recomputed action / "
    "entered episode evaluation utility",
    "CRN was fake: stable_seed(eval_seed, action) produced action-dependent streams while labelled "
    "shared_across_policies=True (no common per-bank/episode uniform)",
    "F1 primary Holm family p-values were blank and mislabelled NOT_EVALUATED_SMOKE in a development run; "
    "H1/H2/H3/H4 never computed",
    "validator PASSED this run by only checking F1 family membership (4 rows), not real p-values, sample "
    "size, fold isolation, learned-decision provenance, CRN replay, or Holm arithmetic",
]

NO_THRESHOLD_CHANGE_ATTESTATION = (
    "No frozen scientific quantity was changed in response to this invalid run: g0=0.005, g1=0.020, "
    "S_min=0.90, Sp_min=0.95, epsilon_max=0.005, r_max=0.20, rho_min=0.50, p_min=0.10, "
    "min_action_change=0.10, min_net_gain=0.010, propensity_floor=0.20, tau_grid, all cost/H scenarios, "
    "and the AXIS-R / AXIS-T mapping rules remain byte-identical to their frozen manifests.")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _hash_tree(root: Path) -> dict:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = {"sha256": _sha_bytes(p.read_bytes()), "size": p.stat().st_size}
    return out


def build_manifest() -> dict:
    if not INVALID_DIR.is_dir():
        raise SystemExit(f"REFUSED: invalid run directory not found at {INVALID_DIR}")
    files = _hash_tree(INVALID_DIR)
    orig_manifest = {}
    gm = INVALID_DIR / "reports" / "generation_manifest.json"
    if gm.is_file():
        m = json.loads(gm.read_text())
        orig_manifest = {k: m.get(k) for k in ("run_role", "smoke", "scientific_claims_evaluated",
                         "development_iteration_consumed", "n_fleet_cells", "n_replicates",
                         "banks_per_cell", "episodes", "master_seed", "config_sha256",
                         "design_freeze_sha256", "generated_utc")}
    superseded = None
    if OLD_READINESS.is_file():
        superseded = {"path": str(OLD_READINESS.relative_to(ROOT)),
                      "sha256": _sha_bytes(OLD_READINESS.read_bytes()),
                      "status": "SUPERSEDED_NOT_DELETED",
                      "reason": "bound a smoke-only readiness whose validator did not enforce the "
                                "sample-size / fold / learned-policy / CRN / F1-inference contracts"}
    return {
        "schema": "D3_INVALID_IMPLEMENTATION_RUN_MANIFEST_V1",
        "append_only": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": "D3_CORRECTIVE_IMPLEMENTATION_RERUN_V1",
        "run_role": "D3_INVALID_IMPLEMENTATION_RUN_NOT_EVIDENTIARY",
        "scientific_evidence_eligible": False,
        "development_iteration_counted": "false_due_to_contract_nonexecution",
        "must_not_be_used_for": ["scientific_development_conclusion", "threshold_selection",
                                 "threshold_modification", "confirmatory_evidence"],
        "preserved_directory": str(INVALID_DIR.relative_to(ROOT)),
        "preserved_file_count": len(files),
        "original_generation_manifest": orig_manifest,
        "invalidity_reasons": INVALIDITY_REASONS,
        "no_threshold_change_attestation": NO_THRESHOLD_CHANGE_ATTESTATION,
        "superseded_readiness": superseded,
        "corrective_scope": {
            "authorized_rerun": "D3_CORRECTIVE_IMPLEMENTATION_RERUN_V1",
            "new_output_directory": "outputs/opal_s_g3_d3_development_corrective_v1",
            "must_not_overwrite": str(INVALID_DIR.relative_to(ROOT)),
            "sample_size_contract": "governance/D3_CORRECTIVE_SAMPLE_SIZE_CONTRACT.json",
        },
        "per_file_sha256": files,
    }


def preserve() -> dict:
    """Write the append-only manifest. If it already exists, verify the preserved bytes are unchanged
    rather than overwriting; fail-closed if the invalid run drifted."""
    new = build_manifest()
    if MANIFEST.is_file():
        prev = json.loads(MANIFEST.read_text())
        if prev.get("per_file_sha256") != new["per_file_sha256"]:
            raise SystemExit("REFUSED: invalid-run bytes changed since the append-only manifest was written")
        return prev
    MANIFEST.write_text(json.dumps(new, indent=2))
    return new


def verify() -> tuple[bool, list]:
    """Confirm the preserved invalid run is byte-identical to the append-only manifest."""
    if not MANIFEST.is_file():
        return False, ["invalid-run manifest missing"]
    recorded = json.loads(MANIFEST.read_text()).get("per_file_sha256", {})
    current = _hash_tree(INVALID_DIR) if INVALID_DIR.is_dir() else {}
    drift = []
    for rel, meta in recorded.items():
        cur = current.get(rel)
        if not cur or cur["sha256"] != meta["sha256"]:
            drift.append(rel)
    return (not drift), drift


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["preserve", "verify"])
    args = ap.parse_args()
    if args.mode == "preserve":
        m = preserve()
        print(json.dumps({"manifest": str(MANIFEST.relative_to(ROOT)),
                          "preserved_file_count": m["preserved_file_count"],
                          "scientific_evidence_eligible": m["scientific_evidence_eligible"],
                          "superseded_readiness": bool(m.get("superseded_readiness"))}, indent=2))
        return 0
    ok, drift = verify()
    print(json.dumps({"invalid_run_intact": ok, "drift": drift}, indent=2))
    return 0 if ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
