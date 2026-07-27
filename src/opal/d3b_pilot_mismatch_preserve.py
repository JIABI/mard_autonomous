"""Append-only preservation of the D3B H3/H4 corrective run invalidated by the pilot/calibration
deployment-information-set mismatch.

The run at outputs/opal_s_g3_d3b_development_corrective_h3h4_v1 completed and its H3/H4 machinery
behaved as specified, but its diagnostic THRESHOLD was calibrated on a different information set than
the one used at deployment:

  * calibration scored each cell from ALL banks_per_cell=16 banks
    (generate_d3b._cell_bank_feats with context_idx=target_idx=range(16)),
  * evaluation scored each cell from the 4 PILOT banks only,
  * FOLD.pilot_deployment_split took a FIXED prefix (bank_idx < 4), and
  * ENV._assign_kstar lays k* down in contiguous blocks, so for R_POSITIVE the first 8 banks are
    k*=0 and the last 8 are k*=2 -- the fixed prefix is therefore deterministically coupled to the
    hidden latent ordering (pilot = 4x k*=0, deployment = 4x k*=0 + 8x k*=2).

The resulting H3 failure is an IMPLEMENTATION defect, not a valid scientific finding about the
diagnostic. This module records the run byte-exactly and refuses to let it be reinterpreted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs" / "opal_s_g3_d3b_development_corrective_h3h4_v1"
MANIFEST = ROOT / "governance" / "D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH_MANIFEST.json"

STATUS = "D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH"
INTERPRETATION = "PROHIBITED_AS_DEPLOYMENT_MATCHED_H3_EVIDENCE"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hash(root: Path = RUN):
    """Deterministic (relative path, size, sha256) digest over the whole preserved tree."""
    files = sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: str(p.relative_to(root)))
    entries = [[str(p.relative_to(root)), p.stat().st_size, _sha(p)] for p in files]
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest(), entries


def _csv(path: Path):
    import csv
    return list(csv.DictReader(open(path))) if path.is_file() else []


def observed_results(root: Path = RUN):
    holm = {r["member"]: r for r in _csv(root / "summaries" / "08_primary_holm_family.csv")}
    oc = {r["endpoint"]: r for r in _csv(root / "summaries" / "03_diagnostic_oc.csv")}
    h4 = _csv(root / "summaries" / "06_safe_fallback_noninferiority.csv")
    val = json.loads((root / "reports" / "d3b_validation.json").read_text())
    h3 = oc.get("H3_nonactionable_abstention", {})
    h4r = h4[0] if h4 else {}
    return {
        "H1_actionable_sensitivity": {"status": holm.get("H1_actionable_sensitivity", {}).get("status"),
                                      "n": oc.get("H1_actionable_sensitivity", {}).get("n"),
                                      "count": oc.get("H1_actionable_sensitivity", {}).get("count")},
        "H2_latent_null_specificity": {"status": holm.get("H2_latent_null_specificity", {}).get("status"),
                                       "n": oc.get("H2_latent_null_specificity", {}).get("n"),
                                       "count": oc.get("H2_latent_null_specificity", {}).get("count")},
        "H3_nonactionable_abstention": {"status": holm.get("H3_nonactionable_abstention", {}).get("status"),
                                        "n": h3.get("n"), "count": h3.get("count"),
                                        "point_rate": h3.get("point_rate"),
                                        "exact_lower_bound": h3.get("exact_lower_bound"),
                                        "false_activation_rate": h3.get("false_activation_rate")},
        "H4_safe_fallback_NI": {"status": holm.get("H4_safe_fallback_NI", {}).get("status"),
                                "endpoint_status": holm.get("H4_safe_fallback_NI", {}).get("endpoint_status"),
                                "actual_K0_routed_n": h4r.get("actual_K0_routed_n"),
                                "required_n": h4r.get("required_n"),
                                "meets_power": h4r.get("meets_power")},
        "H5_actionable_recovery": {"status": holm.get("H5_actionable_recovery", {}).get("status")},
        "validation": {"status": val.get("status"), "n_failed": val.get("n_failed"),
                       "failed": val.get("failed")},
    }


def write(root: Path = RUN, manifest: Path = MANIFEST):
    if not root.is_dir():
        raise SystemExit(f"missing run to preserve: {root}")
    th, entries = tree_hash(root)
    rep = root / "reports"
    man = {
        "schema": "D3B_INVALID_IMPLEMENTATION_PILOT_CALIBRATION_MISMATCH_MANIFEST_V1",
        "status": STATUS,
        "authorization": "D3B_DEPLOYMENT_ISOMORPHISM_AND_H4_ASSURANCE_CORRIGENDUM_V2",
        "author_approval_status": "AUTHOR_APPROVED_NOT_SIGNED",
        "author_signature": None,
        "run_role": "DEVELOPMENT_CORRECTIVE_NOT_CONFIRMATORY",
        "original_output_path": str(root.relative_to(ROOT)),
        "generation_manifest_sha256": _sha(rep / "generation_manifest.json"),
        "reduction_manifest_sha256": _sha(rep / "d3b_reduction.json"),
        "validation_manifest_sha256": _sha(rep / "d3b_validation.json"),
        "development_frozen_sha256": _sha(rep / "development_frozen.json"),
        "observed_results": observed_results(root),
        "defect": {
            "name": "DEPLOYMENT_INFORMATION_SET_MISMATCH_PILOT_VS_CALIBRATION",
            "calibration_information_set": "all banks_per_cell=16 banks per cell",
            "deployment_information_set": "4 pilot banks per cell",
            "calibration_site": "src/opal/generate_d3b.py: _cell_bank_feats(...) with default "
                                "context_idx=target_idx=range(banks_per_cell) at the "
                                "tau_and_diagnostic_calibration stage",
            "deployment_site": "src/opal/generate_d3b.py: evaluation uses "
                               "FOLD.pilot_deployment_split(i, bpc, pilot_fraction) == 'pilot'",
            "fixed_prefix_coupling": "FOLD.pilot_deployment_split selects bank_idx < 4; "
                                     "ENV._assign_kstar emits contiguous k* blocks, so R_POSITIVE "
                                     "banks 0-7 are k*=0 and 8-15 are k*=2; the pilot prefix is "
                                     "therefore deterministically confounded with the hidden latent "
                                     "ordering (pilot k*=[0,0,0,0]; deployment k*=[0,0,0,0,2x8])",
            "consequence": "the calibrated tau_high was selected under a 16-bank score distribution "
                           "and applied to a 4-bank score distribution with a different mean, "
                           "variance and latent composition; the observed H3 abstention 2996/5373 "
                           "is an artefact of that mismatch, not a property of the diagnostic",
            "classification": "IMPLEMENTATION_DEFECT_NOT_A_VALID_H3_SCIENTIFIC_FAILURE",
        },
        "h4_arithmetic_defect": {
            "previous_rule": "N_eligible = ceil(required_n / p) = ceil(10208/0.95) = 10746",
            "why_wrong": "10746*0.95 = 10208.7 is an EXPECTATION, not a probabilistic guarantee; "
                         "P(X >= 10208 | N=10746, p=0.95) = 0.523816",
            "observed_actual_K0_routed_n": 8856,
            "required_actual_K0_routed_n": 10208,
        },
        "scientific_evidence_eligible": False,
        "interpretation": INTERPRETATION,
        "may_be_used_as_corrected_result": False,
        "may_be_resumed": False,
        "may_be_overwritten": False,
        "superseded_by": "outputs/opal_s_g3_d3b_deployment_isomorphic_corrective_v2 "
                         "(after ./run_opal_s_g3_d3b.sh --pilot-v2-development)",
        "n_files": len(entries),
        "tree_sha256": th,
        "file_entries": entries,
    }
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(man, indent=2))
    return man


def verify(root: Path = RUN, manifest: Path = MANIFEST):
    if not manifest.is_file():
        return False, "manifest missing"
    man = json.loads(manifest.read_text())
    if not root.is_dir():
        return False, "preserved run missing"
    th, entries = tree_hash(root)
    if th != man["tree_sha256"]:
        recorded = {e[0]: (e[1], e[2]) for e in man["file_entries"]}
        now = {e[0]: (e[1], e[2]) for e in entries}
        drift = sorted(set(recorded) ^ set(now)) + sorted(k for k in set(recorded) & set(now)
                                                          if recorded[k] != now[k])
        return False, f"tree drift: {drift[:10]}"
    if man["scientific_evidence_eligible"] is not False or man["interpretation"] != INTERPRETATION:
        return False, "manifest interpretation tampered"
    return True, "intact"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "write":
        m = write()
        print(json.dumps({"status": m["status"], "n_files": m["n_files"],
                          "tree_sha256": m["tree_sha256"],
                          "scientific_evidence_eligible": m["scientific_evidence_eligible"]}, indent=2))
    else:
        ok, msg = verify()
        print(json.dumps({"preserved_pilot_mismatch_run_intact": ok, "detail": msg}, indent=2))
        sys.exit(0 if ok else 1)
