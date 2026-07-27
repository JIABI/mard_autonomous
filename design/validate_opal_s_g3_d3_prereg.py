#!/usr/bin/env python3
"""OPAL-S / G3-D3 preregistration SCHEMA validator (design-only, deterministic).

Checks that the markdown protocol and its JSON mirror are mutually consistent, that the JSON is
non-runnable, that no scientific threshold has been silently filled or reverse-engineered, that
D2-v4 is not prematurely labelled a null control, that PC4/H*/multiplicity/opportunity semantics
are the corrected ones, and that no premature FROZEN / READY_TO_RUN_D3 marker is present. It
imports NO D3 experiment code and writes nothing outside its own report path.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD = ROOT / "protocol" / "OPAL_S_G3_D3_PREREGISTRATION.md"
JSON = ROOT / "config" / "opal_s_g3_d3.template.json"

# phrases that MUST appear in the markdown (the corrected semantics)
MD_REQUIRED = [
    "Ω_q^raw",
    "Ω*",
    "no_probe",
    "D2_V4_FROZEN_LEGACY_EVIDENCE_GM_INDETERMINATE",
    "ε_registry",
    "r_max",
    "ε_realized",
    "Holm",
    "NO_FINITE_ADOPTION_H",
    "PRIMARY ESTIMATION OBJECTIVE",
    "READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS",
    "one-sided non-inferiority",
    "mechanism cell / fleet replicate",
    "UNDEFINED_INSUFFICIENT_ORACLE_HEADROOM",
    "design-only",
]
# phrases that MUST NOT appear (removed defects / premature freeze)
MD_FORBIDDEN = [
    "all direction-neutral",
    "D2_V4_FROZEN_NEGATIVE_OPPORTUNITY_CONTROL",
    "READY_TO_RUN_D3",
    "bootstrap maxT): PC1 (4 OC cells), PC2, PC3, PC4",  # the old single-maxT-over-heterogeneous line
]

# author-specified scientific thresholds that MUST now be non-null (2026-07-23 selection)
AUTHOR_SPECIFIED = [
    ("opportunity", "g0_null_upper"),
    ("opportunity", "g1_positive_lower"),
    ("rho", "rho_min"),
    ("diagnostic", "oc_targets", "S_min"),
    ("diagnostic", "oc_targets", "Sp_min"),
    ("safe_k", "r_max_switch_rate_cap"),
    ("safe_k", "epsilon_quantities", "epsilon_max_confirmatory_tolerance", "value"),
    ("safe_probe", "p_min"),
    ("multiplicity", "alpha"),
]
# values that must STILL be null (future development-calibration outputs)
FUTURE_CALIBRATION_NULL = [
    ("safe_k", "tau"),
]


def _get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return "__MISSING__"
        d = d[k]
    return d


def validate(md_text: str | None = None, cfg: dict | None = None) -> dict:
    md = md_text if md_text is not None else MD.read_text()
    cfg = cfg if cfg is not None else json.loads(JSON.read_text())
    checks = {}

    checks["json_non_runnable"] = (cfg.get("run_role") == "TEMPLATE_NOT_RUNNABLE")
    checks["schema_v2"] = (cfg.get("schema_version") == "opal_s_g3_d3_prereg_template_2")
    checks["status_not_frozen"] = (str(cfg.get("protocol_status", "")).find("frozen") < 0
                                   and cfg.get("max_declarable_status") == "READY_FOR_AUTHOR_SELECTION_OF_D3_DESIGN_INPUTS")
    # D2 must be either PENDING or ADJUDICATED to a NON-NULL stratum by the formal G_M rule; it must
    # NOT be prejudged/labelled a null or negative-opportunity control.
    _prole = str(_get(cfg, ["lineage", "predecessor_role"]))
    _pstatus = str(_get(cfg, ["d2_v4_stratum_adjudication", "status"]))
    checks["d2_not_prejudged_null"] = (
        ("NEGATIVE" not in _prole and "OPPORTUNITY_CONTROL" not in _prole)
        and _pstatus in ("PENDING_GM_ADJUDICATION", "ADJUDICATED_WEAK", "ADJUDICATED_POSITIVE",
                         "ADJUDICATED_INDETERMINATE_BOUNDARY_UNCERTAINTY"))

    # markdown required / forbidden phrases
    missing = [p for p in MD_REQUIRED if p not in md]
    present_forbidden = [p for p in MD_FORBIDDEN if p in md]
    checks["md_required_present"] = (len(missing) == 0)
    checks["md_forbidden_absent"] = (len(present_forbidden) == 0)

    # opportunity semantics
    checks["gross_omega_can_be_negative"] = (_get(cfg, ["opportunity", "gross_raw_probe_opportunity", "can_be_negative"]) is True)
    checks["net_omega_star_nonneg_with_no_probe"] = (
        _get(cfg, ["opportunity", "net_optimised_option_value", "includes_no_probe_option"]) is True
        and _get(cfg, ["opportunity", "net_optimised_option_value", "guaranteed_nonnegative"]) is True)
    checks["monotonicity_truth_only"] = (_get(cfg, ["opportunity", "monotonicity_identity", "scope"]) == "simulator_truth_oracle_only")

    # multiplicity: no single raw maxT over heterogeneous endpoints; outer Holm; EXACTLY 4 F1 endpoints
    checks["no_single_raw_maxT"] = (_get(cfg, ["multiplicity", "no_single_raw_maxT_over_heterogeneous_endpoints"]) is True)
    checks["outer_holm"] = ("holm" in str(_get(cfg, ["multiplicity", "outer_family_F1_correction"])).lower())
    reg = _get(cfg, ["multiplicity", "endpoint_registry"])
    checks["endpoint_registry_4"] = (isinstance(reg, list) and len(reg) == 4
                                     and _get(cfg, ["multiplicity", "f1_endpoint_count"]) == 4)
    # FPR/MOR are DERIVED, not F1, not double-counted in Holm
    der = _get(cfg, ["multiplicity", "derived_consistency_not_in_f1"])
    checks["fpr_mor_derived_not_in_f1"] = (isinstance(der, list) and {"FPR", "MOR"} == {d.get("id") for d in der}
                                           and _get(cfg, ["multiplicity", "fpr_mor_not_counted_twice_in_holm"]) is True)

    # PC4 / H*
    checks["pc4_estimation_objective_default"] = (_get(cfg, ["pc4_h_star", "status"]) == "PRIMARY_ESTIMATION_OBJECTIVE"
                                                  and _get(cfg, ["pc4_h_star", "in_f1_claim_gate"]) is False)
    checks["hstar_no_finite_rule"] = ("NO_FINITE_ADOPTION_H" in str(_get(cfg, ["pc4_h_star", "no_finite_rule"])))

    # Safe-K three epsilon quantities + r_max + no auto-loosen
    eq = _get(cfg, ["safe_k", "epsilon_quantities"])
    checks["safe_k_three_epsilons"] = (isinstance(eq, dict)
        and "epsilon_max_confirmatory_tolerance" in eq and "epsilon_registry_theorem_bound" in eq
        and "epsilon_realized_reportable" in eq)
    checks["safe_k_no_loosen_via_switch_rate"] = (_get(cfg, ["safe_k", "higher_switch_rate_cannot_loosen_margin"]) is True)
    checks["per_bank_lcb_forbidden_pc2"] = (_get(cfg, ["safe_k", "per_bank_independent_lcb_forbidden_for_pc2"]) is True)

    # rho joint inference
    checks["rho_no_point_ratio"] = (_get(cfg, ["rho", "no_direct_point_ratio"]) is True)
    checks["rho_fieller"] = ("fieller" in str(_get(cfg, ["rho", "interval_method"])).lower())

    # independent unit = cell
    checks["unit_is_cell"] = (_get(cfg, ["population_and_unit", "independent_sampling_cluster_unit"]) == "mechanism_cell_fleet_replicate")

    # design-only tooling permission + isolation flags
    dot = _get(cfg, ["governance", "design_only_tooling_permission"])
    checks["design_tooling_isolated_flag"] = (isinstance(dot, dict)
        and dot.get("must_not_import_d3_experiment_modules") is True
        and dot.get("must_not_implement_or_call_final_opal_s_policy") is True)
    checks["no_frozen_or_ready_marker"] = (_get(cfg, ["governance", "no_frozen_or_ready_to_run_d3_this_stage"]) is True)

    # author-specified thresholds now non-null; future-calibration fields still null
    specified = {"/".join(p): (_get(cfg, list(p)) not in (None, "__MISSING__")) for p in AUTHOR_SPECIFIED}
    still_null = {"/".join(p): (_get(cfg, list(p)) is None) for p in FUTURE_CALIBRATION_NULL}
    checks["author_thresholds_specified"] = all(specified.values())
    checks["future_calibration_fields_null"] = all(still_null.values())
    checks["selection_basis_recorded"] = (str(_get(cfg, ["author_selection", "selection_basis"])).startswith("AUTHOR_SPECIFIED"))
    checks["not_from_d2_performance"] = (_get(cfg, ["author_selection", "not_selected_from_d2_observed_performance"]) is True)
    checks["author_not_signed"] = (_get(cfg, ["author_selection", "author_signed"]) is False)

    # g0 < g1 (now active)
    g0 = _get(cfg, ["opportunity", "g0_null_upper"]); g1 = _get(cfg, ["opportunity", "g1_positive_lower"])
    checks["g0_lt_g1"] = (isinstance(g0, (int, float)) and isinstance(g1, (int, float)) and g0 < g1)

    # derived-consistency identities: F_max = 1 - Sp_min ; M_max = 1 - S_min ; delta_harm ceiling = eps/r_max
    S = _get(cfg, ["diagnostic", "oc_targets", "S_min"]); Sp = _get(cfg, ["diagnostic", "oc_targets", "Sp_min"])
    F = _get(cfg, ["diagnostic", "oc_targets", "F_max"]); M = _get(cfg, ["diagnostic", "oc_targets", "M_max"])
    checks["fpr_mor_arithmetic_identity"] = (isinstance(Sp, (int, float)) and isinstance(F, (int, float))
        and abs(F - (1 - Sp)) < 1e-9 and isinstance(S, (int, float)) and isinstance(M, (int, float))
        and abs(M - (1 - S)) < 1e-9)
    eps = _get(cfg, ["safe_k", "epsilon_quantities", "epsilon_max_confirmatory_tolerance", "value"])
    rmax = _get(cfg, ["safe_k", "r_max_switch_rate_cap"])
    dh = _get(cfg, ["safe_k", "epsilon_quantities", "required_delta_harm_ceiling", "value"])
    checks["delta_harm_ceiling_identity"] = (isinstance(eps, (int, float)) and isinstance(rmax, (int, float))
        and isinstance(dh, (int, float)) and rmax > 0 and abs(dh - eps / rmax) < 1e-9)
    # tau grid frozen but numeric tau not
    checks["tau_grid_frozen_numeric_tau_null"] = (isinstance(_get(cfg, ["safe_k", "policy_class", "tau_grid_frozen"]), list)
        and _get(cfg, ["safe_k", "tau"]) is None)

    ok = all(checks.values())
    return {"ok": ok, "checks": checks, "md_missing": missing, "md_forbidden_present": present_forbidden,
            "author_specified": specified, "future_fields_null": still_null}


def design_tooling_imports_ok() -> dict:
    """Static check: no design/*.py imports an opal.* (D2/D3 experiment) module."""
    bad = {}
    for p in sorted((ROOT / "design").glob("*.py")):
        src = p.read_text()
        hits = re.findall(r"^\s*(?:import|from)\s+(opal[\w\.]*|\.\.?src\.opal[\w\.]*)", src, re.M)
        if hits:
            bad[p.name] = hits
    return {"ok": len(bad) == 0, "violations": bad}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "prereg_validation.json"))
    args = ap.parse_args()
    res = validate()
    res["design_tooling_imports"] = design_tooling_imports_ok()
    res["ok"] = bool(res["ok"] and res["design_tooling_imports"]["ok"])
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({"ok": res["ok"], "failed_checks": [k for k, v in res["checks"].items() if not v],
                      "design_import_violations": res["design_tooling_imports"]["violations"]}, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
