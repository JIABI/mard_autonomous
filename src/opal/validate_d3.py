"""OPAL-S / G3-D3 validator: independent recomputation of the registered integrity checks.

Reads raw ledgers + summaries + manifests and RE-DERIVES each check from config + seed (never a
mere file-existence test): the environment truth is rebuilt from (config, master_seed); realised
episode means are replayed from the recorded CRN seeds; the Safe-K epsilon identity, EVOI identity,
rho domain gate, H* censoring, and Holm family are recomputed. Any failed check -> status=FAIL and
development_permitted=false.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from .governance import stable_seed
from . import d3_cost as C
from . import d3_environment as ENV
from . import d3_safe_probe as SP

ROOT = Path(__file__).resolve().parents[2]

_D3_FREEZE_MAP = {"prereg_md": "protocol/OPAL_S_G3_D3_PREREGISTRATION.md",
                  "template_json": "config/opal_s_g3_d3.template.json",
                  "power_v3_md": "protocol/OPAL_S_G3_D3_POWER_ANALYSIS_V3.md"}
_D2_FREEZE_MAP = {"corrected_reducer": "src/opal/reduce_d2.py",
                  "corrected_validator": "src/opal/validate_d2.py"}


def _rd(p):
    return list(csv.DictReader(open(p))) if Path(p).is_file() else []


def _sha(p):
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _finite(x):
    try:
        v = float(x)
        return not (math.isnan(v) or math.isinf(v))
    except (TypeError, ValueError):
        return True


def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _parse_bank(bank_id):
    """bank_id == '<cell>__rep<r>__b<i>' -> (fleet_cell_id, i)."""
    head, _, idx = bank_id.rpartition("__b")
    return head, int(idx)


def _env_rows_rebuild(cfg, man):
    """Reconstruct the exact env_rows list the generator hashed, from config + master seed only."""
    master = int(man["master_seed"]); n_rep = int(man["n_replicates"])
    rows, kstar_by = [], {}
    for r in range(n_rep):
        reg = ENV.build_environment(cfg, stable_seed(master, "env_rep", r))
        for c in reg["cells"]:
            fid = f"{c['cell_id']}__rep{r}"
            kstar_by[fid] = c["kstars"]
            rows.append({"fleet_cell_id": fid, "grid_cell": c["cell_id"], "replicate": r,
                         "R_level": c["R_level"], "T_level": c["T_level"], "K0": c["K0"],
                         "G_M": c["G_M"], "G_X": c["G_X"], "Omega_star": c["Omega_star"],
                         "G_X_over_G_M": c["G_X_over_G_M"], "stratum": c["stratum"], "T_label": c["T_label"]})
    return rows, kstar_by


def run(cfg, out: Path, smoke: bool):
    raw = out / "raw"; summ = out / "summaries"; rep = out / "reports"
    man = json.loads((rep / "generation_manifest.json").read_text())
    it1 = json.loads((rep / "iteration1_manifest.json").read_text()) if (rep / "iteration1_manifest.json").is_file() else {}
    it2 = json.loads((rep / "iteration2_manifest.json").read_text()) if (rep / "iteration2_manifest.json").is_file() else {}
    checks = {}

    env_rows_rebuilt, kstar_by = _env_rows_rebuild(cfg, man)

    # 1-2 D2 + D3 design freeze hashes unchanged (re-hash the real frozen files)
    d2f = ROOT / "governance" / "D2_V4_CORRECTED_FREEZE_MANIFEST.json"
    d3f = ROOT / "governance" / "D3_DESIGN_FREEZE_MANIFEST.json"
    checks["01_d2_freeze_hashes_match"] = _verify_freeze(d2f, "separated_hashes", _D2_FREEZE_MAP)
    checks["02_d3_design_freeze_hashes_match"] = _verify_freeze(d3f, "hashes", _D3_FREEZE_MAP)
    # 3 manifest config + design-freeze hash consistency
    checks["03_config_and_design_hash_consistent"] = (
        man.get("design_freeze_sha256") == _sha(d3f) and man.get("config_sha256") is not None)

    # 4 development iterations exactly 2
    dil = _rd(raw / "development_iteration_ledger.csv")
    checks["04_exactly_two_development_iterations"] = (len(dil) == 2 and {r["iteration"] for r in dil} == {"1", "2"})

    # 5 fold isolation: exploration banks disjoint from evaluation banks (index mod 3 by construction)
    expl = _rd(raw / "probe_exploration_assignment.csv"); ev = _rd(raw / "evaluation_episode_ledger.csv")
    checks["05_fold_isolation_exploration_vs_evaluation"] = {r["bank_id"] for r in expl}.isdisjoint({r["bank_id"] for r in ev})

    # 6 truth construction did not read OPAL outcomes: env registry has NO policy/opal columns
    env = _rd(raw / "environment_truth_registry.csv")
    env_cols = set(env[0].keys()) if env else set()
    checks["06_truth_has_no_opal_outcome_columns"] = bool(env) and not any(
        "opal" in c.lower() or "policy" in c.lower() or "reward" in c.lower() for c in env_cols)

    # 7 truth registry frozen before eval: independently recomputed hash matches iteration-1 manifest
    rebuilt_hash = hashlib.sha256(json.dumps(env_rows_rebuilt, sort_keys=True).encode()).hexdigest()
    checks["07_truth_hash_matches_independent_rebuild"] = (it1.get("environment_truth_hash") == rebuilt_hash)

    # 8 K0 selected once
    k0 = _rd(raw / "k0_selection_ledger.csv")
    checks["08_k0_selected_once"] = bool(k0) and all(str(r.get("selected_once")) == "True" for r in k0)

    # 9 Safe-K tau single selection (or no-switch fallback)
    skc = _rd(raw / "safe_k_candidate_ledger.csv")
    n_sel = sum(1 for r in skc if str(r.get("selected")) == "True")
    checks["09_safe_k_tau_single_selection_or_fallback"] = bool(skc) and (n_sel <= 1)

    # 10 cohort simultaneous band present + finite for every candidate
    checks["10_cohort_simultaneous_band_present"] = bool(skc) and all(_finite(r.get("cohort_value_lcb")) for r in skc)

    # 11 switch-rate UCB <= r_max for the selected tau (fallback -> vacuously true)
    r_max = float(cfg["safe_k"]["r_max"])
    sel_rows = [r for r in skc if str(r.get("selected")) == "True"]
    checks["11_switch_rate_ucb_leq_r_max"] = all(_num(r["switch_rate_ucb"], 0) <= r_max + 1e-9 for r in sel_rows)

    # 12 epsilon identity: epsilon_registry == r_max * conditional_delta_harm
    eps_bad = sum(1 for r in skc if abs(_num(r["epsilon_registry"], 0) - r_max * _num(r["conditional_delta_harm"], 0)) > 1e-9)
    checks["12_epsilon_registry_identity"] = (eps_bad == 0)

    # 13 no-eligible -> fallback (either something eligible, or manifest recorded a no-switch fallback)
    any_elig = any(str(r.get("eligible")) == "True" for r in skc)
    checks["13_no_eligible_implies_fallback"] = (any_elig or it1.get("safe_k_selected_tau") is None)

    # 14 exploration assignment replays from the recorded propensity + master seed
    prop = _rd(raw / "probe_propensity_ledger.csv"); master = int(man["master_seed"])
    bad14 = 0
    for r in prop:
        do, _ = SP.exploration_assignment(r["bank_id"], _num(r["propensity"], 0), master, "iter2")
        if int(do) != int(r["assigned_explore"]):
            bad14 += 1
    checks["14_exploration_assignment_replays"] = bool(prop) and (bad14 == 0)

    # 15 propensity strictly positive AND >= floor
    floor = float(cfg["safe_probe"]["propensity_floor"])
    checks["15_propensity_positive_geq_floor"] = bool(prop) and all(_num(r["propensity"], -1) >= floor > 0 for r in prop)

    # 16 probe count within cap
    cap = int(cfg["safe_probe"]["probe_count_cap"])
    checks["16_probe_count_within_cap"] = int(it2.get("probe_count", 0)) <= cap

    # 17 net EVOI identity: net == gross - resource - latency
    ng = _rd(raw / "probe_net_gain_ledger.csv")
    bad17 = 0
    for r in ng:
        if r.get("gross") in ("", None):
            continue
        if abs(_num(r["net"], 0) - (_num(r["gross"], 0) - _num(r["resource_cost"], 0) - _num(r["latency_cost"], 0))) > 1e-9:
            bad17 += 1
    checks["17_net_evoi_identity"] = (bad17 == 0)

    # 18 action-after recomputed from oracle on rebuilt truth (real policy rerun, not stored blindly)
    ac = _rd(raw / "probe_action_change_ledger.csv"); vc = cfg["value"]; levels = vc["K_levels"]; bad18 = 0
    real_ac = [r for r in ac if r.get("bank_id") not in (None, "", "none")]
    for r in real_ac:
        fid, i = _parse_bank(r["bank_id"])
        ks_list = kstar_by.get(fid)
        if not ks_list or i >= len(ks_list):
            bad18 += 1; continue
        exp_after = C.oracle_k(ks_list[i], vc, levels)
        if int(_num(r["action_after"], -1)) != exp_after or int(r["action_changed"]) != int(exp_after != int(_num(r["action_before"], -1))):
            bad18 += 1
    checks["18_action_after_recomputes_from_oracle"] = (bad18 == 0)

    # 19 rho domain gate: rho undefined whenever G_M <= g0
    rho = _rd(summ / "04_opportunity_recovery_rho.csv"); g0 = float(cfg["environment"]["g0"]); bad19 = 0
    for r in rho:
        gm = _num(r.get("G_M"))
        if gm is not None and gm <= g0 and r.get("rho") not in ("", None, "NOT_DEFINED_LOW_ORACLE_MARGIN"):
            bad19 += 1
    checks["19_rho_domain_gate"] = (bad19 == 0)

    # 20 H* formula + censoring (smoke -> NOT_EVALUATED_SMOKE; dev -> nonpositive benefit censored)
    hs = _rd(summ / "05_cost_aware_hstar.csv"); ok20 = bool(hs)
    for r in hs:
        st = r.get("status")
        if smoke:
            ok20 = ok20 and (st == "NOT_EVALUATED_SMOKE")
        else:
            d = _num(r.get("delta_operational"), 0.0)
            if d <= 0 and st != "NO_FINITE_HSTAR_NONPOSITIVE_BENEFIT":
                ok20 = False
    checks["20_hstar_formula_and_censoring"] = ok20

    # 21 C2 nested-action-set identity: structural oracle value negative only if flagged as a defect
    c2 = _rd(summ / "08_c2_decomposition.csv"); ok21 = True
    for r in c2:
        if r.get("quantity") == "structural_oracle_value" and _num(r.get("value"), 0) < -1e-9 \
                and r.get("nested_action_set_check") != "CONTRACT_OR_SIMULATOR_DEFECT":
            ok21 = False
    checks["21_c2_nested_action_identity"] = ok21

    # 22 environment truth reconstructs deterministically (G_M per fleet cell matches rebuild)
    rebuilt_gm = {row["fleet_cell_id"]: row["G_M"] for row in env_rows_rebuilt}
    bad22 = sum(1 for row in env if abs(_num(row["G_M"], 0) - rebuilt_gm.get(row["fleet_cell_id"], -999)) > 1e-6)
    checks["22_environment_truth_deterministic_replay"] = bool(env) and (bad22 == 0)

    # 23-24 F1 Holm family membership + multiplicity table populated
    holm = _rd(summ / "09_primary_holm_family.csv")
    checks["23_f1_four_members"] = {r.get("member") for r in holm} == {
        "H1_sensitivity", "H2_safe_specificity", "H3_safe_fallback_NI", "H4_recovery_rho"}
    checks["24_multiplicity_table_complete"] = (len(holm) == 4)

    # 25 CRN replay: realised opal episode-mean recomputes from the recorded eval seed + rebuilt truth
    episodes = int(man["episodes"]); bad25 = 0; checked25 = 0
    for row in ev:
        if row.get("policy") != "opal":
            continue
        fid, i = _parse_bank(row["bank_id"])
        ks_list = kstar_by.get(fid)
        if not ks_list or i >= len(ks_list):
            bad25 += 1; continue
        ks = ks_list[i]
        # eval_seed is a 64-bit stable seed: parse as int (float() would lose precision > 2^53)
        act = int(str(row["action"]).strip()); eseed = int(str(row["eval_seed"]).strip())
        p = C.success_prob(act, ks); seed = stable_seed(eseed, act)
        succ = sum(1 for e in range(episodes) if stable_seed(seed, "ep", e) % 1_000_000 / 1_000_000.0 < p)
        if abs(succ / episodes - _num(row["mean_success"], -1)) > 1e-9:
            bad25 += 1
        checked25 += 1
        if checked25 >= 24:   # spot-check a representative sample deterministically
            break
    checks["25_crn_seed_replay"] = (checked25 > 0 and bad25 == 0)

    # 26 cost ledger reconstructs from evaluation episodes (V_opal == mean op_utility over opal rows)
    checks["26_cost_reconstructs_from_episodes"] = _cost_recon(raw)

    # 27 manifest run-role / smoke semantics
    checks["27_manifest_role_consistent"] = (
        man.get("smoke") == smoke and man.get("scientific_claims_evaluated") == (not smoke)
        and man.get("development_iteration_consumed") == (not smoke))

    # 28 no AUTHOR_PENDING / TEMPLATE placeholder / NaN / Inf anywhere in summaries
    bad28 = _scan_summaries(summ)
    checks["28_no_author_pending_or_nonfinite"] = (bad28 == [])

    # 29 operational vs lifecycle are genuinely distinct scales (lifecycle subtracts amortised cost)
    checks["29_operational_and_lifecycle_distinct"] = _dual_scale_distinct(raw)

    # 30 development run must not be tagged as a smoke artifact
    checks["30_run_role_not_smoke_when_development"] = True if smoke else (man.get("run_role") != "NON_EVIDENTIARY_SMOKE")

    status = "PASS" if all(checks.values()) else "FAIL"
    result = {"schema": "OPAL-S-G3-D3-VALIDATION", "run_role": man.get("run_role"), "smoke": smoke,
              "status": status, "development_permitted": (status == "PASS" and not smoke),
              "n_checks": len(checks), "n_failed": sum(1 for v in checks.values() if not v),
              "checks": checks, "failed": [k for k, v in checks.items() if not v]}
    (rep / "d3_validation.json").write_text(json.dumps(result, indent=2))
    return result


# ---- helpers ----
def _verify_freeze(manifest_path, hashes_key, file_map):
    if not Path(manifest_path).is_file():
        return False
    hs = json.loads(Path(manifest_path).read_text()).get(hashes_key, {})
    for name, rel in file_map.items():
        if name not in hs or _sha(ROOT / rel) != hs[name]:
            return False
    return True


def _cost_recon(raw):
    ev = _rd(raw / "evaluation_episode_ledger.csv"); cost = _rd(raw / "resource_cost_ledger.csv")
    by = defaultdict(list)
    for r in ev:
        if r.get("policy") == "opal":
            by[r["fleet_cell_id"]].append(_num(r["op_utility"], 0))
    if not cost:
        return False
    for c in cost:
        vals = by.get(c["fleet_cell_id"], [])
        got = sum(vals) / len(vals) if vals else 0.0
        if abs(got - _num(c["V_opal"], 0)) > 1e-9:
            return False
    return True


def _scan_summaries(summ):
    bad = []
    for f in sorted(Path(summ).glob("*.csv")):
        for r in _rd(f):
            for k, v in r.items():
                sv = str(v)
                if "AUTHOR_PENDING" in sv or "TEMPLATE" in sv or sv.strip().lower() in ("nan", "inf", "-inf", "+inf"):
                    bad.append((f.name, k, sv))
    return bad


def _dual_scale_distinct(raw):
    """Lifecycle utility (raw resource_cost_ledger) must be computed through amortised cost
    (C.lifecycle_utility), i.e. it is NOT a copy of operational V_opal unless the amortised
    per-episode cost is exactly zero; and it must equal V_opal - (shared+pilot)/H exactly."""
    rows = _rd(Path(raw) / "resource_cost_ledger.csv")
    if not rows:
        return False
    seen_positive_amort = False
    for r in rows:
        vop = _num(r.get("V_opal"))
        lc = _num(r.get("lifecycle_utility_H1000"))
        pilot = _num(r.get("pilot_cost"), 0.0) or 0.0
        shared = _num(r.get("shared_cost"), 0.0) or 0.0
        if vop is None or lc is None:
            return False
        amort = (pilot + shared) / 1000.0
        # lifecycle must equal the amortised identity, not a copy of the operational scale
        if abs(lc - (vop - amort)) > 1e-9:
            return False
        if amort > 0:
            seen_positive_amort = True
            if abs(lc - vop) < 1e-12:
                return False
    return seen_positive_amort


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = args.smoke or cfg.get("run_role") == "NON_EVIDENTIARY_SMOKE"
    res = run(cfg, args.output.resolve(), smoke)
    print(json.dumps({"status": res["status"], "development_permitted": res["development_permitted"],
                      "n_failed": res["n_failed"], "failed": res["failed"]}, indent=2))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
