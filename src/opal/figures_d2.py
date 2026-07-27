"""OPAL-G3 D2 figure pipeline (deterministic, CPU, PDF + PNG).

Reads ONLY the numbered summary CSVs (never embedded values, never raw event files). Every
figure is regenerated from disk, so figures always match the summaries. Figures carry a
NON_EVIDENTIARY_SMOKE watermark when the run role is a smoke, and contain no placeholder or
internal editing markers.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read(p):
    if not Path(p).is_file():
        return []
    with open(p) as f:
        return list(csv.DictReader(f))


def _save(fig, outdir, name, watermark):
    if watermark:
        fig.text(0.5, 0.5, watermark, fontsize=34, color="0.85", ha="center", va="center",
                 rotation=30, zorder=-1, alpha=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(Path(outdir) / f"{name}.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)


def build(summ_dir, fig_dir, run_role):
    summ = Path(summ_dir); figs = Path(fig_dir); figs.mkdir(parents=True, exist_ok=True)
    wm = ("NON-EVIDENTIARY SMOKE" if "smoke" in run_role else
          "NON-EVIDENTIARY EXPLORATORY" if "exploratory" in run_role else "")
    made = []

    # Main 1: mechanism/commitment phase map (mean K* per cell, per executor)
    r = _read(summ / "01_phase_map_summary.csv")
    if r:
        fig, ax = plt.subplots(figsize=(7, 4))
        for ex in sorted(set(x["executor"] for x in r)):
            xs = [i for i, x in enumerate(r) if x["executor"] == ex]
            ys = [float(x["mean_kstar"]) for x in r if x["executor"] == ex]
            ax.plot(range(len(ys)), ys, marker="o", ms=3, lw=1, label=ex)
        ax.set_xlabel("mechanism cell (descriptive)"); ax.set_ylabel("mean K* (reserved)")
        ax.set_title("Mechanism phase map: reserved capacity across cells"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_main_1_phase_map", wm); made.append("fig_main_1_phase_map")

    # Main 2: friction response and phi*
    r = _read(summ / "02_commitment_friction_response.csv")
    if r:
        fig, ax = plt.subplots(figsize=(7, 4))
        for mode in sorted(set(x["commitment_mode"] for x in r)):
            pts = sorted(((float(x["phi"]), float(x["cell_balanced_utility"])) for x in r if x["commitment_mode"] == mode))
            ax.plot([p for p, _ in pts], [u for _, u in pts], marker="o", ms=3, label=mode)
        ax.set_xlabel("commitment friction φ"); ax.set_ylabel("cell-balanced OPAL utility")
        ax.set_title("Friction response by commitment mode"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_main_2_friction_response", wm); made.append("fig_main_2_friction_response")

    # Main 3: resource frontier.  C1 is descriptive when the OPAL and comparator
    # resource ranges have no common support, so the figure must not imply that
    # the plotted arms are equal-budget matches.
    r = _read(summ / "03_equal_resource_frontier.csv")
    if r:
        fig, ax = plt.subplots(figsize=(9, 5))
        feas = [x for x in r if x.get("feasible", "True") == "True" and x["commitment_mode"] == r[0]["commitment_mode"]]
        labels = {
            "am_evoi_without_option_pricing": "AM-EVOI (no option price)",
            "best_fixed_k": "best fixed K",
            "fixed_full_probe_panel": "fixed full probe panel",
            "full_opal": "full OPAL",
            "generic_information_gain_acquisition": "generic information gain",
            "one_look_no_reserve": "one look / no reserve",
            "random_budget_matched": "random budget-matched",
            "reserve_all_always_exercise": "reserve all / always exercise",
            "reserve_all_with_microgate": "reserve all / microgate",
            "static_moe_qualifier": "static MoE qualifier",
            "uncertainty_reduction_acquisition": "uncertainty reduction",
        }
        markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*"]
        for i, x in enumerate(feas):
            ax.scatter(float(x["mean_resource"]), float(x["mean_utility"]), s=34,
                       marker=markers[i % len(markers)], label=labels.get(x["arm"], x["arm"]))
        ax.set_xlabel("mean total lifecycle resource"); ax.set_ylabel("mean utility")
        ax.set_title("Success–cost frontier (descriptive; no common resource support)")
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=7, frameon=False)
        fig.subplots_adjust(right=0.72)
        _save(fig, figs, "fig_main_3_frontier", wm); made.append("fig_main_3_frontier")

    # Main 4: reserve/exercise decomposition
    r = _read(summ / "04_reserve_exercise_decomposition.csv")
    if r:
        fig, ax = plt.subplots(figsize=(7, 4))
        arms = [x["arm"] for x in r if x["commitment_mode"] == r[0]["commitment_mode"]]
        base = [x for x in r if x["commitment_mode"] == r[0]["commitment_mode"]]
        import numpy as np
        xi = np.arange(len(base))
        ax.bar(xi, [float(x["mean_k_exercised"]) for x in base], 0.5, label="exercised")
        ax.bar(xi, [float(x["mean_idle"]) for x in base], 0.5, bottom=[float(x["mean_k_exercised"]) for x in base], label="idle")
        ax.bar(xi, [float(x["mean_spot"]) for x in base], 0.5, bottom=[float(x["mean_k_exercised"]) + float(x["mean_idle"]) for x in base], label="spot")
        ax.set_xticks(xi); ax.set_xticklabels([a.replace("_", "\n") for a in arms], fontsize=6)
        ax.set_ylabel("capacity units"); ax.set_title("Reserve / exercise / idle / spot decomposition"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_main_4_reserve_exercise", wm); made.append("fig_main_4_reserve_exercise")

    # Extended: probe EVOI/selection
    r = _read(summ / "06_probe_selection_map.csv")
    if r:
        fig, ax = plt.subplots(figsize=(7, 4))
        strategies = sorted(set(x["acq_strategy"] for x in r))
        probeids = sorted(set(x["probe_id"] for x in r))
        import numpy as np
        for i, strat in enumerate(strategies):
            ys = [sum(int(x["charged_count"]) for x in r if x["acq_strategy"] == strat and x["probe_id"] == pid) for pid in probeids]
            ax.bar(np.arange(len(probeids)) + i * 0.18, ys, 0.18, label=strat)
        ax.set_xticks(np.arange(len(probeids))); ax.set_xticklabels(probeids, fontsize=6, rotation=15)
        ax.set_ylabel("charged count"); ax.set_title("Probe selection by acquisition strategy"); ax.legend(fontsize=7)
        _save(fig, figs, "fig_ext_2_probe_selection", wm); made.append("fig_ext_2_probe_selection")

    # Extended: coordinate posterior calibration
    r = _read(summ / "07_coordinate_posterior_calibration.csv")
    if r:
        fig, ax = plt.subplots(figsize=(6, 4))
        import numpy as np
        xi = np.arange(len(r))
        ax.bar(xi - 0.2, [float(x["mean_prior_var"]) for x in r], 0.4, label="prior var")
        ax.bar(xi + 0.2, [float(x["mean_post_var"]) for x in r], 0.4, label="post var")
        ax.set_xticks(xi); ax.set_xticklabels([x["coord"] for x in r]); ax.set_ylabel("variance")
        ax.set_title("Coordinate posterior variance reduction"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_ext_1_posterior_calibration", wm); made.append("fig_ext_1_posterior_calibration")

    # Extended: executor comparison
    r = _read(summ / "10_executor_comparison.csv")
    if r:
        fig, ax = plt.subplots(figsize=(5, 4))
        import numpy as np
        xi = np.arange(len(r))
        ax.bar(xi, [float(x["mean_utility"]) for x in r], 0.5)
        ax.set_xticks(xi); ax.set_xticklabels([x["executor"] for x in r], fontsize=8)
        ax.set_ylabel("mean utility"); ax.set_title("Executor comparison")
        _save(fig, figs, "fig_ext_3_executor", wm); made.append("fig_ext_3_executor")

    # Main: friction-response curve with phi* / censoring
    r = _read(summ / "02b_friction_boundary.csv")
    pts = [(float(x["phi"]), float(x["contrast_point"]), float(x["simult_lo"]), float(x["simult_hi"]))
           for x in r if x["phi"] != "PHI_STAR" and x["contrast_point"] not in ("", "CENSORED")]
    if pts:
        import numpy as np
        fig, ax = plt.subplots(figsize=(7, 4)); pts.sort()
        xs = [p for p, _, _, _ in pts]
        ax.plot(xs, [c for _, c, _, _ in pts], marker="o", ms=3, label="contrast")
        ax.fill_between(xs, [lo for _, _, lo, _ in pts], [hi for _, _, hi, _ in pts], alpha=0.2, label="simultaneous band")
        ax.axhline(0, color="0.5", lw=0.8)
        star = [x for x in r if x["phi"] == "PHI_STAR"]
        ax.set_title("Friction response (φ*: %s)" % (star[0]["contrast_point"] if star else "NA"))
        ax.set_xlabel("φ"); ax.set_ylabel("full_opal − comparator (paired, cell-balanced)"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_main_5_friction_boundary", wm); made.append("fig_main_5_friction_boundary")

    # Extended: oracle regret with simultaneous CI
    r = _read(summ / "11_oracle_gap_summary.csv")
    if r and r[0].get("cell_balanced_regret") not in (None, ""):
        import numpy as np
        fig, ax = plt.subplots(figsize=(7, 4)); xi = np.arange(len(r))
        pts = [float(x["cell_balanced_regret"]) for x in r]
        los = [float(x["simult_lo"]) for x in r]; his = [float(x["simult_hi"]) for x in r]
        ax.errorbar(xi, pts, yerr=[np.array(pts) - np.array(los), np.array(his) - np.array(pts)], fmt="o", capsize=3)
        ax.axhline(float(r[0]["non_inferiority_margin"]), color="r", ls="--", label="non-inferiority margin")
        ax.set_xticks(xi); ax.set_xticklabels([x["oracle"].replace("_descriptive", "").replace("_", "\n") for x in r], fontsize=6)
        ax.set_ylabel("OPAL regret vs oracle"); ax.set_title("Oracle regret (simultaneous CI)"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_ext_5_oracle_regret", wm); made.append("fig_ext_5_oracle_regret")

    # Extended: OOD selective-risk curve
    r = _read(summ / "12_abstention_selective_risk.csv")
    if r and "coverage_target" in (r[0] if r else {}):
        fig, ax = plt.subplots(figsize=(7, 4))
        for strat in sorted(set(x["stratum"] for x in r)):
            xs = [(float(x["actual_coverage"]), float(x["mean_success"])) for x in r if x["stratum"] == strat and x["mean_success"] not in ("", "nan")]
            xs.sort()
            if xs:
                ax.plot([a for a, _ in xs], [b for _, b in xs], marker="o", ms=3, label=strat)
        ax.set_xlabel("retained coverage"); ax.set_ylabel("mean success"); ax.set_title("Selective risk–coverage"); ax.legend(fontsize=8)
        _save(fig, figs, "fig_ext_6_selective_risk", wm); made.append("fig_ext_6_selective_risk")

    # Extended: evidence-recycling estimator comparison
    r = _read(summ / "17_evidence_recycling_summary.csv")
    rr = [x for x in r if x.get("estimate") not in ("", None)]
    if rr:
        import numpy as np
        fig, ax = plt.subplots(figsize=(7, 4)); xi = np.arange(len(rr))
        ax.bar(xi, [float(x["estimate"]) for x in rr], 0.6,
               color=["0.4" if x["suppressed"] == "True" else "C0" for x in rr])
        ax.set_xticks(xi); ax.set_xticklabels([x["estimator"] for x in rr], fontsize=6, rotation=15)
        ax.set_ylabel("estimated target value"); ax.set_title("Evidence recycling (grey = suppressed)")
        _save(fig, figs, "fig_ext_7_evidence_recycling", wm); made.append("fig_ext_7_evidence_recycling")

    manifest = {"run_role": run_role, "figures": made, "formats": ["pdf", "png"],
                "source": "summary CSVs only (no embedded values)"}
    (figs / "figure_manifest.json").write_text(json.dumps(manifest, indent=2))
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--run-role", default="non_evidentiary_smoke")
    args = ap.parse_args()
    made = build(args.output / "summaries", args.output / "figures", args.run_role)
    print(json.dumps({"status": "FIGURES_BUILT", "n_figures": len(made), "figures": made,
                      "dir": str(args.output / "figures")}, indent=2))


if __name__ == "__main__":
    main()
