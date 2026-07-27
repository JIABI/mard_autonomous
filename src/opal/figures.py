"""OPAL-G3 figure pipeline. Every figure reads a frozen summary CSV; no number is
embedded in plot code. Produces PDF + PNG and a figure-source map."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Figures:
    def __init__(self, summ: Path, figdir: Path):
        self.summ = summ
        self.figdir = figdir
        figdir.mkdir(parents=True, exist_ok=True)
        self.map_rows = []

    def _save(self, name, fig, source_csv):
        fig.savefig(self.figdir / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(self.figdir / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        self.map_rows.append({"figure": f"{name}.pdf", "source_csv": source_csv})

    def fig1_architecture(self):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        stages = ["UNDERWRITE\n(MoE)", "ACQUIRE\n(EVOI)", "RESERVE\n(capacity)", "EXERCISE\n(MRAD/EIG)", "SETTLE\n(IPS/DR)"]
        for i, s in enumerate(stages):
            ax.add_patch(plt.Rectangle((i * 1.9, 0.3), 1.6, 0.7, fill=True, alpha=0.25))
            ax.text(i * 1.9 + 0.8, 0.65, s, ha="center", va="center", fontsize=8)
            if i < len(stages) - 1:
                ax.annotate("", xy=(i * 1.9 + 1.75, 0.65), xytext=(i * 1.9 + 1.6, 0.65),
                            arrowprops=dict(arrowstyle="->"))
        ax.set_xlim(0, len(stages) * 1.9); ax.set_ylim(0, 1.3); ax.axis("off")
        ax.set_title("OPAL architecture and registered contract path")
        self._save("fig1_opal_architecture", fig, "static_architecture")

    def fig2_friction(self):
        df = pd.read_csv(self.summ / "friction_response_summary.csv")
        ref = df[df["executor"] == df["executor"].iloc[0]] if "executor" in df else df
        fig, ax = plt.subplots(figsize=(7, 5))
        for arm, g in ref.groupby("arm"):
            g = g.sort_values("phi")
            ax.plot(g["phi"], g["mean_utility"], marker="o", label=arm, alpha=0.8)
            ax.fill_between(g["phi"], g["ci_low"], g["ci_high"], alpha=0.08)
        ax.set_xlabel("friction φ"); ax.set_ylabel("U_π(φ) = v·P(Y=1) − C_reservation(φ) − C_exercise − C_info − C_delay")
        ax.set_title("Friction response (registered utility; success value not φ-scaled)"); ax.legend(fontsize=6, ncol=2)
        self._save("fig2_friction_response", fig, "friction_response_summary.csv")

    def fig3_acquisition(self):
        df = pd.read_csv(self.summ / "probe_evoi_summary.csv")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(df["probe"].astype(str), df["times_selected"])
        ax.set_ylabel("times selected"); ax.set_title("Decision-focused probe acquisition (EVOI)")
        ax.tick_params(axis="x", rotation=30)
        self._save("fig3_evidence_acquisition", fig, "probe_evoi_summary.csv")

    def fig4_external_physical(self):
        # External/physical evidence is BLOCKED. Do NOT substitute simulator oracle
        # data as an external panel. Emit an honest status figure only.
        import json
        pf = self.summ.parents[1] / "reports" / "OPAL_PUBLIC_DATA_PREFLIGHT.json"
        status = json.loads(pf.read_text()) if pf.is_file() else {"external_evaluation_status": "BLOCKED"}
        fig, ax = plt.subplots(figsize=(7, 4)); ax.axis("off")
        txt = ("EXTERNAL / PHYSICAL VALIDATION: BLOCKED\n\n"
               f"external_evaluation_status = {status.get('external_evaluation_status','BLOCKED')}\n"
               "Olympus benchmark provenance and Causal Chambers physical compatibility\n"
               "have not passed the fail-closed Phase-0 audit. No external or physical\n"
               "result is shown. This panel is a governance status report, NOT a\n"
               "scientific result derived from simulator oracle data.")
        ax.text(0.5, 0.5, txt, ha="center", va="center", fontsize=9, family="monospace")
        self._save("fig4_external_physical_validation", fig, "OPAL_PUBLIC_DATA_PREFLIGHT.json")

    def fig5_deployment(self):
        df = pd.read_csv(self.summ / "evidence_recycling_summary.csv")
        fig, ax = plt.subplots(figsize=(7, 4))
        for est, g in df.groupby("estimator"):
            g = g.sort_values("audit_rate")
            ax.plot(g["audit_rate"], g["estimate"], marker="o", label=est)
        ax.set_xlabel("audit rate"); ax.set_ylabel("recycled estimate")
        ax.set_title("Audited evidence recycling (naive vs IPS vs DR)"); ax.legend(fontsize=7)
        self._save("fig5_deployment_regimes", fig, "evidence_recycling_summary.csv")

    def all(self):
        self.fig1_architecture(); self.fig2_friction(); self.fig3_acquisition()
        self.fig4_external_physical(); self.fig5_deployment()
        pd.DataFrame(self.map_rows).to_csv(self.figdir / "figure_source_map.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summaries", required=True, type=Path)
    ap.add_argument("--figdir", required=True, type=Path)
    args = ap.parse_args()
    Figures(args.summaries.resolve(), args.figdir.resolve()).all()
    print(f"figures written to {args.figdir}")


if __name__ == "__main__":
    main()
