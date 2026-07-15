#!/usr/bin/env python3
"""Build machine-readable and LaTeX tables plus a claims provenance map."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


FILES = {
    2: "2_Supplementary_Data_1_empirical.csv",
    3: "3_Supplementary_Data_2_empirical.csv",
    7: "7_Certificate_Scan.csv",
    13: "13_irec_bank_summary.csv",
    14: "14_certificate_alpha_summary.csv",
    16: "16_transport_summary.csv",
    18: "18_prospective_prediction_summary.csv",
    19: "19_gate_roc_drift_summary.csv",
}


def t_ci(values: pd.Series) -> tuple[float, float, float]:
    x = values.to_numpy(float)
    mean = float(x.mean())
    half = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mean, mean - half, mean + half


def build(statistics: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    data = {n: pd.read_csv(statistics / name) for n, name in FILES.items()}
    gate = data[2].query("cohort == 'confirmatory'")[["bank_id", "bank_class", "final_verdict"]]
    irec = gate.merge(data[13], on="bank_id", validate="one_to_one")
    cert = data[7].query("alpha == 0.05").groupby("bank_id").psi_t.mean().rename("I_cert_0_05")
    table1 = (
        irec.join(cert, on="bank_id")
        .groupby(["bank_class", "final_verdict"], as_index=False)
        .agg(banks=("bank_id", "nunique"), mean_I_rec=("debiased_cross_fit_I_rec", "mean"),
             min_I_rec=("debiased_cross_fit_I_rec", "min"), max_I_rec=("debiased_cross_fit_I_rec", "max"),
             max_abs_identity_error=("held_out_R_L_minus_R_A", lambda x: float(np.max(np.abs(x - irec.loc[x.index, "debiased_cross_fit_I_rec"])))),
             mean_I_cert_0_05=("I_cert_0_05", "mean"))
    )
    table1.to_csv(output / "main_table_1_mechanism.csv", index=False)

    bank = (
        data[3].groupby(["bank_id", "final_verdict", "policy"], as_index=False).identification_rate.mean()
        .pivot(index=["bank_id", "final_verdict"], columns="policy", values="identification_rate")
        .reset_index()
    )
    rows = []
    for policy in [c for c in bank.columns if c not in {"bank_id", "final_verdict", "MRAD_gated"}]:
        for scope, mask in (("ADMIT", bank.final_verdict.eq("ADMIT")), ("all", pd.Series(True, index=bank.index))):
            delta = bank.loc[mask, "MRAD_gated"] - bank.loc[mask, policy]
            mean, low, high = t_ci(delta)
            rows.append(dict(policy=policy, scope=scope, n=int(mask.sum()), mean_difference=mean,
                             CI_low=low, CI_high=high,
                             p_value=float(stats.ttest_1samp(delta, 0.0).pvalue)))
    table2 = pd.DataFrame(rows)
    table2.to_csv(output / "main_table_2_policy_contrasts.csv", index=False)
    data[14].to_csv(output / "supplementary_table_certificate_alpha.csv", index=False)

    provenance = {
        "r1.mean_I_rec_by_class": {
            "source_files": [FILES[2], FILES[13]],
            "source_columns": ["bank_class", "debiased_cross_fit_I_rec"],
            "reduction": "mean over unique confirmatory banks",
            "values": table1.set_index("bank_class").mean_I_rec.to_dict(),
            "paper_location": "Results R1 / Main Table 1",
        },
        "r2.certificate_alpha_scan": {
            "source_files": [FILES[14]],
            "source_columns": list(data[14].columns),
            "reduction": "summary file 14, regenerated from files 5 and 7",
            "values": data[14].to_dict(orient="records"),
            "paper_location": "Results R2 / Fig. 2",
        },
        "r3.transport": {
            "source_files": [FILES[16]],
            "source_columns": list(data[16].columns),
            "reduction": "common-seed mode pivot and registered identity calibration",
            "values": data[16].iloc[0].to_dict(),
            "paper_location": "Results R3 / Fig. 3",
        },
        "r4.prospective": {
            "source_files": [FILES[18]],
            "source_columns": list(data[18].columns),
            "reduction": "frozen confirmatory decomposition plus paired future-bank t interval",
            "values": data[18].iloc[0].to_dict(),
            "paper_location": "Results R4 / Fig. 4",
        },
    }
    (output / "claims.json").write_text(json.dumps(provenance, indent=2, default=float), encoding="utf-8")
    (output / "main_table_1_mechanism.tex").write_text(
        table1.to_latex(index=False, float_format=lambda x: f"{x:.5f}"), encoding="utf-8"
    )
    (output / "main_table_2_policy_contrasts.tex").write_text(
        table2.to_latex(index=False, float_format=lambda x: f"{x:.5f}"), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--statistics", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.statistics.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
