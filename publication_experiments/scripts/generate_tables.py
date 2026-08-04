#!/usr/bin/env python3
"""Generate LaTeX tables from aggregated run-level results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def format_metric(values: pd.Series) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if not len(values):
        return r"\textemdash"
    mean = float(values.mean())
    if len(values) == 1:
        return f"{mean:.3f}"
    std = float(values.std(ddof=1))
    half = float(t.ppf(0.975, df=len(values) - 1)) * std / np.sqrt(len(values))
    return f"{mean:.3f} $\\pm$ {std:.3f} [{mean-half:.3f}, {mean+half:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    frame = pd.read_csv(args.input)
    if frame.empty:
        raise SystemExit("No aggregated runs; refusing to create evidence-free tables")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite table output: {args.output}")
    args.output.mkdir(parents=True)
    tau_values = pd.to_numeric(
        frame.loc[frame["edit_kind"] == "cse", "tau_cov"], errors="coerce"
    ).dropna().unique()
    if not len(tau_values):
        raise SystemExit("No CSE tau values are available")
    principal_tau = (
        0.85 if np.any(np.isclose(tau_values, 0.85)) else float(np.max(tau_values))
    )
    conditions = [
        "baseline", "recalibration_only", "cse_only",
        "cse_plus_recalibration",
    ]
    rows = []
    for condition in conditions:
        subset = frame[frame["condition"] == condition]
        if condition in {"cse_only", "cse_plus_recalibration"}:
            subset = subset[np.isclose(subset["tau_cov"], principal_tau)]
        rows.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                condition.replace("_", r"\_"),
                format_metric(subset["acc_ft"]),
                format_metric(subset["acc_rt"]),
                format_metric(subset["h_mean"]),
                format_metric(subset["probe_forget_accuracy"]),
                len(subset),
            )
        )
    table = r"""\begin{table}[t]
\centering
\caption{Matched four-condition comparison at $\tau_{\mathrm{cov}}=""" + f"{principal_tau:.2f}" + r"""$.
Values are mean $\pm$ standard deviation [95\% CI] across independent class--seed units.}
\label{tab:factorial}
\begin{tabular}{lccccc}
\toprule
Condition & $\mathrm{Acc}_{ft}$ & $\mathrm{Acc}_{rt}$ & H-Mean &
Probe $\mathrm{Acc}_{f}$ & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (args.output / "four_condition.tex").write_text(table, encoding="utf-8")
    tau_rows = []
    cse = frame[frame["condition"] == "cse_plus_recalibration"]
    for tau, subset in cse.groupby("tau_cov"):
        tau_rows.append(
            f"{tau:.2f} & {format_metric(subset['selected_channel_percentage'])} & "
            f"{format_metric(subset['acc_ft'])} & {format_metric(subset['acc_rt'])} & "
            f"{format_metric(subset['probe_forget_accuracy'])} & {len(subset)} \\\\"
        )
    tau_table = r"""\begin{table}[t]
\centering
\caption{CSE plus recalibration across prespecified coverage thresholds.}
\label{tab:tau}
\begin{tabular}{cccccc}
\toprule
$\tau_{\mathrm{cov}}$ & Selected (\%) & $\mathrm{Acc}_{ft}$ &
$\mathrm{Acc}_{rt}$ & Probe $\mathrm{Acc}_{f}$ & $n$ \\
\midrule
""" + "\n".join(tau_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (args.output / "tau_ablation.tex").write_text(tau_table, encoding="utf-8")
    print(f"Wrote LaTeX tables to {args.output}")


if __name__ == "__main__":
    main()
