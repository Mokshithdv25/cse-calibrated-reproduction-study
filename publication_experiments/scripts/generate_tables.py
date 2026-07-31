#!/usr/bin/env python3
"""Generate LaTeX tables from aggregated run-level results."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def format_metric(values: pd.Series) -> str:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if not len(values):
        return r"\textemdash"
    mean = float(values.mean())
    if len(values) == 1:
        return f"{mean:.3f}"
    return f"{mean:.3f} $\\pm$ {float(values.std(ddof=1)):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    frame = pd.read_csv(args.input)
    if frame.empty:
        raise SystemExit("No aggregated runs; refusing to create evidence-free tables")
    args.output.mkdir(parents=True, exist_ok=True)
    tau_values = pd.to_numeric(
        frame.loc[frame["edit_kind"] == "cse", "tau_cov"], errors="coerce"
    ).dropna().unique()
    if not len(tau_values):
        raise SystemExit("No CSE tau values are available")
    principal_tau = (
        0.10 if np.any(np.isclose(tau_values, 0.10)) else float(np.min(tau_values))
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
Values are mean $\pm$ standard deviation across independent class--seed units.}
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
