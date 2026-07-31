#!/usr/bin/env python3
"""Generate publication PDF figures from aggregated run-level CSV data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY = [
    "baseline", "recalibration_only", "cse_only", "cse_plus_recalibration"
]
LABELS = {
    "baseline": "Baseline",
    "recalibration_only": "Recalibration only",
    "cse_only": "CSE only",
    "cse_plus_recalibration": "CSE + recalibration",
}


def representative_tau(frame: pd.DataFrame) -> float:
    values = pd.to_numeric(
        frame.loc[frame["edit_kind"] == "cse", "tau_cov"], errors="coerce"
    ).dropna().unique()
    if not len(values):
        raise ValueError("No CSE tau values are available")
    return 0.10 if np.any(np.isclose(values, 0.10)) else float(np.min(values))


def save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output / name, format="pdf", bbox_inches="tight")
    plt.close(fig)


def mean_ci(group: pd.core.groupby.SeriesGroupBy) -> tuple[pd.Series, pd.Series]:
    mean = group.mean()
    count = group.count()
    error = 1.96 * group.std(ddof=1).fillna(0) / np.sqrt(count.clip(lower=1))
    return mean, error


def four_condition(frame: pd.DataFrame, output: Path) -> None:
    principal_tau = representative_tau(frame)
    data = frame[
        frame["condition"].isin(PRIMARY)
        & (frame["tau_cov"].isna() | np.isclose(frame["tau_cov"], principal_tau))
    ]
    metrics = ["acc_ft", "acc_rt", "h_mean", "probe_forget_accuracy"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, metric in zip(axes, metrics):
        values, errors, labels, ns = [], [], [], []
        for condition in PRIMARY:
            series = pd.to_numeric(
                data.loc[data["condition"] == condition, metric], errors="coerce"
            ).dropna()
            values.append(series.mean() if len(series) else np.nan)
            errors.append(
                1.96 * series.std(ddof=1) / np.sqrt(len(series))
                if len(series) > 1 else 0
            )
            labels.append(LABELS[condition])
            ns.append(len(series))
        axis.bar(range(4), values, yerr=errors, capsize=3)
        axis.set_xticks(range(4), [f"{label}\n(n={n})" for label, n in zip(labels, ns)],
                        rotation=30, ha="right")
        axis.set_title(metric.replace("_", " "))
        axis.set_ylim(0, 1)
    save(fig, output, "four_condition_comparison.pdf")


def tau_panels(frame: pd.DataFrame, output: Path) -> None:
    data = frame[frame["condition"] == "cse_plus_recalibration"].dropna(
        subset=["tau_cov"]
    )
    metrics = [
        "selected_channel_percentage", "acc_ft", "acc_rt", "h_mean",
        "probe_forget_accuracy",
    ]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.3))
    for axis, metric in zip(axes, metrics):
        grouped = data.groupby("tau_cov")[metric]
        mean, error = mean_ci(grouped)
        counts = grouped.count()
        axis.errorbar(mean.index, mean.values, yerr=error.values, marker="o", capsize=3)
        for x, y, n in zip(mean.index, mean.values, counts.values):
            axis.annotate(f"n={n}", (x, y), xytext=(0, 7),
                          textcoords="offset points", ha="center", fontsize=7)
        axis.set_xlabel(r"$\tau_{cov}$")
        axis.set_title(metric.replace("_", " "))
    save(fig, output, "tau_metric_panels.pdf")


def per_class(frame: pd.DataFrame, output: Path) -> None:
    tau = representative_tau(frame)
    data = frame[
        (frame["condition"] == "cse_plus_recalibration")
        & np.isclose(frame["tau_cov"], tau, equal_nan=False)
    ]
    pivot = data.groupby("forget_class")[["acc_ft", "acc_rt"]].mean()
    fig, axis = plt.subplots(figsize=(7, 4))
    pivot.plot.bar(ax=axis)
    axis.set_ylabel("Accuracy")
    axis.set_title(f"Per-class results at tau={tau:.2f}")
    axis.legend(["Forget test", "Retain test"])
    save(fig, output, "per_forget_class.pdf")


def random_control(frame: pd.DataFrame, output: Path) -> None:
    data = frame[frame["condition"].isin([
        "cse_only", "random_subnet_only",
        "cse_plus_recalibration", "random_subnet_plus_recalibration",
    ])]
    grouped = data.groupby(["condition", "tau_cov"])["probe_forget_accuracy"]
    fig, axis = plt.subplots(figsize=(7, 4))
    for condition, group in data.groupby("condition"):
        values = group.groupby("tau_cov")["probe_forget_accuracy"]
        mean, error = mean_ci(values)
        axis.errorbar(mean.index, mean.values, yerr=error.values, marker="o",
                      capsize=3, label=f"{condition} (n={values.count().sum()})")
    axis.set_xlabel(r"$\tau_{cov}$")
    axis.set_ylabel("Fresh-probe forget accuracy")
    axis.legend(fontsize=7)
    save(fig, output, "cse_vs_random_subnet.pdf")


def logit_distributions(frame: pd.DataFrame, output: Path) -> None:
    tau = representative_tau(frame)
    data = frame[
        frame["condition"].isin(PRIMARY)
        & (frame["tau_cov"].isna() | np.isclose(frame["tau_cov"], tau))
    ]
    values, labels = [], []
    for condition in PRIMARY:
        combined: list[float] = []
        for raw in data.loc[data["condition"] == condition, "forget_logits_json"]:
            decoded = json.loads(raw)
            if decoded:
                combined.extend(decoded)
        if combined:
            values.append(combined)
            labels.append(f"{LABELS[condition]}\n(n={len(combined)})")
    fig, axis = plt.subplots(figsize=(8, 4))
    axis.violinplot(values, showmeans=True, showextrema=False)
    axis.set_xticks(range(1, len(labels) + 1), labels, rotation=20, ha="right")
    axis.set_ylabel("True forget-class logit")
    save(fig, output, "forget_logit_distributions.pdf")


def confusion_matrices(frame: pd.DataFrame, output: Path) -> None:
    tau = representative_tau(frame)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, condition in zip(axes, PRIMARY):
        subset = frame[frame["condition"] == condition]
        if condition in {"cse_only", "cse_plus_recalibration"}:
            subset = subset[np.isclose(subset["tau_cov"], tau)]
        matrices = [
            np.asarray(json.loads(value), dtype=float)
            for value in subset["confusion_matrix_json"]
        ]
        matrix = np.mean(matrices, axis=0) if matrices else np.zeros((10, 10))
        row_sum = matrix.sum(1, keepdims=True)
        normalized = np.divide(matrix, row_sum, out=np.zeros_like(matrix),
                               where=row_sum != 0)
        image = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
        axis.set_title(f"{LABELS[condition]}\n(n={len(matrices)})")
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
    fig.colorbar(image, ax=axes, shrink=0.75)
    save(fig, output, "representative_confusion_matrices.pdf")


def head_vs_probe(frame: pd.DataFrame, output: Path) -> None:
    data = frame.dropna(subset=["acc_ft", "probe_forget_accuracy"])
    fig, axis = plt.subplots(figsize=(6, 5))
    for condition, group in data.groupby("condition"):
        if condition not in PRIMARY:
            continue
        axis.scatter(group["acc_ft"], group["probe_forget_accuracy"],
                     label=f"{LABELS[condition]} (n={len(group)})", alpha=0.75)
    axis.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1)
    axis.set_xlabel("Original-head forget accuracy")
    axis.set_ylabel("Fresh-probe forget accuracy")
    axis.legend(fontsize=7)
    save(fig, output, "original_head_vs_fresh_probe.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    frame = pd.read_csv(args.input)
    if frame.empty:
        raise SystemExit("No aggregated runs; refusing to create evidence-free figures")
    args.output.mkdir(parents=True, exist_ok=True)
    four_condition(frame, args.output)
    tau_panels(frame, args.output)
    per_class(frame, args.output)
    random_control(frame, args.output)
    logit_distributions(frame, args.output)
    confusion_matrices(frame, args.output)
    head_vs_probe(frame, args.output)
    print(f"Wrote seven PDF figures to {args.output}")


if __name__ == "__main__":
    main()
