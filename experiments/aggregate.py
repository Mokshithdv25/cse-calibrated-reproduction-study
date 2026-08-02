"""Aggregate completed Phase 1 runs and calculate prespecified factorial effects."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiments.artifacts import atomic_json, atomic_text


METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "acc_ft": ("acc_ft",),
    "acc_rt": ("acc_rt",),
    "h_mean": ("h_mean",),
    "overall_test_accuracy": ("overall_test_accuracy",),
    "forget_cross_entropy": ("splits", "test", "forget", "cross_entropy"),
    "retain_cross_entropy": ("splits", "test", "retain", "cross_entropy"),
    "overall_ece": ("splits", "test", "overall", "ece"),
    "overall_brier": ("splits", "test", "overall", "brier"),
    "overall_entropy": ("splits", "test", "overall", "predictive_entropy"),
    "overall_confidence": ("splits", "test", "overall", "mean_confidence"),
}


def _nested(payload: dict[str, Any], path: tuple[str, ...]) -> float | None:
    value: Any = payload
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return None if value is None else float(value)


def load_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "completed":
            continue
        run = payload["run"]
        metrics = payload["metrics"]
        rows.append({
            **run,
            "source": str(path.resolve()),
            "checkpoint_file_sha256": payload["baseline"]["checkpoint_file_sha256"],
            "split_hashes": payload["data_integrity"]["split_hashes"],
            **{name: _nested(metrics, metric_path) for name, metric_path in METRIC_PATHS.items()},
        })
    return rows


def verify_matched(rows: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["backbone"], row["forget_class"], int(row["seed"]))].append(row)
    for key, group in grouped.items():
        checkpoints = {row["checkpoint_file_sha256"] for row in group}
        splits = {json.dumps(row["split_hashes"], sort_keys=True) for row in group}
        if len(checkpoints) != 1:
            raise RuntimeError(f"Conditions do not share one checkpoint for {key}")
        if len(splits) != 1:
            raise RuntimeError(f"Conditions do not share one split set for {key}")


def factorial_units(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    verify_matched(rows)
    by_key = {
        (
            row["backbone"], row["forget_class"], int(row["seed"]),
            row["condition"], row.get("tau_cov"), int(row["recalibration_epochs"]),
        ): row
        for row in rows
    }
    units: list[dict[str, Any]] = []
    d_rows = [row for row in rows if row["condition"] == "cse_plus_recalibration"]
    for combined in d_rows:
        base = (combined["backbone"], combined["forget_class"], int(combined["seed"]))
        tau = combined["tau_cov"]
        epochs = int(combined["recalibration_epochs"])
        a = by_key.get((*base, "baseline", None, 0))
        b = by_key.get((*base, "cse_only", tau, 0))
        c = by_key.get((*base, "recalibration_only", None, epochs))
        if not all((a, b, c)):
            continue
        row: dict[str, Any] = {
            "backbone": base[0], "forget_class": base[1], "seed": base[2],
            "tau_cov": tau, "recalibration_epochs": epochs,
            "checkpoint_file_sha256": combined["checkpoint_file_sha256"],
        }
        for metric in METRIC_PATHS:
            values = [cell[metric] for cell in (a, b, c, combined)]
            if any(value is None for value in values):
                continue
            av, bv, cv, dv = map(float, values)
            row[f"{metric}__D_minus_B_recalibration_after_cse"] = dv - bv
            row[f"{metric}__D_minus_C_cse_after_recalibration"] = dv - cv
            row[f"{metric}__C_minus_A_pure_recalibration"] = cv - av
            row[f"{metric}__B_minus_A_pure_cse"] = bv - av
            row[f"{metric}__interaction"] = (dv - cv) - (bv - av)
        units.append(row)
    return units


def bootstrap_interval(values: np.ndarray, seed: int = 1729) -> tuple[float, float]:
    if len(values) == 1:
        return float(values[0]), float(values[0])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(10_000, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def summarize(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, float, int], list[dict[str, Any]]] = defaultdict(list)
    for row in units:
        groups[(row["backbone"], float(row["tau_cov"]), int(row["recalibration_epochs"]))].append(row)
    output: list[dict[str, Any]] = []
    for (backbone, tau, epochs), rows in sorted(groups.items()):
        summary: dict[str, Any] = {
            "backbone": backbone, "tau_cov": tau,
            "recalibration_epochs": epochs, "n_units": len(rows),
            "n_seeds": len({row["seed"] for row in rows}),
            "n_forget_classes": len({row["forget_class"] for row in rows}),
            "effects": {},
        }
        effect_columns = sorted(
            key for key in rows[0] if "__" in key
        )
        for column in effect_columns:
            values = np.asarray(
                [row[column] for row in rows if row.get(column) is not None],
                dtype=float,
            )
            if not len(values):
                continue
            low, high = bootstrap_interval(values)
            summary["effects"][column] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else None,
                "bootstrap_95_ci": [low, high],
            }
        output.append(summary)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        atomic_text(path, "")
        return
    fields = sorted({key for row in rows for key in row})
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    rows = load_runs(args.input.resolve())
    units = factorial_units(rows)
    summary = summarize(units)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "factorial_effect_units.csv", units)
    atomic_json(args.output / "factorial_effects_summary.json", {
        "schema_version": 1,
        "completed_run_count": len(rows),
        "complete_factorial_unit_count": len(units),
        "effect_definitions": {
            "A": "baseline",
            "B": "CSE only",
            "C": "recalibration only",
            "D": "CSE plus recalibration",
            "D_minus_B": "recalibration effect after CSE",
            "D_minus_C": "CSE effect after recalibration",
            "C_minus_A": "pure recalibration effect",
            "B_minus_A": "pure CSE effect",
            "interaction": "(D - C) - (B - A)",
        },
        "summaries": summary,
    })
    print(f"Loaded {len(rows)} completed runs; formed {len(units)} factorial units")


if __name__ == "__main__":
    main()
