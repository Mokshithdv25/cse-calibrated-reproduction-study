#!/usr/bin/env python3
"""Validate, aggregate, pair, and interpret CSE publication results."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    SCHEMA_VERSION, atomic_write_json, build_grid, load_config,
    validate_result_completion_marker, validate_result_document,
)


def flatten_result(payload: dict[str, Any], source: Path) -> dict[str, Any]:
    run = payload["run"]
    metrics = payload["metrics"]
    probe = payload.get("feature_probe") or {}
    mia = metrics.get("mia") or {}
    edit = payload["edit"]
    return {
        "source_file": str(source.resolve()),
        "run_id": run["run_id"],
        "experiment_name": run["experiment_name"],
        "stage": run["stage"],
        "backbone": run["backbone"],
        "forget_class": run["forget_class"],
        "seed": int(run["seed"]),
        "condition": run["condition"],
        "edit_kind": run["edit_kind"],
        "recalibration_mode": run["recalibration_mode"],
        "tau_cov": run.get("tau_cov"),
        "random_subnet_seed": run.get("random_subnet_seed"),
        "status": payload["status"],
        "checkpoint_file_sha256": payload["baseline"]["checkpoint_file_sha256"],
        "baseline_state_dict_sha256": payload["baseline"]["state_dict_sha256"],
        "acc_f": metrics["acc_f"],
        "acc_ft": metrics["acc_ft"],
        "acc_r": metrics["acc_r"],
        "acc_rt": metrics["acc_rt"],
        "h_mean": metrics["h_mean"],
        "overall_test_accuracy": metrics["overall_test_accuracy"],
        "forget_precision": metrics["forget_precision"],
        "forget_recall": metrics["forget_recall"],
        "forget_predicted_probability": (
            metrics["forget_predicted_probability"] or {}
        ).get("mean"),
        "forget_logit_mean": (
            metrics["forget_logit_distribution"] or {}
        ).get("mean"),
        "retain_macro_accuracy": metrics["retain_macro_accuracy"],
        "mia_accuracy": mia.get("accuracy"),
        "mia_advantage": mia.get("advantage"),
        "selected_channels": edit.get("selected_channels"),
        "selected_channel_percentage": edit.get("selected_channel_percentage"),
        "runtime_seconds": payload["runtime"]["seconds"],
        "peak_gpu_memory_bytes": payload["runtime"]["peak_gpu_memory_bytes"],
        "probe_overall_accuracy": probe.get("overall_accuracy"),
        "probe_forget_accuracy": probe.get("forget_class_accuracy"),
        "probe_retain_accuracy": probe.get("retain_class_accuracy"),
        "probe_binary_accuracy": probe.get("forget_vs_retain_binary_accuracy"),
        "confusion_matrix_json": json.dumps(metrics["confusion_matrix"]),
        "forget_logits_json": json.dumps(
            (metrics["forget_logit_distribution"] or {}).get("values")
        ),
        "per_class_accuracy_json": json.dumps(metrics["per_class_test_accuracy"]),
    }


def load_documents(input_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    documents: list[dict[str, Any]] = []
    failures: list[str] = []
    for path in sorted(input_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            validate_result_document(payload)
            documents.append({"payload": payload, "path": path})
        except Exception as exc:
            failures.append(f"{path}: {type(exc).__name__}: {exc}")
    return documents, failures


def assess_integrity(
    documents: list[dict[str, Any]], config: dict[str, Any]
) -> list[str]:
    failures: list[str] = []
    pipeline_hashes = {
        document["payload"]["configuration"].get("pipeline_sha256")
        for document in documents
    }
    if len(pipeline_hashes) > 2 or (documents and None in pipeline_hashes):
        failures.append("Result documents have unexpected or missing pipeline hashes")
    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for document in documents:
        payload = document["payload"]
        run = payload["run"]
        key = (run["backbone"], run["forget_class"], int(run["seed"]))
        groups.setdefault(key, []).append(payload)
        if payload["baseline"].get("post_condition_restoration_verified") is not True:
            failures.append(f"{run['run_id']}: post-condition restoration not verified")
        if payload["edit"].get("hooks_removed_verified") is not True:
            failures.append(f"{run['run_id']}: hook removal not verified")
        if payload["data_integrity"].get("recalibration_forget_samples") != 0:
            failures.append(f"{run['run_id']}: recalibration contamination")
        if payload["data_integrity"].get(
            "probe_test_disjoint_from_probe_train"
        ) is not True:
            failures.append(f"{run['run_id']}: probe split leakage")
        if config["evaluation"]["feature_probe"] and payload["feature_probe"] is None:
            failures.append(f"{run['run_id']}: required feature probe missing")
        principal = run["condition"] in {
            "baseline", "recalibration_only", "cse_only",
            "cse_plus_recalibration",
        }
        tau_required = run.get("tau_cov") is None or any(
            abs(float(run["tau_cov"]) - float(tau)) < 1e-12
            for tau in config["evaluation"]["mia_tau"]
        )
        if principal and tau_required and payload["metrics"].get("mia") is None:
            failures.append(f"{run['run_id']}: required MIA missing")
    tolerance = float(config["evaluation"]["no_op_tolerance"])
    metric_keys = [
        "acc_f", "acc_ft", "acc_r", "acc_rt", "h_mean",
        "overall_test_accuracy", "retain_macro_accuracy",
    ]
    for key, payloads in groups.items():
        checkpoint_hashes = {
            payload["baseline"]["checkpoint_file_sha256"] for payload in payloads
        }
        state_hashes = {
            payload["baseline"]["state_dict_sha256"] for payload in payloads
        }
        split_hashes = {
            json.dumps(payload["data_integrity"]["split_hashes"], sort_keys=True)
            for payload in payloads
        }
        if len(checkpoint_hashes) != 1 or len(state_hashes) != 1:
            failures.append(f"{key}: conditions did not share one identical checkpoint")
        if len(split_hashes) != 1:
            failures.append(f"{key}: dataset indices changed across conditions")
        by_condition: dict[str, list[dict[str, Any]]] = {}
        for payload in payloads:
            by_condition.setdefault(payload["run"]["condition"], []).append(payload)
        for left_name, right_name in [
            ("baseline", "noop_edit"),
            ("recalibration_only", "noop_plus_recalibration"),
        ]:
            left = by_condition.get(left_name, [])
            right = by_condition.get(right_name, [])
            if len(left) == 1 and len(right) == 1:
                deltas = [
                    abs(float(left[0]["metrics"][metric])
                        - float(right[0]["metrics"][metric]))
                    for metric in metric_keys
                    if left[0]["metrics"][metric] is not None
                    and right[0]["metrics"][metric] is not None
                ]
                if any(delta > tolerance for delta in deltas):
                    failures.append(
                        f"{key}: {right_name} differs from {left_name} beyond {tolerance}"
                    )
        cse_sizes = {
            float(payload["run"]["tau_cov"]): payload["edit"]["selected_channels"]
            for payload in payloads
            if payload["run"]["condition"] == "cse_only"
        }
        for payload in payloads:
            if payload["run"]["edit_kind"] != "random":
                continue
            tau = float(payload["run"]["tau_cov"])
            if payload["edit"]["selected_channels"] != cse_sizes.get(tau):
                failures.append(
                    f"{payload['run']['run_id']}: random subnet size does not match CSE"
                )
    return failures


def ci95(values: pd.Series) -> tuple[float | None, float | None]:
    clean = values.dropna().astype(float).to_numpy()
    if not len(clean):
        return None, None
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return mean, mean
    try:
        from scipy.stats import t
        critical = float(t.ppf(0.975, df=len(clean) - 1))
    except Exception:
        critical = 1.96
    half = critical * float(np.std(clean, ddof=1)) / math.sqrt(len(clean))
    return mean - half, mean + half


METRICS = [
    "acc_f", "acc_ft", "acc_r", "acc_rt", "h_mean",
    "overall_test_accuracy", "forget_precision", "forget_recall",
    "forget_predicted_probability", "forget_logit_mean",
    "retain_macro_accuracy", "mia_accuracy", "mia_advantage",
    "selected_channels", "selected_channel_percentage", "runtime_seconds",
    "peak_gpu_memory_bytes", "probe_overall_accuracy",
    "probe_forget_accuracy", "probe_retain_accuracy", "probe_binary_accuracy",
]


def collapse_random_repeats(frame: pd.DataFrame) -> pd.DataFrame:
    """Average random-subnet seeds within a matched class/seed/tau unit.

    Random masks are repeated controls, not extra independent dataset/model
    replicates. This prevents pseudo-replication in confidence intervals.
    """
    random_mask = frame["edit_kind"] == "random"
    fixed = frame.loc[~random_mask].copy()
    random_rows = frame.loc[random_mask].copy()
    if random_rows.empty:
        return fixed
    keys = [
        "experiment_name", "stage", "backbone", "forget_class", "seed",
        "condition", "edit_kind", "recalibration_mode", "tau_cov",
    ]
    numeric = [metric for metric in METRICS if metric in random_rows]
    collapsed = random_rows.groupby(keys, dropna=False)[numeric].mean().reset_index()
    collapsed["random_subnet_seed"] = "within_unit_mean"
    collapsed["run_id"] = "random_within_unit_mean"
    return pd.concat([fixed, collapsed], ignore_index=True, sort=False)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    units = collapse_random_repeats(frame)
    group_keys = [
        "backbone", "condition", "edit_kind", "recalibration_mode", "tau_cov",
    ]
    rows: list[dict[str, Any]] = []
    for group_values, group in units.groupby(group_keys, dropna=False):
        row = dict(zip(group_keys, group_values))
        row["n_units"] = int(len(group))
        row["n_forget_classes"] = int(group["forget_class"].nunique())
        row["n_seeds"] = int(group["seed"].nunique())
        for metric in METRICS:
            if metric not in group:
                continue
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            lower, upper = ci95(values)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else None
            )
            row[f"{metric}_ci95_low"] = lower
            row[f"{metric}_ci95_high"] = upper
            row[f"{metric}_n"] = int(len(values))
        rows.append(row)
    return pd.DataFrame(rows)


PAIR_DEFINITIONS = [
    ("baseline", "recalibration_only", "recalibration_increment"),
    ("baseline", "cse_only", "cse_increment_without_recalibration"),
    ("recalibration_only", "cse_plus_recalibration",
     "cse_increment_with_recalibration"),
    ("recalibration_only_frozen", "cse_plus_recalibration_frozen",
     "cse_increment_with_frozen_forget_logit"),
    ("random_subnet_only", "cse_only", "cse_vs_random_without_recalibration"),
    ("random_subnet_plus_recalibration", "cse_plus_recalibration",
     "cse_vs_random_with_recalibration"),
    ("recalibration_only", "random_subnet_plus_recalibration",
     "random_increment_with_recalibration"),
]


def paired_differences(frame: pd.DataFrame) -> pd.DataFrame:
    units = collapse_random_repeats(frame)
    rows: list[dict[str, Any]] = []
    for left_name, right_name, comparison in PAIR_DEFINITIONS:
        left = units[units["condition"] == left_name]
        right = units[units["condition"] == right_name]
        if left.empty or right.empty:
            continue
        for _, right_row in right.iterrows():
            candidates = left[
                (left["backbone"] == right_row["backbone"])
                & (left["forget_class"] == right_row["forget_class"])
                & (left["seed"] == right_row["seed"])
            ]
            if left_name not in {"baseline", "recalibration_only",
                                 "recalibration_only_frozen"}:
                candidates = candidates[candidates["tau_cov"] == right_row["tau_cov"]]
            if len(candidates) != 1:
                continue
            left_row = candidates.iloc[0]
            row = {
                "comparison": comparison,
                "left_condition": left_name,
                "right_condition": right_name,
                "backbone": right_row["backbone"],
                "forget_class": right_row["forget_class"],
                "seed": int(right_row["seed"]),
                "tau_cov": right_row["tau_cov"],
            }
            for metric in METRICS:
                left_value = left_row.get(metric)
                right_value = right_row.get(metric)
                if pd.notna(left_value) and pd.notna(right_value):
                    row[f"delta_{metric}"] = float(right_value) - float(left_value)
                else:
                    row[f"delta_{metric}"] = None
            rows.append(row)
    pairs = pd.DataFrame(rows)
    if pairs.empty:
        return pairs
    without = pairs[pairs["comparison"] == "cse_increment_without_recalibration"]
    with_recal = pairs[pairs["comparison"] == "cse_increment_with_recalibration"]
    interaction_rows: list[dict[str, Any]] = []
    for _, d_minus_c in with_recal.iterrows():
        candidates = without[
            (without["backbone"] == d_minus_c["backbone"])
            & (without["forget_class"] == d_minus_c["forget_class"])
            & (without["seed"] == d_minus_c["seed"])
            & (without["tau_cov"] == d_minus_c["tau_cov"])
        ]
        if len(candidates) != 1:
            continue
        b_minus_a = candidates.iloc[0]
        row = {
            "comparison": "factorial_interaction_D_minus_C_minus_B_minus_A",
            "left_condition": "(cse_only - baseline)",
            "right_condition": "(cse_plus_recalibration - recalibration_only)",
            "backbone": d_minus_c["backbone"],
            "forget_class": d_minus_c["forget_class"],
            "seed": int(d_minus_c["seed"]),
            "tau_cov": d_minus_c["tau_cov"],
        }
        for metric in METRICS:
            column = f"delta_{metric}"
            left_value, right_value = b_minus_a.get(column), d_minus_c.get(column)
            row[column] = (
                None if pd.isna(left_value) or pd.isna(right_value)
                else float(right_value) - float(left_value)
            )
        interaction_rows.append(row)
    if interaction_rows:
        pairs = pd.concat([pairs, pd.DataFrame(interaction_rows)], ignore_index=True)
    return pairs


def paired_summary(pairs: pd.DataFrame) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if pairs.empty:
        return output
    for (comparison, tau), group in pairs.groupby(
        ["comparison", "tau_cov"], dropna=False
    ):
        row: dict[str, Any] = {
            "comparison": comparison,
            "tau_cov": None if pd.isna(tau) else float(tau),
            "n_pairs": int(len(group)),
        }
        for metric in METRICS:
            column = f"delta_{metric}"
            if column not in group:
                continue
            values = pd.to_numeric(group[column], errors="coerce").dropna()
            low, high = ci95(values)
            row[f"{column}_mean"] = float(values.mean()) if len(values) else None
            row[f"{column}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else None
            )
            row[f"{column}_ci95_low"] = low
            row[f"{column}_ci95_high"] = high
            if len(values) > 1 and float(values.std(ddof=1)) > 0:
                dz = float(values.mean() / values.std(ddof=1))
                correction = 1.0 - 3.0 / (4.0 * (len(values) - 1) - 1.0)
                row[f"{column}_cohens_dz"] = dz
                row[f"{column}_hedges_gz"] = dz * correction
            else:
                row[f"{column}_cohens_dz"] = None
                row[f"{column}_hedges_gz"] = None
        output.append(row)
    return output


def scientific_conclusion(
    stage: str,
    complete: bool,
    frame: pd.DataFrame,
    pair_summary_rows: list[dict[str, Any]],
) -> str:
    if not complete:
        return """# Scientific conclusion

Status: **PENDING — INCOMPLETE EXPERIMENT GRID**

No prespecified outcome is selected. The factorial grid, causal controls,
feature probes, and required MIA runs must all be complete.

Supporting evidence:

- Valid completed runs, if any, are summarized in `results.csv`.

Contradicting or missing evidence:

- One or more required run IDs are missing, failed, corrupt, or duplicated.
- A manuscript conclusion would therefore be premature.
"""
    if stage != "stage2":
        return f"""# Scientific conclusion

Status: **VALIDATION ONLY — {stage.upper()} COMPLETE**

The `{stage}` grid is complete, but it is not the core multi-class publication
experiment. These results validate execution and integrity only. No
prespecified scientific outcome is selected and the manuscript must not be
revised from this stage alone.
"""
    pairs = pd.DataFrame(pair_summary_rows)
    cse = pairs[pairs["comparison"] == "cse_increment_with_recalibration"]
    random = pairs[pairs["comparison"] == "cse_vs_random_without_recalibration"]
    feature_delta = pd.to_numeric(
        cse.get("delta_probe_forget_accuracy_mean"), errors="coerce"
    ).dropna()
    head_delta = pd.to_numeric(cse.get("delta_acc_ft_mean"), errors="coerce").dropna()
    random_delta = pd.to_numeric(
        random.get("delta_probe_forget_accuracy_mean"), errors="coerce"
    ).dropna()
    unit_pairs = paired_differences(frame)
    unit_feature = pd.to_numeric(
        unit_pairs.loc[
            unit_pairs["comparison"] == "cse_increment_with_recalibration",
            "delta_probe_forget_accuracy",
        ],
        errors="coerce",
    ).dropna()
    unstable = (
        len(unit_feature) > 1
        and (
            float(unit_feature.std(ddof=1)) > 0.10
            or (unit_feature.min() < 0 < unit_feature.max())
        )
    )
    mean_feature = float(feature_delta.mean()) if len(feature_delta) else 0.0
    mean_head = float(head_delta.abs().mean()) if len(head_delta) else 0.0
    mean_random = float(random_delta.mean()) if len(random_delta) else 0.0
    recal_probe = pd.to_numeric(
        frame.loc[
            frame["condition"] == "recalibration_only", "probe_forget_accuracy"
        ],
        errors="coerce",
    ).dropna()
    mean_recovered_probe = (
        float(recal_probe.mean()) if len(recal_probe) else 0.0
    )
    if unstable:
        outcome = 3
        title = "Results are unstable across matched classes or seeds"
        claim = (
            "The public protocol is unstable; seed, forget class, and backbone "
            "heterogeneity must be treated as the central result."
        )
    elif mean_feature <= -0.05 and mean_random <= -0.03:
        outcome = 2
        title = "CSE adds measurable encoder-level forgetting"
        claim = (
            "CSE reduces fresh-probe forget-class recoverability beyond the "
            "matched baseline and matched random subnet. The incremental effect "
            "and uncertainty should be reported; complete unlearning additionally "
            "requires supportive MIA evidence."
        )
    elif (
        abs(mean_feature) < 0.05
        and mean_head < 0.05
        and mean_recovered_probe >= 0.50
    ):
        outcome = 1
        title = "Recalibration explains nearly all observed head-level forgetting"
        claim = (
            "Near-zero original-head forget accuracy is largely a classifier "
            "retraining artifact, while fresh probes recover the class. The "
            "combined protocol does not demonstrate encoder-level unlearning."
        )
    else:
        outcome = 3
        title = "Results do not cleanly satisfy a stable prespecified outcome"
        claim = (
            "Effects vary or fall between the prespecified thresholds. Report "
            "the uncertainty and avoid favorable condition selection."
        )
    return f"""# Scientific conclusion

Status: **COMPLETE — OUTCOME {outcome}**

## {title}

{claim}

## Supporting evidence

- Mean paired CSE increment in feature-probe forget accuracy:
  `{mean_feature:+.4f}`.
- Mean absolute paired CSE increment in original-head forget accuracy:
  `{mean_head:.4f}`.
- Mean paired CSE-versus-random feature-probe difference:
  `{mean_random:+.4f}`.
- Mean recalibration-only fresh-probe forget accuracy:
  `{mean_recovered_probe:.4f}`.

## Contradicting evidence and qualification

- Aggregate means can hide class- and seed-specific reversals; consult
  `paired_differences.csv`.
- MIA estimates describe a balanced loss-threshold attack and do not prove
  deletion against all adversaries.
- This study evaluates the public within-CIFAR-10 protocol, not the paper's
  original cross-dataset Table 1 protocol.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--corrective-input", required=True, type=Path)
    ap.add_argument("--validation-report", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    config = load_config(args.config.resolve())
    expected = build_grid(config)
    expected_ids = {spec.run_id for spec in expected}
    validation_report = json.loads(
        args.validation_report.read_text(encoding="utf-8")
    )
    if (
        validation_report.get("complete") is not True
        or validation_report.get("condition_set") != "all"
        or validation_report.get("expected_run_count") != len(expected_ids)
        or validation_report.get("failure_count") != 0
    ):
        raise RuntimeError("Combined fail-closed validation is not complete")
    documents: list[dict[str, Any]] = []
    failures: list[str] = []
    for spec in expected:
        corrective = spec.recalibration_mode != "none"
        path = (args.corrective_input if corrective else args.input) / f"{spec.run_id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            validate_result_document(
                payload, spec.run_id,
                require_recalibration_evidence=corrective,
            )
            if corrective:
                validate_result_completion_marker(path, payload)
            documents.append({"payload": payload, "path": path})
        except Exception as exc:
            failures.append(f"{path}: {type(exc).__name__}: {exc}")
    actual_ids = [doc["payload"]["run"]["run_id"] for doc in documents]
    counts = Counter(actual_ids)
    duplicates = sorted(run_id for run_id, count in counts.items() if count > 1)
    actual_set = set(actual_ids)
    missing = sorted(expected_ids - actual_set)
    unexpected = sorted(actual_set - expected_ids)
    config_mismatch = sorted(
        doc["payload"]["run"]["run_id"]
        for doc in documents
        if doc["payload"]["configuration"].get("config_sha256")
        != config["_config_sha256"]
    )
    integrity_failures = assess_integrity(documents, config)
    complete = not any([
        missing, unexpected, duplicates, failures, config_mismatch,
        integrity_failures,
    ])
    rows = [flatten_result(doc["payload"], doc["path"]) for doc in documents]
    frame = pd.DataFrame(rows)
    summary = summarize(frame) if not frame.empty else pd.DataFrame()
    pairs = paired_differences(frame) if not frame.empty else pd.DataFrame()
    pair_summaries = paired_summary(pairs)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite aggregation output: {args.output}")
    args.output.mkdir(parents=True)
    frame.to_csv(args.output / "results.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    pairs.to_csv(args.output / "paired_differences.csv", index=False)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete" if complete else "incomplete",
        "expected_run_count": len(expected_ids),
        "valid_result_count": len(rows),
        "integrity_failures": integrity_failures,
        "summary": json.loads(summary.to_json(orient="records")) if not summary.empty else [],
        "paired_summary": pair_summaries,
    }
    atomic_write_json(args.output / "results.json", bundle)
    report = f"""# Completeness report

Status: **{"COMPLETE" if complete else "INCOMPLETE"}**

- Expected unique runs: {len(expected_ids)}
- Valid result documents: {len(rows)}
- Missing runs: {len(missing)}
- Unexpected runs: {len(unexpected)}
- Duplicate run IDs: {len(duplicates)}
- Invalid/failed documents: {len(failures)}
- Configuration mismatches: {len(config_mismatch)}
- Integrity failures: {len(integrity_failures)}

## Missing run IDs

{chr(10).join(f"- `{value}`" for value in missing) if missing else "- None"}

## Duplicate run IDs

{chr(10).join(f"- `{value}`" for value in duplicates) if duplicates else "- None"}

## Invalid or failed documents

{chr(10).join(f"- {value}" for value in failures) if failures else "- None"}

## Integrity failures

{chr(10).join(f"- {value}" for value in integrity_failures) if integrity_failures else "- None"}
"""
    (args.output / "completeness_report.md").write_text(report, encoding="utf-8")
    conclusion = scientific_conclusion(
        config["stage"], complete, frame, pair_summaries
    )
    (args.output / "SCIENTIFIC_CONCLUSION.md").write_text(
        conclusion, encoding="utf-8"
    )
    if config["stage"] in {"stage1", "stage2"}:
        gate_name = f"{config['stage']}_gate.json"
        gate = REPO_ROOT / "publication_experiments" / "manifests" / gate_name
        atomic_write_json(gate, {
            "schema_version": 1,
            "passed": complete,
            "experiment_name": config["experiment_name"],
            "config_sha256": config["_config_sha256"],
            "completeness_report": str(
                (args.output / "completeness_report.md").resolve()
            ),
        })
    print(
        f"Aggregated {len(rows)}/{len(expected_ids)} valid runs; "
        f"status={'complete' if complete else 'incomplete'}"
    )
    if not complete:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
