#!/usr/bin/env python3
"""Compare the 55 original and corrective recalibrated result artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    atomic_write_json, build_grid, canonical_json, load_config, sha256_bytes,
    sha256_file, validate_result_completion_marker, validate_result_document,
)


SCALARS = {
    "forget_accuracy": ("metrics", "acc_ft"),
    "retain_accuracy": ("metrics", "acc_rt"),
    "h_mean": ("metrics", "h_mean"),
    "forgotten_class_confidence": ("metrics", "forget_predicted_probability", "mean"),
    "feature_probe_forget_accuracy": ("feature_probe", "forget_class_accuracy"),
    "feature_probe_retain_accuracy": ("feature_probe", "retain_class_accuracy"),
    "feature_probe_overall_accuracy": ("feature_probe", "overall_accuracy"),
}
UNAVAILABLE_METRICS = {
    "forget_loss": "not serialized by the prespecified metric implementation",
    "retain_loss": "not serialized by the prespecified metric implementation",
    "ece": "not serialized by the prespecified metric implementation",
    "entropy": "not serialized by the prespecified metric implementation",
}


def nested(payload: dict[str, Any], path: tuple[str, ...]) -> Any:
    value: Any = payload
    for key in path:
        if value is None or not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--original-input", required=True, type=Path)
    ap.add_argument("--corrective-input", required=True, type=Path)
    ap.add_argument("--validation-report", required=True, type=Path)
    ap.add_argument("--output-json", required=True, type=Path)
    ap.add_argument("--output-csv", required=True, type=Path)
    ap.add_argument("--output-md", required=True, type=Path)
    args = ap.parse_args()
    for output in (args.output_json, args.output_csv, args.output_md):
        if output.exists():
            raise FileExistsError(f"Refusing to overwrite comparison artifact: {output}")
    validation = json.loads(args.validation_report.read_text(encoding="utf-8"))
    if validation.get("complete") is not True or validation.get("failure_count") != 0:
        raise RuntimeError("Corrective validation report is not complete")
    config = load_config(args.config.resolve())
    specs = [spec for spec in build_grid(config) if spec.recalibration_mode != "none"]
    if len(specs) != 55:
        raise RuntimeError(f"Expected 55 corrective comparisons, got {len(specs)}")
    rows: list[dict[str, Any]] = []
    failures: list[str] = []
    for spec in specs:
        original_path = args.original_input / f"{spec.run_id}.json"
        corrective_path = args.corrective_input / f"{spec.run_id}.json"
        original = json.loads(original_path.read_text(encoding="utf-8"))
        corrective = json.loads(corrective_path.read_text(encoding="utf-8"))
        validate_result_document(original, spec.run_id, require_recalibration_evidence=False)
        validate_result_document(corrective, spec.run_id)
        validate_result_completion_marker(corrective_path, corrective)
        row: dict[str, Any] = {
            "run_id": spec.run_id, "seed": spec.seed,
            "condition": spec.condition, "tau_cov": spec.tau_cov,
            "original_sha256": sha256_file(original_path),
            "corrective_sha256": sha256_file(corrective_path),
        }
        for label, path in SCALARS.items():
            left, right = nested(original, path), nested(corrective, path)
            row[f"original_{label}"] = left
            row[f"corrective_{label}"] = right
            row[f"delta_{label}"] = (
                None if left is None or right is None else float(right) - float(left)
            )
            row[f"exact_{label}"] = left == right
            if left != right:
                failures.append(f"{spec.run_id}: deterministic metric changed: {label}")
        for key in ("selected_channels", "selected_channel_indices", "random_subnet_seed", "tau_cov"):
            equal = original["edit"].get(key) == corrective["edit"].get(key)
            row[f"exact_edit_{key}"] = equal
            if not equal:
                failures.append(f"{spec.run_id}: edit identity changed: {key}")
        original_logits = nested(original, ("metrics", "forget_logit_distribution", "values"))
        corrective_logits = nested(corrective, ("metrics", "forget_logit_distribution", "values"))
        row["original_forget_logits_sha256"] = sha256_bytes(
            canonical_json(original_logits).encode()
        )
        row["corrective_forget_logits_sha256"] = sha256_bytes(
            canonical_json(corrective_logits).encode()
        )
        row["exact_forget_logits"] = original_logits == corrective_logits
        if original_logits != corrective_logits:
            failures.append(f"{spec.run_id}: deterministic forget logits changed")
        rows.append(row)
    report = {
        "schema_version": 1,
        "status": "complete" if not failures else "scientific-mismatch",
        "complete": not failures and len(rows) == 55,
        "expected_comparisons": 55,
        "completed_comparisons": len(rows),
        "deterministic_equality_expected": True,
        "unavailable_historical_metrics": UNAVAILABLE_METRICS,
        "failure_count": len(failures),
        "failures": failures,
        "rows": rows,
    }
    atomic_write_json(args.output_json, report)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Original versus corrective recalibration comparison", "",
        f"Status: **{report['status'].upper()}**", "",
        f"- Compared cells: {len(rows)}/55",
        f"- Deterministic mismatches: {len(failures)}",
        "- Exact forget-logit equality was required under the pinned environment.",
        "- Forget loss, retain loss, ECE, and entropy were not serialized in the original artifacts and are reported as unavailable rather than reconstructed.",
    ]
    args.output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Compared {len(rows)}/55 cells; status={report['status']}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
