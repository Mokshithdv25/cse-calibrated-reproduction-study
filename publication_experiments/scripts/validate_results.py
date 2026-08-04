#!/usr/bin/env python3
"""Fail-closed validator for original, corrective, and combined publication evidence."""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    atomic_write_json, build_grid, load_config, pipeline_sha256, sha256_file,
    validate_result_completion_marker, validate_result_document,
)


BASELINE_TRUE_FIELDS = (
    "encoder_eval_mode_verified", "encoder_frozen_verified",
    "encoder_requires_grad_false_verified",
    "batch_norm_statistics_immutable_verified",
    "only_classifier_head_parameters_changed",
)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--original-input", required=True, type=Path)
    ap.add_argument("--corrective-input", type=Path, default=None)
    ap.add_argument(
        "--condition-set", choices=("all", "recalibration-proof"), default="all"
    )
    ap.add_argument("--checkpoint-root", required=True, type=Path)
    ap.add_argument("--dataset-archive", required=True, type=Path)
    ap.add_argument("--report-json", required=True, type=Path)
    ap.add_argument("--report-md", required=True, type=Path)
    return ap


def add(
    failures: list[dict[str, str]], category: str, message: str,
    run_id: str | None = None,
) -> None:
    item = {"category": category, "message": message}
    if run_id is not None:
        item["run_id"] = run_id
    failures.append(item)


def validate_recalibration_bundle(
    path: Path, expected_run_id: str
) -> dict[str, Any]:
    """Validate the exact on-disk artifact contract used by the full gate."""
    failures: list[dict[str, str]] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_result_document(payload, expected_run_id)
        validate_result_completion_marker(path, payload)
    except Exception as exc:
        add(failures, "artifact", f"{type(exc).__name__}: {exc}", expected_run_id)
    return {
        "status": "complete" if not failures else "failed",
        "complete": not failures,
        "validated_run_count": 1 if not failures else 0,
        "failure_count": len(failures),
        "failures": failures,
    }


def validate_baseline(
    payload: dict[str, Any], failures: list[dict[str, str]]
) -> None:
    run_id = payload["run"]["run_id"]
    baseline = payload["baseline"]
    training = baseline.get("training", {})
    for key in ("identical_checkpoint_verified", "post_condition_restoration_verified"):
        if baseline.get(key) is not True:
            add(failures, "checkpoint", f"{key} is not true", run_id)
    if baseline.get("restored_state_dict_sha256") != baseline.get("state_dict_sha256"):
        add(failures, "checkpoint", "Loaded baseline state hash mismatch", run_id)
    if baseline.get("post_condition_restoration_sha256") != baseline.get(
        "state_dict_sha256"
    ):
        add(failures, "checkpoint", "Restored baseline state hash mismatch", run_id)
    for key in BASELINE_TRUE_FIELDS:
        if training.get(key) is not True:
            add(failures, "baseline_training", f"{key} is not true", run_id)
    for label, before, after in (
        ("encoder parameters", "encoder_parameters_before_sha256", "encoder_parameters_after_sha256"),
        ("encoder state", "encoder_state_before_sha256", "encoder_state_after_sha256"),
        ("BatchNorm buffers", "batch_norm_buffers_before_sha256", "batch_norm_buffers_after_sha256"),
    ):
        if not training.get(before) or training.get(before) != training.get(after):
            add(failures, "baseline_training", f"{label} hashes differ", run_id)
    changed = set(training.get("changed_state_names", []))
    head = set(training.get("head_parameter_names", []))
    if not changed or not changed.issubset(head):
        add(failures, "baseline_training", "Baseline changed state outside head", run_id)


def validate_one(
    path: Path,
    spec,
    config: dict[str, Any],
    failures: list[dict[str, str]],
    *,
    corrective: bool,
) -> dict[str, Any] | None:
    run_id = spec.run_id
    if not path.is_file():
        add(failures, "completeness", f"Missing result file: {path}", run_id)
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        validate_result_document(
            payload, run_id,
            require_recalibration_evidence=(spec.recalibration_mode != "none"),
        )
        if corrective:
            validate_result_completion_marker(path, payload)
    except Exception as exc:
        add(failures, "artifact", f"{type(exc).__name__}: {exc}", run_id)
        return None
    if payload["configuration"].get("config_sha256") != config["_config_sha256"]:
        add(failures, "configuration", "Configuration hash mismatch", run_id)
    if corrective:
        if payload["configuration"].get("pipeline_sha256") != pipeline_sha256(REPO_ROOT):
            add(failures, "provenance", "Corrective pipeline hash mismatch", run_id)
        if payload["recalibration"].get("instrumentation_git_commit") != payload[
            "provenance"
        ].get("git_commit"):
            add(
                failures, "provenance",
                "Instrumentation commit does not match result provenance", run_id,
            )
    validate_baseline(payload, failures)
    integrity = payload["data_integrity"]
    if integrity.get("archive_sha256") != config["dataset"]["expected_archive_sha256"]:
        add(failures, "dataset", "Dataset archive hash mismatch", run_id)
    if integrity.get("recalibration_forget_samples") != 0:
        add(failures, "recalibration", "Forget samples entered recalibration", run_id)
    if integrity.get("probe_test_disjoint_from_probe_train") is not True:
        add(failures, "feature_probe", "Probe split leakage", run_id)
    if payload["edit"].get("hooks_removed_verified") is not True:
        add(failures, "hooks", "Edit hook cleanup not verified", run_id)
    probe = payload.get("feature_probe")
    if config["evaluation"]["feature_probe"] and probe is None:
        add(failures, "feature_probe", "Required feature probe missing", run_id)
    elif probe is not None:
        if probe.get("encoder_frozen") is not True:
            add(failures, "feature_probe", "Feature-probe encoder not frozen", run_id)
        if probe.get("train_indices_sha256") != integrity["split_hashes"].get(
            "probe_train"
        ):
            add(failures, "feature_probe", "Probe train split hash mismatch", run_id)
        if probe.get("test_indices_sha256") != integrity["split_hashes"].get("test"):
            add(failures, "feature_probe", "Probe test split hash mismatch", run_id)
    if payload["baseline"].get("training", {}).get("split_hashes") != integrity.get(
        "split_hashes"
    ):
        add(failures, "dataset", "Baseline/result split hashes differ", run_id)
    if spec.recalibration_mode != "none":
        recalibration = payload["recalibration"]
        if recalibration.get("retain_indices_sha256") != integrity[
            "split_hashes"
        ].get("retain_train"):
            add(failures, "recalibration", "Retain split hash mismatch", run_id)
        if recalibration.get("hook_count_after_condition") != 0:
            add(failures, "hooks", "Hook remained after condition", run_id)
        if corrective:
            reference = recalibration.get("reference_original_result") or {}
            if reference.get("checkpoint_and_split_identity_verified") is not True:
                add(failures, "reference_identity", "Checkpoint/split identity missing", run_id)
            if reference.get("selected_subnet_or_mask_identity_verified") is not True:
                add(failures, "reference_identity", "Subnet/mask identity missing", run_id)
    return payload


def validate(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config.resolve())
    specs = build_grid(config)
    if args.condition_set == "recalibration-proof":
        specs = [spec for spec in specs if spec.recalibration_mode != "none"]
        if len(specs) != 55:
            raise RuntimeError(f"Corrective grid must be 55 runs, got {len(specs)}")
        if args.corrective_input is None:
            raise ValueError("--corrective-input is required for corrective validation")
    failures: list[dict[str, str]] = []
    documents: list[dict[str, Any]] = []
    source_counts = collections.Counter()
    for spec in specs:
        use_corrective = (
            spec.recalibration_mode != "none" and args.corrective_input is not None
        )
        root = args.corrective_input if use_corrective else args.original_input
        payload = validate_one(
            root / f"{spec.run_id}.json", spec, config, failures,
            corrective=use_corrective,
        )
        if payload is not None:
            documents.append(payload)
            source_counts["corrective" if use_corrective else "original"] += 1

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for payload in documents:
        run = payload["run"]
        grouped[(run["backbone"], run["forget_class"], int(run["seed"]))].append(
            payload
        )
    expected_per_seed = 11 if args.condition_set == "recalibration-proof" else 22
    expected_group_keys = {
        (spec.backbone, spec.forget_class, int(spec.seed)) for spec in specs
    }
    missing_group_keys = sorted(expected_group_keys - set(grouped))
    for key in missing_group_keys:
        add(failures, "completeness", f"Missing complete seed group: {key}")
    for key, group in sorted(grouped.items()):
        if len(group) != expected_per_seed:
            add(
                failures, "completeness",
                f"{key} has {len(group)} valid results, expected {expected_per_seed}",
            )
        checkpoint_hashes = {
            payload["baseline"]["checkpoint_file_sha256"] for payload in group
        }
        state_hashes = {
            payload["baseline"]["state_dict_sha256"] for payload in group
        }
        split_hashes = {
            json.dumps(payload["data_integrity"]["split_hashes"], sort_keys=True)
            for payload in group
        }
        if len(checkpoint_hashes) != 1 or len(state_hashes) != 1:
            add(failures, "checkpoint", f"{key} checkpoint hashes differ")
        if len(split_hashes) != 1:
            add(failures, "dataset", f"{key} split hashes differ")
        seed = key[2]
        checkpoint = args.checkpoint_root / f"resnet18__airplane__s{seed}.pt"
        if not checkpoint.is_file():
            add(failures, "checkpoint_artifact", f"Missing checkpoint: {checkpoint}")
        elif checkpoint_hashes and sha256_file(checkpoint) != next(iter(checkpoint_hashes)):
            add(failures, "checkpoint_artifact", f"Seed {seed} checkpoint bytes differ")
        cse_sizes = {
            float(payload["run"]["tau_cov"]): payload["edit"].get("selected_channels")
            for payload in group if payload["run"]["condition"] == "cse_only"
        }
        if args.condition_set == "recalibration-proof":
            # Corrective CSE/random cells are checked against their original
            # counterpart in the runner before recalibration.
            continue
        for payload in group:
            if payload["run"].get("edit_kind") == "random":
                tau = float(payload["run"]["tau_cov"])
                if payload["edit"].get("selected_channels") != cse_sizes.get(tau):
                    add(
                        failures, "matched_random", "Random subnet size mismatch",
                        payload["run"]["run_id"],
                    )

    if not args.dataset_archive.is_file():
        add(failures, "dataset_artifact", "CIFAR-10 archive is missing")
    elif sha256_file(args.dataset_archive) != config["dataset"][
        "expected_archive_sha256"
    ]:
        add(failures, "dataset_artifact", "CIFAR-10 archive bytes differ")
    categories = collections.Counter(item["category"] for item in failures)
    result_hashes = {
        payload["run"]["run_id"]: sha256_file(
            (args.corrective_input if (
                payload["run"]["recalibration_mode"] != "none"
                and args.corrective_input is not None
            ) else args.original_input) / f"{payload['run']['run_id']}.json"
        )
        for payload in documents
    }
    pipeline_hashes = sorted({
        payload["configuration"].get("pipeline_sha256") for payload in documents
    })
    instrumentation_commits = sorted({
        payload["recalibration"].get("instrumentation_git_commit")
        for payload in documents
        if payload["run"]["recalibration_mode"] != "none"
    })
    if None in pipeline_hashes:
        add(failures, "provenance", "A result is missing its pipeline hash")
    if None in instrumentation_commits:
        add(failures, "provenance", "A recalibrated result is missing its instrumentation commit")
    categories = collections.Counter(item["category"] for item in failures)
    return {
        "schema_version": 1,
        "status": "complete" if not failures and len(documents) == len(specs) else "failed",
        "complete": not failures and len(documents) == len(specs),
        "condition_set": args.condition_set,
        "expected_run_count": len(specs),
        "validated_run_count": len(documents),
        "source_counts": dict(sorted(source_counts.items())),
        "expected_checkpoint_count": 5,
        "config_sha256": config["_config_sha256"],
        "instrumented_pipeline_sha256": pipeline_sha256(REPO_ROOT),
        "result_file_sha256": dict(sorted(result_hashes.items())),
        "result_pipeline_sha256_values": pipeline_hashes,
        "recalibration_instrumentation_commits": instrumentation_commits,
        "failure_count": len(failures),
        "failure_categories": dict(sorted(categories.items())),
        "failures": failures,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Publication evidence validation",
        "",
        f"Status: **{report['status'].upper()}**",
        "",
        f"- Condition set: `{report['condition_set']}`",
        f"- Expected runs: {report['expected_run_count']}",
        f"- Validated runs: {report['validated_run_count']}",
        f"- Source counts: `{json.dumps(report['source_counts'], sort_keys=True)}`",
        f"- Failures: {report['failure_count']}",
        "",
        "## Failure categories",
        "",
    ]
    lines.extend(
        f"- `{name}`: {count}"
        for name, count in report["failure_categories"].items()
    )
    if not report["failure_categories"]:
        lines.append("- None")
    lines.extend(["", "## Failures", ""])
    lines.extend(
        f"- `{item.get('run_id', 'global')}` [{item['category']}]: {item['message']}"
        for item in report["failures"]
    )
    if not report["failures"]:
        lines.append("- None")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parser().parse_args()
    report = validate(args)
    if args.report_json.exists() or args.report_md.exists():
        raise FileExistsError("Refusing to overwrite an existing validation report")
    atomic_write_json(args.report_json, report)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report_md.with_suffix(args.report_md.suffix + ".incomplete")
    temporary.write_text(render_markdown(report), encoding="utf-8")
    temporary.replace(args.report_md)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
