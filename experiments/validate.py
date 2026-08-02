"""Fail-fast completeness and integrity validation for Phase 1 result bundles."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from experiments.artifacts import REQUIRED_FILES, atomic_text
from experiments.spec import FactorialSpec, build_grid, load_config, run_directory


def _read_json(path: Path, failures: list[str]) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        failures.append(f"{path}: invalid JSON: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(payload, dict):
        failures.append(f"{path}: expected a JSON object")
        return None
    return payload


def _validate_npz(path: Path, required: set[str], failures: list[str]) -> dict[str, np.ndarray] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = sorted(required - set(archive.files))
            if missing:
                failures.append(f"{path}: missing NPZ arrays: {missing}")
                return None
            return {name: archive[name] for name in required}
    except Exception as exc:
        failures.append(f"{path}: unreadable NPZ: {type(exc).__name__}: {exc}")
        return None


def validate_run(path: Path, spec: FactorialSpec) -> tuple[list[str], dict[str, Any] | None]:
    failures: list[str] = []
    if not path.is_dir():
        return [f"{spec.run_id}: missing condition directory: {path}"], None
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        failures.append(f"{spec.run_id}: missing required files: {missing}")

    status = _read_json(path / "status.json", failures) if (path / "status.json").is_file() else None
    metrics = _read_json(path / "metrics.json", failures) if (path / "metrics.json").is_file() else None
    selected = (
        _read_json(path / "selected_channels.json", failures)
        if (path / "selected_channels.json").is_file() else None
    )
    if (path / "config.yaml").is_file():
        try:
            if not isinstance(yaml.safe_load((path / "config.yaml").read_text()), dict):
                failures.append(f"{spec.run_id}: config.yaml is not a mapping")
        except Exception as exc:
            failures.append(f"{spec.run_id}: config.yaml is invalid: {exc}")
    if (path / "timing.json").is_file():
        timing = _read_json(path / "timing.json", failures)
        if timing is not None:
            try:
                valid_timing = float(timing.get("elapsed_seconds", -1)) >= 0
            except (TypeError, ValueError):
                valid_timing = False
            if not valid_timing:
                failures.append(f"{spec.run_id}: timing is missing or invalid")
    for name in ("environment.txt", "git_state.txt", "stdout.log"):
        artifact = path / name
        if artifact.is_file() and not artifact.read_text(encoding="utf-8").strip():
            failures.append(f"{spec.run_id}: {name} is empty")

    for split in ("train", "test"):
        arrays = _validate_npz(
            path / f"predictions_{split}.npz",
            {"indices", "labels", "logits", "group"}, failures,
        ) if (path / f"predictions_{split}.npz").is_file() else None
        if arrays is not None:
            count = len(arrays["indices"])
            if arrays["labels"].shape != (count,) or arrays["group"].shape != (count,):
                failures.append(f"{spec.run_id}: {split} prediction rows are misaligned")
            if arrays["logits"].ndim != 2 or arrays["logits"].shape[0] != count:
                failures.append(f"{spec.run_id}: {split} logits are misaligned")
    pre = _validate_npz(
        path / "embeddings_pre.npz", {"indices", "labels", "embeddings"}, failures
    ) if (path / "embeddings_pre.npz").is_file() else None
    post = _validate_npz(
        path / "embeddings_post.npz", {"indices", "labels", "embeddings"}, failures
    ) if (path / "embeddings_post.npz").is_file() else None
    if pre is not None and post is not None:
        if not np.array_equal(pre["indices"], post["indices"]):
            failures.append(f"{spec.run_id}: pre/post embedding indices differ")
        if not np.array_equal(pre["labels"], post["labels"]):
            failures.append(f"{spec.run_id}: pre/post embedding labels differ")
        if pre["embeddings"].shape != post["embeddings"].shape:
            failures.append(f"{spec.run_id}: pre/post embedding shapes differ")
    if status is None or metrics is None:
        return failures, metrics
    if status.get("status") != "completed":
        failures.append(f"{spec.run_id}: status is {status.get('status')!r}, not completed")
    if metrics.get("status") != "completed":
        failures.append(f"{spec.run_id}: metrics document is not completed")
    if status.get("run_id") != spec.run_id:
        failures.append(f"{spec.run_id}: status run_id mismatch")
    if metrics.get("run", {}).get("run_id") != spec.run_id:
        failures.append(f"{spec.run_id}: metrics run_id mismatch")

    baseline = metrics.get("baseline", {})
    baseline_training = baseline.get("training", {})
    data = metrics.get("data_integrity", {})
    state = metrics.get("state_integrity", {})
    if not baseline.get("checkpoint_file_sha256"):
        failures.append(f"{spec.run_id}: checkpoint file hash is missing")
    if not baseline.get("state_dict_sha256"):
        failures.append(f"{spec.run_id}: checkpoint state-dict hash is missing")
    if baseline.get("identical_checkpoint_verified") is not True:
        failures.append(f"{spec.run_id}: identical checkpoint start was not verified")
    if baseline.get("post_condition_restoration_verified") is not True:
        failures.append(f"{spec.run_id}: exact checkpoint restoration was not verified")
    if baseline_training.get("encoder_frozen_verified") is not True:
        failures.append(f"{spec.run_id}: baseline encoder freeze was not verified")
    if baseline_training.get("encoder_requires_grad_false_verified") is not True:
        failures.append(
            f"{spec.run_id}: baseline encoder requires_grad state was not verified"
        )
    if baseline_training.get("encoder_eval_mode_verified") is not True:
        failures.append(f"{spec.run_id}: baseline encoder eval mode was not verified")
    if baseline_training.get("batch_norm_statistics_immutable_verified") is not True:
        failures.append(f"{spec.run_id}: baseline BatchNorm immutability was not verified")
    for label, before_key, after_key in (
        (
            "encoder parameters",
            "encoder_parameters_before_sha256",
            "encoder_parameters_after_sha256",
        ),
        (
            "encoder state",
            "encoder_state_before_sha256",
            "encoder_state_after_sha256",
        ),
        (
            "BatchNorm buffers",
            "batch_norm_buffers_before_sha256",
            "batch_norm_buffers_after_sha256",
        ),
    ):
        before = baseline_training.get(before_key)
        after = baseline_training.get(after_key)
        if not before or not after or before != after:
            failures.append(f"{spec.run_id}: baseline {label} hashes differ")
    baseline_changed = set(baseline_training.get("changed_state_names", []))
    baseline_head = set(baseline_training.get("head_parameter_names", []))
    if (
        baseline_training.get("only_classifier_head_parameters_changed") is not True
        or not baseline_changed
        or not baseline_changed.issubset(baseline_head)
    ):
        failures.append(f"{spec.run_id}: baseline changed state outside the head")
    if data.get("recalibration_forget_samples") != 0:
        failures.append(f"{spec.run_id}: forget samples appeared in recalibration")
    if state.get("encoder_frozen_verified") is not True:
        failures.append(f"{spec.run_id}: encoder freeze was not verified")
    before_hash = state.get("encoder_state_before_sha256")
    after_hash = state.get("encoder_state_after_sha256")
    if not before_hash or not after_hash or before_hash != after_hash:
        failures.append(
            f"{spec.run_id}: encoder parameter/BatchNorm-buffer hashes differ"
        )
    changed = set(state.get("changed_state_names", []))
    head = set(state.get("head_state_names", []))
    if state.get("only_head_state_changed") is not True or not changed.issubset(head):
        failures.append(f"{spec.run_id}: non-head model state changed")
    if state.get("initial_hook_count") != 0:
        failures.append(f"{spec.run_id}: condition began with active hooks")
    if state.get("final_hook_count") != 0:
        failures.append(f"{spec.run_id}: hooks remained active after the condition")
    if selected is None or selected.get("hooks_removed_verified") is not True:
        failures.append(f"{spec.run_id}: edit-hook removal was not verified")
    if selected is not None:
        mask = selected.get("mask")
        indices = selected.get("selected_channel_indices") or []
        try:
            mask_matches = isinstance(mask, list) and sum(map(int, mask)) == len(indices)
        except (TypeError, ValueError):
            mask_matches = False
        if not mask_matches:
            failures.append(f"{spec.run_id}: selected-channel mask/count mismatch")
    if not isinstance(data.get("split_hashes"), dict) or not data.get("split_hashes"):
        failures.append(f"{spec.run_id}: dataset split hashes are missing")
    return failures, metrics


def validate_results(config: dict[str, Any], root: Path) -> tuple[list[str], dict[str, Any]]:
    specs = build_grid(config)
    failures: list[str] = []
    completed: list[tuple[FactorialSpec, dict[str, Any]]] = []
    for spec in specs:
        path = run_directory(root, config["dataset"]["name"], spec)
        run_failures, payload = validate_run(path, spec)
        failures.extend(run_failures)
        if not run_failures and payload is not None:
            completed.append((spec, payload))

    grouped: dict[tuple[str, str, int], list[tuple[FactorialSpec, dict[str, Any]]]] = defaultdict(list)
    for spec, payload in completed:
        grouped[(spec.backbone, spec.forget_class, spec.seed)].append((spec, payload))
    for key, group in grouped.items():
        checkpoint_hashes = {
            payload["baseline"]["checkpoint_file_sha256"] for _, payload in group
        }
        state_hashes = {
            payload["baseline"]["state_dict_sha256"] for _, payload in group
        }
        split_hashes = {
            json.dumps(payload["data_integrity"]["split_hashes"], sort_keys=True)
            for _, payload in group
        }
        if len(checkpoint_hashes) != 1 or len(state_hashes) != 1:
            failures.append(f"{key}: checkpoint hashes differ across conditions")
        if len(split_hashes) != 1:
            failures.append(f"{key}: dataset split hashes differ across conditions")

    report = {
        "schema_version": 1,
        "expected_run_count": len(specs),
        "validated_run_count": len(completed),
        "failure_count": len(failures),
        "complete": not failures and len(completed) == len(specs),
        "failures": failures,
    }
    return failures, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    config = load_config(args.config.resolve())
    failures, report = validate_results(config, args.input.resolve())
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        if args.report.exists():
            raise FileExistsError(f"Refusing to overwrite validation report: {args.report}")
        atomic_text(args.report, rendered)
    print(rendered, end="")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
