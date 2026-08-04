#!/usr/bin/env python3
"""Run restartable matched CSE publication experiments."""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from common import (  # noqa: E402
    SCHEMA_VERSION, atomic_write_result_document, build_grid, collect_provenance,
    load_config, pipeline_sha256, sha256_file, validate_result_completion_marker,
    validate_result_document, write_grid_csv,
)
from runtime import (  # noqa: E402
    applied_edit, classification_metrics, ensure_baseline_checkpoint,
    feature_probe, hardware_info, hook_count, load_baseline_model, load_data,
    membership_attack, pick_device, recalibrate_head, set_deterministic,
    state_dict_hash,
)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--write-grid-only", action="store_true")
    ap.add_argument("--limit-runs", type=int, default=None)
    ap.add_argument(
        "--condition-set", choices=("all", "recalibration-proof"), default="all",
        help="Run the full grid or only the 55 recalibrated corrective cells.",
    )
    ap.add_argument(
        "--reference-results", type=Path, default=None,
        help="Original result root used to prove checkpoint, split, CSE, and mask identity.",
    )
    ap.add_argument(
        "--checkpoint-output", type=Path, default=None,
        help="Persistent checkpoint root (use a Google Drive path in Colab).",
    )
    return ap


def completed_result(
    path: Path, run_id: str, config_sha: str, pipeline_sha: str | None = None
) -> bool:
    if not path.exists():
        return False
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    validate_result_document(payload, run_id)
    validate_result_completion_marker(path, payload)
    if payload["configuration"].get("config_sha256") != config_sha:
        raise RuntimeError(
            f"Existing result was created by a different config: {path}"
        )
    if pipeline_sha and payload["configuration"].get("pipeline_sha256") != pipeline_sha:
        raise RuntimeError(
            f"Existing result was created by different pipeline code: {path}"
        )
    return True


def run_one(
    spec,
    config: dict[str, Any],
    output: Path,
    provenance: dict[str, Any],
    device,
    checkpoint_output: Path | None,
    reference_results: Path | None,
) -> Path:
    started = time.perf_counter()
    set_deterministic(spec.seed)
    active_config = copy.deepcopy(config)
    active_config["_active_forget_class"] = spec.forget_class
    data = load_data(active_config, spec.forget_class, spec.seed)
    checkpoint, checkpoint_file_hash, baseline_training = ensure_baseline_checkpoint(
        REPO_ROOT, active_config, spec, data, device, checkpoint_output
    )
    checkpoint_file_hash_before_load = sha256_file(checkpoint)
    if checkpoint_file_hash_before_load != checkpoint_file_hash:
        raise RuntimeError("Checkpoint bytes changed between verification and loading")
    model, checkpoint_payload = load_baseline_model(active_config, checkpoint, device)
    baseline_state_hash = checkpoint_payload["state_dict_hash"]
    restored_hash = state_dict_hash(model)
    if restored_hash != baseline_state_hash:
        raise RuntimeError("Every condition must start from the identical baseline")
    if checkpoint_payload["metadata"]["split_hashes"] != data.split_hashes:
        raise RuntimeError("Dataset indices changed relative to the baseline checkpoint")
    if device.type == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats(device)
    no_op_reference = None
    if spec.edit_kind == "noop":
        no_op_reference = classification_metrics(model, data, active_config, device)
    with applied_edit(model, data, active_config, spec, device) as edit_info:
        reference_evidence = None
        if reference_results is not None:
            reference_path = reference_results / f"{spec.run_id}.json"
            if not reference_path.is_file():
                raise FileNotFoundError(
                    f"Missing original counterpart for corrective run: {reference_path}"
                )
            reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
            validate_result_document(
                reference_payload, spec.run_id,
                require_recalibration_evidence=False,
            )
            if reference_payload["baseline"]["checkpoint_file_sha256"] != checkpoint_file_hash:
                raise RuntimeError("Corrective run checkpoint differs from original")
            if reference_payload["baseline"]["state_dict_sha256"] != baseline_state_hash:
                raise RuntimeError("Corrective run baseline state differs from original")
            if reference_payload["data_integrity"]["split_hashes"] != data.split_hashes:
                raise RuntimeError("Corrective run data splits differ from original")
            reference_edit = reference_payload["edit"]
            for key in (
                "selected_channels", "selected_channel_indices",
                "random_subnet_seed", "tau_cov",
            ):
                if reference_edit.get(key) != edit_info.get(key):
                    raise RuntimeError(
                        f"Corrective edit differs from original for {key}: "
                        f"{edit_info.get(key)!r} != {reference_edit.get(key)!r}"
                    )
            reference_evidence = {
                "result_path": str(reference_path.resolve()),
                "result_sha256": sha256_file(reference_path),
                "checkpoint_and_split_identity_verified": True,
                "selected_subnet_or_mask_identity_verified": True,
            }
        recalibration_info = recalibrate_head(
            model, data, active_config, spec, device
        )
        recalibration_info["instrumentation_git_commit"] = provenance.get("git_commit")
        recalibration_info["checkpoint_file_sha256_before_load"] = (
            checkpoint_file_hash_before_load
        )
        recalibration_info["reference_original_result"] = reference_evidence
        metrics = classification_metrics(model, data, active_config, device)
        metrics["mia"] = membership_attack(
            model, data, active_config, spec, device
        )
        probe = feature_probe(model, data, active_config, spec, device)
        if spec.condition == "noop_edit":
            tolerance = float(active_config["evaluation"]["no_op_tolerance"])
            checked = [
                "acc_f", "acc_ft", "acc_r", "acc_rt", "h_mean",
                "overall_test_accuracy", "retain_macro_accuracy",
            ]
            deltas = {
                key: abs(float(metrics[key]) - float(no_op_reference[key]))
                for key in checked
                if metrics[key] is not None and no_op_reference[key] is not None
            }
            if any(delta > tolerance for delta in deltas.values()):
                raise RuntimeError(
                    f"No-op edit changed metrics beyond tolerance {tolerance}: {deltas}"
                )
            edit_info["no_op_metric_deltas"] = deltas
            edit_info["no_op_tolerance_verified"] = True
    if hook_count(model):
        raise RuntimeError("Hook leakage detected after condition")
    edit_info["hooks_removed_verified"] = True
    recalibration_info["hook_count_after_condition"] = hook_count(model)
    model.load_state_dict(checkpoint_payload["state_dict"], strict=True)
    post_condition_restoration_hash = state_dict_hash(model)
    if post_condition_restoration_hash != baseline_state_hash:
        raise RuntimeError("Model parameters failed exact baseline restoration")
    checkpoint_file_hash_after_restoration = sha256_file(checkpoint)
    recalibration_info["checkpoint_file_sha256_after_restoration"] = (
        checkpoint_file_hash_after_restoration
    )
    if checkpoint_file_hash_after_restoration != checkpoint_file_hash_before_load:
        raise RuntimeError("Checkpoint file changed during condition execution")
    import torch
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda" else None
    )
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "run": spec.as_dict(),
        "configuration": {
            "config_path": config["_config_path"],
            "config_sha256": config["_config_sha256"],
            "pipeline_sha256": config["_pipeline_sha256"],
            "resolved": {
                key: value for key, value in config.items()
                if not key.startswith("_")
            },
        },
        "provenance": {**provenance, "hardware": hardware_info(device)},
        "data_integrity": {
            "dataset": "CIFAR10",
            "archive_sha256": data.archive_sha256,
            "split_hashes": data.split_hashes,
            "recalibration_forget_samples": recalibration_info["forget_samples_seen"],
            "probe_test_disjoint_from_probe_train": True,
        },
        "baseline": {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_file_sha256": checkpoint_file_hash,
            "state_dict_sha256": baseline_state_hash,
            "restored_state_dict_sha256": restored_hash,
            "identical_checkpoint_verified": restored_hash == baseline_state_hash,
            "post_condition_restoration_sha256": post_condition_restoration_hash,
            "post_condition_restoration_verified": (
                post_condition_restoration_hash == baseline_state_hash
            ),
            "training": baseline_training,
        },
        "edit": edit_info,
        "recalibration": recalibration_info,
        "metrics": metrics,
        "feature_probe": probe,
        "runtime": {
            "seconds": time.perf_counter() - started,
            "peak_gpu_memory_bytes": peak_memory,
        },
    }
    result_path = output / f"{spec.run_id}.json"
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite result: {result_path}")
    atomic_write_result_document(result_path, result)
    validate_result_completion_marker(result_path, result)
    return result_path


def main() -> None:
    args = parser().parse_args()
    config = load_config(args.config.resolve())
    config["_pipeline_sha256"] = pipeline_sha256(REPO_ROOT)
    grid = build_grid(config)
    if args.condition_set == "recalibration-proof":
        grid = [spec for spec in grid if spec.recalibration_mode != "none"]
        if len(grid) != 55:
            raise RuntimeError(
                f"Corrective condition set must contain exactly 55 runs, got {len(grid)}"
            )
        if args.reference_results is None:
            raise RuntimeError(
                "--reference-results is required for recalibration-proof runs"
            )
        reference_pipeline_hashes = set()
        for spec in grid:
            reference_path = args.reference_results / f"{spec.run_id}.json"
            if not reference_path.is_file():
                raise FileNotFoundError(f"Missing original reference: {reference_path}")
            reference_payload = json.loads(reference_path.read_text(encoding="utf-8"))
            validate_result_document(
                reference_payload, spec.run_id,
                require_recalibration_evidence=False,
            )
            reference_pipeline_hashes.add(
                reference_payload["configuration"].get("pipeline_sha256")
            )
        if len(reference_pipeline_hashes) != 1 or None in reference_pipeline_hashes:
            raise RuntimeError("Original reference results have inconsistent pipeline hashes")
        config["_baseline_recipe_pipeline_sha256"] = next(
            iter(reference_pipeline_hashes)
        )
    manifest_path = (
        REPO_ROOT / "publication_experiments" / "manifests" /
        f"experiment_grid__{config['experiment_name']}__{args.condition_set}.csv"
    )
    write_grid_csv(grid, manifest_path)
    if args.condition_set == "all":
        canonical_grid = (
            REPO_ROOT / "publication_experiments" / "manifests" / "experiment_grid.csv"
        )
        write_grid_csv(grid, canonical_grid)
    print(f"Validated {len(grid)} runs; grid: {manifest_path}")
    if args.write_grid_only:
        return
    required_gates = []
    if config["stage"] in {"stage2", "stage3"}:
        required_gates.append("stage1_gate.json")
    if config["stage"] == "stage3":
        required_gates.append("stage2_gate.json")
    for gate_name in required_gates:
        gate_path = (
            REPO_ROOT / "publication_experiments" / "manifests" / gate_name
        )
        if not gate_path.exists():
            raise RuntimeError(
                f"{config['stage']} is blocked until {gate_name} exists and passes"
            )
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if gate.get("passed") is not True:
            raise RuntimeError(f"{config['stage']} is blocked by failed {gate_name}")
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = collect_provenance(REPO_ROOT, config, sys.argv)
    device = pick_device()
    print(f"Device: {device}; full precision float32")
    selected = grid[: args.limit_runs] if args.limit_runs is not None else grid
    completed = 0
    skipped = 0
    for position, spec in enumerate(selected, start=1):
        path = args.output / f"{spec.run_id}.json"
        if path.exists():
            if not args.resume:
                raise FileExistsError(
                    f"{path} exists; use --resume after verifying it"
                )
            if completed_result(
                path, spec.run_id, config["_config_sha256"],
                config["_pipeline_sha256"],
            ):
                skipped += 1
                print(f"[{position}/{len(selected)}] resume skip {spec.run_id}")
                continue
        print(f"[{position}/{len(selected)}] run {spec.run_id}", flush=True)
        written = run_one(
            spec, config, args.output, provenance, device, args.checkpoint_output,
            args.reference_results,
        )
        completed += 1
        print(f"  saved {written}", flush=True)
    print(f"Finished: completed={completed}, resumed={skipped}, total={len(selected)}")


if __name__ == "__main__":
    main()
