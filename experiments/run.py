"""Run the matched Phase 1 CSE factorial experiment.

Example:
    python -m experiments.run --config configs/experiments/factorial_cifar10_resnet18.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.artifacts import (
    atomic_json,
    atomic_npz,
    atomic_text,
    atomic_yaml,
    prepare_run_directory,
)
from experiments.metrics import summarize_predictions
from experiments.spec import FactorialSpec, build_grid, load_config, run_directory
from publication_experiments.scripts.common import (
    CIFAR10_CLASSES,
    collect_provenance,
    pipeline_sha256,
)
from publication_experiments.scripts.runtime import (
    applied_edit,
    classifier_head,
    ensure_baseline_checkpoint,
    extract_features,
    hardware_info,
    hook_count,
    load_baseline_model,
    load_data,
    make_loader,
    recalibrate_head,
    set_deterministic,
    state_dict_hash,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in {"true", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no"}:
        return False
    raise argparse.ArgumentTypeError("expected true or false")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=Path("runs/phase1"))
    ap.add_argument("--checkpoint-output", type=Path, default=None)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", type=_bool, default=False, metavar="BOOL")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--conditions", nargs="+", choices=(
        "baseline", "cse_only", "recalibration_only", "cse_plus_recalibration",
    ))
    ap.add_argument("--tau", nargs="+", type=float)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--limit-runs", type=int, default=None, help=argparse.SUPPRESS)
    return ap


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if name == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(name)


def smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    active = copy.deepcopy(config)
    active["stage"] = "smoke"
    active["experiment_name"] += "__smoke"
    active["forget_classes"] = active["forget_classes"][:1]
    active["seeds"] = active["seeds"][:1]
    active["tau_cov"] = active["tau_cov"][:1]
    active["factorial"]["recalibration_epochs"] = [
        active["factorial"]["recalibration_epochs"][0]
    ]
    active["dataset"]["validation_per_class"] = min(
        2, int(active["dataset"]["validation_per_class"])
    )
    active["dataset"]["max_train_per_class"] = 8
    active["dataset"]["max_test_per_class"] = 4
    active["dataset"]["image_size"] = 32
    active["baseline_training"]["epochs"] = 1
    active["baseline_training"]["minimum_validation_accuracy"] = 0.0
    active["baseline_training"]["legacy_checkpoint"] = None
    active["evaluation"]["feature_probe"] = False
    active["evaluation"]["artifact_capture"]["embedding_samples_per_class"] = 2
    active["_smoke_validation_only"] = True
    return active


@torch.no_grad()
def capture_predictions(model, data, config, device) -> dict[str, dict[str, np.ndarray]]:
    model.eval()
    output: dict[str, dict[str, np.ndarray]] = {}
    for name, dataset, indices in (
        ("train", data.train, data.train_indices),
        ("test", data.test, data.test_indices),
    ):
        labels: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        loader = make_loader(
            dataset, indices, int(config["evaluation"]["batch_size"]), False, 0
        )
        for images, targets in loader:
            labels.append(targets.cpu())
            logits.append(model(images.to(device)).float().cpu())
        output[name] = {
            "indices": np.asarray(indices, dtype=np.int64),
            "labels": torch.cat(labels).numpy().astype(np.int64),
            "logits": torch.cat(logits).numpy().astype(np.float32),
        }
    return output


def embedding_indices(data, per_class: int, seed: int) -> list[int]:
    labels = list(map(int, data.test.targets))
    selected: list[int] = []
    rng = np.random.default_rng(seed + 4049)
    for class_id in range(10):
        candidates = np.asarray(
            [index for index in data.test_indices if labels[index] == class_id],
            dtype=np.int64,
        )
        rng.shuffle(candidates)
        selected.extend(map(int, candidates[:per_class]))
    return sorted(selected)


def capture_embeddings(model, data, config, device, indices: list[int]) -> dict[str, np.ndarray]:
    features, labels = extract_features(model, data.test, indices, config, device)
    return {
        "indices": np.asarray(indices, dtype=np.int64),
        "labels": labels.numpy().astype(np.int64),
        "embeddings": features.numpy().astype(np.float32),
    }


def _head_state_names(model: torch.nn.Module) -> set[str]:
    head = classifier_head(model)
    head_parameter_ids = {id(parameter) for parameter in head.parameters()}
    return {
        name for name, parameter in model.named_parameters()
        if id(parameter) in head_parameter_ids
    }


def _non_head_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    head_names = _head_state_names(model)
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name not in head_names
    }


def _changed_state_names(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> list[str]:
    return sorted(name for name in before if not torch.equal(before[name], after[name]))


def _class_counts(dataset, indices: list[int]) -> dict[str, int]:
    labels = list(map(int, dataset.targets))
    counts = {name: 0 for name in CIFAR10_CLASSES}
    for index in indices:
        counts[CIFAR10_CLASSES[labels[index]]] += 1
    return counts


def _environment_text(provenance: dict[str, Any], device: torch.device) -> str:
    lines = [
        f"recorded_at_utc={_utc_now()}",
        f"python={sys.version.replace(os.linesep, ' ')}",
        f"platform={platform.platform()}",
        f"device={device}",
        f"torch={torch.__version__}",
        f"numpy={np.__version__}",
    ]
    for package, version in sorted(provenance.get("packages", {}).items()):
        lines.append(f"package.{package}={version}")
    for key, value in sorted(hardware_info(device).items()):
        lines.append(f"hardware.{key}={value}")
    return "\n".join(lines) + "\n"


def _git_state_text() -> str:
    commands = (
        ("commit", ["git", "rev-parse", "HEAD"]),
        ("branch", ["git", "branch", "--show-current"]),
        ("remote", ["git", "remote", "-v"]),
        ("status", ["git", "status", "--short", "--branch"]),
        ("diff_stat", ["git", "diff", "--stat"]),
    )
    sections: list[str] = []
    for label, command in commands:
        result = subprocess.run(
            command, cwd=REPO_ROOT, text=True, capture_output=True, check=False
        )
        sections.append(f"[{label}]\n{result.stdout.rstrip()}\n")
    return "\n".join(sections)


def run_one(
    spec: FactorialSpec,
    config: dict[str, Any],
    run_path: Path,
    checkpoint_root: Path,
    provenance: dict[str, Any],
    device: torch.device,
    command: list[str],
) -> None:
    started_wall = _utc_now()
    started = time.perf_counter()
    log_lines = [
        f"[{started_wall}] start {spec.run_id}",
        f"command={shlex.join(command)}",
        f"device={device}",
    ]
    atomic_json(run_path / "status.json", {
        "status": "running", "run_id": spec.run_id,
        "started_at_utc": started_wall,
    })
    try:
        set_deterministic(spec.seed)
        active = copy.deepcopy(config)
        active["_active_forget_class"] = spec.forget_class
        active["recalibration"]["epochs"] = spec.recalibration_epochs
        data = load_data(active, spec.forget_class, spec.seed)
        checkpoint, checkpoint_file_hash, baseline_training = ensure_baseline_checkpoint(
            REPO_ROOT, active, spec, data, device, checkpoint_root
        )
        model, checkpoint_payload = load_baseline_model(active, checkpoint, device)
        baseline_hash = checkpoint_payload["state_dict_hash"]
        if state_dict_hash(model) != baseline_hash:
            raise RuntimeError("Condition did not begin from the exact baseline state")
        if checkpoint_payload["metadata"]["split_hashes"] != data.split_hashes:
            raise RuntimeError("Condition split hashes differ from the checkpoint")
        if hook_count(model) != 0:
            raise RuntimeError("Condition began with persistent forward hooks")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        initial_state = {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        }
        encoder_before = _non_head_state(model)
        encoder_before_hash = state_dict_hash(encoder_before)
        embedding_subset = embedding_indices(
            data,
            int(active["evaluation"]["artifact_capture"]["embedding_samples_per_class"]),
            spec.seed,
        )
        pre_embeddings = capture_embeddings(
            model, data, active, device, embedding_subset
        )
        with applied_edit(model, data, active, spec, device) as edit_info:
            recalibration = recalibrate_head(model, data, active, spec, device)
            encoder_after = _non_head_state(model)
            encoder_after_hash = state_dict_hash(encoder_after)
            encoder_changes = _changed_state_names(encoder_before, encoder_after)
            if encoder_changes:
                raise RuntimeError(
                    f"Frozen encoder parameters or buffers changed: {encoder_changes}"
                )
            post_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            changed_names = _changed_state_names(initial_state, post_state)
            head_names = _head_state_names(model)
            non_head_changes = sorted(set(changed_names) - head_names)
            if non_head_changes:
                raise RuntimeError(f"Non-head state changed: {non_head_changes}")
            if spec.recalibration_mode == "none" and changed_names:
                raise RuntimeError(
                    f"Parameter state changed without recalibration: {changed_names}"
                )
            predictions = capture_predictions(model, data, active, device)
            post_embeddings = capture_embeddings(
                model, data, active, device, embedding_subset
            )
            forget_id = CIFAR10_CLASSES.index(spec.forget_class)
            metrics = summarize_predictions(
                predictions, forget_id,
                int(active["evaluation"].get("calibration_bins", 15)),
            )
        if hook_count(model) != 0:
            raise RuntimeError("Forward hook leaked after condition")
        model.load_state_dict(checkpoint_payload["state_dict"], strict=True)
        restored_hash = state_dict_hash(model)
        if restored_hash != baseline_hash:
            raise RuntimeError("Exact post-condition checkpoint restoration failed")

        selected_indices = edit_info.get("selected_channel_indices") or []
        if edit_info.get("selected_channels") is not None and (
            int(edit_info["selected_channels"]) != len(selected_indices)
        ):
            raise RuntimeError("Selected-channel count does not match its index mask")
        feature_dim = int(active["backbone"]["feature_dim"])
        selected_mask = np.zeros(feature_dim, dtype=bool)
        selected_mask[np.asarray(selected_indices, dtype=int)] = True
        selected_payload = {
            **edit_info,
            "mask": selected_mask.astype(int).tolist(),
            "mask_length": feature_dim,
            "count_verified": int(selected_mask.sum()) == len(selected_indices),
            "hooks_removed_verified": True,
        }
        resolved_config = {
            key: value for key, value in active.items() if not key.startswith("_")
        }
        resolved_config["run"] = spec.as_dict()
        resolved_config["command"] = command
        resolved_config["device"] = str(device)
        resolved_config["checkpoint"] = {
            "path": str(checkpoint.resolve()),
            "file_sha256": checkpoint_file_hash,
            "state_dict_sha256": baseline_hash,
        }
        metrics_payload = {
            "schema_version": 1,
            "status": "completed",
            "run": spec.as_dict(),
            "metrics": metrics,
            "baseline": {
                "checkpoint_file_sha256": checkpoint_file_hash,
                "state_dict_sha256": baseline_hash,
                "restored_state_dict_sha256": restored_hash,
                "identical_checkpoint_verified": True,
                "post_condition_restoration_verified": True,
                "training": baseline_training,
            },
            "data_integrity": {
                "dataset": active["dataset"]["name"],
                "archive_sha256": data.archive_sha256,
                "split_hashes": data.split_hashes,
                "recalibration_forget_samples": recalibration["forget_samples_seen"],
                "retain_indices_sha256": data.split_hashes["retain_train"],
                "class_counts": {
                    "train": _class_counts(data.train, data.train_indices),
                    "validation": _class_counts(data.train, data.validation_indices),
                    "test": _class_counts(data.test, data.test_indices),
                },
            },
            "state_integrity": {
                "initial_hook_count": 0,
                "final_hook_count": 0,
                "encoder_frozen_verified": True,
                "encoder_state_before_sha256": encoder_before_hash,
                "encoder_state_after_sha256": encoder_after_hash,
                "changed_state_names": changed_names,
                "head_state_names": sorted(head_names),
                "only_head_state_changed": not non_head_changes,
            },
            "recalibration": recalibration,
            "provenance": {
                **provenance,
                "device": str(device),
                "determinism": {
                    "seed": spec.seed,
                    "torch_deterministic_algorithms": True,
                    "cudnn_benchmark": False,
                },
                "smoke_validation_only": bool(active.get("_smoke_validation_only", False)),
            },
        }
        elapsed = time.perf_counter() - started
        peak_gpu_memory = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else None
        )
        timing = {
            "started_at_utc": started_wall,
            "completed_at_utc": _utc_now(),
            "elapsed_seconds": elapsed,
            "device": str(device),
            "peak_gpu_memory_bytes": peak_gpu_memory,
        }
        for split_name, arrays in predictions.items():
            groups = np.where(arrays["labels"] == forget_id, "forget", "retain")
            atomic_npz(run_path / f"predictions_{split_name}.npz", **arrays, group=groups)
        atomic_npz(run_path / "embeddings_pre.npz", **pre_embeddings)
        atomic_npz(run_path / "embeddings_post.npz", **post_embeddings)
        atomic_yaml(run_path / "config.yaml", resolved_config)
        atomic_json(run_path / "metrics.json", metrics_payload)
        atomic_json(run_path / "selected_channels.json", selected_payload)
        atomic_text(run_path / "environment.txt", _environment_text(provenance, device))
        atomic_text(run_path / "git_state.txt", _git_state_text())
        atomic_json(run_path / "timing.json", timing)
        log_lines.extend([
            f"checkpoint_file_sha256={checkpoint_file_hash}",
            f"baseline_state_dict_sha256={baseline_hash}",
            f"selected_channels={len(selected_indices)}",
            f"elapsed_seconds={elapsed:.6f}",
            f"[{timing['completed_at_utc']}] completed {spec.run_id}",
        ])
        atomic_text(run_path / "stdout.log", "\n".join(log_lines) + "\n")
        atomic_json(run_path / "status.json", {
            "status": "completed", "run_id": spec.run_id,
            "started_at_utc": started_wall,
            "completed_at_utc": timing["completed_at_utc"],
            "elapsed_seconds": elapsed,
            "checkpoint_file_sha256": checkpoint_file_hash,
        })
    except Exception as exc:
        failure = {
            "status": "failed", "run_id": spec.run_id,
            "started_at_utc": started_wall, "failed_at_utc": _utc_now(),
            "error_type": type(exc).__name__, "error": str(exc),
        }
        atomic_json(run_path / "status.json", failure)
        log_lines.extend([traceback.format_exc(), f"[{failure['failed_at_utc']}] failed"])
        atomic_text(run_path / "stdout.log", "\n".join(log_lines) + "\n")
        raise


def main() -> None:
    args = parser().parse_args()
    config = load_config(args.config.resolve())
    if config["stage"] == "smoke":
        config["_smoke_validation_only"] = True
    if args.data_root is not None:
        config["dataset"]["root"] = str(args.data_root.resolve())
    if args.smoke:
        config = smoke_config(config)
    config["_pipeline_sha256"] = pipeline_sha256(REPO_ROOT)
    grid = build_grid(
        config, seeds=args.seeds, conditions=args.conditions, tau_cov=args.tau
    )
    if args.limit_runs is not None:
        grid = grid[:args.limit_runs]
    output = args.output.resolve()
    checkpoint_root = (
        args.checkpoint_output.resolve()
        if args.checkpoint_output is not None else output / "_checkpoints"
    )
    planned = [
        {
            **spec.as_dict(),
            "output": str(run_directory(
                output, config["dataset"]["name"], spec
            )),
        }
        for spec in grid
    ]
    print(json.dumps({
        "config": str(args.config.resolve()),
        "config_sha256": config["_config_sha256"],
        "pipeline_sha256": config["_pipeline_sha256"],
        "device": args.device,
        "smoke_validation_only": bool(config.get("_smoke_validation_only", False)),
        "run_count": len(planned),
        "runs": planned,
    }, indent=2))
    if args.dry_run:
        return
    device = resolve_device(args.device)
    provenance = collect_provenance(REPO_ROOT, config, sys.argv)
    command = [sys.executable, "-m", "experiments.run", *sys.argv[1:]]
    completed_count = 0
    resumed_count = 0
    for position, spec in enumerate(grid, start=1):
        path = run_directory(output, config["dataset"]["name"], spec)
        should_run = prepare_run_directory(
            path, resume=args.resume, overwrite=args.overwrite
        )
        if not should_run:
            resumed_count += 1
            print(f"[{position}/{len(grid)}] resume skip {spec.run_id}", flush=True)
            continue
        print(f"[{position}/{len(grid)}] run {spec.run_id}", flush=True)
        run_one(spec, config, path, checkpoint_root, provenance, device, command)
        completed_count += 1
    print(
        f"Finished: completed={completed_count}, resumed={resumed_count}, "
        f"total={len(grid)}"
    )


if __name__ == "__main__":
    main()
