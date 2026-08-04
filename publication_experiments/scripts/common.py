"""Configuration, grid, schema, and provenance helpers.

This module intentionally has no PyTorch dependency so grid/completeness tests
can run before a GPU environment is configured.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 1
RECALIBRATION_EVIDENCE_SCHEMA_VERSION = 2
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: Any, length: int = 16) -> str:
    return sha256_bytes(canonical_json(value).encode())[:length]


def pipeline_sha256(repo: Path) -> str:
    files = sorted(
        [
            *repo.glob("cse/**/*.py"),
            *repo.glob("experiments/**/*.py"),
            *repo.glob("publication_experiments/scripts/*.py"),
        ]
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(repo)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required: python -m pip install pyyaml") from exc
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    validate_config(payload)
    payload["_config_path"] = str(path.resolve())
    payload["_config_sha256"] = sha256_file(path)
    return payload


def validate_config(config: dict[str, Any]) -> None:
    required = {
        "schema_version", "experiment_name", "stage", "dataset", "backbone",
        "forget_classes", "related_classes", "seeds", "tau_cov",
        "random_subnet_seeds", "conditions", "baseline_training",
        "recalibration", "cse", "evaluation",
    }
    missing = sorted(required - config.keys())
    if missing:
        raise ValueError(f"Missing configuration keys: {missing}")
    if config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported config schema {config['schema_version']}; expected {SCHEMA_VERSION}"
        )
    if config["dataset"].get("name") != "CIFAR10":
        raise ValueError("The publication runner currently supports CIFAR10 only")
    unknown = sorted(set(config["forget_classes"]) - set(CIFAR10_CLASSES))
    if unknown:
        raise ValueError(f"Unknown CIFAR-10 forget classes: {unknown}")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("seeds must be a non-empty unique list")
    if any(not 0.0 < float(tau) < 1.0 for tau in config["tau_cov"]):
        raise ValueError("Every tau_cov must be in (0, 1)")
    if len(set(map(float, config["tau_cov"]))) != len(config["tau_cov"]):
        raise ValueError("tau_cov values must be unique")
    if config["baseline_training"].get("shuffle") is not True:
        raise ValueError("Baseline training must set shuffle: true")
    if config["recalibration"].get("shuffle") is not True:
        raise ValueError("Recalibration must set shuffle: true")
    if config["baseline_training"].get("precision") != "float32":
        raise ValueError("Full float32 precision is required by default")
    for forget_class in config["forget_classes"]:
        related = config["related_classes"].get(forget_class)
        if not related:
            raise ValueError(f"No related_classes entry for {forget_class}")
        if forget_class in related:
            raise ValueError(f"{forget_class} cannot be its own background class")
    backbone = config["backbone"]
    supported = {
        "resnet18": ("layer4", 1, 512),
        "efficientnet_b0": ("features.8", 1, 1280),
    }
    if backbone.get("name") not in supported:
        raise ValueError(f"Unsupported publication backbone: {backbone.get('name')}")
    expected = supported[backbone["name"]]
    actual = (
        backbone.get("edit_layer"),
        int(backbone.get("channel_dim")),
        int(backbone.get("feature_dim")),
    )
    if actual != expected:
        raise ValueError(
            f"Unsupported layer mapping for {backbone['name']}: {actual}; expected {expected}"
        )


@dataclass(frozen=True)
class RunSpec:
    experiment_name: str
    stage: str
    backbone: str
    forget_class: str
    seed: int
    condition: str
    edit_kind: str
    recalibration_mode: str
    tau_cov: float | None = None
    random_subnet_seed: int | None = None

    @property
    def run_id(self) -> str:
        semantic = dataclasses.asdict(self)
        prefix = (
            f"{self.backbone}__{self.forget_class}__s{self.seed}__"
            f"{self.condition}"
        )
        if self.tau_cov is not None:
            prefix += f"__tau{self.tau_cov:.2f}"
        if self.random_subnet_seed is not None:
            prefix += f"__r{self.random_subnet_seed}"
        return f"{prefix}__{fingerprint(semantic, 12)}"

    def as_dict(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["run_id"] = self.run_id
        return payload


def build_grid(config: dict[str, Any]) -> list[RunSpec]:
    specs: list[RunSpec] = []
    flags = config["conditions"]
    for forget_class in config["forget_classes"]:
        for seed in config["seeds"]:
            base = dict(
                experiment_name=config["experiment_name"],
                stage=config["stage"],
                backbone=config["backbone"]["name"],
                forget_class=forget_class,
                seed=int(seed),
            )
            if flags.get("primary", True):
                specs.extend([
                    RunSpec(**base, condition="baseline", edit_kind="none",
                            recalibration_mode="none"),
                    RunSpec(**base, condition="recalibration_only", edit_kind="none",
                            recalibration_mode="ordinary"),
                ])
            if flags.get("frozen_forget_logit", False):
                specs.append(
                    RunSpec(**base, condition="recalibration_only_frozen",
                            edit_kind="none", recalibration_mode="frozen_forget_logit")
                )
            if flags.get("noop", False):
                specs.extend([
                    RunSpec(**base, condition="noop_edit", edit_kind="noop",
                            recalibration_mode="none"),
                    RunSpec(**base, condition="noop_plus_recalibration", edit_kind="noop",
                            recalibration_mode="ordinary"),
                ])
            for tau in map(float, config["tau_cov"]):
                if flags.get("primary", True):
                    specs.extend([
                        RunSpec(**base, condition="cse_only", edit_kind="cse",
                                recalibration_mode="none", tau_cov=tau),
                        RunSpec(**base, condition="cse_plus_recalibration",
                                edit_kind="cse", recalibration_mode="ordinary",
                                tau_cov=tau),
                    ])
                if flags.get("frozen_forget_logit", False):
                    specs.append(
                        RunSpec(**base, condition="cse_plus_recalibration_frozen",
                                edit_kind="cse",
                                recalibration_mode="frozen_forget_logit",
                                tau_cov=tau)
                    )
                if flags.get("random_subnet", False):
                    for random_seed in config["random_subnet_seeds"]:
                        specs.extend([
                            RunSpec(
                                **base, condition="random_subnet_only",
                                edit_kind="random", recalibration_mode="none",
                                tau_cov=tau, random_subnet_seed=int(random_seed),
                            ),
                            RunSpec(
                                **base, condition="random_subnet_plus_recalibration",
                                edit_kind="random", recalibration_mode="ordinary",
                                tau_cov=tau, random_subnet_seed=int(random_seed),
                            ),
                        ])
    run_ids = [spec.run_id for spec in specs]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Experiment grid produced duplicate run IDs")
    return specs


def write_grid_csv(specs: Iterable[RunSpec], path: Path) -> None:
    rows = [spec.as_dict() for spec in specs]
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else [
        "experiment_name", "stage", "backbone", "forget_class", "seed",
        "condition", "edit_kind", "recalibration_mode", "tau_cov",
        "random_subnet_seed", "run_id",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def nullify_nonfinite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): nullify_nonfinite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [nullify_nonfinite(v) for v in value]
    if hasattr(value, "item"):
        return nullify_nonfinite(value.item())
    return value


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = nullify_nonfinite(payload)
    encoded = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
        try:
            directory_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError:
            # Directory fsync is not supported by every mounted filesystem.
            pass
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def validate_recalibration_evidence(payload: dict[str, Any]) -> None:
    run = payload.get("run", {})
    if run.get("recalibration_mode") == "none":
        return
    recalibration = payload.get("recalibration", {})
    required = {
        "evidence_schema_version", "instrumentation_git_commit",
        "encoder_parameter_names", "encoder_parameters_before_sha256",
        "encoder_parameters_after_sha256", "encoder_parameters_immutable_verified",
        "encoder_state_names", "encoder_state_before_sha256", "encoder_state_after_sha256",
        "encoder_state_immutable_verified", "unchanged_encoder_state_names",
        "batch_norm_buffers_before_sha256", "batch_norm_buffers_after_sha256",
        "batch_norm_module_hashes_before", "batch_norm_module_hashes_after",
        "batch_norm_statistics_immutable_verified",
        "head_parameters_before_sha256", "head_parameters_after_sha256",
        "head_parameters_changed_verified", "changed_head_parameter_names",
        "changed_state_names", "head_parameter_names",
        "only_classifier_head_parameters_changed", "optimizer_parameter_ids",
        "expected_head_parameter_ids", "optimizer_head_only_verified",
        "mode_audit_before", "mode_audits_during", "mode_audit_after",
        "encoder_eval_mode_verified", "batch_norm_eval_mode_verified",
        "zero_forget_loader_verified", "loader_batches_seen",
        "loader_samples_seen", "loader_observed_label_counts",
        "hook_count_before", "hook_counts_during",
        "hook_count_after_recalibration", "hook_count_after_condition",
        "hook_leakage_absent_verified", "checkpoint_file_sha256_before_load",
        "checkpoint_file_sha256_after_restoration",
    }
    missing = sorted(required - recalibration.keys())
    if missing:
        raise ValueError(f"Recalibration evidence missing fields: {missing}")
    if recalibration["evidence_schema_version"] != RECALIBRATION_EVIDENCE_SCHEMA_VERSION:
        raise ValueError("Recalibration evidence schema version mismatch")
    if not recalibration["instrumentation_git_commit"]:
        raise ValueError("Recalibration instrumentation commit is missing")
    equal_hash_pairs = (
        ("encoder_parameters_before_sha256", "encoder_parameters_after_sha256"),
        ("encoder_state_before_sha256", "encoder_state_after_sha256"),
        ("batch_norm_buffers_before_sha256", "batch_norm_buffers_after_sha256"),
        ("checkpoint_file_sha256_before_load", "checkpoint_file_sha256_after_restoration"),
    )
    for before, after in equal_hash_pairs:
        if not recalibration[before] or recalibration[before] != recalibration[after]:
            raise ValueError(f"Recalibration evidence hashes differ: {before}/{after}")
    before_modules = recalibration["batch_norm_module_hashes_before"]
    after_modules = recalibration["batch_norm_module_hashes_after"]
    if before_modules != after_modules:
        raise ValueError("Per-module BatchNorm hashes differ")
    if not before_modules:
        raise ValueError("Per-module BatchNorm evidence is empty")
    required_bn_buffers = {"running_mean", "running_var", "num_batches_tracked"}
    for module, hashes in before_modules.items():
        if set(hashes) != required_bn_buffers or not all(hashes.values()):
            raise ValueError(f"Incomplete BatchNorm evidence for module {module}")
    true_fields = (
        "encoder_parameters_immutable_verified", "encoder_state_immutable_verified",
        "batch_norm_statistics_immutable_verified", "head_parameters_changed_verified",
        "only_classifier_head_parameters_changed", "optimizer_head_only_verified",
        "encoder_eval_mode_verified", "batch_norm_eval_mode_verified",
        "zero_forget_loader_verified", "hook_leakage_absent_verified",
    )
    for key in true_fields:
        if recalibration.get(key) is not True:
            raise ValueError(f"Recalibration evidence flag is not true: {key}")
    if recalibration["head_parameters_before_sha256"] == recalibration["head_parameters_after_sha256"]:
        raise ValueError("Classifier-head hash did not change during recalibration")
    changed = set(recalibration["changed_state_names"])
    head = set(recalibration["head_parameter_names"])
    changed_head = set(recalibration["changed_head_parameter_names"])
    if not changed or not changed.issubset(head) or changed != changed_head:
        raise ValueError("Changed state is not exactly the changed classifier head")
    encoder_names = set(recalibration["encoder_parameter_names"])
    encoder_state_names = set(recalibration["encoder_state_names"])
    unchanged_encoder = set(recalibration["unchanged_encoder_state_names"])
    if (
        not encoder_names or not encoder_state_names
        or unchanged_encoder != encoder_state_names
        or not encoder_names.issubset(unchanged_encoder)
    ):
        raise ValueError("Unchanged encoder-state names are incomplete")
    if sorted(recalibration["optimizer_parameter_ids"]) != sorted(
        recalibration["expected_head_parameter_ids"]
    ):
        raise ValueError("Optimizer parameter IDs do not match classifier head")
    if recalibration.get("forget_samples_seen") != 0:
        raise ValueError("Forget samples entered recalibration")
    observed = recalibration["loader_observed_label_counts"]
    if str(CIFAR10_CLASSES.index(run["forget_class"])) in observed:
        raise ValueError("Forget label appears in recalibration loader counts")
    if recalibration["loader_batches_seen"] <= 0 or recalibration["loader_samples_seen"] <= 0:
        raise ValueError("Recalibration loader proof is empty")
    for audit_name in ("mode_audit_before", "mode_audit_after"):
        audit = recalibration[audit_name]
        if (
            audit.get("encoder_eval_verified") is not True
            or audit.get("batch_norm_eval_verified") is not True
            or audit.get("encoder_training_modules")
            or audit.get("batch_norm_training_modules")
        ):
            raise ValueError(f"Failed mode audit: {audit_name}")
    for audit in recalibration["mode_audits_during"]:
        if (
            audit.get("encoder_eval_verified") is not True
            or audit.get("batch_norm_eval_verified") is not True
            or audit.get("encoder_training_modules")
            or audit.get("batch_norm_training_modules")
        ):
            raise ValueError("Failed recalibration-time mode audit")
    if not recalibration["mode_audits_during"]:
        raise ValueError("No recalibration-time mode audit was recorded")
    if len(recalibration["hook_counts_during"]) != recalibration["loader_batches_seen"]:
        raise ValueError("Hook audit count does not match recalibration batches")
    if recalibration["hook_count_after_recalibration"] != recalibration["hook_count_before"]:
        raise ValueError("Hook count changed during recalibration")
    if recalibration["hook_count_after_condition"] != 0:
        raise ValueError("A forward hook remained after the condition")


def validate_result_document(
    payload: dict[str, Any],
    expected_run_id: str | None = None,
    *,
    require_recalibration_evidence: bool = True,
) -> None:
    required = {
        "schema_version", "status", "run", "configuration", "provenance",
        "data_integrity", "baseline", "edit", "recalibration", "metrics",
        "feature_probe", "runtime",
    }
    missing = sorted(required - payload.keys())
    if missing:
        raise ValueError(f"Result missing schema keys: {missing}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Result schema version mismatch")
    if payload["status"] != "completed":
        raise ValueError("Result status is not completed")
    if expected_run_id and payload["run"].get("run_id") != expected_run_id:
        raise ValueError("Result run_id mismatch")
    metric_keys = {
        "acc_f", "acc_ft", "acc_r", "acc_rt", "h_mean",
        "overall_test_accuracy", "per_class_test_accuracy", "confusion_matrix",
        "forget_precision", "forget_recall", "forget_predicted_probability",
        "forget_logit_distribution", "retain_macro_accuracy", "mia",
    }
    missing_metrics = sorted(metric_keys - payload["metrics"].keys())
    if missing_metrics:
        raise ValueError(f"Result missing metrics: {missing_metrics}")
    if require_recalibration_evidence:
        validate_recalibration_evidence(payload)


def result_completion_marker(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".complete")


def atomic_write_result_document(path: Path, payload: dict[str, Any]) -> None:
    """Write a validated result, then publish its completion marker last."""
    validate_result_document(payload, payload["run"]["run_id"])
    atomic_write_json(path, payload)
    marker = {
        "schema_version": 1,
        "status": "completed",
        "run_id": payload["run"]["run_id"],
        "result_file": path.name,
        "result_file_sha256": sha256_file(path),
        "recalibration_evidence_schema_version": payload["recalibration"].get(
            "evidence_schema_version"
        ),
    }
    atomic_write_json(result_completion_marker(path), marker)


def validate_result_completion_marker(path: Path, payload: dict[str, Any]) -> None:
    marker_path = result_completion_marker(path)
    if not marker_path.is_file():
        raise ValueError(f"Result completion marker is missing: {marker_path}")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if marker.get("status") != "completed":
        raise ValueError("Result completion marker is not completed")
    if marker.get("run_id") != payload["run"]["run_id"]:
        raise ValueError("Result completion marker run ID mismatch")
    if marker.get("result_file_sha256") != sha256_file(path):
        raise ValueError("Result completion marker hash mismatch")


def _git(repo: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=repo, text=True, capture_output=True, check=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def collect_provenance(repo: Path, config: dict[str, Any], argv: list[str]) -> dict[str, Any]:
    diff = _git(repo, "diff", "--binary") or ""
    packages: dict[str, str | None] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version
        for package in [
            "torch", "torchvision", "numpy", "scipy", "scikit-learn",
            "pandas", "matplotlib", "pyyaml",
        ]:
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
    except ImportError:
        pass
    return {
        "recorded_at_utc": utc_now(),
        "command": [sys.executable, *argv],
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_commit": _git(repo, "rev-parse", "HEAD") or os.environ.get(
            "PREFLIGHT_INSTRUMENTATION_GIT_COMMIT"
        ),
        "git_branch": _git(repo, "branch", "--show-current"),
        "git_status": (_git(repo, "status", "--porcelain=v1") or "").splitlines(),
        "git_diff_sha256": sha256_bytes(diff.encode()),
        "config_path": config["_config_path"],
        "config_sha256": config["_config_sha256"],
        "pipeline_sha256": config.get("_pipeline_sha256"),
    }
