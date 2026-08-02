"""Configuration validation and the prespecified four-cell factorial grid."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from publication_experiments.scripts.common import (
    CIFAR10_CLASSES,
    sha256_file,
    validate_config as validate_legacy_config,
)

PRIMARY_CONDITIONS = (
    "baseline",
    "cse_only",
    "recalibration_only",
    "cse_plus_recalibration",
)


def _fingerprint(value: Any, length: int = 12) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:length]


@dataclass(frozen=True)
class FactorialSpec:
    experiment_name: str
    stage: str
    backbone: str
    forget_class: str
    seed: int
    condition: str
    edit_kind: str
    recalibration_mode: str
    recalibration_epochs: int
    tau_cov: float | None = None
    random_subnet_seed: int | None = None

    @property
    def run_id(self) -> str:
        prefix = (
            f"{self.backbone}__{self.forget_class}__s{self.seed}__"
            f"{self.condition}"
        )
        if self.tau_cov is not None:
            prefix += f"__tau{self.tau_cov:.2f}"
        if self.recalibration_epochs:
            prefix += f"__re{self.recalibration_epochs}"
        return f"{prefix}__{_fingerprint(dataclasses.asdict(self))}"

    def as_dict(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["run_id"] = self.run_id
        return payload


def load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    validate_config(payload)
    payload["_config_path"] = str(path.resolve())
    payload["_config_sha256"] = sha256_file(path)
    return payload


def validate_config(config: dict[str, Any]) -> None:
    validate_legacy_config(config)
    factorial = config.get("factorial")
    if not isinstance(factorial, dict):
        raise ValueError("Missing factorial configuration")
    epochs = factorial.get("recalibration_epochs")
    if not isinstance(epochs, list) or not epochs:
        raise ValueError("factorial.recalibration_epochs must be a non-empty list")
    if any(int(value) <= 0 for value in epochs):
        raise ValueError("Every recalibration epoch count must be positive")
    if len(set(map(int, epochs))) != len(epochs):
        raise ValueError("Recalibration epoch counts must be unique")
    requested = factorial.get("conditions", list(PRIMARY_CONDITIONS))
    unknown = sorted(set(requested) - set(PRIMARY_CONDITIONS))
    if unknown:
        raise ValueError(f"Unknown Phase 1 conditions: {unknown}")
    if set(requested) != set(PRIMARY_CONDITIONS):
        raise ValueError("Phase 1 config must declare all four factorial conditions")
    if config["conditions"].get("random_subnet", False):
        raise ValueError("Phase 1 config must keep later-phase random controls disabled")
    if config["conditions"].get("noop", False):
        raise ValueError("Phase 1 config must keep later-phase no-op controls disabled")
    if config["conditions"].get("frozen_forget_logit", False):
        raise ValueError("Phase 1 config must keep later-phase logit controls disabled")
    required_tau = factorial.get("required_tau_cov")
    if required_tau is not None:
        actual = [float(value) for value in config["tau_cov"]]
        expected = [float(value) for value in required_tau]
        if actual != expected:
            raise ValueError(f"tau_cov must exactly match required_tau_cov: {expected}")
    capture = config["evaluation"].get("artifact_capture")
    if not isinstance(capture, dict):
        raise ValueError("evaluation.artifact_capture is required")
    if int(capture.get("embedding_samples_per_class", 0)) <= 0:
        raise ValueError("embedding_samples_per_class must be positive")


def build_grid(
    config: dict[str, Any],
    *,
    seeds: Iterable[int] | None = None,
    conditions: Iterable[str] | None = None,
    tau_cov: Iterable[float] | None = None,
) -> list[FactorialSpec]:
    selected_seeds = list(map(int, seeds if seeds is not None else config["seeds"]))
    selected_conditions = list(
        conditions if conditions is not None else config["factorial"]["conditions"]
    )
    selected_tau = list(map(float, tau_cov if tau_cov is not None else config["tau_cov"]))
    unknown_conditions = sorted(set(selected_conditions) - set(PRIMARY_CONDITIONS))
    if unknown_conditions:
        raise ValueError(f"Unknown conditions: {unknown_conditions}")
    if not set(selected_seeds).issubset(set(map(int, config["seeds"]))):
        raise ValueError("CLI seeds must be a subset of configured seeds")
    if not set(selected_tau).issubset(set(map(float, config["tau_cov"]))):
        raise ValueError("CLI tau values must be a subset of configured tau_cov")
    epochs = list(map(int, config["factorial"]["recalibration_epochs"]))
    specs: list[FactorialSpec] = []
    for forget_class in config["forget_classes"]:
        if forget_class not in CIFAR10_CLASSES:
            raise ValueError(f"Unknown CIFAR-10 class: {forget_class}")
        for seed in selected_seeds:
            base = dict(
                experiment_name=config["experiment_name"],
                stage=config["stage"],
                backbone=config["backbone"]["name"],
                forget_class=forget_class,
                seed=seed,
                random_subnet_seed=None,
            )
            if "baseline" in selected_conditions:
                specs.append(FactorialSpec(
                    **base, condition="baseline", edit_kind="none",
                    recalibration_mode="none", recalibration_epochs=0,
                ))
            if "cse_only" in selected_conditions:
                for tau in selected_tau:
                    specs.append(FactorialSpec(
                        **base, condition="cse_only", edit_kind="cse",
                        recalibration_mode="none", recalibration_epochs=0,
                        tau_cov=tau,
                    ))
            if "recalibration_only" in selected_conditions:
                for epoch in epochs:
                    specs.append(FactorialSpec(
                        **base, condition="recalibration_only", edit_kind="none",
                        recalibration_mode="ordinary", recalibration_epochs=epoch,
                    ))
            if "cse_plus_recalibration" in selected_conditions:
                for tau in selected_tau:
                    for epoch in epochs:
                        specs.append(FactorialSpec(
                            **base, condition="cse_plus_recalibration",
                            edit_kind="cse", recalibration_mode="ordinary",
                            recalibration_epochs=epoch, tau_cov=tau,
                        ))
    run_ids = [spec.run_id for spec in specs]
    if len(run_ids) != len(set(run_ids)):
        raise RuntimeError("Factorial grid produced duplicate run IDs")
    return specs


def run_directory(output: Path, dataset: str, spec: FactorialSpec) -> Path:
    tau_component = "tau_none" if spec.tau_cov is None else f"tau_{spec.tau_cov:.2f}"
    epoch_component = f"recal_{spec.recalibration_epochs}"
    return (
        output / dataset / spec.backbone / spec.forget_class /
        f"seed_{spec.seed}" / spec.condition / tau_component / epoch_component
    )
