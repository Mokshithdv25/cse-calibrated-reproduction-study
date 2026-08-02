from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from torch import nn
from torch.utils.data import TensorDataset

from experiments.artifacts import REQUIRED_FILES, completed, prepare_run_directory
from experiments.metrics import (
    effect_values,
    expected_calibration_error,
    group_metrics,
    summarize_predictions,
)
from experiments.spec import build_grid, load_config, run_directory
from experiments.validate import validate_results
from publication_experiments.scripts.runtime import (
    DataContext,
    recalibrate_head,
    set_head_only_training_mode,
    train_baseline,
)

REPO = Path(__file__).resolve().parents[1]


def test_prespecified_phase1_grid_has_all_matched_cells():
    config = load_config(REPO / "configs/experiments/factorial_cifar10_resnet18.yaml")
    grid = build_grid(config, seeds=[17])
    assert len(grid) == 28  # A + 6 B + 3 C + (6 x 3) D
    counts = {condition: 0 for condition in config["factorial"]["conditions"]}
    for spec in grid:
        counts[spec.condition] += 1
    assert counts == {
        "baseline": 1,
        "cse_only": 6,
        "recalibration_only": 3,
        "cse_plus_recalibration": 18,
    }
    assert len({spec.run_id for spec in grid}) == len(grid)


def test_gpu_pilot_is_single_seed_single_class_three_epoch_grid():
    config = load_config(
        REPO / "configs/experiments/pilot_cifar10_resnet18_airplane_seed0.yaml"
    )
    grid = build_grid(config)
    assert len(grid) == 14  # A + 6 B + C + 6 D
    assert {spec.seed for spec in grid} == {0}
    assert {spec.forget_class for spec in grid} == {"airplane"}
    assert {
        spec.recalibration_epochs for spec in grid
        if spec.recalibration_mode != "none"
    } == {3}
    assert {
        spec.tau_cov for spec in grid if spec.tau_cov is not None
    } == {0.05, 0.10, 0.20, 0.40, 0.60, 0.85}


def test_run_directory_is_semantic_and_collision_free(tmp_path: Path):
    config = load_config(REPO / "configs/experiments/factorial_smoke.yaml")
    paths = [run_directory(tmp_path, "CIFAR10", spec) for spec in build_grid(config)]
    assert len(paths) == len(set(paths)) == 4
    assert all("seed_17" in str(path) for path in paths)


def test_no_overwrite_and_completed_resume(tmp_path: Path):
    run = tmp_path / "run"
    assert prepare_run_directory(run, resume=False, overwrite=False)
    with pytest.raises(FileExistsError):
        prepare_run_directory(run, resume=False, overwrite=False)
    for name in REQUIRED_FILES:
        (run / name).write_text("{}" if name.endswith(".json") else "x")
    (run / "status.json").write_text(json.dumps({"status": "completed"}))
    assert completed(run)
    assert prepare_run_directory(run, resume=True, overwrite=False) is False
    with pytest.raises(ValueError):
        prepare_run_directory(run, resume=False, overwrite=True)


def test_metric_implementations_and_h_mean():
    logits = np.asarray([[5.0, 0.0], [0.0, 5.0], [3.0, 1.0]], dtype=np.float32)
    labels = np.asarray([0, 1, 1], dtype=np.int64)
    metrics = group_metrics(logits, labels, bins=5)
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["cross_entropy"] > 0
    assert 0 <= metrics["ece"] <= 1
    assert metrics["brier"] >= 0
    assert metrics["predictive_entropy"] >= 0
    assert expected_calibration_error(np.eye(2), np.asarray([0, 1]), 2) == 0

    captured = {
        "train": {"logits": logits, "labels": labels},
        "test": {"logits": logits, "labels": labels},
    }
    summary = summarize_predictions(captured, forget_class_id=0, bins=5)
    assert summary["acc_ft"] == 1.0
    assert summary["acc_rt"] == 0.5
    assert summary["h_mean"] == 0.0  # forget success is zero


def test_factorial_effect_formulas():
    effects = effect_values(10.0, 12.0, 13.0, 18.0)
    assert effects["pure_cse_effect_B_minus_A"] == 2.0
    assert effects["pure_recalibration_effect_C_minus_A"] == 3.0
    assert effects["cse_effect_after_recalibration_D_minus_C"] == 5.0
    assert effects["recalibration_effect_after_cse_D_minus_B"] == 6.0
    assert effects["interaction_D_minus_C_minus_B_minus_A"] == 3.0


class _TinyBNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4))
        self.fc = nn.Linear(4, 10)

    def forward(self, inputs):
        return self.fc(self.encoder(inputs))


def test_head_only_mode_recovers_from_model_train_without_activating_encoder_bn():
    model = _TinyBNClassifier()
    model.train()
    assert model.encoder.training is True
    assert model.encoder[1].training is True
    head = set_head_only_training_mode(model)
    assert head.training is True
    assert model.training is False
    assert model.encoder.training is False
    assert model.encoder[1].training is False


def test_baseline_training_changes_only_head_and_keeps_bn_buffers_immutable():
    generator = torch.Generator().manual_seed(21)
    inputs = torch.randn(60, 4, generator=generator)
    labels = torch.tensor(list(range(10)) * 6)
    dataset = TensorDataset(inputs, labels)
    dataset.targets = labels.tolist()
    data = DataContext(
        train=dataset, test=dataset,
        train_indices=list(range(40)), validation_indices=list(range(40, 60)),
        test_indices=list(range(40, 60)),
        forget_train=[0, 10, 20, 30], forget_test=[40, 50],
        retain_train=[i for i in range(40) if labels[i] != 0],
        retain_test=[i for i in range(40, 60) if labels[i] != 0],
        background=[1, 11], probe_train=list(range(20)),
        split_hashes={}, archive_sha256=None,
    )
    config = {
        "baseline_training": {
            "batch_size": 8, "optimizer": "SGD", "learning_rate": 0.05,
            "momentum": 0.0, "weight_decay": 0.0, "epochs": 2,
        }
    }
    model = _TinyBNClassifier()
    encoder_before = {
        name: value.clone() for name, value in model.encoder.state_dict().items()
    }
    head_before = {
        name: value.clone() for name, value in model.fc.state_dict().items()
    }
    metadata = train_baseline(model, data, config, torch.device("cpu"), seed=17)
    encoder_after = model.encoder.state_dict()
    head_after = model.fc.state_dict()
    assert all(
        torch.equal(value, encoder_after[name])
        for name, value in encoder_before.items()
    )
    assert torch.equal(
        encoder_before["1.running_mean"], encoder_after["1.running_mean"]
    )
    assert torch.equal(
        encoder_before["1.running_var"], encoder_after["1.running_var"]
    )
    assert torch.equal(
        encoder_before["1.num_batches_tracked"],
        encoder_after["1.num_batches_tracked"],
    )
    assert any(
        not torch.equal(value, head_after[name])
        for name, value in head_before.items()
    )
    assert metadata["encoder_frozen_verified"] is True
    assert metadata["encoder_requires_grad_false_verified"] is True
    assert metadata["encoder_eval_mode_verified"] is True
    assert metadata["batch_norm_statistics_immutable_verified"] is True
    assert metadata["encoder_parameters_before_sha256"] == metadata[
        "encoder_parameters_after_sha256"
    ]
    assert metadata["encoder_state_before_sha256"] == metadata[
        "encoder_state_after_sha256"
    ]
    assert metadata["batch_norm_buffers_before_sha256"] == metadata[
        "batch_norm_buffers_after_sha256"
    ]
    assert set(metadata["changed_state_names"]).issubset(
        set(metadata["head_parameter_names"])
    )
    assert model.encoder.training is False
    assert model.encoder[1].training is False


def test_recalibration_keeps_encoder_parameters_and_buffers_frozen():
    generator = torch.Generator().manual_seed(9)
    inputs = torch.randn(30, 4, generator=generator)
    labels = torch.tensor(([1, 2] * 10) + ([0] * 10))
    dataset = TensorDataset(inputs, labels)
    dataset.targets = labels.tolist()
    data = DataContext(
        train=dataset, test=dataset,
        train_indices=list(range(20)), validation_indices=[], test_indices=list(range(30)),
        forget_train=list(range(20, 30)), forget_test=list(range(20, 30)),
        retain_train=list(range(20)), retain_test=list(range(20)),
        background=list(range(10)), probe_train=list(range(20)),
        split_hashes={"retain_train": "fixed"}, archive_sha256=None,
    )
    config = {
        "recalibration": {
            "batch_size": 5, "optimizer": "SGD", "learning_rate": 0.01,
            "momentum": 0.0, "weight_decay": 0.0, "epochs": 2,
        }
    }
    spec = SimpleNamespace(
        recalibration_mode="ordinary", forget_class="airplane", seed=17
    )
    model = _TinyBNClassifier()
    before = {name: value.clone() for name, value in model.encoder.state_dict().items()}
    result = recalibrate_head(model, data, config, spec, torch.device("cpu"))
    after = model.encoder.state_dict()
    assert result["forget_samples_seen"] == 0
    assert all(torch.equal(value, after[name]) for name, value in before.items())
    assert all(parameter.requires_grad is False for parameter in model.encoder.parameters())


def _write_valid_grid(root: Path):
    config = load_config(REPO / "configs/experiments/factorial_smoke.yaml")
    for spec in build_grid(config):
        path = run_directory(root, "CIFAR10", spec)
        path.mkdir(parents=True)
        for name in ("environment.txt", "git_state.txt", "stdout.log"):
            (path / name).write_text("present\n")
        (path / "config.yaml").write_text(yaml.safe_dump({"run": spec.as_dict()}))
        (path / "timing.json").write_text(json.dumps({"elapsed_seconds": 1.0}))
        prediction = {
            "indices": np.asarray([0, 1]),
            "labels": np.asarray([0, 1]),
            "logits": np.zeros((2, 10), dtype=np.float32),
            "group": np.asarray(["forget", "retain"]),
        }
        np.savez_compressed(path / "predictions_train.npz", **prediction)
        np.savez_compressed(path / "predictions_test.npz", **prediction)
        embedding = {
            "indices": np.asarray([0, 1]),
            "labels": np.asarray([0, 1]),
            "embeddings": np.zeros((2, 4), dtype=np.float32),
        }
        np.savez_compressed(path / "embeddings_pre.npz", **embedding)
        np.savez_compressed(path / "embeddings_post.npz", **embedding)
        (path / "status.json").write_text(json.dumps({
            "status": "completed", "run_id": spec.run_id,
        }))
        (path / "selected_channels.json").write_text(json.dumps({
            "hooks_removed_verified": True,
            "selected_channel_indices": [],
            "mask": [0, 0, 0, 0],
        }))
        (path / "metrics.json").write_text(json.dumps({
            "status": "completed",
            "run": spec.as_dict(),
            "baseline": {
                "checkpoint_file_sha256": "same-file",
                "state_dict_sha256": "same-state",
                "identical_checkpoint_verified": True,
                "post_condition_restoration_verified": True,
                "training": {
                    "encoder_frozen_verified": True,
                    "encoder_requires_grad_false_verified": True,
                    "encoder_eval_mode_verified": True,
                    "batch_norm_statistics_immutable_verified": True,
                    "encoder_parameters_before_sha256": "encoder-parameters",
                    "encoder_parameters_after_sha256": "encoder-parameters",
                    "encoder_state_before_sha256": "encoder-state",
                    "encoder_state_after_sha256": "encoder-state",
                    "batch_norm_buffers_before_sha256": "bn-state",
                    "batch_norm_buffers_after_sha256": "bn-state",
                    "changed_state_names": ["fc.weight", "fc.bias"],
                    "head_parameter_names": ["fc.weight", "fc.bias"],
                    "only_classifier_head_parameters_changed": True,
                },
            },
            "data_integrity": {
                "recalibration_forget_samples": 0,
                "split_hashes": {"train": "same-split"},
            },
            "state_integrity": {
                "initial_hook_count": 0,
                "final_hook_count": 0,
                "encoder_frozen_verified": True,
                "encoder_state_before_sha256": "same-encoder",
                "encoder_state_after_sha256": "same-encoder",
                "changed_state_names": [],
                "head_state_names": ["fc.weight", "fc.bias"],
                "only_head_state_changed": True,
            },
        }))
    return config


def test_strict_validator_accepts_only_complete_matched_grid(tmp_path: Path):
    config = _write_valid_grid(tmp_path)
    failures, report = validate_results(config, tmp_path)
    assert failures == []
    assert report["complete"] is True
    assert report["expected_run_count"] == report["validated_run_count"] == 4


@pytest.mark.parametrize(
    ("mutation", "expected"),
    [
        ("checkpoint", "checkpoint hashes differ"),
        ("contamination", "forget samples appeared"),
        ("encoder", "encoder parameter/BatchNorm-buffer hashes differ"),
        ("hook", "hooks remained active"),
        ("missing", "missing condition directory"),
    ],
)
def test_strict_validator_rejects_integrity_failures(
    tmp_path: Path, mutation: str, expected: str
):
    config = _write_valid_grid(tmp_path)
    specs = build_grid(config)
    target = specs[-1]
    path = run_directory(tmp_path, "CIFAR10", target)
    metrics_path = path / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    if mutation == "checkpoint":
        metrics["baseline"]["checkpoint_file_sha256"] = "different"
    elif mutation == "contamination":
        metrics["data_integrity"]["recalibration_forget_samples"] = 1
    elif mutation == "encoder":
        metrics["state_integrity"]["encoder_state_after_sha256"] = "different"
    elif mutation == "hook":
        metrics["state_integrity"]["final_hook_count"] = 1
    elif mutation == "missing":
        for child in path.iterdir():
            child.unlink()
        path.rmdir()
    if mutation != "missing":
        metrics_path.write_text(json.dumps(metrics))
    failures, report = validate_results(config, tmp_path)
    assert report["complete"] is False
    assert any(expected in failure for failure in failures)
