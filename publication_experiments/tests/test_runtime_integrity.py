from __future__ import annotations

from dataclasses import replace

import torch
import pytest
from torch import nn
from torch.utils.data import Dataset, TensorDataset

from common import RunSpec
from common import atomic_write_result_document, validate_result_document
from runtime import (
    DataContext, applied_edit, assert_optimizer_is_head_only, feature_probe,
    hook_count, loader_is_shuffled, make_loader, matched_random_mask,
    recalibrate_head, state_dict_hash,
)
from validate_results import validate_recalibration_bundle


class LabelDataset(Dataset):
    def __init__(self, x: torch.Tensor, y: torch.Tensor):
        self.x = x
        self.y = y
        self.targets = y.tolist()

    def __getitem__(self, index):
        return self.x[index], self.y[index]

    def __len__(self):
        return len(self.y)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Identity()
        self.fc = nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(self.block(x))


class TinyBatchNormClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU())
        self.fc = nn.Linear(4, 10)

    def forward(self, x):
        return self.fc(self.block(x))


def context() -> DataContext:
    x = torch.randn(30, 4)
    y = torch.tensor([0] * 6 + [1] * 12 + [2] * 12)
    dataset = LabelDataset(x, y)
    return DataContext(
        train=dataset,
        test=dataset,
        train_indices=list(range(18)),
        validation_indices=list(range(18, 21)),
        test_indices=list(range(21, 30)),
        forget_train=list(range(6)),
        forget_test=[],
        retain_train=list(range(6, 18)),
        retain_test=list(range(21, 30)),
        background=list(range(6, 12)),
        probe_train=list(range(18)),
        split_hashes={
            "retain_train": "retain", "probe_train": "probe", "test": "test"
        },
        archive_sha256=None,
    )


def config() -> dict:
    return {
        "backbone": {
            "name": "tiny", "edit_layer": "block",
            "channel_dim": 1, "feature_dim": 4,
        },
        "recalibration": {
            "batch_size": 4, "optimizer": "SGD", "learning_rate": 0.01,
            "momentum": 0.0, "weight_decay": 0.0, "epochs": 1,
        },
    }


def spec(mode: str = "none", edit_kind: str = "none") -> RunSpec:
    return RunSpec(
        experiment_name="test", stage="test", backbone="tiny",
        forget_class="airplane", seed=17, condition="test",
        edit_kind=edit_kind, recalibration_mode=mode,
    )


def test_training_loader_shuffled_and_evaluation_loader_not_shuffled():
    dataset = TensorDataset(torch.randn(8, 2), torch.arange(8))
    assert loader_is_shuffled(make_loader(dataset, list(range(8)), 2, True, 1))
    assert not loader_is_shuffled(make_loader(dataset, list(range(8)), 2, False, 1))


def test_random_subnet_size_matches_exactly_and_is_deterministic():
    first = matched_random_mask(512, 37, 7001)
    second = matched_random_mask(512, 37, 7001)
    third = matched_random_mask(512, 37, 7002)
    assert int(first.sum()) == 37
    assert torch.equal(first, second)
    assert not torch.equal(first, third)


def test_noop_edit_is_exact_and_hook_is_removed():
    model = TinyClassifier().eval()
    x = torch.randn(7, 4)
    before = model(x).detach().clone()
    assert hook_count(model) == 0
    with applied_edit(
        model, context(), config(), spec(edit_kind="noop"), torch.device("cpu")
    ) as info:
        assert info["identity_scale"] is True
        assert torch.equal(model(x), before)
        assert hook_count(model) == 1
    assert hook_count(model) == 0
    assert torch.equal(model(x), before)


def test_frozen_forget_logit_row_does_not_change_and_sees_no_forget_data():
    model = TinyClassifier()
    data = context()
    before_weight = model.fc.weight[0].detach().clone()
    before_bias = model.fc.bias[0].detach().clone()
    info = recalibrate_head(
        model, data, config(), spec("frozen_forget_logit"), torch.device("cpu")
    )
    assert info["forget_samples_seen"] == 0
    assert torch.equal(model.fc.weight[0], before_weight)
    assert torch.equal(model.fc.bias[0], before_bias)
    assert len(info["frozen_parameters"]) == 2


def test_recalibration_preserves_encoder_and_all_batch_norm_buffers():
    model = TinyBatchNormClassifier()
    encoder_before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
        if not name.startswith("fc.")
    }
    bn_before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
        if any(name.endswith(suffix) for suffix in (
            "running_mean", "running_var", "num_batches_tracked"
        ))
    }
    info = recalibrate_head(
        model, context(), config(), spec("retain_only"), torch.device("cpu")
    )
    assert info["encoder_parameters_immutable_verified"] is True
    assert info["encoder_state_immutable_verified"] is True
    assert info["batch_norm_statistics_immutable_verified"] is True
    assert info["optimizer_head_only_verified"] is True
    assert info["zero_forget_loader_verified"] is True
    assert info["hook_leakage_absent_verified"] is True
    assert info["changed_state_names"]
    assert set(info["changed_state_names"]).issubset({"fc.weight", "fc.bias"})
    for name, before in encoder_before.items():
        assert torch.equal(model.state_dict()[name], before), name
    for name, before in bn_before.items():
        assert torch.equal(model.state_dict()[name], before), name
    assert model.block[1].training is False


def test_recalibration_rejects_forget_example_in_retain_loader():
    data = context()
    data.retain_train = [0, *data.retain_train]
    with pytest.raises(RuntimeError, match="Forget-class samples entered recalibration"):
        recalibrate_head(
            TinyClassifier(), data, config(), spec("retain_only"),
            torch.device("cpu"),
        )


def test_optimizer_rejects_any_encoder_parameter():
    model = TinyBatchNormClassifier()
    optimizer = torch.optim.SGD(
        [*model.fc.parameters(), model.block[0].weight], lr=0.01
    )
    with pytest.raises(RuntimeError, match="not exactly the classifier head"):
        assert_optimizer_is_head_only(optimizer, model.fc)


def real_recalibration_payload() -> dict:
    model = TinyBatchNormClassifier()
    info = recalibrate_head(
        model, context(), config(), spec("retain_only"), torch.device("cpu")
    )
    info.update({
        "instrumentation_git_commit": "test-commit",
        "checkpoint_file_sha256_before_load": "checkpoint-hash",
        "checkpoint_file_sha256_after_restoration": "checkpoint-hash",
        "hook_count_after_condition": 0,
    })
    return {
        "schema_version": 1, "status": "completed",
        "run": {
            "run_id": "tiny-recalibration", "recalibration_mode": "retain_only",
            "forget_class": "airplane",
        },
        "configuration": {}, "provenance": {}, "data_integrity": {},
        "baseline": {}, "edit": {}, "recalibration": info,
        "metrics": {
            "acc_f": 0.0, "acc_ft": 0.0, "acc_r": 0.0, "acc_rt": 0.0,
            "h_mean": 0.0, "overall_test_accuracy": 0.0,
            "per_class_test_accuracy": {}, "confusion_matrix": [],
            "forget_precision": 0.0, "forget_recall": 0.0,
            "forget_predicted_probability": {},
            "forget_logit_distribution": {}, "retain_macro_accuracy": 0.0,
            "mia": None,
        },
        "feature_probe": None, "runtime": {},
    }


def test_real_recalibration_bundle_passes_production_artifact_validator(tmp_path):
    payload = real_recalibration_payload()
    path = tmp_path / "tiny-recalibration.json"
    atomic_write_result_document(path, payload)
    report = validate_recalibration_bundle(path, "tiny-recalibration")
    assert report["complete"] is True
    assert report["status"] == "complete"


def test_schema_rejects_missing_recalibration_encoder_hash():
    payload = real_recalibration_payload()
    del payload["recalibration"]["encoder_parameters_before_sha256"]
    with pytest.raises(ValueError, match="missing fields"):
        validate_result_document(payload, "tiny-recalibration")


def test_schema_rejects_mutated_batch_norm_buffer_hash():
    payload = real_recalibration_payload()
    module = next(iter(payload["recalibration"]["batch_norm_module_hashes_after"]))
    payload["recalibration"]["batch_norm_module_hashes_after"][module][
        "running_mean"
    ] = "mutated"
    with pytest.raises(ValueError, match="Per-module BatchNorm hashes differ"):
        validate_result_document(payload, "tiny-recalibration")


def test_state_hash_restoration_is_stable():
    model = TinyClassifier()
    baseline = {key: value.detach().clone() for key, value in model.state_dict().items()}
    first = state_dict_hash(model)
    with torch.no_grad():
        model.fc.weight.add_(1)
    assert state_dict_hash(model) != first
    model.load_state_dict(baseline)
    assert state_dict_hash(model) == first


def test_feature_probe_uses_fixed_train_and_disjoint_test_splits():
    x = torch.randn(60, 4)
    y = torch.tensor(list(range(10)) * 6)
    dataset = LabelDataset(x, y)
    data = DataContext(
        train=dataset, test=dataset,
        train_indices=list(range(40)), validation_indices=list(range(40, 50)),
        test_indices=list(range(40, 60)),
        forget_train=[i for i in range(40) if y[i] == 0],
        forget_test=[i for i in range(40, 60) if y[i] == 0],
        retain_train=[i for i in range(40) if y[i] != 0],
        retain_test=[i for i in range(40, 60) if y[i] != 0],
        background=[i for i in range(40) if y[i] == 1],
        probe_train=list(range(30)),
        split_hashes={
            "retain_train": "retain", "probe_train": "probe", "test": "test"
        },
        archive_sha256=None,
    )
    probe_config = config()
    probe_config["evaluation"] = {
        "feature_probe": True, "batch_size": 8, "probe_epochs": 1,
        "probe_learning_rate": 0.01, "binary_probe": True,
    }
    result = feature_probe(
        TinyClassifier(), data, probe_config, spec(), torch.device("cpu")
    )
    assert result is not None
    assert result["encoder_frozen"] is True
    assert result["train_indices_sha256"] == "probe"
    assert result["test_indices_sha256"] == "test"
    assert len(result["confusion_matrix"]) == 10
