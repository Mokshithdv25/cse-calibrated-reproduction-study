from __future__ import annotations

from dataclasses import replace

import torch
from torch import nn
from torch.utils.data import Dataset, TensorDataset

from common import RunSpec
from runtime import (
    DataContext, applied_edit, feature_probe, hook_count, loader_is_shuffled,
    make_loader, matched_random_mask, recalibrate_head, state_dict_hash,
)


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
