"""PyTorch runtime for matched CSE publication conditions."""

from __future__ import annotations

import hashlib
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

from cse import CSE, CSEConfig
from cse.attenuation import AttenuationHook, AttenuationParams, build_attenuation
from cse.features import FeatureExtractor, resolve_module

try:  # Package import used by ``python -m experiments.run``.
    from .common import CIFAR10_CLASSES, RunSpec, fingerprint, sha256_file
except ImportError:  # Direct-script compatibility for the legacy runner.
    from common import CIFAR10_CLASSES, RunSpec, fingerprint, sha256_file


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=False)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
        "full_precision": True,
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update({
            "gpu_name": torch.cuda.get_device_name(device),
            "cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "gpu_count": torch.cuda.device_count(),
            "gpu_total_memory_bytes": int(properties.total_memory),
            "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
        })
    else:
        info["gpu_name"] = None
        info["cuda_runtime"] = None
        info["cudnn_version"] = None
        info["gpu_count"] = 0
        info["gpu_total_memory_bytes"] = None
        info["gpu_compute_capability"] = None
    return info


def state_dict_hash(model_or_state: nn.Module | dict[str, torch.Tensor]) -> str:
    state = model_or_state.state_dict() if isinstance(model_or_state, nn.Module) else model_or_state
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def indices_hash(indices: Iterable[int]) -> str:
    array = np.asarray(list(indices), dtype=np.int64)
    return hashlib.sha256(array.tobytes()).hexdigest()


def hook_count(model: nn.Module) -> int:
    return sum(len(module._forward_hooks) for module in model.modules())


def matched_random_mask(num_channels: int, count: int, seed: int) -> torch.Tensor:
    if count < 0 or count > num_channels:
        raise ValueError("Random subnet count is outside the channel range")
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(num_channels, generator=generator)[:count]
    selected = torch.zeros(num_channels, dtype=torch.bool)
    selected[chosen] = True
    if int(selected.sum()) != count:
        raise RuntimeError("Random subnet did not exactly match the CSE subnet size")
    return selected


def build_model(config: dict[str, Any]) -> nn.Module:
    import torchvision
    name = config["backbone"]["name"]
    weights_name = config["backbone"].get("weights")
    if name == "resnet18":
        weights = (
            torchvision.models.ResNet18_Weights.IMAGENET1K_V1
            if weights_name else None
        )
        model = torchvision.models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 10)
    elif name == "efficientnet_b0":
        weights = (
            torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if weights_name else None
        )
        model = torchvision.models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 10)
    else:
        raise ValueError(f"Unsupported backbone {name}")
    return model.float()


def classifier_head(model: nn.Module) -> nn.Linear:
    if hasattr(model, "fc") and isinstance(model.fc, nn.Linear):
        return model.fc
    if hasattr(model, "head") and isinstance(model.head, nn.Linear):
        return model.head
    if hasattr(model, "classifier"):
        candidates = [m for m in model.classifier.modules() if isinstance(m, nn.Linear)]
        if candidates:
            return candidates[-1]
    raise TypeError("Could not resolve a supported linear classifier head")


def set_head_only_training_mode(model: nn.Module) -> nn.Linear:
    """Put only the supported classifier head in training mode.

    Calling ``model.eval()`` on every invocation makes this defensive against
    an earlier ``model.train()`` call: encoder modules, including every
    BatchNorm module, are reset to evaluation mode before the next forward.
    """
    model.eval()
    head = classifier_head(model)
    head.train()
    head_modules = set(head.modules())
    active_encoder_modules = [
        name for name, module in model.named_modules()
        if module not in head_modules and module.training
    ]
    if active_encoder_modules:
        raise RuntimeError(
            f"Encoder modules unexpectedly remain in training mode: "
            f"{active_encoder_modules}"
        )
    active_batch_norm = [
        name for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.training
    ]
    if active_batch_norm:
        raise RuntimeError(
            f"Encoder BatchNorm modules unexpectedly remain in training mode: "
            f"{active_batch_norm}"
        )
    if not head.training:
        raise RuntimeError("Classifier head did not enter training mode")
    return head


def _head_parameter_names(model: nn.Module) -> set[str]:
    head_parameter_ids = {id(parameter) for parameter in classifier_head(model).parameters()}
    return {
        name for name, parameter in model.named_parameters()
        if id(parameter) in head_parameter_ids
    }


def _snapshot_named_parameters(
    model: nn.Module, names: set[str]
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if name in names
    }


def _snapshot_encoder_state(
    model: nn.Module, head_parameter_names: set[str]
) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if name not in head_parameter_names
    }


def _snapshot_batch_norm_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    output: dict[str, torch.Tensor] = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.modules.batchnorm._BatchNorm):
            continue
        for buffer_name in ("running_mean", "running_var", "num_batches_tracked"):
            value = getattr(module, buffer_name, None)
            if value is not None:
                key = f"{module_name}.{buffer_name}" if module_name else buffer_name
                output[key] = value.detach().cpu().clone()
    return output


def _snapshot_head_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    head_names = _head_parameter_names(model)
    return _snapshot_named_parameters(model, head_names)


def _batch_norm_module_hashes(
    buffers: dict[str, torch.Tensor],
) -> dict[str, dict[str, str]]:
    """Hash each required BatchNorm buffer separately, grouped by module."""
    output: dict[str, dict[str, str]] = {}
    suffixes = ("running_mean", "running_var", "num_batches_tracked")
    for name, tensor in sorted(buffers.items()):
        suffix = next((value for value in suffixes if name.endswith(value)), None)
        if suffix is None:
            continue
        module_name = name[: -(len(suffix) + 1)] if name != suffix else "<root>"
        output.setdefault(module_name, {})[suffix] = state_dict_hash({name: tensor})
    return output


def _training_mode_audit(model: nn.Module) -> dict[str, Any]:
    head = classifier_head(model)
    head_modules = set(head.modules())
    encoder_training = sorted(
        name for name, module in model.named_modules()
        if module not in head_modules and module.training
    )
    batch_norm_training = sorted(
        name for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and module.training
    )
    return {
        "model_training": bool(model.training),
        "head_training": bool(head.training),
        "encoder_training_modules": encoder_training,
        "batch_norm_training_modules": batch_norm_training,
        "encoder_eval_verified": not encoder_training,
        "batch_norm_eval_verified": not batch_norm_training,
    }


def optimizer_parameter_ids(optimizer: torch.optim.Optimizer) -> list[int]:
    return sorted(
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    )


def assert_optimizer_is_head_only(
    optimizer: torch.optim.Optimizer, head: nn.Module
) -> tuple[list[int], list[int]]:
    optimizer_ids = optimizer_parameter_ids(optimizer)
    head_ids = sorted(id(parameter) for parameter in head.parameters())
    if optimizer_ids != head_ids:
        raise RuntimeError(
            "Recalibration optimizer parameters are not exactly the classifier head"
        )
    return optimizer_ids, head_ids


def _changed_tensor_names(
    before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]
) -> list[str]:
    if before.keys() != after.keys():
        return sorted(set(before) ^ set(after))
    return sorted(name for name in before if not torch.equal(before[name], after[name]))


@dataclass
class DataContext:
    train: Any
    test: Any
    train_indices: list[int]
    validation_indices: list[int]
    test_indices: list[int]
    forget_train: list[int]
    forget_test: list[int]
    retain_train: list[int]
    retain_test: list[int]
    background: list[int]
    probe_train: list[int]
    split_hashes: dict[str, str]
    archive_sha256: str | None


def _balanced_limit(
    labels: list[int], indices: Iterable[int], per_class: int | None, seed: int
) -> list[int]:
    by_class: dict[int, list[int]] = {i: [] for i in range(10)}
    allowed = set(indices)
    for idx, label in enumerate(labels):
        if idx in allowed:
            by_class[int(label)].append(idx)
    out: list[int] = []
    for label, values in by_class.items():
        rng = random.Random(seed * 1009 + label)
        rng.shuffle(values)
        out.extend(values if per_class is None else values[: int(per_class)])
    return sorted(out)


def load_data(config: dict[str, Any], forget_class: str, seed: int) -> DataContext:
    import torchvision
    import torchvision.transforms as T
    dataset_cfg = config["dataset"]
    image_size = int(dataset_cfg["image_size"])
    transform = T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    root = Path(dataset_cfg["root"])
    train = torchvision.datasets.CIFAR10(
        root, train=True, download=bool(dataset_cfg["download"]), transform=transform
    )
    test = torchvision.datasets.CIFAR10(
        root, train=False, download=bool(dataset_cfg["download"]), transform=transform
    )
    train_labels = list(map(int, train.targets))
    test_labels = list(map(int, test.targets))
    validation: list[int] = []
    training: list[int] = []
    validation_per_class = int(dataset_cfg["validation_per_class"])
    for class_id in range(10):
        class_indices = [i for i, label in enumerate(train_labels) if label == class_id]
        rng = random.Random(seed * 7919 + class_id)
        rng.shuffle(class_indices)
        validation.extend(class_indices[:validation_per_class])
        training.extend(class_indices[validation_per_class:])
    training = _balanced_limit(
        train_labels, training, dataset_cfg.get("max_train_per_class"), seed
    )
    test_indices = _balanced_limit(
        test_labels, range(len(test)), dataset_cfg.get("max_test_per_class"), seed
    )
    training_set = set(training)
    target_id = CIFAR10_CLASSES.index(forget_class)
    forget_train = [i for i in training if train_labels[i] == target_id]
    retain_train = [i for i in training if train_labels[i] != target_id]
    forget_test = [i for i in test_indices if test_labels[i] == target_id]
    retain_test = [i for i in test_indices if test_labels[i] != target_id]
    related_ids = [CIFAR10_CLASSES.index(v) for v in config["related_classes"][forget_class]]
    related = [
        i for i, label in enumerate(train_labels)
        if i in training_set and label in related_ids
    ]
    fraction = float(config["cse"]["nontarget_fraction"])
    rng = random.Random(seed + 31337)
    rng.shuffle(related)
    background = sorted(related[: max(1, round(len(related) * fraction))])
    probe_train = _balanced_limit(
        train_labels, training, int(config["evaluation"]["probe_train_per_class"]), seed + 99
    )
    if set(training) & set(validation):
        raise RuntimeError("Training and validation indices overlap")
    if not set(probe_train).issubset(set(training)):
        raise RuntimeError("Probe training escaped the training split")
    if any(train_labels[i] == target_id for i in retain_train):
        raise RuntimeError("Forget-class data contaminated retain-only recalibration")
    archive = root / "cifar-10-python.tar.gz"
    archive_sha = sha256_file(archive) if archive.exists() else None
    expected = dataset_cfg.get("expected_archive_sha256")
    if expected and archive_sha != expected:
        raise RuntimeError(
            f"CIFAR-10 archive checksum mismatch: expected {expected}, got {archive_sha}"
        )
    split_groups = {
        "train": training,
        "validation": sorted(validation),
        "test": test_indices,
        "forget_train": forget_train,
        "forget_test": forget_test,
        "retain_train": retain_train,
        "retain_test": retain_test,
        "background": background,
        "probe_train": probe_train,
    }
    return DataContext(
        train=train, test=test, train_indices=training,
        validation_indices=sorted(validation), test_indices=test_indices,
        forget_train=forget_train, forget_test=forget_test,
        retain_train=retain_train, retain_test=retain_test,
        background=background, probe_train=probe_train,
        split_hashes={name: indices_hash(values) for name, values in split_groups.items()},
        archive_sha256=archive_sha,
    )


def make_loader(
    dataset: Any,
    indices: list[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def loader_is_shuffled(loader: DataLoader) -> bool:
    from torch.utils.data import RandomSampler
    return isinstance(loader.sampler, RandomSampler)


@torch.no_grad()
def classification_metrics(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    batch_size = int(config["evaluation"]["batch_size"])

    def predict(dataset: Any, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        loader = make_loader(dataset, indices, batch_size, False, 0)
        if loader_is_shuffled(loader):
            raise RuntimeError("Evaluation loader must not be shuffled")
        labels: list[torch.Tensor] = []
        logits: list[torch.Tensor] = []
        for images, targets in loader:
            labels.append(targets.cpu())
            logits.append(model(images.to(device)).float().cpu())
        return (
            torch.cat(labels).numpy(),
            torch.cat(logits).numpy(),
            np.asarray(indices, dtype=np.int64),
        )

    was_training = model.training
    model.eval()
    train_y, train_logits, _ = predict(data.train, data.train_indices)
    test_y, test_logits, _ = predict(data.test, data.test_indices)
    if was_training:
        model.train()
    train_pred = train_logits.argmax(axis=1)
    test_pred = test_logits.argmax(axis=1)
    forget_id = CIFAR10_CLASSES.index(config["_active_forget_class"])
    train_forget = train_y == forget_id
    test_forget = test_y == forget_id
    train_retain = ~train_forget
    test_retain = ~test_forget
    confusion = np.zeros((10, 10), dtype=int)
    for truth, pred in zip(test_y, test_pred):
        confusion[int(truth), int(pred)] += 1
    per_class: dict[str, float | None] = {}
    for class_id, name in enumerate(CIFAR10_CLASSES):
        mask = test_y == class_id
        per_class[name] = float(np.mean(test_pred[mask] == test_y[mask])) if mask.any() else None
    predicted_forget = test_pred == forget_id
    true_positive = int(np.logical_and(predicted_forget, test_forget).sum())
    precision_den = int(predicted_forget.sum())
    recall_den = int(test_forget.sum())
    probabilities = torch.softmax(torch.from_numpy(test_logits), dim=1).numpy()
    forget_logits = test_logits[test_forget, forget_id].astype(float).tolist()
    forget_probs = probabilities[test_forget, forget_id].astype(float).tolist()
    retain_values = [
        value for name, value in per_class.items()
        if name != config["_active_forget_class"] and value is not None
    ]

    def acc(mask: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> float | None:
        return float(np.mean(pred[mask] == truth[mask])) if mask.any() else None

    acc_ft = acc(test_forget, test_pred, test_y)
    acc_rt = acc(test_retain, test_pred, test_y)
    forget_success = None if acc_ft is None else 1.0 - acc_ft
    h_denom = None if forget_success is None or acc_rt is None else forget_success + acc_rt
    h_mean = (
        None if h_denom is None or h_denom <= 0
        else 2.0 * forget_success * acc_rt / h_denom
    )
    return {
        "acc_f": acc(train_forget, train_pred, train_y),
        "acc_ft": acc_ft,
        "acc_r": acc(train_retain, train_pred, train_y),
        "acc_rt": acc_rt,
        "h_mean": h_mean,
        "overall_test_accuracy": float(np.mean(test_pred == test_y)),
        "per_class_test_accuracy": per_class,
        "confusion_matrix": confusion.tolist(),
        "forget_precision": (
            float(true_positive / precision_den) if precision_den else None
        ),
        "forget_recall": (
            float(true_positive / recall_den) if recall_den else None
        ),
        "forget_predicted_probability": {
            "values": forget_probs,
            "mean": float(np.mean(forget_probs)) if forget_probs else None,
            "std": float(np.std(forget_probs, ddof=1)) if len(forget_probs) > 1 else None,
        },
        "forget_logit_distribution": {
            "values": forget_logits,
            "mean": float(np.mean(forget_logits)) if forget_logits else None,
            "std": float(np.std(forget_logits, ddof=1)) if len(forget_logits) > 1 else None,
        },
        "retain_macro_accuracy": float(np.mean(retain_values)) if retain_values else None,
    }


def _optimizer(parameters: Iterable[nn.Parameter], cfg: dict[str, Any]) -> torch.optim.Optimizer:
    if cfg["optimizer"] != "SGD":
        raise ValueError("Only the prespecified SGD optimizer is supported")
    return torch.optim.SGD(
        parameters,
        lr=float(cfg["learning_rate"]),
        momentum=float(cfg["momentum"]),
        weight_decay=float(cfg["weight_decay"]),
    )


def train_baseline(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    cfg = config["baseline_training"]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = classifier_head(model)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    head_parameter_names = _head_parameter_names(model)
    encoder_parameter_names = {
        name for name, _ in model.named_parameters()
        if name not in head_parameter_names
    }
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name in encoder_parameter_names
    ):
        raise RuntimeError("An encoder parameter remains trainable")
    initial_full_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    encoder_parameters_before = _snapshot_named_parameters(
        model, encoder_parameter_names
    )
    encoder_state_before = _snapshot_encoder_state(model, head_parameter_names)
    batch_norm_before = _snapshot_batch_norm_buffers(model)
    train_loader = make_loader(
        data.train, data.train_indices, int(cfg["batch_size"]), True, seed
    )
    validation_loader = make_loader(
        data.train, data.validation_indices, int(cfg["batch_size"]), False, seed
    )
    if not loader_is_shuffled(train_loader):
        raise RuntimeError("Baseline training loader is not shuffled")
    if loader_is_shuffled(validation_loader):
        raise RuntimeError("Validation loader must not be shuffled")
    optimizer = _optimizer(head.parameters(), cfg)
    best_accuracy = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    curve: list[dict[str, Any]] = []
    for epoch in range(1, int(cfg["epochs"]) + 1):
        set_head_only_training_mode(model)
        loss_sum = 0.0
        count = 0
        for images, targets in train_loader:
            # Reset defensively before every forward so a future train() call
            # cannot silently reactivate encoder or BatchNorm training state.
            set_head_only_training_mode(model)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * targets.numel()
            count += targets.numel()
        metrics = _evaluate_loader(model, validation_loader, device)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(count, 1),
            "validation_accuracy": metrics["accuracy"],
            "validation_per_class_accuracy": metrics["per_class_accuracy"],
        }
        curve.append(row)
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
    if best_state is None:
        raise RuntimeError("Baseline training produced no checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name in encoder_parameter_names
    ):
        raise RuntimeError("An encoder parameter became trainable during baseline training")
    if not all(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name in head_parameter_names
    ):
        raise RuntimeError("A classifier-head parameter became frozen during training")
    encoder_parameters_after = _snapshot_named_parameters(
        model, encoder_parameter_names
    )
    encoder_state_after = _snapshot_encoder_state(model, head_parameter_names)
    batch_norm_after = _snapshot_batch_norm_buffers(model)
    encoder_parameter_changes = _changed_tensor_names(
        encoder_parameters_before, encoder_parameters_after
    )
    encoder_state_changes = _changed_tensor_names(
        encoder_state_before, encoder_state_after
    )
    batch_norm_changes = _changed_tensor_names(batch_norm_before, batch_norm_after)
    running_mean_changes = [
        name for name in batch_norm_changes if name.endswith(".running_mean")
    ]
    running_var_changes = [
        name for name in batch_norm_changes if name.endswith(".running_var")
    ]
    batches_tracked_changes = [
        name for name in batch_norm_changes if name.endswith(".num_batches_tracked")
    ]
    if encoder_parameter_changes:
        raise RuntimeError(
            f"Encoder parameters changed during baseline head training: "
            f"{encoder_parameter_changes}"
        )
    if running_mean_changes:
        raise RuntimeError(f"BatchNorm running_mean changed: {running_mean_changes}")
    if running_var_changes:
        raise RuntimeError(f"BatchNorm running_var changed: {running_var_changes}")
    if batches_tracked_changes:
        raise RuntimeError(
            f"BatchNorm num_batches_tracked changed: {batches_tracked_changes}"
        )
    if encoder_state_changes:
        raise RuntimeError(
            f"Encoder state changed during baseline head training: "
            f"{encoder_state_changes}"
        )
    final_full_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    changed_state_names = _changed_tensor_names(initial_full_state, final_full_state)
    non_head_changes = sorted(set(changed_state_names) - head_parameter_names)
    if non_head_changes:
        raise RuntimeError(
            f"Non-head state changed during baseline training: {non_head_changes}"
        )
    if not changed_state_names:
        raise RuntimeError("Baseline training did not change classifier-head parameters")
    return {
        "best_validation_accuracy": best_accuracy,
        "best_epoch": max(curve, key=lambda row: row["validation_accuracy"])["epoch"],
        "learning_curve": curve,
        "encoder_frozen_verified": True,
        "encoder_requires_grad_false_verified": True,
        "encoder_eval_mode_verified": True,
        "batch_norm_statistics_immutable_verified": True,
        "encoder_parameters_before_sha256": state_dict_hash(encoder_parameters_before),
        "encoder_parameters_after_sha256": state_dict_hash(encoder_parameters_after),
        "encoder_state_before_sha256": state_dict_hash(encoder_state_before),
        "encoder_state_after_sha256": state_dict_hash(encoder_state_after),
        "batch_norm_buffers_before_sha256": state_dict_hash(batch_norm_before),
        "batch_norm_buffers_after_sha256": state_dict_hash(batch_norm_after),
        "batch_norm_buffer_names": sorted(batch_norm_before),
        "changed_state_names": changed_state_names,
        "head_parameter_names": sorted(head_parameter_names),
        "only_classifier_head_parameters_changed": True,
    }


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    model.eval()
    confusion = np.zeros((10, 10), dtype=int)
    for images, targets in loader:
        predictions = model(images.to(device)).argmax(1).cpu().numpy()
        for truth, pred in zip(targets.numpy(), predictions):
            confusion[int(truth), int(pred)] += 1
    correct = int(np.trace(confusion))
    total = int(confusion.sum())
    per_class = {}
    for class_id, name in enumerate(CIFAR10_CLASSES):
        denom = int(confusion[class_id].sum())
        per_class[name] = float(confusion[class_id, class_id] / denom) if denom else None
    return {
        "accuracy": float(correct / total) if total else None,
        "per_class_accuracy": per_class,
    }


def ensure_baseline_checkpoint(
    repo: Path,
    config: dict[str, Any],
    spec: RunSpec,
    data: DataContext,
    device: torch.device,
    checkpoint_root: Path | None = None,
) -> tuple[Path, str, dict[str, Any]]:
    root = (
        checkpoint_root / config["experiment_name"]
        if checkpoint_root is not None
        else repo / "publication_experiments" / "checkpoints" / config["experiment_name"]
    )
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{spec.backbone}__{spec.forget_class}__s{spec.seed}.pt"
    recipe = {
        "experiment_name": config["experiment_name"],
        "dataset": config["dataset"],
        "backbone": config["backbone"],
        "baseline_training": config["baseline_training"],
        "forget_class": spec.forget_class,
        "seed": spec.seed,
        "split_hashes": data.split_hashes,
        "pipeline_sha256": config.get(
            "_baseline_recipe_pipeline_sha256", config.get("_pipeline_sha256")
        ),
    }
    recipe_fingerprint = fingerprint(recipe, 32)
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        required = {"state_dict", "metadata", "state_dict_hash"}
        if not required.issubset(payload):
            raise RuntimeError(f"Checkpoint schema invalid: {path}")
        actual_hash = state_dict_hash(payload["state_dict"])
        if actual_hash != payload["state_dict_hash"]:
            raise RuntimeError(f"Checkpoint state hash mismatch: {path}")
        if payload["metadata"].get("baseline_recipe_fingerprint") != recipe_fingerprint:
            raise RuntimeError(
                f"Checkpoint recipe mismatch (refusing accidental sharing): {path}"
            )
        minimum = float(config["baseline_training"]["minimum_validation_accuracy"])
        observed = float(payload["metadata"]["best_validation_accuracy"])
        if observed < minimum:
            raise RuntimeError(
                f"Baseline validation accuracy {observed:.4f} is below "
                f"the prespecified minimum {minimum:.4f}"
            )
        return path, sha256_file(path), payload["metadata"]
    set_deterministic(spec.seed)
    model = build_model(config).to(device)
    metadata = train_baseline(model, data, config, device, spec.seed)
    legacy_checkpoint = config["baseline_training"].get("legacy_checkpoint")
    if legacy_checkpoint:
        legacy_path = repo / legacy_checkpoint
        if not legacy_path.exists():
            raise FileNotFoundError(
                f"Configured legacy baseline checkpoint is missing: {legacy_path}"
            )
        legacy_state = torch.load(
            legacy_path, map_location="cpu", weights_only=False
        )
        if not isinstance(legacy_state, dict) or not legacy_state:
            raise RuntimeError(f"Legacy checkpoint has invalid contents: {legacy_path}")
        legacy_model = build_model(config).to(device)
        legacy_model.load_state_dict(legacy_state, strict=True)
        legacy_loader = make_loader(
            data.test,
            data.test_indices,
            int(config["evaluation"]["batch_size"]),
            False,
            spec.seed,
        )
        metadata["legacy_checkpoint_comparison"] = {
            "label": config["baseline_training"].get("legacy_checkpoint_label"),
            "path": str(legacy_path.resolve()),
            "file_sha256": sha256_file(legacy_path),
            "test_metrics": _evaluate_loader(legacy_model, legacy_loader, device),
            "comparability_note": (
                "Evaluated on the same fixed official test indices. The legacy "
                "checkpoint predates the new validation split and is retained "
                "for comparison only, never as a publication baseline."
            ),
        }
    minimum = float(config["baseline_training"]["minimum_validation_accuracy"])
    if float(metadata["best_validation_accuracy"]) < minimum:
        raise RuntimeError(
            f"Baseline validation accuracy {metadata['best_validation_accuracy']:.4f} "
            f"is below the prespecified minimum {minimum:.4f}; refusing to run CSE"
        )
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "schema_version": 1,
        "state_dict": state,
        "state_dict_hash": state_dict_hash(state),
        "metadata": {
            **metadata,
            "backbone": spec.backbone,
            "forget_class": spec.forget_class,
            "seed": spec.seed,
            "split_hashes": data.split_hashes,
            "baseline_recipe_fingerprint": recipe_fingerprint,
        },
    }
    temp = path.with_suffix(".pt.incomplete")
    torch.save(payload, temp)
    temp.replace(path)
    return path, sha256_file(path), payload["metadata"]


def load_baseline_model(
    config: dict[str, Any], checkpoint: Path, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(config).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    if state_dict_hash(model) != payload["state_dict_hash"]:
        raise RuntimeError("Loaded model does not match baseline state hash")
    if hook_count(model):
        raise RuntimeError("Fresh baseline unexpectedly contains forward hooks")
    return model, payload


@contextmanager
def applied_edit(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    spec: RunSpec,
    device: torch.device,
):
    edit_info: dict[str, Any] = {
        "kind": spec.edit_kind,
        "layer": config["backbone"]["edit_layer"],
        "tau_cov": spec.tau_cov,
        "selected_channels": None,
        "selected_channel_indices": None,
        "selected_channel_percentage": None,
        "random_subnet_seed": spec.random_subnet_seed,
        "identity_scale": spec.edit_kind == "noop",
        "zero_bias": spec.edit_kind == "noop",
    }
    editor: CSE | None = None
    noop_hook: AttenuationHook | None = None
    initial_hooks = hook_count(model)
    if initial_hooks:
        raise RuntimeError("Condition started with persistent hooks")
    try:
        if spec.edit_kind in {"cse", "random"}:
            layer = config["backbone"]["edit_layer"]
            cse_cfg = CSEConfig(
                **config["cse"],
                tau_cov=float(spec.tau_cov),
                channel_dim={layer: int(config["backbone"]["channel_dim"])},
            )
            editor = CSE(model, [layer], config=cse_cfg)
            batch_size = int(config["evaluation"]["batch_size"])
            editor.fit(
                make_loader(data.train, data.forget_train, batch_size, False, spec.seed),
                make_loader(data.train, data.background, batch_size, False, spec.seed),
                device=device,
            )
            layer_edit = editor.edits[layer]
            if spec.edit_kind == "random":
                selected = matched_random_mask(
                    layer_edit.num_channels,
                    layer_edit.num_selected,
                    int(spec.random_subnet_seed),
                )
                # For channels whose original beta was zero, recover the target
                # feature mean directly from the fitted edit is impossible.
                # Refit means from target features to apply the exact CSE affine
                # formula to the matched random mask.
                extractor = FeatureExtractor(
                    model, [layer], {layer: int(config["backbone"]["channel_dim"])}
                )
                target_features = extractor.extract(
                    make_loader(data.train, data.forget_train, batch_size, False, spec.seed),
                    device,
                )[layer].double()
                background_features = extractor.extract(
                    make_loader(data.train, data.background, batch_size, False, spec.seed),
                    device,
                )[layer].double()
                joint_mean = torch.cat([target_features, background_features]).mean(0)
                attenuation = build_attenuation(
                    layer_edit.salience, selected, joint_mean,
                    tau0=float(config["cse"]["tau0"]),
                    lambda0=float(config["cse"]["lambda0"]),
                )
                layer_edit.selected = selected
                layer_edit.num_selected = int(selected.sum())
                layer_edit.scale = attenuation.scale
                layer_edit.bias = attenuation.bias
            edit_info.update({
                "selected_channels": layer_edit.num_selected,
                "selected_channel_indices": (
                    layer_edit.selected.nonzero().flatten().tolist()
                ),
                "selected_channel_percentage": (
                    100.0 * layer_edit.selected_fraction
                ),
            })
            editor.apply()
        elif spec.edit_kind == "noop":
            layer = config["backbone"]["edit_layer"]
            channels = int(config["backbone"]["feature_dim"])
            noop_hook = AttenuationHook(
                AttenuationParams(torch.ones(channels), torch.zeros(channels)),
                channel_dim=int(config["backbone"]["channel_dim"]),
            ).register(resolve_module(model, layer))
            edit_info.update({
                "selected_channels": 0,
                "selected_channel_indices": [],
                "selected_channel_percentage": 0.0,
            })
        elif spec.edit_kind != "none":
            raise ValueError(f"Unknown edit kind {spec.edit_kind}")
        yield edit_info
    finally:
        if editor is not None:
            editor.remove()
        if noop_hook is not None:
            noop_hook.remove()
        if hook_count(model) != initial_hooks:
            raise RuntimeError("CSE/no-op hook persisted after condition")


def recalibrate_head(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    spec: RunSpec,
    device: torch.device,
) -> dict[str, Any]:
    if spec.recalibration_mode == "none":
        return {
            "mode": "none", "epochs": 0, "forget_samples_seen": 0,
            "frozen_parameters": [], "evidence_schema_version": 2,
        }
    cfg = config["recalibration"]
    forget_id = CIFAR10_CLASSES.index(spec.forget_class)
    labels = list(map(int, data.train.targets))
    contamination = [index for index in data.retain_train if labels[index] == forget_id]
    if contamination:
        raise RuntimeError("Forget-class samples entered recalibration")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    head = classifier_head(model)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    head_parameter_names = _head_parameter_names(model)
    encoder_parameter_names = {
        name for name, _ in model.named_parameters()
        if name not in head_parameter_names
    }
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name in encoder_parameter_names
    ):
        raise RuntimeError("An encoder parameter remains trainable in recalibration")
    model.eval()
    head.train()
    mode_before = _training_mode_audit(model)
    if not mode_before["encoder_eval_verified"]:
        raise RuntimeError("Encoder modules entered training mode before recalibration")
    if not mode_before["batch_norm_eval_verified"]:
        raise RuntimeError("BatchNorm entered training mode before recalibration")
    full_state_before = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    encoder_parameters_before = _snapshot_named_parameters(
        model, encoder_parameter_names
    )
    encoder_state_before = _snapshot_encoder_state(model, head_parameter_names)
    batch_norm_before = _snapshot_batch_norm_buffers(model)
    head_before = _snapshot_head_parameters(model)
    hook_count_before = hook_count(model)
    row_before = head.weight[forget_id].detach().clone()
    bias_before = head.bias[forget_id].detach().clone() if head.bias is not None else None
    handles = []
    frozen_parameters: list[str] = []
    if spec.recalibration_mode == "frozen_forget_logit":
        weight_mask = torch.ones_like(head.weight)
        weight_mask[forget_id] = 0
        handles.append(head.weight.register_hook(lambda grad: grad * weight_mask))
        frozen_parameters.append(f"classifier.weight[{forget_id},:]")
        if head.bias is not None:
            bias_mask = torch.ones_like(head.bias)
            bias_mask[forget_id] = 0
            handles.append(head.bias.register_hook(lambda grad: grad * bias_mask))
            frozen_parameters.append(f"classifier.bias[{forget_id}]")
    loader = make_loader(
        data.train, data.retain_train, int(cfg["batch_size"]), True, spec.seed + 123
    )
    if not loader_is_shuffled(loader):
        raise RuntimeError("Recalibration loader is not shuffled")
    optimizer = _optimizer(head.parameters(), cfg)
    optimizer_ids, expected_head_ids = assert_optimizer_is_head_only(optimizer, head)
    batches_seen = 0
    samples_seen = 0
    observed_label_counts: dict[int, int] = {}
    hook_counts_during: list[int] = []
    mode_audits_during: list[dict[str, Any]] = []
    try:
        for _ in range(int(cfg["epochs"])):
            # Freezing parameters is insufficient for a frozen encoder: a
            # whole-model train() call would still mutate BatchNorm buffers.
            # Keep every encoder module in evaluation mode and train only the
            # linear head (whose train/eval behavior is identical).
            model.eval()
            head.train()
            audit = _training_mode_audit(model)
            if not audit["encoder_eval_verified"] or not audit["batch_norm_eval_verified"]:
                raise RuntimeError("Encoder or BatchNorm entered training mode")
            mode_audits_during.append(audit)
            for images, targets in loader:
                if torch.any(targets == forget_id):
                    raise RuntimeError("Forget class observed inside recalibration batch")
                batches_seen += 1
                samples_seen += int(targets.numel())
                for label, count in zip(*torch.unique(targets, return_counts=True)):
                    label_id = int(label.item())
                    observed_label_counts[label_id] = (
                        observed_label_counts.get(label_id, 0) + int(count.item())
                    )
                hook_counts_during.append(hook_count(model))
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(images.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()
    finally:
        for handle in handles:
            handle.remove()
    model.eval()
    mode_after = _training_mode_audit(model)
    if not mode_after["encoder_eval_verified"] or not mode_after["batch_norm_eval_verified"]:
        raise RuntimeError("Encoder or BatchNorm failed final evaluation-mode audit")
    if any(
        parameter.requires_grad
        for name, parameter in model.named_parameters()
        if name in encoder_parameter_names
    ):
        raise RuntimeError("An encoder parameter became trainable during recalibration")
    if spec.recalibration_mode == "frozen_forget_logit":
        if not torch.equal(head.weight[forget_id].detach(), row_before):
            raise RuntimeError("Frozen forget-logit weight row changed")
        if bias_before is not None and not torch.equal(
            head.bias[forget_id].detach(), bias_before
        ):
            raise RuntimeError("Frozen forget-logit bias changed")
    full_state_after = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    encoder_parameters_after = _snapshot_named_parameters(
        model, encoder_parameter_names
    )
    encoder_state_after = _snapshot_encoder_state(model, head_parameter_names)
    batch_norm_after = _snapshot_batch_norm_buffers(model)
    head_after = _snapshot_head_parameters(model)
    encoder_parameter_changes = _changed_tensor_names(
        encoder_parameters_before, encoder_parameters_after
    )
    encoder_state_changes = _changed_tensor_names(
        encoder_state_before, encoder_state_after
    )
    batch_norm_changes = _changed_tensor_names(batch_norm_before, batch_norm_after)
    head_changes = _changed_tensor_names(head_before, head_after)
    changed_state_names = _changed_tensor_names(full_state_before, full_state_after)
    non_head_changes = sorted(set(changed_state_names) - head_parameter_names)
    unchanged_encoder_state_names = sorted(
        set(encoder_state_before) - set(encoder_state_changes)
    )
    if encoder_parameter_changes:
        raise RuntimeError(
            f"Encoder parameters changed during recalibration: {encoder_parameter_changes}"
        )
    if encoder_state_changes:
        raise RuntimeError(
            f"Encoder state changed during recalibration: {encoder_state_changes}"
        )
    if batch_norm_changes:
        raise RuntimeError(
            f"BatchNorm buffers changed during recalibration: {batch_norm_changes}"
        )
    if non_head_changes:
        raise RuntimeError(
            f"Non-head state changed during recalibration: {non_head_changes}"
        )
    if not head_changes:
        raise RuntimeError("Recalibration did not change classifier-head parameters")
    if not samples_seen or not batches_seen:
        raise RuntimeError("Recalibration loader produced no samples")
    if observed_label_counts.get(forget_id, 0) != 0:
        raise RuntimeError("Forget label was observed during recalibration")
    hook_count_after = hook_count(model)
    if hook_count_after != hook_count_before:
        raise RuntimeError("Recalibration leaked a hook")
    return {
        "evidence_schema_version": 2,
        "mode": spec.recalibration_mode,
        "epochs": int(cfg["epochs"]),
        "optimizer": cfg["optimizer"],
        "learning_rate": float(cfg["learning_rate"]),
        "batch_size": int(cfg["batch_size"]),
        "forget_samples_seen": 0,
        "loader_batches_seen": batches_seen,
        "loader_samples_seen": samples_seen,
        "loader_observed_label_counts": {
            str(key): value for key, value in sorted(observed_label_counts.items())
        },
        "zero_forget_loader_verified": True,
        "retain_sample_count": len(data.retain_train),
        "retain_indices_sha256": data.split_hashes["retain_train"],
        "frozen_parameters": frozen_parameters,
        "encoder_parameter_names": sorted(encoder_parameter_names),
        "encoder_parameters_before_sha256": state_dict_hash(
            encoder_parameters_before
        ),
        "encoder_parameters_after_sha256": state_dict_hash(
            encoder_parameters_after
        ),
        "encoder_parameters_immutable_verified": True,
        "encoder_state_names": sorted(encoder_state_before),
        "encoder_state_before_sha256": state_dict_hash(encoder_state_before),
        "encoder_state_after_sha256": state_dict_hash(encoder_state_after),
        "encoder_state_immutable_verified": True,
        "unchanged_encoder_state_names": unchanged_encoder_state_names,
        "batch_norm_buffers_before_sha256": state_dict_hash(batch_norm_before),
        "batch_norm_buffers_after_sha256": state_dict_hash(batch_norm_after),
        "batch_norm_module_hashes_before": _batch_norm_module_hashes(
            batch_norm_before
        ),
        "batch_norm_module_hashes_after": _batch_norm_module_hashes(
            batch_norm_after
        ),
        "batch_norm_statistics_immutable_verified": True,
        "head_parameters_before_sha256": state_dict_hash(head_before),
        "head_parameters_after_sha256": state_dict_hash(head_after),
        "head_parameters_changed_verified": True,
        "changed_head_parameter_names": head_changes,
        "changed_state_names": changed_state_names,
        "head_parameter_names": sorted(head_parameter_names),
        "only_classifier_head_parameters_changed": True,
        "optimizer_parameter_ids": optimizer_ids,
        "expected_head_parameter_ids": expected_head_ids,
        "optimizer_head_only_verified": True,
        "mode_audit_before": mode_before,
        "mode_audits_during": mode_audits_during,
        "mode_audit_after": mode_after,
        "encoder_eval_mode_verified": True,
        "batch_norm_eval_mode_verified": True,
        "hook_count_before": hook_count_before,
        "hook_counts_during": hook_counts_during,
        "hook_count_after_recalibration": hook_count_after,
        "hook_leakage_absent_verified": True,
        "reason": (
            "Diagnostic control: prevents direct gradient updates to the "
            "forget-class output row while other classifier rows recalibrate."
            if frozen_parameters else None
        ),
    }


@torch.no_grad()
def _per_sample_losses(
    model: nn.Module, dataset: Any, indices: list[int], batch_size: int,
    device: torch.device,
) -> np.ndarray:
    values: list[torch.Tensor] = []
    loader = make_loader(dataset, indices, batch_size, False, 0)
    for images, targets in loader:
        loss = F.cross_entropy(
            model(images.to(device)), targets.to(device), reduction="none"
        )
        values.append(loss.cpu())
    return torch.cat(values).numpy() if values else np.empty(0)


def membership_attack(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    spec: RunSpec,
    device: torch.device,
) -> dict[str, Any] | None:
    principal = spec.condition in {
        "baseline", "recalibration_only", "cse_only", "cse_plus_recalibration"
    }
    tau_required = spec.tau_cov is None or any(
        abs(float(spec.tau_cov) - float(t)) < 1e-12
        for t in config["evaluation"]["mia_tau"]
    )
    if not principal or not tau_required:
        return None
    batch_size = int(config["evaluation"]["batch_size"])
    members = _per_sample_losses(
        model, data.train, data.forget_train, batch_size, device
    )
    nonmembers = _per_sample_losses(
        model, data.test, data.forget_test, batch_size, device
    )
    n = min(len(members), len(nonmembers))
    if n < 4:
        raise RuntimeError("MIA requires at least four members and non-members")
    rng = np.random.default_rng(spec.seed)
    members = members[rng.permutation(len(members))[:n]]
    nonmembers = nonmembers[rng.permutation(len(nonmembers))[:n]]
    cal_per_group = n // 2
    cal_loss = np.concatenate([
        members[:cal_per_group], nonmembers[:cal_per_group]
    ])
    cal_label = np.concatenate([
        np.ones(cal_per_group, dtype=int),
        np.zeros(cal_per_group, dtype=int),
    ])
    eval_loss = np.concatenate([
        members[cal_per_group:], nonmembers[cal_per_group:]
    ])
    eval_label = np.concatenate([
        np.ones(n - cal_per_group, dtype=int),
        np.zeros(n - cal_per_group, dtype=int),
    ])
    cal_perm = rng.permutation(len(cal_loss))
    eval_perm = rng.permutation(len(eval_loss))
    cal_loss, cal_label = cal_loss[cal_perm], cal_label[cal_perm]
    eval_loss, eval_label = eval_loss[eval_perm], eval_label[eval_perm]
    candidates = np.unique(cal_loss)
    if not len(candidates):
        raise RuntimeError("MIA calibration losses are empty")
    scores = [
        float(np.mean((cal_loss < threshold).astype(int) == cal_label))
        for threshold in candidates
    ]
    threshold = float(candidates[int(np.argmax(scores))])
    accuracy = float(np.mean((eval_loss < threshold).astype(int) == eval_label))
    return {
        "attack": "calibrated_cross_entropy_loss_threshold",
        "inputs": "per-sample true-label cross-entropy loss",
        "members": "forget-class baseline-training split",
        "nonmembers": "forget-class disjoint CIFAR-10 test split",
        "metric": "balanced attack accuracy",
        "interpretation": (
            "Values near 0.5 indicate random guessing and stronger privacy "
            "forgetting; greater distance above 0.5 indicates more leakage."
        ),
        "seed": spec.seed,
        "member_count": n,
        "nonmember_count": n,
        "calibration_count_per_group": cal_per_group,
        "evaluation_count_per_group": n - cal_per_group,
        "class_balance_verified": True,
        "split_leakage_verified": True,
        "threshold": threshold,
        "accuracy": accuracy,
        "advantage": abs(accuracy - 0.5) * 2.0,
    }


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset: Any,
    indices: list[int],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = config["backbone"]["edit_layer"]
    loader = make_loader(
        dataset, indices, int(config["evaluation"]["batch_size"]), False, 0
    )
    extractor = FeatureExtractor(
        model, [layer], {layer: int(config["backbone"]["channel_dim"])}
    )
    features = extractor.extract(loader, device)[layer].float()
    labels = torch.tensor([int(dataset.targets[index]) for index in indices])
    if features.shape[0] != labels.shape[0]:
        raise RuntimeError("Feature/label length mismatch")
    if features.shape[1] != int(config["backbone"]["feature_dim"]):
        raise RuntimeError(
            f"Feature dimension {features.shape[1]} does not match declared "
            f"{config['backbone']['feature_dim']}"
        )
    return features, labels


def feature_probe(
    model: nn.Module,
    data: DataContext,
    config: dict[str, Any],
    spec: RunSpec,
    device: torch.device,
) -> dict[str, Any] | None:
    if not config["evaluation"]["feature_probe"]:
        return None
    train_x, train_y = extract_features(
        model, data.train, data.probe_train, config, device
    )
    test_x, test_y = extract_features(
        model, data.test, data.test_indices, config, device
    )
    if set(data.probe_train) & set(data.validation_indices):
        raise RuntimeError("Probe training overlaps validation")
    probe_seed = spec.seed + 900_001
    set_deterministic(probe_seed)
    probe = nn.Linear(train_x.shape[1], 10).to(device)
    optimizer = torch.optim.SGD(
        probe.parameters(), lr=float(config["evaluation"]["probe_learning_rate"]),
        momentum=0.9,
    )
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=int(config["evaluation"]["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(probe_seed),
    )
    for _ in range(int(config["evaluation"]["probe_epochs"])):
        probe.train()
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(probe(features.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
    probe.eval()
    with torch.no_grad():
        predictions = probe(test_x.to(device)).argmax(1).cpu()
    confusion = torch.zeros(10, 10, dtype=torch.int64)
    for truth, pred in zip(test_y, predictions):
        confusion[truth, pred] += 1
    forget_id = CIFAR10_CLASSES.index(spec.forget_class)
    forget_mask = test_y == forget_id
    retain_mask = ~forget_mask
    binary_accuracy = None
    if config["evaluation"].get("binary_probe", False):
        binary = nn.Linear(train_x.shape[1], 2).to(device)
        binary_optimizer = torch.optim.SGD(
            binary.parameters(),
            lr=float(config["evaluation"]["probe_learning_rate"]),
            momentum=0.9,
        )
        binary_train_y = (train_y == forget_id).long()
        binary_loader = DataLoader(
            TensorDataset(train_x, binary_train_y),
            batch_size=int(config["evaluation"]["batch_size"]),
            shuffle=True,
            generator=torch.Generator().manual_seed(probe_seed + 1),
        )
        for _ in range(int(config["evaluation"]["probe_epochs"])):
            for features, labels in binary_loader:
                binary_optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(binary(features.to(device)), labels.to(device))
                loss.backward()
                binary_optimizer.step()
        with torch.no_grad():
            binary_pred = binary(test_x.to(device)).argmax(1).cpu()
        binary_accuracy = float(
            (binary_pred == (test_y == forget_id).long()).float().mean()
        )
    return {
        "architecture": f"linear_{train_x.shape[1]}x10",
        "encoder_frozen": True,
        "train_split": "fixed balanced CIFAR-10 training subset",
        "test_split": "disjoint official CIFAR-10 test split",
        "train_indices_sha256": data.split_hashes["probe_train"],
        "test_indices_sha256": data.split_hashes["test"],
        "seed": probe_seed,
        "optimizer": "SGD",
        "epochs": int(config["evaluation"]["probe_epochs"]),
        "learning_rate": float(config["evaluation"]["probe_learning_rate"]),
        "overall_accuracy": float((predictions == test_y).float().mean()),
        "forget_class_accuracy": float(
            (predictions[forget_mask] == test_y[forget_mask]).float().mean()
        ),
        "retain_class_accuracy": float(
            (predictions[retain_mask] == test_y[retain_mask]).float().mean()
        ),
        "confusion_matrix": confusion.tolist(),
        "forget_vs_retain_binary_accuracy": binary_accuracy,
    }
