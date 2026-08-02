"""Per-example prediction capture and publication metrics."""

from __future__ import annotations

from typing import Any

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, bins: int = 15
) -> float:
    confidence = probabilities.max(axis=1)
    predicted = probabilities.argmax(axis=1)
    correct = predicted == labels
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = (confidence > lower) & (confidence <= upper)
        if index == 0:
            mask |= confidence == 0.0
        if mask.any():
            value += float(mask.mean()) * abs(
                float(correct[mask].mean()) - float(confidence[mask].mean())
            )
    return value


def group_metrics(logits: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict[str, Any]:
    if not len(labels):
        return {key: None for key in (
            "count", "accuracy", "cross_entropy", "ece", "brier",
            "predictive_entropy", "mean_confidence",
        )}
    probabilities = softmax(logits)
    rows = np.arange(len(labels))
    true_probability = np.clip(probabilities[rows, labels], 1e-12, 1.0)
    one_hot = np.eye(probabilities.shape[1], dtype=np.float64)[labels]
    entropy = -(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))).sum(1)
    return {
        "count": int(len(labels)),
        "accuracy": float(np.mean(probabilities.argmax(1) == labels)),
        "cross_entropy": float(np.mean(-np.log(true_probability))),
        "ece": expected_calibration_error(probabilities, labels, bins),
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "predictive_entropy": float(np.mean(entropy)),
        "mean_confidence": float(np.mean(probabilities.max(axis=1))),
    }


def summarize_predictions(
    captured: dict[str, dict[str, np.ndarray]], forget_class_id: int, bins: int = 15
) -> dict[str, Any]:
    output: dict[str, Any] = {"calibration_bins": bins, "splits": {}}
    for split_name, arrays in captured.items():
        labels = arrays["labels"]
        forget = labels == forget_class_id
        retain = ~forget
        split_metrics = {
            "overall": group_metrics(arrays["logits"], labels, bins),
            "forget": group_metrics(arrays["logits"][forget], labels[forget], bins),
            "retain": group_metrics(arrays["logits"][retain], labels[retain], bins),
        }
        output["splits"][split_name] = split_metrics
    test = output["splits"]["test"]
    forget_accuracy = test["forget"]["accuracy"]
    retain_accuracy = test["retain"]["accuracy"]
    forget_success = None if forget_accuracy is None else 1.0 - forget_accuracy
    denominator = None if forget_success is None else forget_success + retain_accuracy
    h_mean = (
        None if denominator is None or denominator <= 0
        else 2.0 * forget_success * retain_accuracy / denominator
    )
    output.update({
        "acc_ft": forget_accuracy,
        "acc_rt": retain_accuracy,
        "forget_success": forget_success,
        "h_mean": h_mean,
        "overall_test_accuracy": test["overall"]["accuracy"],
    })
    train = output["splits"]["train"]
    output["acc_f"] = train["forget"]["accuracy"]
    output["acc_r"] = train["retain"]["accuracy"]
    return output


def effect_values(
    baseline: float, cse_only: float, recalibration_only: float, combined: float
) -> dict[str, float]:
    c_minus_a = recalibration_only - baseline
    b_minus_a = cse_only - baseline
    d_minus_c = combined - recalibration_only
    return {
        "recalibration_effect_after_cse_D_minus_B": combined - cse_only,
        "cse_effect_after_recalibration_D_minus_C": d_minus_c,
        "pure_recalibration_effect_C_minus_A": c_minus_a,
        "pure_cse_effect_B_minus_A": b_minus_a,
        "interaction_D_minus_C_minus_B_minus_A": d_minus_c - b_minus_a,
    }
