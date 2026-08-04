from __future__ import annotations

import json
from pathlib import Path

import pytest

from common import (
    SCHEMA_VERSION, atomic_write_json, build_grid, load_config,
    nullify_nonfinite, validate_result_document,
)

ROOT = Path(__file__).resolve().parents[1]


def test_stage1_grid_is_unique_and_complete():
    config = load_config(ROOT / "configs" / "resnet18_stage1.yaml")
    grid = build_grid(config)
    assert len(grid) == 150
    assert len({spec.run_id for spec in grid}) == len(grid)
    conditions = {spec.condition for spec in grid}
    assert {
        "baseline", "recalibration_only", "cse_only",
        "cse_plus_recalibration", "random_subnet_only",
        "random_subnet_plus_recalibration", "noop_edit",
        "recalibration_only_frozen", "cse_plus_recalibration_frozen",
    }.issubset(conditions)


def test_null_metrics_are_not_serialized_as_nan(tmp_path):
    path = tmp_path / "result.json"
    atomic_write_json(path, {"missing": float("nan"), "infinite": float("inf")})
    payload = json.loads(path.read_text())
    assert payload == {"infinite": None, "missing": None}


def _valid_result(run_id: str = "test") -> dict:
    metrics = {
        "acc_f": 0.1, "acc_ft": 0.1, "acc_r": 0.9, "acc_rt": 0.9,
        "h_mean": 0.9, "overall_test_accuracy": 0.8,
        "per_class_test_accuracy": {}, "confusion_matrix": [],
        "forget_precision": None, "forget_recall": 0.1,
        "forget_predicted_probability": {"values": [], "mean": None},
        "forget_logit_distribution": {"values": [], "mean": None},
        "retain_macro_accuracy": 0.9, "mia": None,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "run": {"run_id": run_id, "recalibration_mode": "none"},
        "configuration": {},
        "provenance": {},
        "data_integrity": {},
        "baseline": {},
        "edit": {},
        "recalibration": {},
        "metrics": metrics,
        "feature_probe": None,
        "runtime": {},
    }


def test_fixed_result_schema_rejects_missing_metric():
    payload = _valid_result()
    validate_result_document(payload, "test")
    del payload["metrics"]["acc_ft"]
    with pytest.raises(ValueError, match="missing metrics"):
        validate_result_document(payload)
