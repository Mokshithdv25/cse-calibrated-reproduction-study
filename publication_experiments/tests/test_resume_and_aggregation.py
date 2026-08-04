from __future__ import annotations

import pandas as pd
import pytest

from aggregate_results import collapse_random_repeats
from common import SCHEMA_VERSION, atomic_write_result_document
from run_publication_suite import completed_result


def valid_result(run_id: str, config_sha: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed",
        "run": {"run_id": run_id, "recalibration_mode": "none"},
        "configuration": {"config_sha256": config_sha},
        "provenance": {},
        "data_integrity": {},
        "baseline": {},
        "edit": {},
        "recalibration": {},
        "metrics": {
            "acc_f": 0.1, "acc_ft": 0.1, "acc_r": 0.9, "acc_rt": 0.9,
            "h_mean": 0.9, "overall_test_accuracy": 0.8,
            "per_class_test_accuracy": {}, "confusion_matrix": [],
            "forget_precision": None, "forget_recall": 0.1,
            "forget_predicted_probability": {}, "forget_logit_distribution": {},
            "retain_macro_accuracy": 0.9, "mia": None,
        },
        "feature_probe": None,
        "runtime": {},
    }


def test_resume_recognizes_one_valid_completed_result(tmp_path):
    path = tmp_path / "run.json"
    atomic_write_result_document(path, valid_result("run", "config"))
    assert completed_result(path, "run", "config") is True


def test_random_masks_are_collapsed_before_inference():
    rows = []
    for random_seed, value in [(1, 0.2), (2, 0.4), (3, 0.6)]:
        rows.append({
            "experiment_name": "e", "stage": "s", "backbone": "resnet18",
            "forget_class": "airplane", "seed": 17,
            "condition": "random_subnet_only", "edit_kind": "random",
            "recalibration_mode": "none", "tau_cov": 0.1,
            "random_subnet_seed": random_seed, "acc_ft": value,
        })
    collapsed = collapse_random_repeats(pd.DataFrame(rows))
    assert len(collapsed) == 1
    assert collapsed.iloc[0]["acc_ft"] == pytest.approx(0.4)
    assert collapsed.iloc[0]["random_subnet_seed"] == "within_unit_mean"
