"""Atomic, append-safe experiment artifact helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml


REQUIRED_FILES = (
    "config.yaml", "metrics.json", "predictions_train.npz",
    "predictions_test.npz", "embeddings_pre.npz", "embeddings_post.npz",
    "selected_channels.json", "environment.txt", "git_state.txt",
    "stdout.log", "timing.json", "status.json",
)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_text(path, json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_yaml(path: Path, payload: dict[str, Any]) -> None:
    atomic_text(path, yaml.safe_dump(payload, sort_keys=False))


def atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".npz", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def completed(path: Path) -> bool:
    status = path / "status.json"
    if not status.exists():
        return False
    payload = json.loads(status.read_text(encoding="utf-8"))
    return payload.get("status") == "completed" and all(
        (path / name).is_file() for name in REQUIRED_FILES
    )


def prepare_run_directory(path: Path, *, resume: bool, overwrite: bool) -> bool:
    if overwrite:
        raise ValueError(
            "Overwriting experiment evidence is disabled; choose a new output root"
        )
    if not path.exists():
        path.mkdir(parents=True)
        return True
    if resume and completed(path):
        return False
    raise FileExistsError(
        f"Run directory already exists and will not be modified: {path}"
    )
