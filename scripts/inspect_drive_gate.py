#!/usr/bin/env python3
"""Read-only inventory of a publication gate Drive root.

Distinguishes core scientific artifacts (results JSONs, checkpoints) from
administrative files (logs, validation reports, manifests, notebooks) that
may have been added after the original GPU gate completed.

Does not create, modify, move, rename, or delete anything under results/ or
checkpoints/.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "publication_experiments" / "scripts"))

from common import build_grid, load_config, sha256_file  # noqa: E402

SCIENTIFIC_DIRS = frozenset({"results", "checkpoints"})
ADMIN_NAME_HINTS = (
    "validation", "report", "manifest", "log", "preflight", "launch",
    "control", "notebook", "aggregated", "figures", "tables", "dry_run",
    "metadata", "completeness", "evidence_bundle",
)
ARTIFACT_EXTENSIONS = {
    ".json": "json",
    ".json.complete": "completion_marker",
    ".pt": "checkpoint",
    ".csv": "manifest_csv",
    ".md": "markdown",
    ".log": "log",
    ".txt": "text",
    ".ipynb": "notebook",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".npz": "npz",
    ".pdf": "pdf",
    ".zip": "archive",
}


def classify_path(relative: Path) -> str:
    parts = relative.parts
    if not parts:
        return "gate_root"
    top = parts[0]
    if top in SCIENTIFIC_DIRS:
        if top == "results" and relative.suffix == ".json":
            return "scientific_result_json"
        if relative.name.endswith(".json.complete"):
            return "scientific_completion_marker"
        if top == "checkpoints" and relative.suffix == ".pt":
            return "scientific_checkpoint"
        return f"scientific_{top}_other"
    lowered = "/".join(parts).lower()
    if any(hint in lowered for hint in ADMIN_NAME_HINTS):
        return "administrative"
    ext = relative.suffix.lower()
    if relative.name.endswith(".json.complete"):
        ext = ".json.complete"
    if ext in ARTIFACT_EXTENSIONS:
        return f"admin_{ARTIFACT_EXTENSIONS[ext]}"
    return "other"


def inventory_tree(root: Path) -> list[dict]:
    rows: list[dict] = []
    if not root.is_dir():
        raise FileNotFoundError(f"Gate root not found: {root}")
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(root)
        rows.append({
            "relative_path": rel.as_posix(),
            "category": classify_path(rel),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return rows


def expected_run_ids(config_path: Path) -> list[str]:
    config = load_config(config_path)
    return [spec.run_id for spec in build_grid(config)]


def resolve_checkpoint_dir(gate_root: Path) -> Path:
    """Return the directory containing baseline .pt files for this gate."""
    checkpoints_dir = gate_root / "checkpoints"
    if not checkpoints_dir.is_dir():
        return checkpoints_dir
    top_level = sorted(checkpoints_dir.glob("*.pt"))
    if top_level:
        return checkpoints_dir
    candidates: list[tuple[int, Path]] = []
    for path in sorted(checkpoints_dir.rglob("resnet18__airplane__s*.pt")):
        parent = path.parent
        count = len(list(parent.glob("resnet18__airplane__s*.pt")))
        candidates.append((count, parent))
    if not candidates:
        return checkpoints_dir
    # Prefer a directory with exactly five seed checkpoints.
    exact = [parent for count, parent in candidates if count == 5]
    if exact:
        return exact[0]
    return candidates[0][1]


def build_report(gate_root: Path, config_path: Path, checkpoint_root: Path | None = None) -> dict:
    gate_root = gate_root.resolve()
    rows = inventory_tree(gate_root)
    by_category = Counter(row["category"] for row in rows)

    results_dir = gate_root / "results"
    checkpoints_dir = checkpoint_root.resolve() if checkpoint_root else resolve_checkpoint_dir(gate_root)
    expected = expected_run_ids(config_path)
    expected_set = set(expected)

    found_results: dict[str, str] = {}
    missing_results: list[str] = []
    extra_results: list[str] = []

    if results_dir.is_dir():
        for path in sorted(results_dir.glob("*.json")):
            if path.name.endswith(".json.complete"):
                continue
            found_results[path.stem] = sha256_file(path)
        for run_id in expected:
            if run_id not in found_results:
                missing_results.append(run_id)
        for run_id in sorted(set(found_results) - expected_set):
            extra_results.append(run_id)
    else:
        missing_results = list(expected)

    checkpoint_files = sorted(checkpoints_dir.glob("resnet18__airplane__s*.pt"))
    if not checkpoint_files:
        checkpoint_files = sorted(checkpoints_dir.glob("*.pt"))
    checkpoint_info = [
        {"path": p.relative_to(gate_root).as_posix(), "sha256": sha256_file(p)}
        for p in checkpoint_files
    ]

    admin_paths = [
        row["relative_path"] for row in rows
        if row["category"].startswith("admin") or row["category"] == "administrative"
    ]
    gate_root_files = [
        row for row in rows if "/" not in row["relative_path"]
    ]

    # Sample one CSE and one random result for embedded artifact keys.
    embedded_keys: dict[str, list[str]] = {}
    for label, condition in (("cse_example", "cse_only"), ("random_example", "random_subnet_only")):
        for run_id in expected:
            if condition not in run_id:
                continue
            path = results_dir / f"{run_id}.json"
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            embedded_keys[label] = {
                "run_id": run_id,
                "edit_keys": sorted((payload.get("edit") or {}).keys()),
                "feature_probe_present": payload.get("feature_probe") is not None,
                "forget_logit_distribution_present": (
                    "forget_logit_distribution" in (payload.get("metrics") or {})
                ),
                "selected_channel_indices_count": len(
                    (payload.get("edit") or {}).get("selected_channel_indices") or []
                ),
            }
            break

    baseline_checkpoint_hashes = set()
    split_hash_values = set()
    if results_dir.is_dir():
        for run_id in expected:
            path = results_dir / f"{run_id}.json"
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            baseline_checkpoint_hashes.add(
                payload["baseline"]["checkpoint_file_sha256"]
            )
            split_hash_values.add(
                json.dumps(payload["data_integrity"]["split_hashes"], sort_keys=True)
            )

    return {
        "gate_root": str(gate_root),
        "config_path": str(config_path.resolve()),
        "artifact_location_map": {
            "scientific_result_jsons": f"{results_dir}/*.json",
            "completion_markers": f"{results_dir}/*.json.complete",
            "baseline_checkpoints": f"{checkpoints_dir}/resnet18__airplane__s{{0-4}}.pt",
            "masks_and_subnets": (
                "Embedded in each result JSON under edit.* "
                "(selected_channel_indices, selected_channels, tau_cov, random_subnet_seed)"
            ),
            "feature_probes": "Embedded in each result JSON under feature_probe.*",
            "forget_logits": "Embedded in metrics.forget_logit_distribution.values",
            "predictions": (
                "Embedded in metrics.confusion_matrix and metrics.per_class_test_accuracy; "
                "feature_probe.confusion_matrix for linear probe"
            ),
            "embeddings": (
                "Not written as separate npz/npy in this gate pipeline; "
                "only aggregated probe metrics are serialized"
            ),
            "logs_validation_manifests": (
                "May exist at gate root or sibling paths; classified as administrative "
                "unless under results/ or checkpoints/"
            ),
        },
        "inventory_summary": dict(sorted(by_category.items())),
        "total_files": len(rows),
        "scientific_results": {
            "directory": str(results_dir),
            "expected_count": len(expected),
            "found_count": len(found_results),
            "missing_count": len(missing_results),
            "extra_count": len(extra_results),
            "missing_run_ids": missing_results[:5],
            "extra_run_ids": extra_results[:5],
            "complete": len(missing_results) == 0 and len(found_results) == len(expected),
        },
        "scientific_checkpoints": {
            "directory": str(checkpoints_dir),
            "expected_count": 5,
            "found_count": len(checkpoint_files),
            "files": checkpoint_info,
            "complete": len(checkpoint_files) == 5,
        },
        "embedded_artifact_evidence": embedded_keys,
        "integrity_evidence": {
            "unique_baseline_checkpoint_hashes_in_results": sorted(baseline_checkpoint_hashes),
            "unique_split_hash_groups_in_results": len(split_hash_values),
            "note": (
                "These hashes describe the current on-disk scientific artifacts. "
                "They do not prove the gate root was historically pristine; "
                "administrative files may exist elsewhere under the gate root."
            ),
        },
        "administrative_artifacts": {
            "gate_root_level_files": gate_root_files,
            "admin_hint_paths_sample": admin_paths[:40],
            "admin_hint_path_count": len(admin_paths),
        },
        "recommended_reference_paths": {
            "original_results": str(results_dir),
            "checkpoints": str(checkpoints_dir),
            "preflight_outputs": str(gate_root.parent / "preflight_v2"),
            "corrective_outputs": str(
                gate_root.parent / "airplane_5seed_random_probe_gate_recalibration_proof_v2"
            ),
        },
        "policy": {
            "results_and_checkpoints_read_only": True,
            "do_not_claim_historical_unchanged": True,
        },
    }


def render_markdown(report: dict) -> str:
    sci = report["scientific_results"]
    ckpt = report["scientific_checkpoints"]
    lines = [
        "# Drive gate discovery report",
        "",
        f"Gate root: `{report['gate_root']}`",
        "",
        "## Scientific artifacts",
        "",
        f"- Results dir: `{sci['directory']}`",
        f"- Expected JSONs: **{sci['expected_count']}**",
        f"- Found JSONs: **{sci['found_count']}**",
        f"- Missing: **{sci['missing_count']}**",
        f"- Extra: **{sci['extra_count']}**",
        f"- Scientific results complete: **{sci['complete']}**",
        "",
        f"- Checkpoints dir: `{ckpt['directory']}`",
        f"- Found checkpoints: **{ckpt['found_count']}** / {ckpt['expected_count']}",
        "",
        "## Embedded artifact locations (inside result JSONs)",
        "",
    ]
    for label, info in report["embedded_artifact_evidence"].items():
        lines.append(f"### {label}")
        for key, value in info.items():
            lines.append(f"- `{key}`: {value!r}")
        lines.append("")
    lines.extend([
        "## Artifact location map",
        "",
    ])
    for key, value in report["artifact_location_map"].items():
        lines.append(f"- **{key}**: {value}")
    lines.extend([
        "",
        "## Integrity evidence (current state only)",
        "",
        f"- Unique baseline checkpoint hashes in results: "
        f"`{report['integrity_evidence']['unique_baseline_checkpoint_hashes_in_results']}`",
        f"- Unique split-hash groups: "
        f"{report['integrity_evidence']['unique_split_hash_groups_in_results']}",
        f"- Note: {report['integrity_evidence']['note']}",
        "",
        "## Administrative / non-scientific files",
        "",
        f"- Inventory categories: `{json.dumps(report['inventory_summary'], sort_keys=True)}`",
        f"- Admin-hint paths (sample): {len(report['administrative_artifacts']['admin_hint_paths_sample'])} shown",
        "",
        "## Recommended paths for corrective work",
        "",
    ])
    for key, value in report["recommended_reference_paths"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--gate-root",
        type=Path,
        required=True,
        help="Original gate root, e.g. .../airplane_5seed_random_probe_gate",
    )
    ap.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "publication_experiments/configs/resnet18_airplane_five_seed_gate.yaml",
    )
    ap.add_argument("--report-json", type=Path, required=True)
    ap.add_argument("--report-md", type=Path, required=True)
    ap.add_argument(
        "--checkpoint-root",
        type=Path,
        default=None,
        help="Override checkpoint directory when files live in a nested subfolder",
    )
    args = ap.parse_args()

    report = build_report(args.gate_root, args.config, args.checkpoint_root)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.report_md.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps({
        "scientific_results_complete": report["scientific_results"]["complete"],
        "found_results": report["scientific_results"]["found_count"],
        "found_checkpoints": report["scientific_checkpoints"]["found_count"],
        "report_json": str(args.report_json),
        "report_md": str(args.report_md),
    }, indent=2))
    if not report["scientific_results"]["complete"]:
        raise SystemExit(2)
    if not report["scientific_checkpoints"]["complete"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
