#!/usr/bin/env python3
"""Build a deterministic evidence archive without checkpoints or raw datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output", type=Path, default=ROOT / "evidence_bundle.zip"
    )
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    result_path = ROOT / "aggregated_results" / "results.json"
    status = json.loads(result_path.read_text(encoding="utf-8")).get("status")
    if status != "complete" and not args.allow_incomplete:
        raise SystemExit(
            "Aggregated results are incomplete; use --allow-incomplete only for "
            "a clearly marked pipeline-review archive"
        )
    includes = [
        ROOT / "README.md",
        ROOT / "RUNBOOK.md",
        ROOT / "configs",
        ROOT / "notebooks",
        ROOT / "scripts",
        ROOT / "tests",
        ROOT / "manifests",
        ROOT / "raw_results",
        ROOT / "aggregated_results",
        ROOT / "figures",
        ROOT / "tables",
    ]
    files: list[Path] = []
    for item in includes:
        if item.is_file():
            files.append(item)
        elif item.exists():
            files.extend(
                path for path in item.rglob("*")
                if path.is_file() and "__pycache__" not in path.parts
            )
    marker = {
        "bundle_status": status,
        "complete_publication_evidence": status == "complete",
        "note": (
            "This archive contains a completed experiment evidence bundle."
            if status == "complete"
            else "INCOMPLETE pipeline-review bundle; do not cite as final results."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "publication_experiments/BUNDLE_STATUS.json",
            json.dumps(marker, indent=2) + "\n",
        )
        for path in sorted(set(files)):
            archive.write(path, Path("publication_experiments") / path.relative_to(ROOT))
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Wrote {args.output} ({len(files)} files, sha256={digest})")


if __name__ == "__main__":
    main()
