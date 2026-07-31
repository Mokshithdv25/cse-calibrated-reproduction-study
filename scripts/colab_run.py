#!/usr/bin/env python3
"""Colab runner — call after colab_setup or from all-in-one notebook cell."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str], cwd: Path) -> None:
    print("\n>>>", " ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=cwd)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run CSE reproduction phases on Colab")
    ap.add_argument("--project-dir", default="/content/CSE")
    ap.add_argument("--phase", choices=("all", "quickstart", "readme", "paper", "diagnostic"), default="all")
    ap.add_argument("--head-epochs", type=int, default=15)
    ap.add_argument("--skip-paper", action="store_true", help="skip ImageNet cross-dataset phase")
    ap.add_argument("--skip-diagnostic", action="store_true")
    args = ap.parse_args()

    root = Path(args.project_dir)
    if not (root / "cse").is_dir():
        sys.exit(f"Missing project at {root}. Run setup cell first.")

    os.chdir(root)
    evidence = root / "evidence"
    evidence.mkdir(exist_ok=True)
    (root / "checkpoints").mkdir(exist_ok=True)

    py = sys.executable

    if args.phase in ("all", "quickstart"):
        run([py, "examples/quickstart.py"], root)

    if args.phase in ("all", "readme"):
        run(
            [
                py,
                "scripts/reproduce_cifar10.py",
                "--backbone",
                "resnet18",
                "--forget-class",
                "airplane",
                "--related",
                "bird",
                "ship",
                "--data",
                "./data",
                "--head-epochs",
                str(args.head_epochs),
            ],
            root,
        )

    if args.phase in ("all", "paper") and not args.skip_paper:
        if not (root / "scripts/reproduce_paper_crossdataset.py").is_file():
            print("Skipping paper phase — reproduce_paper_crossdataset.py not found (upload bundle zip).")
        else:
            run(
                [
                    py,
                    "scripts/reproduce_paper_crossdataset.py",
                    "--hf-imagenet",
                    "--head-epochs",
                    str(args.head_epochs),
                    "--batch-size",
                    "128",
                    "--data",
                    "./data",
                    "--out",
                    "evidence/colab_paper_crossdataset.json",
                ],
                root,
            )

    if args.phase in ("all", "diagnostic") and not args.skip_diagnostic:
        if not (root / "scripts/diagnose_cifar10.py").is_file():
            print("Skipping diagnostic — diagnose_cifar10.py not found (upload bundle zip).")
        else:
            run(
                [
                    py,
                    "scripts/diagnose_cifar10.py",
                    "--head-epochs",
                    str(args.head_epochs),
                    "--save-checkpoint",
                    "checkpoints/colab_baseline.pt",
                    "--tau-cov",
                    "0.85",
                    "0.3",
                    "0.2",
                    "0.1",
                    "0.05",
                    "--recalibrate-epochs",
                    "3",
                    "--skip-mia",
                    "--out",
                    "evidence/colab_diagnostic.json",
                ],
                root,
            )

    print("\nDone. Logs in:", evidence)


if __name__ == "__main__":
    main()
