"""Diagnostic extension for the public within-CIFAR-10 CSE protocol.

Finetunes the head once, then sweeps ``tau_cov`` on the same model without
retraining. Optional retain-only classifier-head recalibration is a local
extension, not part of the public README protocol. When recalibration is
enabled, the result is a combined CSE-plus-recalibration condition and cannot
identify CSE's incremental causal contribution.

Example
-------
    # Quick directional check (~30-60 min): subsampled finetune + tau_cov sweep
    python scripts/diagnose_cifar10.py --quick

    # Stronger baseline, full finetune data (slow, but still one finetune pass)
    python scripts/diagnose_cifar10.py --head-epochs 10 --tau-cov 0.85 0.6 0.5

    # Reuse a saved baseline checkpoint and only sweep tau_cov (fastest)
    python scripts/diagnose_cifar10.py --load-checkpoint checkpoints/diag_baseline.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from cse import CSE, CSEConfig
from cse.eval import accuracy, membership_inference
from cse.eval.metrics import UnlearningReport
from cse.utils import indices_for_labels, sample_fraction, set_seed

import importlib.util

_repro_path = Path(__file__).resolve().parent / "reproduce_cifar10.py"
_spec = importlib.util.spec_from_file_location("reproduce_cifar10", _repro_path)
_repro = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_repro)

BACKBONES = _repro.BACKBONES
CIFAR10_CLASSES = _repro.CIFAR10_CLASSES
build_model = _repro.build_model
cifar10_splits = _repro.cifar10_splits
finetune_head = _repro.finetune_head


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def subsample_balanced(
    labels: list[int],
    class_ids: list[int],
    per_class: int,
    seed: int,
) -> list[int]:
    """Sample up to ``per_class`` indices per class (for faster finetune)."""
    import random

    rng = random.Random(seed)
    out: list[int] = []
    for cid in class_ids:
        cls_idx = [i for i, y in enumerate(labels) if y == cid]
        rng.shuffle(cls_idx)
        out.extend(cls_idx[:per_class])
    return sorted(out)


def evaluate(
    model: nn.Module,
    train,
    test,
    forget_train_idx,
    forget_test_idx,
    retain_train_idx,
    retain_test_idx,
    loader_fn,
    device: torch.device,
    seed: int,
    skip_mia: bool = False,
) -> UnlearningReport:
    mia = float("nan")
    if not skip_mia:
        mia = membership_inference(
            model,
            loader_fn(train, forget_train_idx),
            loader_fn(test, forget_test_idx),
            device,
            seed=seed,
        )
    return UnlearningReport(
        acc_f=accuracy(model, loader_fn(train, forget_train_idx), device),
        acc_ft=accuracy(model, loader_fn(test, forget_test_idx), device),
        acc_r=accuracy(model, loader_fn(train, retain_train_idx), device),
        acc_rt=accuracy(model, loader_fn(test, retain_test_idx), device),
        mia=mia,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast CSE CIFAR-10 diagnostic")
    ap.add_argument("--backbone", default="resnet18", choices=list(BACKBONES))
    ap.add_argument("--forget-class", default="airplane", choices=CIFAR10_CLASSES)
    ap.add_argument("--related", nargs="+", default=["bird", "ship"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--head-epochs", type=int, default=None)
    ap.add_argument("--finetune-per-class", type=int, default=None,
                    help="subsample finetune set to N images/class (faster, approximate)")
    ap.add_argument("--tau-cov", nargs="+", type=float, default=[0.85, 0.6, 0.5, 0.4])
    ap.add_argument("--quick", action="store_true",
                    help="head-epochs=3, finetune-per-class=500 (directional only)")
    ap.add_argument("--load-checkpoint", default=None,
                    help="skip finetune and load a saved baseline state_dict")
    ap.add_argument("--save-checkpoint", default=None,
                    help="save baseline model after finetune")
    ap.add_argument("--out", default="evidence/diagnostic_results.json")
    ap.add_argument("--skip-mia", action="store_true",
                    help="skip MIA during eval (much faster)")
    ap.add_argument("--recalibrate-epochs", type=int, default=0,
                    help="after CSE edit, fine-tune head on retain set for N epochs "
                         "(fixes head out-of-distribution problem)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.quick:
        if args.head_epochs is None:
            args.head_epochs = 3
        if args.finetune_per_class is None:
            args.finetune_per_class = 500
    if args.head_epochs is None:
        args.head_epochs = 10

    set_seed(args.seed)
    device = pick_device()

    train, test = cifar10_splits(args.data)
    train_labels = list(train.targets)
    test_labels = list(test.targets)

    target_id = CIFAR10_CLASSES.index(args.forget_class)
    related_ids = [CIFAR10_CLASSES.index(c) for c in args.related]

    forget_train_idx = indices_for_labels(train_labels, [target_id])
    forget_test_idx = indices_for_labels(test_labels, [target_id])
    retain_train_idx = [i for i, y in enumerate(train_labels) if y != target_id]
    retain_test_idx = [i for i, y in enumerate(test_labels) if y != target_id]
    related_train_idx = indices_for_labels(train_labels, related_ids)
    background_idx = sample_fraction(related_train_idx, fraction=0.10, seed=args.seed)

    def loader_fn(dataset, idx, bs=64, shuffle=False):
        return DataLoader(Subset(dataset, idx), batch_size=bs, shuffle=shuffle)

    cfg = BACKBONES[args.backbone]
    layer = args.layer or cfg["layer"]

    model = build_model(args.backbone).to(device)

    if args.load_checkpoint:
        model.load_state_dict(torch.load(args.load_checkpoint, map_location=device))
        model.eval()
        print(f"Loaded checkpoint: {args.load_checkpoint}")
    else:
        if args.finetune_per_class:
            all_class_ids = list(range(len(CIFAR10_CLASSES)))
            finetune_idx = subsample_balanced(
                train_labels, all_class_ids, args.finetune_per_class, args.seed)
            print(f"Finetune: {args.head_epochs} epochs on "
                  f"{len(finetune_idx)} images ({args.finetune_per_class}/class)")
        else:
            finetune_idx = retain_train_idx + forget_train_idx
            print(f"Finetune: {args.head_epochs} epochs on full train ({len(finetune_idx)} images)")

        finetune_head(
            model,
            loader_fn(train, finetune_idx, bs=128, shuffle=True),
            device,
            epochs=args.head_epochs,
        )
        if args.save_checkpoint:
            path = Path(args.save_checkpoint)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
            print(f"Saved checkpoint: {path}")

    original = evaluate(
        model, train, test,
        forget_train_idx, forget_test_idx,
        retain_train_idx, retain_test_idx,
        loader_fn, device, args.seed, skip_mia=args.skip_mia,
    )

    # Snapshot baseline weights so each tau sweep starts fresh (recalibration
    # mutates the head; restore uses this instead of --load-checkpoint alone).
    baseline_state = {k: v.clone() for k, v in model.state_dict().items()}

    print("\n" + "=" * 72)
    print("CSE CIFAR-10 diagnostic")
    print("=" * 72)
    print(f"device={device}  backbone={args.backbone}  forget={args.forget_class!r}")
    print(f"head_epochs={args.head_epochs}  finetune_per_class={args.finetune_per_class}")
    print(f"tau_cov sweep={args.tau_cov}")
    print(f"Original: {original.as_row()}")
    print("-" * 72)
    print(f"{'tau_cov':>8}  {'selected':>12}  {'Acc_ft':>7}  {'Acc_rt':>7}  "
          f"{'H-Mean':>7}  {'dAcc_ft':>8}  {'dAcc_rt':>8}")
    print("-" * 72)

    rows = [{
        "tau_cov": None,
        "selected": None,
        "selected_pct": None,
        "acc_ft": original.acc_ft,
        "acc_rt": original.acc_rt,
        "h_mean": original.h_mean,
        "mia": original.mia,
        "tag": "original",
    }]

    for tau in args.tau_cov:
        config = CSEConfig(tau_cov=tau, channel_dim={layer: cfg["channel_dim"]})
        editor = CSE(model, layers=[layer], config=config)
        editor.fit(
            loader_fn(train, forget_train_idx),
            loader_fn(train, background_idx),
            device=device,
        )
        edit = editor.edits[layer]
        selected = edit.num_selected
        selected_pct = 100.0 * edit.selected_fraction

        editor.apply()

        if args.recalibrate_epochs > 0:
            # Re-anchor the frozen head to the edited encoder's feature distribution.
            # Only the retain set is used — we must not re-expose the forget class.
            print(f"  recalibrating head for {args.recalibrate_epochs} epoch(s) "
                  f"on retain set ({len(retain_train_idx)} images) ...")
            finetune_head(
                model,
                loader_fn(train, retain_train_idx, bs=128, shuffle=True),
                device,
                epochs=args.recalibrate_epochs,
            )

        report = evaluate(
            model, train, test,
            forget_train_idx, forget_test_idx,
            retain_train_idx, retain_test_idx,
            loader_fn, device, args.seed, skip_mia=args.skip_mia,
        )
        editor.remove()

        # Recalibration updates head weights; restore full baseline for next tau.
        if args.recalibrate_epochs > 0:
            model.load_state_dict(baseline_state)
            model.eval()

        d_ft = report.acc_ft - original.acc_ft
        d_rt = report.acc_rt - original.acc_rt
        print(f"{tau:8.2f}  {selected:4d}/{edit.num_channels} ({selected_pct:5.1f}%)  "
              f"{report.acc_ft:7.3f}  {report.acc_rt:7.3f}  {report.h_mean:7.3f}  "
              f"{d_ft:+8.3f}  {d_rt:+8.3f}")

        rows.append({
            "tau_cov": tau,
            "selected": selected,
            "selected_pct": round(selected_pct, 1),
            "acc_ft": report.acc_ft,
            "acc_rt": report.acc_rt,
            "h_mean": report.h_mean,
            "mia": report.mia,
            "delta_acc_ft": d_ft,
            "delta_acc_rt": d_rt,
            "tag": (
                "cse_plus_retain_only_recalibration"
                if args.recalibrate_epochs > 0
                else "cse_only"
            ),
        })

    print("-" * 72)
    if args.recalibrate_epochs > 0:
        print("Negative dAcc_ft describes the combined CSE + retain-only "
              "recalibration condition; it does not isolate CSE's effect.")
    else:
        print("Negative dAcc_ft describes the CSE-only condition in this "
              "within-CIFAR-10 diagnostic.")
    print("These metrics are not a reproduction of the paper's cross-dataset Table 1.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": "within_cifar10_diagnostic_extension",
        "claim_limit": (
            "Combined CSE plus retain-only head recalibration; no "
            "recalibration-only control, so no incremental causal CSE claim."
            if args.recalibrate_epochs > 0
            else "CSE-only tau sweep under the public within-CIFAR-10 setup."
        ),
        "backbone": args.backbone,
        "forget_class": args.forget_class,
        "head_epochs": args.head_epochs,
        "finetune_per_class": args.finetune_per_class,
        "recalibrate_epochs": args.recalibrate_epochs,
        "device": str(device),
        "original": rows[0],
        "sweeps": rows[1:],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
