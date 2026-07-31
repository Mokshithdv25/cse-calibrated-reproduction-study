"""Fast CSE diagnostic for Fashion-MNIST.

Same fixed protocol as ``diagnose_cifar10.py``: head finetune, small tau_cov
sweep, optional retain-only head recalibration. Images are resized to 224 and
replicated to 3 channels for ImageNet-pretrained backbones.

Default forget class: ``T-shirt/top``. D_b uses 10% of related upper-body
classes (``Pullover``, ``Coat``, ``Shirt``).

Example
-------
    python scripts/diagnose_fashion_mnist.py --head-epochs 10 \\
        --tau-cov 0.3 0.2 0.1 0.05 --recalibrate-epochs 3 --skip-mia \\
        --save-checkpoint checkpoints/fmnist_baseline.pt \\
        --out runs/diagnostic_fashion_mnist.json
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
build_model = _repro.build_model
finetune_head = _repro.finetune_head

FMNIST_CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def fashion_mnist_splits(root: str):
    import torchvision
    import torchvision.transforms as T

    tf = T.Compose([
        T.Grayscale(num_output_channels=3),
        T.Resize(224),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train = torchvision.datasets.FashionMNIST(
        root, train=True, download=True, transform=tf)
    test = torchvision.datasets.FashionMNIST(
        root, train=False, download=True, transform=tf)
    return train, test


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def subsample_balanced(labels, class_ids, per_class, seed):
    import random

    rng = random.Random(seed)
    out: list[int] = []
    for cid in class_ids:
        cls_idx = [i for i, y in enumerate(labels) if y == cid]
        rng.shuffle(cls_idx)
        out.extend(cls_idx[:per_class])
    return sorted(out)


def evaluate(model, train, test, forget_train_idx, forget_test_idx,
             retain_train_idx, retain_test_idx, loader_fn, device, seed,
             skip_mia=False) -> UnlearningReport:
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
    ap = argparse.ArgumentParser(description="Fast CSE Fashion-MNIST diagnostic")
    ap.add_argument("--backbone", default="resnet18", choices=list(BACKBONES))
    ap.add_argument("--forget-class", default="T-shirt/top", choices=FMNIST_CLASSES)
    ap.add_argument("--related", nargs="+", default=["Pullover", "Coat", "Shirt"])
    ap.add_argument("--data", default="./data")
    ap.add_argument("--layer", default=None)
    ap.add_argument("--head-epochs", type=int, default=10)
    ap.add_argument("--finetune-per-class", type=int, default=None)
    ap.add_argument("--tau-cov", nargs="+", type=float, default=[0.3, 0.2, 0.1, 0.05])
    ap.add_argument("--load-checkpoint", default=None)
    ap.add_argument("--save-checkpoint", default=None)
    ap.add_argument("--out", default="runs/diagnostic_fashion_mnist.json")
    ap.add_argument("--skip-mia", action="store_true")
    ap.add_argument("--recalibrate-epochs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()

    train, test = fashion_mnist_splits(args.data)
    train_labels = list(train.targets)
    test_labels = list(test.targets)

    target_id = FMNIST_CLASSES.index(args.forget_class)
    related_ids = [FMNIST_CLASSES.index(c) for c in args.related]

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
    baseline_state = None

    if args.load_checkpoint:
        model.load_state_dict(torch.load(args.load_checkpoint, map_location=device))
        model.eval()
        print(f"Loaded checkpoint: {args.load_checkpoint}")
    else:
        if args.finetune_per_class:
            all_class_ids = list(range(len(FMNIST_CLASSES)))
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
        baseline_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if args.save_checkpoint:
            path = Path(args.save_checkpoint)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
            print(f"Saved checkpoint: {path}")
    if baseline_state is None and args.recalibrate_epochs > 0:
        baseline_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    original = evaluate(
        model, train, test,
        forget_train_idx, forget_test_idx,
        retain_train_idx, retain_test_idx,
        loader_fn, device, args.seed, skip_mia=args.skip_mia,
    )

    print("\n" + "=" * 72)
    print("CSE Fashion-MNIST diagnostic")
    print("=" * 72)
    print(f"device={device}  backbone={args.backbone}  forget={args.forget_class!r}")
    print(f"head_epochs={args.head_epochs}  recalibrate={args.recalibrate_epochs}")
    print(f"tau_cov sweep={args.tau_cov}")
    print(f"Original: {original.as_row()}")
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
        editor.apply()

        if args.recalibrate_epochs > 0:
            print(f"  recalibrating head for {args.recalibrate_epochs} epoch(s) ...")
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

        if baseline_state is not None:
            model.load_state_dict(baseline_state)
            model.to(device)
            model.eval()

        d_ft = report.acc_ft - original.acc_ft
        d_rt = report.acc_rt - original.acc_rt
        selected_pct = 100.0 * edit.selected_fraction
        print(f"{tau:8.2f}  {edit.num_selected:4d}/{edit.num_channels} ({selected_pct:5.1f}%)  "
              f"{report.acc_ft:7.3f}  {report.acc_rt:7.3f}  {report.h_mean:7.3f}  "
              f"{d_ft:+8.3f}  {d_rt:+8.3f}")

        rows.append({
            "tau_cov": tau,
            "selected": edit.num_selected,
            "selected_pct": round(selected_pct, 1),
            "acc_ft": report.acc_ft,
            "acc_rt": report.acc_rt,
            "h_mean": report.h_mean,
            "mia": report.mia,
            "delta_acc_ft": d_ft,
            "delta_acc_rt": d_rt,
            "tag": "cse",
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "fashion_mnist",
        "backbone": args.backbone,
        "forget_class": args.forget_class,
        "related": args.related,
        "head_epochs": args.head_epochs,
        "recalibrate_epochs": args.recalibrate_epochs,
        "device": str(device),
        "original": rows[0],
        "sweeps": rows[1:],
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
