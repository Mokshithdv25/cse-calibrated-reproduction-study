# CSE README Protocol Audit and Reproduction Evidence

Prepared from the local checkout on 2026-07-14. This document separates the
official repository README run from later diagnostic extensions.

## Repository provenance

- Remote: `https://github.com/VishalPramanik/CSE.git`
- Branch: `main`
- Commit: `a8462398a987bc9f5629aa4b1fa4e6a6e831d322`
- README SHA-256: `e49234580a9eeee938c977719474f3f67c73a899a7582fd943c175d96ca2571e`
- Only tracked local change: `scripts/reproduce_cifar10.py` (MPS fallback and
  `shuffle=True` for classifier-head finetuning). The exact patch is preserved
  in `patches/reproduce_cifar10_fix.diff`.

## README command followed

The command recorded for the real-data run matches the repository README:

```bash
TORCH_HOME=./torch_cache .venv/bin/python scripts/reproduce_cifar10.py \
  --backbone resnet18 \
  --forget-class airplane \
  --related bird ship \
  --data ./data
```

The completed post-fix output is preserved in
`evidence/readme_protocol/reproduce_cifar10_run2.log`, SHA-256
`354e96f56e7f21ad8b37bf074d7150f526d68b944944a0426dcf450b57a86288`).

Result:

```text
Backbone=resnet18  forget='airplane'  D_b=['bird', 'ship'] (10%)  edit-layer=layer4
Original : Acc_f=0.868  Acc_ft=0.849  Acc_r=0.811  Acc_rt=0.794  H-Mean=0.254  MIA=0.514
layer4 | channels=512 | selected=381 (74.4%)
CSE      : Acc_f=0.987  Acc_ft=0.980  Acc_r=0.595  Acc_rt=0.582  H-Mean=0.039  MIA=0.504
```

This run used the README command and default CSE configuration, but it was not
an untouched-code run: the training loader was shuffled to prevent the
reinitialized classifier from collapsing onto the final class in the ordered
dataset, and MPS support was added. Evaluation loaders remained unshuffled.

## Real dataset and split verification

The local CIFAR-10 archive is the official archive:

- `data/cifar-10-python.tar.gz`
- MD5: `c58f30108f718f92721af3b95e74349a`

The cached ImageNet-pretrained ResNet-18 weights are also present:

- `torch_cache/hub/checkpoints/resnet18-f37072fd.pth`
- SHA-256: `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`

The script constructs these subsets from the real CIFAR-10 labels:

| Subset | Construction | Size |
|---|---|---:|
| Forget train | CIFAR-10 train, label `airplane` | 5,000 |
| Forget test | CIFAR-10 test, label `airplane` | 1,000 |
| Retain train | CIFAR-10 train, every non-airplane label | 45,000 |
| Retain test | CIFAR-10 test, every non-airplane label | 9,000 |
| Related pool | CIFAR-10 train, `bird` and `ship` | 10,000 |
| `D_b` | Seeded 10% sample of the related pool | 1,000 |

`Acc_ft` and `Acc_rt` therefore come from different loaders and different
example sets. Similar baseline values do not indicate duplicated or predefined
output.

## Quickstart separation

`examples/quickstart.py` is a synthetic sanity check. It creates artificial
64-dimensional features and reports subnet recovery, channel variance, and a
non-target toy accuracy. It explicitly states that real `Acc_ft`, H-Mean, and
MIA metrics are produced by `scripts/reproduce_cifar10.py`.

The real-data logs and diagnostic JSON files were not produced by the
quickstart. The Hugging Face Space is an explainer/demo and is not evidence of
the real-data reproduction.

## Default diagnostic evidence

The stronger-baseline diagnostic reused the same CIFAR-10 forget, retain, and
`D_b` construction while training the classifier head for 15 epochs. It saved a
full ResNet-18 checkpoint at `checkpoints/diag_baseline_strong.pt` (122 state
tensors, including a `10 x 512` classifier weight matrix).

Files:

- `evidence/readme_protocol/reproduce_cifar10_initial_unshuffled.log`
- `evidence/diagnostic_extension/diagnostic_strong_run.log`
- `evidence/diagnostic_extension/diagnostic_strong.json`
- `evidence/diagnostic_extension/diagnostic_strong_rerun.log`
- `evidence/diagnostic_extension/diagnostic_strong_rerun.json`
- `scripts/diagnose_cifar10.py`

With the repository default `tau_cov=0.85`, the diagnostic produced:

| Configuration | Selected channels | `Acc_ft` | `Acc_rt` |
|---|---:|---:|---:|
| Original | - | 0.808 | 0.809 |
| CSE, `tau_cov=0.85` | 380/512 | 0.951 | 0.646 |

The saved-checkpoint rerun reproduced the same metrics.

The rerun log displays `head_epochs=10` because that is the diagnostic CLI
default when a checkpoint is loaded; no new head training occurs in that path.
The checkpoint itself was created by the 15-epoch run. A separate read-only
checkpoint evaluation on 2026-07-14 independently reconfirmed
`Acc_ft=0.808` across all 1,000 forget-test images. The 9,000-image retain
evaluation was not repeated in that CPU-only audit; the original run and saved-
checkpoint rerun already agree on `Acc_rt=0.8093333333333333`.

## Extension evidence (not the README or paper-default protocol)

The reported result `Acc_ft 0.808 -> 0.005`, `Acc_rt 0.809 -> 0.821` came from
an explicitly modified diagnostic protocol:

- `tau_cov=0.10` instead of the repository/paper default `0.85`
- 3 epochs of classifier-head recalibration on the 45,000-image retain-only
  training set after the encoder edit
- no forget-class images used during recalibration

Files:

- `evidence/diagnostic_extension/diagnostic_fix1_fix2.log`
- `evidence/diagnostic_extension/diagnostic_fix1_fix2.json`
- `scripts/diagnose_cifar10.py`
- `checkpoints/diag_baseline_strong.pt`

The exact result is 5/1,000 correct forget-test predictions (`Acc_ft=0.005`)
and 7,385/9,000 correct retain-test predictions
(`Acc_rt=0.8205555555555556`). This is a diagnostic extension and should not be
described as a strict reproduction of Table 1.

## README protocol versus paper protocol

The current README script and the paper do not describe the same evaluation:

- The README script builds `D_t`, `D_b`, forget-test, and retain-test subsets
  from CIFAR-10 train/test.
- Section 4 of the paper describes a cross-dataset probe: forget CIFAR-10
  `airplane`, evaluate forgetting on ImageNet `airliner/aircraft`, and retain a
  nearby category such as `warplane`. It also states that `D_b` comes from the
  evaluation dataset.

Therefore the defensible claim is:

> We ran and diagnosed the real-data protocol implemented by the current
> repository README. We did not yet execute the paper's stated cross-dataset
> CIFAR-10-to-ImageNet protocol because that mapping is not implemented by
> `scripts/reproduce_cifar10.py`.

## Recommended files to share with the author

1. `evidence/AUTHOR_PROTOCOL_EVIDENCE.md` (this audit)
2. `evidence/readme_protocol/reproduce_cifar10_initial_unshuffled.log`
3. `evidence/readme_protocol/reproduce_cifar10_run2.log`
4. `patches/reproduce_cifar10_fix.diff`
5. `evidence/diagnostic_extension/diagnostic_strong_run.log`
6. `evidence/diagnostic_extension/diagnostic_strong.json`
7. `evidence/diagnostic_extension/diagnostic_fix1_fix2.log`
8. `evidence/diagnostic_extension/diagnostic_fix1_fix2.json`
9. `scripts/diagnose_cifar10.py`

Do not use the former Hugging Face Space or any superseded generated report as
reproduction evidence. The diagnostic changes are extensions that differ from
the paper's stated `tau_cov=0.85`, training-free setup.
