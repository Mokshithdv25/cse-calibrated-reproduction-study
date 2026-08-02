# Phase 1 Google Colab GPU pilot

This runbook instantiates the existing Phase 1 design for exactly one forget
class (`airplane`), one seed (`0`), all six configured CSE coverage thresholds,
and three recalibration epochs. It contains 14 condition runs: one A baseline,
six B CSE-only cells, one C recalibration-only cell, and six D combined cells.

## Create and publish the branch locally

```bash
cd /path/to/cse-calibrated-reproduction-study
git switch -c codex/phase1-factorial-pilot
git add README.md EXPERIMENTS.md REPRODUCIBILITY.md RESULT_SCHEMA.md \
  PAPER_CLAIMS.md COLAB_PILOT.md pyproject.toml \
  configs/experiments experiments publication_experiments \
  reports/claim_evidence_map.json tests/test_phase1_experiments.py
git diff --cached --check
git diff --cached --stat
git commit -m "Add validated Phase 1 CSE factorial pipeline"
git push -u origin codex/phase1-factorial-pilot
git ls-remote --heads origin refs/heads/codex/phase1-factorial-pilot
```

## Clone the branch in a new Colab runtime

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
!git clone --branch codex/phase1-factorial-pilot --single-branch \
  https://github.com/Mokshithdv25/cse-calibrated-reproduction-study.git \
  /content/cse-calibrated-reproduction-study
%cd /content/cse-calibrated-reproduction-study
```

For an existing Colab clone instead:

```bash
%cd /content/cse-calibrated-reproduction-study
!git fetch origin codex/phase1-factorial-pilot
!git switch codex/phase1-factorial-pilot || git switch -c codex/phase1-factorial-pilot --track origin/codex/phase1-factorial-pilot
!git pull --ff-only origin codex/phase1-factorial-pilot
```

## Install and verify the environment

Select a GPU runtime before running these cells. The project supports Python
3.10 or 3.11.

```bash
!nvidia-smi
!python --version
!python -m pip install --upgrade pip
!python -m pip install -r publication_experiments/configs/requirements-colab.txt
!python -m pip install -e .
!python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
!python -m pytest -q -p no:cacheprovider tests publication_experiments/tests
```

If `python --version` is not 3.10 or 3.11, stop rather than bypassing the
project's declared environment constraint.

## Pilot command

Do not change the config between conditions. The output and checkpoint roots
below are Drive-backed so a runtime disconnect does not erase completed cells.

```bash
!python -m experiments.run \
  --config configs/experiments/pilot_cifar10_resnet18_airplane_seed0.yaml \
  --device cuda \
  --data-root /content/data \
  --output /content/drive/MyDrive/cse_phase1/pilot_airplane_seed0 \
  --checkpoint-output /content/drive/MyDrive/cse_phase1/checkpoints \
  --overwrite false
```

After a disconnect, use the identical command with `--resume`. Completed
condition bundles are skipped; existing failed or partial bundles are retained
and require a new output root rather than being overwritten.

## Mandatory post-run gate and aggregation

The validator exits nonzero if any expected condition is absent or incomplete,
checkpoint or split hashes differ, recalibration saw a forget example, encoder
parameters or BatchNorm buffers changed, checkpoint restoration failed, or a
hook remains active.

```bash
!python -m experiments.validate \
  --config configs/experiments/pilot_cifar10_resnet18_airplane_seed0.yaml \
  --input /content/drive/MyDrive/cse_phase1/pilot_airplane_seed0
```

Only after that command succeeds:

```bash
!python -m experiments.aggregate \
  --input /content/drive/MyDrive/cse_phase1/pilot_airplane_seed0 \
  --output /content/drive/MyDrive/cse_phase1/pilot_airplane_seed0_aggregated
```

The pilot remains a single-seed, single-class review gate. Do not launch the
three-seed configuration or add forget classes until its baseline quality,
integrity report, per-cell metrics, and factorial effects have been reviewed.

## Planning estimate

The pilot performs approximately 675,000 baseline-training examples, 850,500
retain-only recalibration examples, 770,000 train/test prediction forwards, and
about 65,000 CSE fitting forwards, all at 224-pixel resolution. With strict
determinism and zero DataLoader workers, plan approximately 3--6 hours on a T4,
1.5--3 hours on an L4, or 1--2 hours on an A100. These are capacity-planning
ranges, not measured benchmarks; record the actual per-condition timings.

Each condition stores roughly 5--8 MB of compressed predictions and embeddings.
Fourteen bundles plus one approximately 45 MB ResNet-18 checkpoint should use
about 120--180 MB on Drive; reserve 250 MB for logs and filesystem overhead.
CIFAR-10 needs roughly another 0.5 GB locally, while the Python/PyTorch
environment can require several additional gigabytes of ephemeral Colab disk.
