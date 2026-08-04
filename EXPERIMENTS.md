# Phase 1 factorial experiments

The `experiments` package implements the minimum matched experiment needed to
separate CSE from retain-only classifier-head recalibration. It is additive:
the audited implementation in `cse/`, preserved evidence in `evidence/`, and
the completed manuscript evidence are not modified by a run.

The code-level assumptions and the BatchNorm freeze correction are recorded in
[`experiments/IMPLEMENTATION_AUDIT.md`](experiments/IMPLEMENTATION_AUDIT.md).

## Design

Every condition for one backbone, forget class, and seed begins from the same
checkpoint file and exact state-dict hash.

| Cell | Encoder edit | Retain-only head recalibration |
|---|---|---|
| A: `baseline` | none | none |
| B: `cse_only` | CSE | none |
| C: `recalibration_only` | none | 1, 3, or 5 epochs |
| D: `cse_plus_recalibration` | CSE | 1, 3, or 5 epochs |

The prespecified CSE coverage thresholds are `0.05, 0.10, 0.20, 0.40, 0.60,
0.85`. In this implementation `tau_cov` is the cumulative fraction of total
channel salience covered by the selected channels; it is not the fraction of
channels selected.

The runner reports both conventions needed to interpret the factorial:

- recalibration after CSE: `D - B`;
- CSE after recalibration: `D - C`;
- pure recalibration: `C - A`;
- pure CSE: `B - A`;
- interaction: `(D - C) - (B - A)`.

## Commands

Validate the complete 84-run single-class, three-seed grid without writing:

```bash
python -m experiments.run \
  --config configs/experiments/factorial_cifar10_resnet18.yaml \
  --device auto \
  --dry-run
```

Run the small CPU execution smoke test against an existing CIFAR-10 download:

```bash
python -m experiments.run \
  --config configs/experiments/factorial_smoke.yaml \
  --device cpu \
  --data-root ./data \
  --output runs/phase1-smoke \
  --overwrite false
```

Resume skips only complete, schema-complete run directories:

```bash
python -m experiments.run \
  --config configs/experiments/factorial_cifar10_resnet18.yaml \
  --resume \
  --output runs/phase1
```

Useful prespecified subsets can be selected with `--seeds`, `--conditions`,
and `--tau`. `--smoke` defensively caps the dataset, epochs, class, seed, and
tau even when supplied with the full config. Smoke outputs are marked
`smoke_validation_only: true` and must never be used as scientific evidence.

Run aggregation only after all intended cells complete:

```bash
python -m experiments.aggregate \
  --input runs/phase1 \
  --output reports/phase1
```

This creates unit-level effects and deterministic bootstrap summaries. A
missing A/B/C/D match is excluded rather than silently imputed.

For the seed-0, airplane-only, three-epoch GPU pilot and strict post-run gate,
use [`COLAB_PILOT.md`](COLAB_PILOT.md). The validator must succeed before
aggregation:

```bash
python -m experiments.validate \
  --config configs/experiments/pilot_cifar10_resnet18_airplane_seed0.yaml \
  --input runs/pilot_airplane_seed0
```

## Safety and invariants

- The baseline starts from ImageNet-pretrained encoder weights and a fresh
  classifier head. During head adaptation the entire encoder remains frozen
  and in evaluation mode; only the classifier head is in training mode.
  Encoder parameters and buffers are byte-compared before and after training,
  including every BatchNorm `running_mean`, `running_var`, and
  `num_batches_tracked` value.
- Recalibration loaders contain retain examples only and assert zero forget
  examples in every batch.
- All encoder parameters and buffers are byte-compared before and after
  recalibration. BatchNorm remains in evaluation mode. Publication runs
  serialize collective encoder hashes, the complete encoder state, per-module
  `running_mean`, `running_var`, and `num_batches_tracked` hashes, optimizer
  parameter IDs, loader label counts, module-mode audits, hook counts, and
  checkpoint hashes; a completion marker is emitted only after validation.
- Only the classifier head may change; CSE itself is a removable forward hook.
- Every condition begins from and restores the same state-dict hash.
- Split hashes, checkpoint hashes, command, device, environment, git state,
  and timing are recorded.
- Existing run directories are never overwritten. `--overwrite true` is
  deliberately rejected; use a new output root.
- Failed directories are retained with `status: failed` for diagnosis.

The smoke suite checks execution integrity only. Publication claims require
the complete prespecified grid, baseline quality gate, and aggregate review.

## Relationship to the README audit protocol

The pilot intentionally reuses the README audit's CIFAR-10 source, deterministic
`Resize(224) -> ToTensor -> ImageNet normalization` transform, ImageNet-pretrained
ResNet-18, fresh ten-class linear head, SGD learning rate/momentum, batch size,
`airplane` target, `bird`/`ship` background classes, `layer4` edit point, and
10% background fraction.

It is not an exact replay of the README run. The publication design holds out
500 training examples per class for validation, trains the head for up to 15
epochs and restores the best validation checkpoint, keeps encoder BatchNorm
statistics immutable, uses explicit deterministic loader generators and split
hashes, draws the background only from the non-validation training split with
a separate deterministic seed, reuses one immutable checkpoint across all
cells, sweeps six tau values, and adds retain-only recalibration. The README
audit used all 50,000 training examples, two final-state head epochs, global-RNG
shuffling, train-mode encoder BatchNorm, a 1,000-example related-class
background draw, one default tau, and no matched recalibration-only cell.
