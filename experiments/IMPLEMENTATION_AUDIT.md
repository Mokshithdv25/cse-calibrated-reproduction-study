# Pre-implementation audit

This audit records the Phase 1 runner's assumptions against the checked-in CSE
implementation. It is a code audit, not an experimental result.

## Selection and edit mechanics

- `cse/subnet.py` computes an uncentered standardized second moment for target
  and background features and solves the regularized generalized eigenproblem.
- SciPy returns eigenpairs in ascending order; the implementation explicitly
  reorders them in descending eigenvalue order.
- Generalized eigenvectors are explicitly normalized to unit Euclidean norm
  before channel salience is computed.
- Channel salience is the eigenvalue-weighted squared loading. Greedy selection
  takes descending salience until cumulative salience reaches `tau_cov` times
  total salience. Therefore `tau_cov=0.85` means 85% salience coverage, not 85%
  of channels.
- `cse/attenuation.py` applies an affine forward hook only to selected
  channels. `cse/erasure.py` removes existing edit hooks before applying a new
  edit and removes all handles on context exit.

## Features, head, and restoration

- `cse/features.py` uses scoped temporary hooks and removes them in `finally`.
  Convolutional activations use channel axis 1 and are pooled over spatial
  dimensions; token features use the configured channel axis.
- `publication_experiments/scripts/runtime.py` creates a fresh ten-class linear
  head and freezes all other parameters for baseline head training. The Phase
  1 baseline path additionally keeps the encoder in evaluation mode and
  verifies immutable BatchNorm running statistics and counters.
- Every factorial condition loads one checkpoint state and validates both its
  file hash and state-dict hash. Dataset split hashes must match checkpoint
  metadata. The full checkpoint state is restored after the condition.
- Recalibration uses only `retain_train`, checks class identity before training
  and in every batch, and exposes only head parameters to the optimizer.
- The audit found that the prior recalibration loop called `model.train()`,
  which could update frozen encoder BatchNorm buffers. Phase 1 keeps the model
  in evaluation mode, trains the linear head only, and byte-compares every
  non-head parameter and buffer before and after recalibration.

## Testable invariants

The runner refuses a condition when hooks exist at entry or exit, split or
checkpoint hashes differ, a forget-class example reaches recalibration, a
non-head state value changes, a no-recalibration condition changes parameters,
the selected count differs from its mask, or exact checkpoint restoration
fails. Run directories are append-safe and never overwritten.
