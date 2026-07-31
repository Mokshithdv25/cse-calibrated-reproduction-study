# Evidence map

The evidence is organized by protocol so the public workflow and the later
diagnostic extension cannot be mistaken for one experiment.

## Public README-style protocol

- `readme_protocol/reproduce_cifar10_run2.log`
  - Mac MPS, seed 0, two classifier-head epochs.
  - Includes the shuffled training-loader fix documented in
    `../patches/reproduce_cifar10_fix.diff`.
  - Baseline `Acc_ft=0.849`, `Acc_rt=0.794`.
  - Default `tau_cov=0.85` CSE: `Acc_ft=0.980`, `Acc_rt=0.582`.

## Strong-baseline diagnostic evidence

- `diagnostic_extension/diagnostic_strong_rerun.{log,json}`
  - Loads the saved 15-epoch seed-0 Mac checkpoint.
  - CSE-only tau sweep without recalibration.
- `diagnostic_extension/diagnostic_fix1_fix2.{log,json}`
  - Loads that same checkpoint.
  - Combines a smaller tau sweep with three epochs of retain-only classifier-head
    recalibration.
  - At `tau_cov=0.10`: `Acc_ft=0.005`, `Acc_rt=0.820555...`, selected 20/512.

The second pair is not a recalibration-only control and does not identify CSE's
incremental causal effect.

## Raw CUDA evidence

`cuda_raw/` contains the three files extracted without modification from the
successful downloaded archive `cse_colab_evidence (1).zip`:

- `colab_readme_run.log`
- `colab_diagnostic.log`
- `colab_diagnostic.json`

The raw README log confirms the default failure. The raw diagnostic files
confirm the combined CSE-plus-recalibration behavior. The CUDA checkpoint was
not included in the downloaded archive and is not available here. The two CUDA
jobs trained separate nominally identical seed-0 baselines, so their matching
baseline metrics are not proof of checkpoint identity.

## Source-of-truth narrative

`AUTHOR_PROTOCOL_EVIDENCE.md` is retained byte-for-byte from the local audit and
provides the detailed protocol explanation. Some paths inside it refer to the
original working checkout; `provenance/MANIFEST.json` is the canonical file map
for this clean repository.

## Exclusions

This repository intentionally excludes datasets, pretrained weights,
checkpoints, paper PDFs, derived reports, demo applications, deployment files,
and incomplete publication-experiment outputs.
