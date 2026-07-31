# Evidence map

The evidence is organized by protocol so the public workflow and the later
diagnostic extension cannot be mistaken for one experiment.

## Public README-style protocol

- `readme_protocol/reproduce_cifar10_initial_unshuffled.log`
  - Preserves the invalid early run in which the ordered head-training loader
    collapsed the classifier onto the final class.
- `readme_protocol/reproduce_cifar10_run2.log`
  - Mac MPS, seed 0, two classifier-head epochs.
  - Includes the shuffled training-loader fix documented in
    `../patches/reproduce_cifar10_fix.diff`.
  - Baseline `Acc_ft=0.849`, `Acc_rt=0.794`.
  - Default `tau_cov=0.85` CSE: `Acc_ft=0.980`, `Acc_rt=0.582`.

## Strong-baseline diagnostic evidence

- `diagnostic_extension/diagnostic_strong.{log,json}`
  - Creates the 15-epoch seed-0 Mac baseline and runs the CSE-only tau sweep.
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

## Additional within-dataset diagnostics

- `diagnostic_extension/diagnostic_fashion_mnist.{log,json}`
  - Apple MPS Fashion-MNIST extension; at `tau_cov=0.10`, the combined condition
    changes `Acc_ft` from 0.869 to 0.000 and `Acc_rt` from 0.835 to 0.885.
- `diagnostic_extension/diagnostic_svhn.{log,json}`
  - Apple MPS SVHN extension; at `tau_cov=0.10`, the combined condition changes
    `Acc_ft` from 0.310 to 0.000 and `Acc_rt` from 0.418 to 0.441.

These are analogous within-dataset calibrated extensions, not reproductions of
the paper's cross-dataset Table 1 conditions.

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

`AUTHOR_PROTOCOL_EVIDENCE.md` preserves the detailed source-checkout protocol
explanation. The claim map under `papers/cse_replicability_study/` uses the
curated paths in this repository; `provenance/MANIFEST.json` remains the
canonical map for the initial clean evidence release.

## Exclusions

This repository intentionally excludes datasets, pretrained weights,
checkpoints, old or superseded report PDFs, demo applications, deployment
files, and incomplete or generated publication-experiment outputs. The only
committed manuscript PDF is the reviewed preprint under `output/pdf/`.
