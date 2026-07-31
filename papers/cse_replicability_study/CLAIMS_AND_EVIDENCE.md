# CSE replicability study: claims and evidence map

This file is the submission-audit index for `main.tex`. It separates the upstream
README protocol, the independent calibrated diagnostic extension, and execution-only
publication-pipeline smoke artifacts. A claim should not appear in the manuscript unless
its scope and supporting artifact are listed here.

## Protocol boundary

| Manuscript claim | Evidence | Allowed wording |
|---|---|---|
| Repository provenance is upstream commit `a8462398a987bc9f5629aa4b1fa4e6e831d322`. | `evidence/AUTHOR_PROTOCOL_EVIDENCE.md`; `publication_experiments/manifests/source_provenance.json` | Exact provenance for this checkout and study. |
| The public README command evaluates within CIFAR-10, while the CVPR paper describes cross-dataset semantic probes. | `README.md`; `scripts/reproduce_cifar10.py`; `assets/CSE_CVPR2026_paper.pdf`, Section 4; `evidence/AUTHOR_PROTOCOL_EVIDENCE.md` | “README-protocol audit,” not “Table 1 reproduction.” |
| The synthetic quickstart is a plumbing sanity check, not real-data evidence. | `examples/quickstart.py`; `evidence/AUTHOR_PROTOCOL_EVIDENCE.md` | Never use quickstart output as support for `Acc_ft`, `Acc_rt`, H-Mean, or MIA claims. |

## Original README-protocol evidence

| Claim | Primary artifact | Exact supported result |
|---|---|---|
| The initial unshuffled head-finetune run was invalid because the ordered loader collapsed the classifier. | `evidence/readme_protocol/reproduce_cifar10_initial_unshuffled.log`; `patches/reproduce_cifar10_fix.diff`; `scripts/reproduce_cifar10.py` | Implementation finding limited to the public script's head-finetune loader. |
| After the shuffle fix, the README-default Mac MPS run moved metrics in the undesired direction. | `evidence/readme_protocol/reproduce_cifar10_run2.log` | Original: `Acc_ft=0.849`, `Acc_rt=0.794`; CSE: `Acc_ft=0.980`, `Acc_rt=0.582`; selected `381/512` channels. |
| A stronger-baseline Mac MPS sweep without recalibration showed the same direction across tested thresholds. | `evidence/diagnostic_extension/diagnostic_strong_rerun.json`; `evidence/diagnostic_extension/diagnostic_strong_rerun.log` | Baseline: `0.808/0.809`; at `tau_cov=0.85`: `0.951/0.646`, selected `380/512`; all tested `tau_cov` values increased `Acc_ft`. |
| NVIDIA CUDA confirmed the default CIFAR-10 direction. | `evidence/cuda_raw/colab_readme_run.log` | Baseline `Acc_ft=0.808`, `Acc_rt=0.809`; default CSE without recalibration `0.951/0.645`, selected `380/512`; device recorded as NVIDIA RTX PRO 6000 Blackwell Server Edition. |

## Calibrated diagnostic extension

Every result in this section combines a CSE encoder edit with three epochs of retain-only
head recalibration. The current evidence has no publication-scale recalibration-only
control. Therefore these artifacts support a combined-condition result, not a claim that
CSE caused the improvement.

| Claim | Primary artifact | Exact supported result |
|---|---|---|
| The combined condition produces near-zero forget accuracy on CIFAR-10 Mac MPS with retain accuracy near the baseline. | `evidence/diagnostic_extension/diagnostic_fix1_fix2.json` | At `tau_cov=0.10`: `Acc_ft 0.808 -> 0.005`, `Acc_rt 0.809333 -> 0.820556`, selected `20/512`. |
| CUDA qualitatively confirms the calibrated CIFAR-10 direction. | `evidence/cuda_raw/colab_diagnostic.json` | At `tau_cov=0.20`: `Acc_ft 0.808 -> 0.000`, `Acc_rt 0.809 -> 0.819`, selected `49/512`; this job's baseline is not byte-identical to the separate default CUDA job. |
| An analogous within-dataset Fashion-MNIST diagnostic shows forget suppression and improved retain accuracy on Apple MPS. | `evidence/diagnostic_extension/diagnostic_fashion_mnist.json` | At `tau_cov=0.10`: `Acc_ft 0.869 -> 0.000`, `Acc_rt 0.834556 -> 0.884889`. |
| An analogous within-dataset SVHN diagnostic shows forget suppression with modest retain improvement at one threshold on Apple MPS. | `evidence/diagnostic_extension/diagnostic_svhn.json` | At `tau_cov=0.10`: `Acc_ft 0.309865 -> 0.000`, `Acc_rt 0.417570 -> 0.440644`. Other tested thresholds do not all improve retain accuracy. |

## Explicit exclusions

- Superseded generated reports are excluded from this repository and are not sources for
  manuscript claims.
- `publication_experiments/raw_results/smoke_local/` is a complete 10-run integrity smoke
  grid, but its one-epoch, tiny-split baseline validation accuracy is 13%. Its numerical
  results are excluded from scientific inference.
- `publication_experiments/aggregated_results/` remains `PENDING`; no publication-scale
  factorial grid has been aggregated.
- Incomplete CIFAR-100 and STL-10 runs are excluded because no matching completed JSON
  result exists in the evidence package.
- MIA is missing in most diagnostic JSON files and must not be described as reproduced or
  validated beyond the specific README run that reports it.
- The unfinished `scripts/reproduce_paper_crossdataset.py` is not evidence that the
  paper's cross-dataset protocol ran.

## Public-release sanitation

Before creating a supplement, remove or rewrite absolute workstation paths from derived
smoke JSON/CSV files, exclude caches/checkpoints unless licensing and size are deliberate,
and scan all selected files for credentials and personal metadata. Do not include
`secrets.local.env.example`, editor state, deployment folders, duplicate ZIP archives, or
the unfiltered working-tree status manifest in an anonymous submission.
