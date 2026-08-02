# Calibrated CSE Reproduction Study

Independent, evidence-backed audit of the public Contrastive Subnet Erasure
(CSE) CIFAR-10 workflow, with a clearly separated calibrated diagnostic
extension.

> **Scientific status:** this repository contains an arXiv-ready independent
> preprint package for a descriptive protocol audit and calibrated diagnostic
> extension. It is not peer reviewed, not a causal study of CSE versus
> classifier-head recalibration, and not a reproduction of the paper's
> cross-dataset Table 1.

## Research question

What happens when an independent researcher runs the public CSE repository's
within-CIFAR-10 workflow, and does the later calibrated extension demonstrate
forgetting beyond what retain-only classifier-head recalibration would cause by
itself?

The archived evidence answers the first part and motivates—but does not answer—
the second:

1. The public README-style workflow with the repository-default
   `tau_cov=0.85` moved the measured metrics in the wrong direction.
2. A later diagnostic extension using a smaller `tau_cov` and three epochs of
   retain-only classifier-head recalibration produced near-zero forget-class
   accuracy while retaining approximately 0.82 retain-set accuracy.
3. Because the extension changed tau and recalibration together and has no
   matched recalibration-only control, it does not isolate CSE's incremental
   effect.

## Verified observations

All values below are transcribed from committed raw logs or JSON files. Lower
`Acc_ft` is the desired forgetting direction; higher `Acc_rt` is the desired
retention direction.

| Protocol and platform | Before `Acc_ft` / `Acc_rt` | After `Acc_ft` / `Acc_rt` | Selected channels | Interpretation |
|---|---:|---:|---:|---|
| README-style, 2-epoch head, Mac MPS, default `tau=0.85` | 0.849 / 0.794 | 0.980 / 0.582 | 381/512 | Public workflow failed in this audit |
| Strong 15-epoch baseline, Mac MPS, CSE-only `tau=0.85` | 0.808 / 0.809 | 0.951 / 0.646 | 380/512 | Failure persisted with a stronger head |
| Same saved Mac baseline, `tau=0.10` + 3-epoch retain-only recalibration | 0.808 / 0.809 | 0.005 / 0.821 | 20/512 | Combined extension improved the measured direction |
| CUDA confirmation, default `tau=0.85` | 0.808 / 0.809 | 0.951 / 0.645 | 380/512 | Qualitatively confirmed the default failure |
| CUDA diagnostic, `tau=0.10` + retain-only recalibration | 0.808 / 0.809 | 0.001 / 0.816 | 20/512 | Qualitatively confirmed the combined result |

The two CUDA jobs trained separate nominally identical seed-0 baselines. Their
reported baseline metrics match, but the CUDA checkpoint was not preserved, so
byte-identical checkpoint identity cannot be established.

## Contributions of this repository

- Preserves the public-protocol failure and calibrated-extension evidence as
  distinct experimental conditions.
- Records the upstream commit and the exact local patch that added an Apple MPS
  fallback and shuffled classifier-head training.
- Provides a checkpoint-reusing tau-sweep harness with optional retain-only
  head recalibration.
- Publishes checksums and raw CUDA logs without distributing datasets,
  pretrained weights, or checkpoints.
- States the minimum matched causal experiment required before making a
  stronger CSE-specific claim.

## Publication package

- [Reviewed six-page preprint PDF](output/pdf/CSE_Replicability_Study_Preprint.pdf)
- [LaTeX source and arXiv handoff](papers/cse_replicability_study/)
- [Claim-to-evidence map](papers/cse_replicability_study/CLAIMS_AND_EVIDENCE.md)
- [Publication and submission guide](papers/PUBLICATION_GUIDE.md)
- [Tested factorial experiment pipeline](publication_experiments/)
- [Unified Phase 1 factorial runner](EXPERIMENTS.md)
- [Phase 1 implementation audit](experiments/IMPLEMENTATION_AUDIT.md)
- [Reproducibility contract](REPRODUCIBILITY.md)
- [Phase 1 artifact schema](RESULT_SCHEMA.md)
- [Machine-readable claim map](reports/claim_evidence_map.json)
- [Google Colab Phase 1 pilot runbook](COLAB_PILOT.md)

The manuscript reports only the completed README-protocol and calibrated
diagnostic evidence. The factorial pipeline's completed small-data smoke grid
validates execution integrity only; its values are excluded from manuscript
inference. No arXiv upload, license selection, or account-bound attestation is
represented by this repository.

## Reproduce the documented protocols

Use Python 3.10 or 3.11 in a clean environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
```

The commands download CIFAR-10 and torchvision's ImageNet-pretrained ResNet-18
weights. Generated data, checkpoints, and runs are ignored by Git.

### 1. Public README-style within-CIFAR-10 workflow

```bash
python scripts/reproduce_cifar10.py \
  --backbone resnet18 \
  --forget-class airplane \
  --related bird ship \
  --data ./data \
  --seed 0
```

### 2. Strong baseline and CSE-only tau sweep

```bash
python scripts/diagnose_cifar10.py \
  --head-epochs 15 \
  --tau-cov 0.85 0.60 0.50 0.40 \
  --skip-mia \
  --save-checkpoint checkpoints/diag_baseline_strong.pt \
  --out runs/diagnostic_strong.json \
  --seed 0
```

### 3. Combined calibrated diagnostic extension

```bash
python scripts/diagnose_cifar10.py \
  --load-checkpoint checkpoints/diag_baseline_strong.pt \
  --tau-cov 0.30 0.20 0.10 0.05 \
  --recalibrate-epochs 3 \
  --skip-mia \
  --out runs/diagnostic_tau_plus_recalibration.json \
  --seed 0
```

The third command is a **combined CSE plus recalibration extension**. It must
not be described as a CSE-only result.

## Evidence and provenance

- [`evidence/README.md`](evidence/README.md) maps each claim to raw evidence.
- [`provenance/MANIFEST.json`](provenance/MANIFEST.json) records checksums,
  upstream provenance, missing metadata, and the excluded checkpoint hash.
- [`patches/reproduce_cifar10_fix.diff`](patches/reproduce_cifar10_fix.diff)
  records the local change relative to upstream.
- [`NOTICE`](NOTICE) records code attribution and the independent-study status.
- [`provenance/PUBLICATION_PACKAGE.md`](provenance/PUBLICATION_PACKAGE.md)
  records how the reviewed publication package was integrated and what remains
  excluded.

## Limitations

- One CIFAR-10 forget class (`airplane`) and seed 0 dominate the current
  evidence.
- There is no matched recalibration-only condition.
- The calibrated runs skipped MIA, and no encoder feature-recoverability probe
  was run.
- CUDA checkpoint identity, exact CUDA package versions, driver information,
  and runtime duration were not preserved.
- The CUDA default and calibrated jobs trained separate nominally identical
  seed-0 baselines; matching reported metrics do not establish byte identity.
- The public script evaluates within CIFAR-10; it does not implement the
  paper's CIFAR-10-to-ImageNet cross-dataset Table 1 protocol.
- Near-zero accuracy from the original classifier head does not by itself prove
  that forget-class information was erased from the encoder.

## Roadmap to stronger claims

See [`ROADMAP.md`](ROADMAP.md). The next decision point is a matched four-cell
factorial experiment on one byte-identical checkpoint:

1. baseline,
2. retain-only recalibration,
3. CSE-only at `tau=0.10`,
4. CSE plus the same recalibration.

A fresh linear probe is required to test feature recoverability. Multiple
seeds/classes, random-subnet controls, and MIA should follow only after this
minimal causal ablation passes its integrity checks.

## License and attribution

The included CSE implementation is derived from
[`VishalPramanik/CSE`](https://github.com/VishalPramanik/CSE) at commit
`a8462398a987bc9f5629aa4b1fa4e6a6e831d322` and remains under its MIT License.
This independent study is not endorsed by the original authors.
