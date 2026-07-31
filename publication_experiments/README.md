# CSE publication experiments

This directory is an additive, evidence-preserving experiment pipeline for the
independent audit of Contrastive Subnet Erasure (CSE). It does not replace the
public README experiment, the existing diagnostic evidence, or
`papers/cse_replicability_study/main.tex`.

The primary question is whether CSE causes forgetting beyond retain-only
classifier-head recalibration. The runner therefore restores one byte-identical
baseline checkpoint before every condition and evaluates a factorial design:

| Encoder edit | Head recalibration | Condition |
|---|---|---|
| off | off | `baseline` |
| off | on | `recalibration_only` |
| CSE | off | `cse_only` |
| CSE | on | `cse_plus_recalibration` |

Matched random-subnet, no-op, and frozen-forget-logit controls are included.
Every completed run is saved atomically as one JSON document. Missing metrics
are represented as JSON `null`, never as zero.

## Quick start

```bash
python publication_experiments/scripts/run_publication_suite.py \
  --config publication_experiments/configs/resnet18_stage1.yaml \
  --output publication_experiments/raw_results \
  --resume
```

Before any expensive run:

```bash
python -m pytest -q publication_experiments/tests
python publication_experiments/scripts/run_publication_suite.py \
  --config publication_experiments/configs/resnet18_stage1.yaml \
  --output publication_experiments/raw_results \
  --write-grid-only
```

See `RUNBOOK.md` for the staged Colab/Drive workflow.

## Scientific status

The local smoke grid completed all 10 expected runs and passed its integrity
checks, but its deliberately tiny data split and undertrained baseline make it
execution-validation evidence only. Existing diagnostic JSON/log files are not
silently imported into this pipeline because they do not contain the complete
matched factorial grid, feature probes, and causal controls.

The independent diagnostic manuscript may be revised against those preserved
legacy evidence files when it is explicitly scoped as a README-protocol audit
and calibrated extension. It must not use smoke-grid values for scientific
inference or claim that the calibrated legacy runs isolate the effect of CSE.
Any future manuscript claims based on this factorial pipeline remain gated on a
complete, validated publication-scale grid.

## Directory policy

- `raw_results/`: append-only, one result JSON per run.
- `checkpoints/`: one immutable baseline per backbone/forget-class/seed.
- `aggregated_results/`, `figures/`, `tables/`: derived and reproducible.
- `manifests/`: source, environment, grid, and dataset provenance.
- Existing repository evidence and manuscript files are never written by this
  pipeline.
