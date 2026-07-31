# Publication experiment runbook

## 1. Create a clean runtime

Use Python 3.10 or 3.11 and install the exact repository requirements plus:

```bash
python -m pip install -r requirements.txt
python -m pip install pandas matplotlib pytest
```

Full precision is the default. CUDA is recommended for the experiment suite.
CPU/MPS can be used for integrity tests and deliberately small smoke runs.

## 2. Verify provenance and data

The original checkout commit and pre-existing working-tree patch are stored in
`manifests/source_provenance.json` and `manifests/upstream_worktree.patch`.
Do not apply that patch twice. The runner records the live commit, live diff
hash, CIFAR-10 archive checksum, package versions, hardware, and command in
every result.

## 3. Run integrity tests

```bash
python -m pytest -q publication_experiments/tests
```

An integrity failure is fatal. Do not proceed to Stage 1 until all tests pass.

## 4. Smoke test

The smoke configuration uses a small balanced subset and is for execution
validation only:

```bash
python publication_experiments/scripts/run_publication_suite.py \
  --config publication_experiments/configs/resnet18_smoke.yaml \
  --output publication_experiments/raw_results/smoke \
  --resume
```

Never pool smoke results with publication results.

## 5. Stage 1

```bash
python publication_experiments/scripts/run_publication_suite.py \
  --config publication_experiments/configs/resnet18_stage1.yaml \
  --output publication_experiments/raw_results/stage1 \
  --resume

python publication_experiments/scripts/aggregate_results.py \
  --config publication_experiments/configs/resnet18_stage1.yaml \
  --input publication_experiments/raw_results/stage1 \
  --output publication_experiments/aggregated_results/stage1
```

Inspect `completeness_report.md`. Stage 2 is allowed only when it reports no
missing, failed, or duplicate runs and the no-op and restoration checks pass.

## 6. Stage 2

```bash
python publication_experiments/scripts/run_publication_suite.py \
  --config publication_experiments/configs/resnet18_core.yaml \
  --output publication_experiments/raw_results/core \
  --resume
```

The runner writes each JSON immediately and uses an atomic rename. Re-running
with `--resume` skips only schema-valid completed runs whose experiment
fingerprint matches the current config.

## 7. Backbone validation

Run `efficientnet_b0_validation.yaml` only after verifying the declared edit
layer (`features.8`) produces a two-dimensional 1280-feature representation
after pooling and the baseline validation metrics are adequate.

## 8. Aggregate and render

```bash
python publication_experiments/scripts/aggregate_results.py \
  --config publication_experiments/configs/resnet18_core.yaml \
  --input publication_experiments/raw_results/core \
  --output publication_experiments/aggregated_results

python publication_experiments/scripts/generate_figures.py \
  --input publication_experiments/aggregated_results/results.csv \
  --output publication_experiments/figures

python publication_experiments/scripts/generate_tables.py \
  --input publication_experiments/aggregated_results/results.csv \
  --output publication_experiments/tables
```

Plots and tables always read derived result files; values are never typed by
hand.

## 9. Interpret and revise

`aggregate_results.py` writes `SCIENTIFIC_CONCLUSION.md` with supporting and
contradicting evidence. It remains explicitly `PENDING` until the required
grid is complete. Only then create
`papers/cse_replicability_study/main_publication_revision.tex`; never overwrite
`main.tex`.

## Recovery rules

- Keep the output directory on Google Drive in Colab.
- Resume from JSON results and immutable baseline checkpoints.
- If a checkpoint hash differs from its sidecar manifest, stop and retrain that
  baseline under a new output directory; do not silently replace it.
- If any hook remains after a condition, stop the suite.
- If a result is corrupt, move it aside manually and rerun. The runner will not
  overwrite it.
