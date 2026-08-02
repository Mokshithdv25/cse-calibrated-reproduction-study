# Reproducibility contract

## Supported environment

Use Python 3.10 or 3.11 and the pinned publication environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r publication_experiments/configs/requirements-colab.txt
python -m pip install -e .
```

The runner supports `cpu`, `cuda`, and `mps`. Publication-scale runs should use
the same device family and package lock within a comparison block. Every run
records the actual device and versions; full precision float32 is the default.

## Determinism and identity

Python, NumPy, CPU PyTorch, and available accelerator RNGs are seeded. Strict
PyTorch deterministic algorithms are enabled. CIFAR-10 train/validation/test,
forget, retain, background, and probe indices have independent SHA-256 hashes.

One immutable checkpoint is created per `(backbone, forget class, seed)` under
the selected checkpoint root. Its recipe fingerprint covers the dataset,
split, backbone, baseline training recipe, and pipeline source hash. A
condition refuses a checkpoint with a mismatched recipe or state hash.

Baseline checkpoint construction uses a newly initialized classifier head on
an ImageNet-pretrained encoder. All encoder parameters are non-trainable, the
encoder and its BatchNorm modules remain in evaluation mode, and only the
classifier head is placed in training mode. Before training, the runner
snapshots every encoder parameter and buffer. Checkpoint creation fails unless
encoder parameters are byte-identical afterward and all BatchNorm
`running_mean`, `running_var`, and `num_batches_tracked` buffers are unchanged.
The checkpoint metadata records the before/after encoder and BatchNorm hashes
and the exact state names that changed.

The test suite is:

```bash
PYTHONPATH=. python -m pytest -q -p no:cacheprovider
```

## Data provenance

The configs pin the SHA-256 of `cifar-10-python.tar.gz`. The data itself is not
committed. Supply an existing root with `--data-root`, or allow torchvision to
download it where the full config permits. Results record both archive and
split hashes.

## Checkpoint and result policy

Generated data, checkpoints, and run outputs are Git-ignored. Preserve them on
durable storage for real experiments. Do not manually rename files inside a
run bundle: completion checks require the schema in `RESULT_SCHEMA.md`.

`--resume` skips complete bundles. It does not mutate a partial or failed
bundle. A rerun after failure must use a new output root, retaining the failed
bundle as provenance.

## Scientific boundary

The original README-protocol and calibrated diagnostic evidence remain
historical observations. They do not become causal evidence through this new
code. Likewise, a CPU smoke run demonstrates only that the pipeline executes;
it cannot update the manuscript's scientific conclusion.
