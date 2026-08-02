# Phase 1 result schema

Each completed condition is stored at:

```text
<output>/CIFAR10/<backbone>/<forget_class>/seed_<n>/
  <condition>/tau_<value-or-none>/recal_<epochs>/
```

The directory is append-safe and contains:

| File | Contents |
|---|---|
| `config.yaml` | Fully resolved run config, command, device, and checkpoint hashes |
| `metrics.json` | Run identity, group metrics, state/data invariants, and provenance |
| `predictions_train.npz` | Ordered indices, labels, logits, and forget/retain group |
| `predictions_test.npz` | Ordered indices, labels, logits, and forget/retain group |
| `embeddings_pre.npz` | Fixed test subset before editing: indices, labels, embeddings |
| `embeddings_post.npz` | The identical subset after the condition |
| `selected_channels.json` | Selected indices, binary mask, count, and hook cleanup |
| `environment.txt` | Python, package, hardware, and device information |
| `git_state.txt` | Commit, branch, remotes, status, and diff stat |
| `stdout.log` | Run events, hashes, selected count, and elapsed time |
| `timing.json` | UTC start/end, elapsed seconds, and device |
| `status.json` | `running`, `failed`, or final `completed` state |

The prediction metrics are reported for train and test, each split into
`overall`, `forget`, and `retain` groups. Every group includes count, accuracy,
cross-entropy, expected calibration error, multiclass Brier score, predictive
entropy, and mean confidence. Top-level `acc_ft`, `acc_rt`, forget success, and
the harmonic mean preserve the manuscript's metric convention.

NPZ ordering is explicit: row `i` in `logits` corresponds to `indices[i]` and
`labels[i]`. Embedding pre/post files use exactly matching indices and labels.
The embedding subset size is configured per class to keep bundles tractable.

JSON uses finite numbers or `null`; missing values are never encoded as zero.
Aggregation verifies that all matched cells share checkpoint and split hashes.
`python -m experiments.validate` additionally requires every configured cell,
matching pre/post encoder hashes (including BatchNorm buffers), zero active
hooks, zero recalibration forget samples, and final `completed` status.
