# Source provenance

- Upstream repository: <https://github.com/VishalPramanik/CSE>
- Upstream branch: `main`
- Upstream commit: `a8462398a987bc9f5629aa4b1fa4e6a6e831d322`
- Study repository: <https://github.com/Mokshithdv25/cse-calibrated-reproduction-study>
- License: MIT; see `LICENSE` and `NOTICE`

The public-protocol script differs from upstream by the patch in
`patches/reproduce_cifar10_fix.diff`, which adds Apple MPS selection and enables
shuffling for classifier-head training. The diagnostic harness and study
documentation are independent extensions.

The source checkout used to prepare this package was intentionally not used as
the Git repository for this study because it contained a dirty mixture of
upstream code, datasets, checkpoints, demos, manuscripts, and incomplete
experiments. This repository was assembled as a selective clean export.
