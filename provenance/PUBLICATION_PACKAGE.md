# Publication-package provenance

The arXiv-ready materials in this repository were integrated on 2026-07-31 from
the reviewed local CSE publication commit
`efe6051350e43876254b3da4c8ed1c1c7fa02b0d`.

The destination repository's existing calibrated-study framing, curated raw
evidence layout, protocol-safe scripts, license, and initial history were
preserved. The upstream repository README and upstream Git internals were not
copied.

## Integrated material

- Author-visible LaTeX manuscript, bibliography, generated `main.bbl`, arXiv
  handoff metadata, claim-to-evidence map, and reviewed PDF.
- Completed Fashion-MNIST and SVHN within-dataset calibrated diagnostics.
- The initial invalid unshuffled README run and the original strong-baseline
  Mac diagnostic pair.
- Diagnostic scripts for Fashion-MNIST, SVHN, and the CUDA/Colab workflow.
- The tested factorial publication-experiment pipeline, configs, schemas,
  manifests, and integrity tests. Generated smoke outputs are excluded from
  the commit and from manuscript inference.

Where the source package used flat evidence paths, documentation was adapted
to this repository's curated `readme_protocol/`, `diagnostic_extension/`, and
`cuda_raw/` layout. The raw CUDA evidence already present here remains the
source of truth; a rounded local summary JSON was not substituted for it.

## Deliberate exclusions

- Datasets, pretrained weights, model checkpoints, and caches.
- ZIP archives and generated evidence bundles.
- Editor/IDE files, machine-local status manifests, secrets, and deployment
  workspaces.
- Superseded report PDFs, incomplete CIFAR-100/STL-10 work, unfinished
  cross-dataset code, and generated publication-pipeline results, figures, and
  tables.
- Upstream repository Git configuration, history, and README framing.

## Claim boundary

The package supports an independent README-protocol audit and a combined
CSE-plus-retain-only-recalibration diagnostic extension. It does not establish
CSE's incremental causal contribution, reproduce the paper's cross-dataset
Table 1 protocol, or represent peer review or arXiv submission.

## Integration validation

- 10 upstream CSE tests passed.
- 11 publication-pipeline integrity tests passed.
- Every committed JSON file parsed successfully.
- The arXiv source compiled without TeX warnings to a six-page PDF.
- All six rendered pages were inspected for clipping, overlap, table overflow,
  and unreadable glyphs.
- The arXiv abstract is ASCII and 1,292 characters.

Reviewed artifact hashes:

- PDF SHA-256: `4c612ddf299f0506a3c212f2be50517332be2d2e74e88b56ad8358210ff30c20`
- `main.tex` SHA-256: `774568a0e5bf8988419b9e3928d6f197471ae024d06d79ed5d282b7e4724c0a8`
- `main.bbl` SHA-256: `9b6d4018dfdbd912a53194acdfcc353ef65bc6f05a8c8cc077e44440ae68cd61`
- `references.bib` SHA-256: `e42c433e341b5831d8faa81325b62d223d79b037ff0c738508afdcc8471e6add`
