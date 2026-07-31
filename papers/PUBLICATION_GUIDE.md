# Publication guide for the CSE replicability study

Verified against official venue pages on 2026-07-31. This guide applies to the
evidence-scoped manuscript in `papers/cse_replicability_study/main.tex`. The paper is an
independent audit of the public CIFAR-10 README protocol plus a calibrated diagnostic
extension. It is not a reproduction of the paper's cross-dataset Table 1 protocol, and
it does not claim that the available combined CSE-plus-recalibration runs isolate CSE's
incremental effect.

## Viable publication routes

| Route | Current status | Fit and constraint |
|---|---|---|
| [TMLR](https://jmlr.org/tmlr/) | Rolling submissions | Reproducibility studies are in scope. Submission is double-blind and must use the official TMLR LaTeX template. Claims must be supported by the submitted evidence; reducing claims is an accepted way to resolve evidence gaps. |
| [arXiv](https://arxiv.org/) | Preprint route | Appropriate for a public technical report after the PDF, source, artifact license, and public evidence links are ready. A preprint is not peer review. TMLR permits arXiv posting, but the anonymous TMLR submission must not link to an identified version. |
| [MLRC at NeurIPS 2026](https://neurips.cc/Conferences/2026/CallForReproducibility) | Decision-dependent, not a direct submission route | A paper must first be accepted by TMLR within the eligibility window and the 2026 hard deadline is 2026-09-30 AoE. The 2026 expression-of-interest soft deadline has passed, so this should not be treated as the primary plan. |
| [WIPE-OUT 2026](https://aiimlab.org/events/ECML_PKDD_2026_WIPE-OUT_2_Workshop_on_Machine_Unlearning_and_Privacy_Preservation) | Closed | The extended paper deadline was 2026-06-19 AoE and the camera-ready date was 2026-07-20. Do not plan around a late submission unless the organizers publicly reopen the track. |

## Selected path: arXiv preprint first

1. Prepare the author-visible **arXiv** preprint and its minimal TeX source package.
   The account-bound submission, license choice, and attestations remain with the author.
2. Preserve the current scientific scope. The existing evidence supports a careful
   README-protocol audit and calibrated diagnostic report; it does not support a causal
   claim that CSE, rather than retain-only recalibration, drives the calibrated outcome.
3. Create a public, sanitized artifact snapshot from the exact evidence listed in
   `papers/cse_replicability_study/CLAIMS_AND_EVIDENCE.md`. Do not expose absolute local
   paths, usernames, editor metadata, secrets, caches, large checkpoints, or unrelated
   Hugging Face deployment material.
4. Compile and visually inspect the final PDF, then verify every artifact link from a
   clean environment before submission.

## Concrete non-experimental blockers

- **Account and category:** confirm the submitting arXiv account, endorsement status,
  primary category, and any cross-list.
- **License and authorship metadata:** select the arXiv distribution license, confirm the
  exact author name, affiliation, contact address, acknowledgments, funding, conflicts,
  and any required AI-use disclosure before external release.
- **Rights and attestations:** confirm the right to post the manuscript and supporting
  artifacts, every author's consent, and the submission agreement.
- **Final arXiv preview:** inspect arXiv's own compiled PDF and verify that its metadata,
  citations, links, tables, and page count match the reviewed local version.

These are packaging and submission decisions, not requests to rerun completed experiments.

## Evidence used by the manuscript

| File | Supported use |
|---|---|
| `evidence/readme_protocol/reproduce_cifar10_run2.log` | README-default Mac result after the documented loader/device patch |
| `evidence/diagnostic_extension/diagnostic_strong_rerun.json` | Mac MPS stronger-baseline sweep without recalibration |
| `evidence/diagnostic_extension/diagnostic_fix1_fix2.json` | Mac MPS combined CSE-plus-recalibration sweep |
| `evidence/cuda_raw/colab_readme_run.log` | Raw NVIDIA CUDA confirmation of the default CIFAR-10 direction |
| `evidence/cuda_raw/colab_diagnostic.json` | Raw NVIDIA CUDA combined calibrated diagnostic |
| `evidence/diagnostic_extension/diagnostic_fashion_mnist.json` | Apple MPS within-dataset Fashion-MNIST extension |
| `evidence/diagnostic_extension/diagnostic_svhn.json` | Apple MPS within-dataset SVHN extension |
| `patches/reproduce_cifar10_fix.diff` | Exact MPS fallback and head-loader shuffle patch |
| `evidence/AUTHOR_PROTOCOL_EVIDENCE.md` | Provenance and protocol boundary |

The `publication_experiments/raw_results/smoke_local/` grid is execution-validation
evidence only. Its 13% baseline is intentionally excluded from manuscript inference.

## Reviewed local build

```bash
cd papers/cse_replicability_study
tectonic --keep-intermediates --outdir ../../tmp/pdfs main.tex
```

The reviewed author-visible PDF is written to
`output/pdf/CSE_Replicability_Study_Preprint.pdf`. The minimal arXiv upload list and
proposed web-form metadata are recorded in
`papers/cse_replicability_study/ARXIV_SUBMISSION.md`.

For a later TMLR submission, migrate the content to the official anonymous TMLR template
and remove identified artifact links; do not alter its formatting rules.
