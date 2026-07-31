# arXiv submission handoff

This is a preparation record, not proof of submission. The author must complete the
account-bound arXiv workflow, select a license, review the arXiv-generated PDF, and make
all required attestations.

## Source upload

Upload only these files from this directory:

- `main.tex` - top-level manuscript source
- `references.bib` - bibliography database
- `main.bbl` - generated bibliography fallback, if present in the reviewed commit

Do not include `main.pdf`, Markdown audit files, Git metadata, logs, auxiliary files,
datasets, checkpoints, caches, or repository evidence in the arXiv TeX source archive.
The public repository is the supporting artifact; arXiv will compile the manuscript
source separately.

Processor: **PDFLaTeX**. The source uses only standard TeX Live packages and no external
figures.

## Proposed metadata

Copy as ASCII text and verify against the rendered manuscript.

**Title**

An Independent Audit of Contrastive Subnet Erasure under its Public CIFAR-10 README Protocol: Default-Configuration Outcomes and Calibrated Diagnostic Extensions

**Authors - confirmation required**

Mokshith D. V. (W. P. Carey School of Business, Arizona State University)

arXiv requires the author's conventional current identity and affiliation. Confirm the
exact full name/family name, whether this affiliation is current, whether this is the
complete author list, and that every author consents before submission.

**Abstract**

We report an independent replicability study of Contrastive Subnet Erasure (CSE), a training-free class-level unlearning method, using its official public GitHub repository. Under the public CIFAR-10 README protocol with ResNet-18, the repository default (tau_cov=0.85) increases forget-set test accuracy from 0.808 to 0.951 on GPU while decreasing retain-set accuracy from 0.809 to 0.645 and selecting 74% of layer4 channels. We verify an unshuffled classifier-head finetuning bug that invalidates an early run, observe broad subnet selection at the default threshold, and investigate feature-head mismatch as a diagnostic hypothesis. A diagnostic extension combining smaller coverage thresholds with three epochs of retain-only head recalibration produces forget accuracy at or below 0.005 while retaining approximately 0.82 accuracy on CIFAR-10. The calibrated CIFAR-10 direction is observed on Apple MPS and NVIDIA CUDA, with analogous within-dataset results on Fashion-MNIST and SVHN using Apple MPS. These combined runs do not isolate the incremental contribution of CSE from recalibration. We do not claim reproduction of the paper's cross-dataset CIFAR-to-ImageNet protocol; the contribution is a documented audit of the implemented README protocol and calibrated diagnostic evidence.

**Comments**

Independent replicability study. 6 pages, 4 tables. Code and evidence: https://github.com/Mokshithdv25/cse-calibrated-reproduction-study

Confirm the page count again in arXiv's rendered preview. If the repository URL will not
remain the artifact location, replace it before submission.

**Categories - author must confirm**

- Proposed primary: `cs.LG` (Machine Learning)
- Proposed cross-list: `cs.CV` (Computer Vision and Pattern Recognition)

Category selection is ultimately the submitter's responsibility and may require
endorsement for the selected archive.

**Fields expected to remain empty for version 1**

- Journal reference: none (the study is not yet published)
- DOI: none
- Report number: none unless Arizona State University supplied one
- MSC classification: not applicable
- ACM classification: optional; no value proposed

## Account-bound confirmations still required

1. Exact author name, family name, author order, and complete author list.
2. Current affiliation and whether the ASU email may appear publicly in the PDF.
3. arXiv account ownership, author registration/ORCID linkage if desired, and category
   endorsement status.
4. Primary category and any cross-list.
5. The arXiv distribution license. No license has been selected or accepted in this repo;
   arXiv states that the submitter's license choice is irrevocable.
6. Rights to post all manuscript text and supporting artifacts, author consent, funding
   or institutional obligations, conflicts, and any required disclosure of writing tools.
7. Final review of arXiv's compiled PDF and acceptance of the submission agreement.

## Final source hygiene check

- Confirm the uploaded source contains only `main.tex`, `references.bib`, and optionally
  the matching `main.bbl`.
- Confirm the title, author list, abstract, and comments match the web-form metadata.
- Confirm citations, tables, page count, PDF metadata, and hyperlinks in arXiv's preview.
- Confirm there are no secrets, private paths, editor comments, hidden files, or unrelated
  artifacts in the upload.
