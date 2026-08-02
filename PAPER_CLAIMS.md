# Paper claim policy

This file separates claims supported by completed archived evidence from claims
that the new factorial pipeline is designed to test.

## Currently supported

1. The audited public within-CIFAR-10 README protocol with default
   `tau_cov=0.85` did not produce the desired forgetting/retention direction in
   the preserved Mac and CUDA runs.
2. A combined extension using smaller `tau_cov` and three epochs of retain-only
   head recalibration produced the desired measured direction on Mac and CUDA.
3. Those combined runs do not isolate the incremental effect of CSE because a
   matched recalibration-only cell was absent.
4. The public script is a within-CIFAR-10 workflow, not a reproduction of the
   paper's cross-dataset Table 1 protocol.

These claims map to preserved source files in
`papers/cse_replicability_study/CLAIMS_AND_EVIDENCE.md` and
`reports/claim_evidence_map.json`.

## Pending Phase 1 evidence

The new A/B/C/D runner can support a claim about CSE's incremental effect only
after the complete publication-scale grid passes all checkpoint, split,
contamination, encoder-freeze, hook-cleanup, and baseline-quality checks.

The relevant estimands are reported per metric:

- `B - A`: pure CSE effect;
- `C - A`: pure recalibration effect;
- `D - B`: recalibration effect after CSE;
- `D - C`: CSE effect after recalibration;
- `(D - C) - (B - A)`: interaction.

No smoke-test value may appear in a scientific result table. No statement that
CSE erases encoder information is permitted from original-head accuracy alone;
that requires the later fresh-probe and feature-recoverability analyses.

## Not yet supported

- broad effectiveness across classes, datasets, architectures, or layers;
- superiority to matched random-channel or magnitude-based edits;
- head-aware mechanistic explanations;
- privacy guarantees or feature-level erasure;
- reproduction of the paper's cross-dataset headline results.

Those are later-phase questions and must not be inferred from Phase 1.
