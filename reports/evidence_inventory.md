# Evidence inventory

This inventory separates evidence fit for a manuscript claim from diagnostic,
superseded, incomplete, and execution-only material. “Publication-ready” means
the artifact is usable for its stated limited purpose; it does not expand that
purpose into a broader causal claim.

| Evidence family | Classification | Permitted use |
|---|---|---|
| Original README protocol Mac MPS run | Preserved but superseded | Protocol provenance only |
| Early unshuffled-head failure evidence | Excluded from scientific inference | Negative diagnostic and audit trail only |
| Corrected README run | Publication-ready | README-protocol reproduction evidence |
| CUDA default-CSE confirmation | Valid but diagnostic only | Device confirmation, not factorial causal evidence |
| Mac tau sweep without recalibration | Valid but diagnostic only | Sensitivity diagnostic |
| Mac and CUDA calibrated diagnostics | Valid but diagnostic only | Combined-protocol diagnostic |
| Fashion-MNIST diagnostics | Valid but diagnostic only | Cross-dataset diagnostic, not Table 1 reproduction |
| SVHN diagnostics | Valid but diagnostic only | Cross-dataset diagnostic, not Table 1 reproduction |
| CPU smoke tests | Excluded from scientific inference | Execution validation only |
| Fourteen-condition seed-0 factorial pilot | Publication-ready | Validated pilot; no multi-seed or multi-class generalization |
| Original 110-condition five-seed gate | Incomplete | 55 non-recalibrated cells usable; 55 recalibrated cells need recorded proof |
| Feature-probe artifacts | Incomplete | Preserve; infer only after combined validation |
| Matched-random controls | Incomplete | Non-recalibrated cells usable; recalibrated cells need recorded proof |
| Manuscript, claims map, publication guide, arXiv package | Publication-ready | Current pre-gate package; update only after validated aggregation review |

The corrected README run and calibrated diagnostic evidence answer different
questions. The former audits the public protocol; the latter tests a stated
retain-only recalibration extension. Neither Fashion-MNIST nor SVHN diagnostic
work is represented as a reproduction of the paper's original cross-dataset
Table 1. Historical failures and CPU smoke runs are explicitly excluded from
scientific inference.
