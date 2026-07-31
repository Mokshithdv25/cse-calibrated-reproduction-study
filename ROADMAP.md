# Scientific roadmap

## Current evidence level

The repository currently supports an independent, single-class descriptive
audit:

- the public within-CIFAR-10 default protocol failed in the observed runs;
- a combined smaller-tau plus retain-only head-recalibration extension improved
  original-head forget and retain metrics;
- the incremental contribution of CSE remains unidentified.

This is a defensible starting point for a workshop-style protocol report or
preprint only if the limitations remain prominent. It is not represented as a
completed conference submission.

## Gate 1: minimal causal ablation

Use one byte-identical baseline checkpoint and the same fixed data indices for:

| CSE | Retain-only head recalibration | Condition |
|---|---|---|
| off | off | Baseline |
| off | on | Recalibration only |
| on (`tau=0.10`) | off | CSE only |
| on (`tau=0.10`) | on | CSE plus recalibration |

Required integrity checks:

- record checkpoint file and state-dict hashes;
- restore the same state before every condition;
- confirm zero forget-class examples enter recalibration;
- remove all edit hooks before the next condition;
- reuse identical train/evaluation indices;
- save one immutable JSON result per condition.

## Gate 2: feature recoverability

Freeze each resulting encoder, train an identical fresh linear probe on a fixed
balanced all-class training split, and evaluate on a disjoint test split.
Report overall, forget-class, and retain-class probe accuracy plus the confusion
matrix. This distinguishes original-head suppression from loss of recoverable
encoder information.

## Gate 3: robustness and controls

After Gate 1 and Gate 2 work end to end:

- run at least three prespecified seeds;
- expand beyond `airplane` to several forget classes;
- add matched random-subnet and no-op edit controls;
- run MIA for the principal conditions and document attack construction;
- report paired effects, means, standard deviations, and confidence intervals.

## Claim decision

- If recalibration-only matches CSE plus recalibration and a fresh probe recovers
  the forget class, frame the result as classifier-head suppression and an
  evaluation confound.
- If CSE produces a consistent incremental probe-level effect beyond
  recalibration and random subnets, report that effect with uncertainty.
- If effects reverse across seeds/classes, make protocol instability the
  central finding.

Do not claim complete unlearning without supporting privacy evidence, and do
not claim Table 1 reproduction unless the exact cross-dataset protocol is
implemented and validated.
