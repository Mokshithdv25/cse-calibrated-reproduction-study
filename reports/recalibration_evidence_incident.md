# Recalibration evidence-contract incident

## Incident statement

The five-seed publication gate should not have been launched before one real
recalibrated result artifact had passed the same final evidence validator used
for publication. That precondition was not met. This was a preventable pipeline
QA failure and consumed user time and paid G4 compute.

## Root cause

The baseline-head training path snapshotted and serialized byte-level encoder
parameter, complete encoder state, and BatchNorm buffer evidence. The
recalibration path enforced freezing in source code but did not serialize
equivalent pre/post evidence. The first final validator correctly refused to
infer historical state from current source-code safeguards, leaving 55
recalibrated artifacts without publication-grade proof.

Unit tests exercised individual safeguards, smoke tests exercised execution,
and dry runs checked grid construction. None created a real recalibrated result
bundle and passed it through the final publication validator. The repository's
pytest configuration also limited discovery to `tests/`, excluding the
publication-specific tests under `publication_experiments/tests/`. Preflight
therefore checked the intended algorithm and grid, but not the final serialized
artifact contract.

## Scope

The affected cells are the 55 conditions with recalibration:

- 5 recalibration-only cells: one per seed 0--4.
- 25 CSE-plus-recalibration cells: five seeds by tau 0.05, 0.10, 0.20, 0.40,
  and 0.85.
- 25 matched-random-plus-recalibration cells: the same five seeds and taus.

The other 55 cells remain usable and must not be rerun: 5 baselines, 25
CSE-only cells, and 25 matched-random-only cells. The original 110 result files
and five checkpoints remain preserved under the original Drive root. The known
validator checks for grid completeness, checkpoint/split consistency, baseline
encoder and BatchNorm immutability, hook cleanup, recorded zero-forget
contamination, feature-probe isolation, matched-random sizes, and the CIFAR-10
archive all passed. The missing serialized recalibration proof is the sole
known publication blocker in that gate.

## Compute impact

The full 110-condition Blackwell gate completed, but half of its result cells
cannot support publication inference until corrected evidence is recorded.
Only those 55 affected cells will be rerun. Exact corrective wall time, GPU
runtime, and storage impact will be recorded from the corrective run artifacts;
they are not estimated here as completed facts.

## Corrective and preventive actions

- Serialize collective encoder-parameter, complete encoder-state, aggregate
  and per-module BatchNorm, classifier-head, mode, optimizer, loader, hook, and
  checkpoint evidence for every recalibrated cell.
- Assert byte identity of every non-head state element and require a head change.
- Write each result atomically and publish a hash-bound completion marker last.
- Integrate one repository-owned fail-closed validator for corrective and
  combined evidence.
- Make pytest discover both core and publication-pipeline tests.
- Add negative contract tests and an end-to-end real recalibration artifact test
  that uses the production validator.
- Require a validated real artifact, a clean 55-cell dry run, and a reviewed
  no-science-change diff before any corrective GPU launch.
- Preserve original artifacts and run only the affected cells into a new,
  non-overwriting Drive root.
