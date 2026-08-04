# Corrective instrumentation diff review

## Scope conclusion

The corrective patch changes the evidence and release path, not the scientific
path. Its executable changes are limited to snapshots, invariance assertions,
evidence serialization, completion markers, validation, original/corrective
comparison, aggregation gating, documentation, and tests.

The checkpoint compatibility branch does not construct a new baseline. For the
55-cell corrective condition set it reads the original result pipeline hash as
the baseline recipe identifier, then requires the existing checkpoint recipe,
checkpoint bytes, loaded state hash, split hashes, and original cell identity
to match. This permits reuse of the exact five original checkpoints while the
instrumentation source hash changes.

## Explicit no-change review

No corrective change was made to:

- model architecture or pretrained-weight selection;
- CSE salience calculation, channel selection, or attenuation;
- matched-random seed construction or mask generation;
- data source, transforms, or split generation;
- baseline or recalibration optimizer type, learning rate, momentum, or weight
  decay;
- baseline or recalibration epoch counts;
- tau values;
- metric formulas;
- feature-probe construction, splits, optimizer, or evaluation;
- baseline checkpoint construction or stored checkpoint bytes.

The runner selects exactly the pre-existing cells whose
`recalibration_mode != none`, requires exactly 55, and rejects a launch without
all 55 original reference artifacts. Before recalibration each cell verifies
the original checkpoint hash, baseline state hash, split hashes, selected CSE
indices or matched-random mask indices, random seed, and tau.

## New fail-closed boundaries

- A recalibrated result is invalid unless all encoder, complete encoder-state,
  BatchNorm, head, optimizer, mode, loader, hook, checkpoint, schema, and commit
  fields are present and internally consistent.
- At least one head parameter must change, while every non-head state tensor
  remains byte-identical.
- A JSON file without its final hash-bound completion marker is incomplete.
- The combined validator requires every expected seed group and the exact
  expected run count.
- Aggregation refuses to start until the combined 110-condition validation
  report is complete with zero failures.
- Original/corrective comparison requires exact deterministic equality for
  stored scientific outputs and exact edit identity. Metrics never serialized
  by the original artifacts are reported unavailable, not reconstructed.
