# Benchmark and Method Restructure Decision

The detailed audit is [ROOT_CAUSE_AUDIT_2026-07-24.md](ROOT_CAUSE_AUDIT_2026-07-24.md).
The implementation sequence is [RESTRUCTURE_BLUEPRINT_2026-07-24.md](RESTRUCTURE_BLUEPRINT_2026-07-24.md).
The literature-backed correction is [LITERATURE_REVIEW_2024_2026.md](LITERATURE_REVIEW_2024_2026.md).

## Decision

The project requires structural reconstruction. The old target generator accepted targets through an evaluated route family's camera frusta. That made the hidden task depend on the method being evaluated and invalidated benchmark comparisons. Threshold tuning cannot repair this circularity.

The benchmark is rebuilt first. QD/RL is retained as a hypothesis, not as an
already demonstrated result: current evidence identifies benchmark
construction and execution observability, not QD or RL, as the demonstrated
bottleneck. The defensible working name is **context-conditioned online QD
archive generation plus constrained RL selection**; the shorter
"contextual online QD+RL" label requires a native two-episode learning loop
and paired causal evidence. A VLA is not substituted without evidence that
language-conditioned perception or planning is required.

## Architecture

Dependencies flow through shared immutable contracts:

```text
public scene -> TaskSpec -> method-independent target generation
             -> complete ViewPose catalogue -> evaluator-only ideal fleet oracle
public mission + observations -> context-conditioned QD/RL -> execution token
execution token -> controller/guard/sensors -> immutable receipt
private targets + receipts -> N0-N5 evaluator
```

Task generation cannot import the method. The method cannot read target truth, witness maps, oracle routes, or evaluator-private losses.

## N0-N5 Funnel

- N0: generated targets.
- N1: targets with at least two legal 3-D ViewPose witnesses in the complete catalogue.
- N2: targets reachable by an evaluator-only ideal target-aware fleet under the same budget.
- N3: targets exposed by one compatible route chain from the evaluated candidate family.
- N4: targets actually measured inside the rendered camera frustum.
- N5: targets confirmed by semantic/depth evidence and deduplication.

Every layer uses one scene, TaskSpec, target manifest, sensor profile, ViewPose universe, fleet budget, evaluator version, and source binding. Counts from different tasks or revisions cannot be combined.

## Target Rules

Targets are generated from SAR support sites and complete ViewPose witnesses. They must satisfy collision clearance, maximum structural distance, local occupied context, three-dimensional separation, four nonempty altitude bands, joint region-height diversity, and the requested density/occlusion profile. Route-family inputs are not part of the CLI or TaskSpec.

## Method Claim

The proposed method emits safe executable multi-UAV ViewPose-route repertoires
with a context-conditioned online QD archive and selects/retasks them with
constrained RL from public belief, fleet, sensor, safety, communication, and
remaining-budget context. Archive entries are versioned and updated only from
realized descriptors; learning rewards use physical confirmation outcomes.
The current CPU implementation is a selector/archive contract scaffold, not a
trained repertoire or native RL result.

Required causal arms are Q1R1, Q1R0, Q0R1, and Q0R0, plus context and realized-descriptor ablations. The claim remains blocked until paired held-out Isaac episodes close execution and perception and show a preregistered gain.

The 2024-2026 evidence changes the implementation contract in four concrete
ways: 3-D FOV and line-of-sight rather than distance-only witnesses; measured
communication rather than mode labels; one per-agent waypoint-heading chain
rather than candidate-route unions; and a perception-aware safety layer with
explicit braking/unknown-obstacle metrics. These are contract requirements,
not optional paper embellishments.

## Build Gates

1. Benchmark independence and validated CLI.
2. Target legality, ViewPose convergence, and N2 calibration.
3. Selected/admitted/applied token identity for 2/4/8 UAVs.
4. Separate N4 projection and N5 semantic/depth confirmation.
5. One real two-episode learning loop with changed checkpoint and next action.
6. Paired train-side pilot across causal arms and strong classical baselines.
7. Frozen validation and one-time blind evaluation.
