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
public scene -> ScenarioSpec -> method-independent target generation -> frozen N0
ScenarioSpec + physical/resource condition -> EpisodeSpec
EpisodeSpec -> converged ViewPose approximation -> evaluator-only ideal fleet oracle
public EpisodeSpec + treatment arm -> MethodSpec
public episode + MethodSpec + observations -> context-conditioned QD/RL -> action proposal
private EpisodeSpec + MethodSpec + proposal -> runtime authorization -> execution token
execution token -> controller/guard/sensors -> private receipt + public outcome
private targets + receipts -> N0-N5 evaluator
```

Task generation cannot import the method. The method cannot read target truth, witness maps, oracle routes, or evaluator-private losses.

`ScenarioSpec` owns scene/layout/overlay content hashes, target generator
version/seed and distribution parameters. It alone defines `scenario_hash`,
the private manifest and stable target IDs. `EpisodeSpec` references that
scenario and adds starts, physics seed, fleet, sensor, communication, resource
budgets to define `episode_hash`. `MethodSpec` separately owns method identity
and Q1R1/Q1R0/Q0R1/Q0R0 treatment. Changing fleet or sensor may
change N1-N5, but it must never regenerate N0. PublicContext is constructed
from the validated EpisodeSpec, not trusted from a caller-provided hash.
Both contracts have a private canonical record and a method-visible public
projection. Target seed, physics seed, manifest, witness mapping and evaluator
losses remain private during execution; the method sees the scenario identity,
public factors, resource condition and online observations.

The four treatment arms must share the exact same `episode_hash`; only their
`method_hash` may differ. Otherwise a method ablation also changes the physical
experimental-unit identity and fragments method-independent N2 evidence.

## N0-N5 Funnel

- N0: generated targets.
- N1: targets visible under the episode sensor in a versioned, multi-resolution
  ViewPose approximation whose convergence error is reported.
- N2: targets reachable by an evaluator-only ideal target-aware fleet under the same budget.
- N3: targets exposed when the evaluator privately projects one compatible,
  target-ID-free geometric route chain onto N2/ViewPose witnesses.
- N4: targets actually measured inside the rendered camera frustum.
- N5: targets confirmed by semantic/depth evidence and deduplication.

Every layer uses one ScenarioSpec, EpisodeSpec, target manifest, sensor profile,
ViewPose approximation version, fleet budget, evaluator version, action-token
digest and source binding. Counts from different scenarios, episodes or
revisions cannot be combined. Visibility and resource difficulty are reported
separately as `N1/N0` and `N2/N1`, with `T_oracle/T_budget` as time pressure.

## Target Rules

Targets are generated from SAR support sites under a fixed generation-visibility
contract owned by ScenarioSpec, never the sensor varied in EpisodeSpec. They
must satisfy collision clearance, maximum structural distance, measured local
occupied context, three-dimensional separation, vertical diversity and the
requested density/occlusion profile. Route-family inputs are not part of the
CLI or ScenarioSpec.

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

1. Scenario/Episode independence, adversarial contract tests and validated CLI.
2. Target legality, ViewPose convergence, and N2 calibration.
3. Selected/admitted/applied token identity for 2/4/8 UAVs.
4. Separate N4 projection and N5 semantic/depth confirmation.
5. One real two-episode learning loop with changed checkpoint and next action.
6. Paired train-side pilot across causal arms and strong classical baselines.
7. Frozen validation and one-time blind evaluation.
