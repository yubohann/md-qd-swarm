# Restructure Blueprint

This is the implementation blueprint derived from the root-cause audit. It is
deliberately narrower than a paper claim and is ordered to prevent benchmark
and method from validating each other.

Live status, experiment matrices, failure handling, and evidence-review
triggers are maintained in [LIVING_IMPLEMENTATION_PLAN.md](LIVING_IMPLEMENTATION_PLAN.md).

## Dependency Boundary

```text
scene -> ScenarioSpec -> taskgen -> private targets and stable target IDs
ScenarioSpec + physical/resource condition -> EpisodeSpec
scene + EpisodeSpec -> converged ViewPose approximation -> oracle
public EpisodeSpec + treatment arm -> MethodSpec
public EpisodeSpec + MethodSpec + observations -> method -> target-ID-free proposal
private EpisodeSpec + MethodSpec + proposal -> action token
action token -> runtime/controller/guard/sensors -> private receipt
N3-admitted receipt -> count-only method outcome
private targets + receipts -> evaluator N0-N5
```

`taskgen` must never import `method`, candidate routes, policy output,
discovery outcome, or evaluator loss. `method` must never read target truth,
witness maps, oracle routes, or private loss sets. The repository checker keeps
these boundaries explicit.

## Scenario, Episode, and Generator Contract

`ScenarioSpec` binds scene/layout/overlay content hashes, generator version and
seed, target count, spatial/cluster/vertical/structural distribution, and one
fixed generation-visibility contract plus split role. It alone defines `scenario_hash`, the
private manifest, and target IDs. `EpisodeSpec` references one scenario and
adds starts, physics seed, fleet, recognition range, camera pitch/FOV, time and
energy budgets, communication parameters, confirmation rule, controller and
guard versions. It defines `episode_hash` but must
not regenerate N0. Runtime receipts bind both episode and action-token digest
and report realized communication bytes, latency, loss, map staleness and
connectivity; a mode label alone is never a measurement.
`MethodSpec` separately binds method ID/version and Q1R1/Q1R0/Q0R1/Q0R0 to
the public episode. Treatment changes `method_hash`, never the paired physical
`episode_hash`. Scenario and Episode have private canonical records and method-visible public
projections. Target seed, physics seed, manifest, witness mapping and evaluator
losses stay private during an episode.

The current v3 CLI grid is intentionally discrete: targets 8/16/24/32/48/64,
fleets 1/2/4/8, recognition ranges 6/10/14 m, camera pitch 0/15/30 degrees,
budgets 120/300/600 s, three spatial point processes, bounded cluster count/radius/fraction,
three continuous vertical profiles plus one diagnostic profile, three CPU geometric
occlusion strata, and confirmation frames 1/3/5. A production City-Lite release calibrates visibility with
`N1/N0` and resource load with `N2/N1` plus `T_oracle/T_budget`, rather than
calling raw counts easy, medium, or hard.

Targets must have obstacle surface clearance at least 0.75 m, bounded maximum
structural clearance, measured local occupied context, convergence-tested ViewPose
witnesses under the fixed generation contract, 3-D separation, and vertical
and region diversity. A target cannot be selected because an EpisodeSpec sensor or
proposed method route happens to see it.

## SAR Scene Work Still Required

The current fixture is a CPU support catalogue, not an Isaac asset release. The
native overlay still needs versioned search sectors, public entrances and
vertical access, collidable rubble/facade/roof hazards, no-fly or slow-flight
zones, target classes, occlusion strata, and separate collision/visual/task
validators. Decorative markers and reference routes must be absent from formal
episodes.

## Funnel and Receipts

N1 is a versioned approximation with an uncertainty interval and must converge
as ViewPose position/yaw/pitch/camera sampling is densified. It must use range,
FOV and line-of-sight geometry. N2 must use the exact runtime
fleet and time budget and report an optimality gap or a documented heuristic
bound; the current capacity proxy is neither a bound nor an optimum. N3 is one compatible
multi-agent chain with waypoint-heading pairs, never a pool union. N3
candidates contain geometry, never evaluator-private target IDs. N4 uses
measured camera poses and frame timestamps. N5 uses semantic/depth
evidence, consecutive-frame confirmation, private matching, and deduplication.

The runtime lifecycle is immutable and ordered:

```text
selected -> admitted -> commanded -> guarded -> applied -> arrival
-> dwell -> frames -> observation
```

Guard modifications need a derived token with a parent and reason; they cannot
be silently reported as execution of the original route.
Directly constructed, incomplete, non-finite, negative, cross-episode, or
wrong-digest receipts must be rejected before evaluator accounting.
Method-side outcomes contain only admitted N4/N5 counts, not evaluator target
IDs, and cannot be projected before N3 geometry accepts the receipt.

## Context-Conditioned QD and RL

The exact phrase "contextual online QD+RL" is provisional: the 2024-2026
search found no established robotics method under that name. The implementable
claim is **context-conditioned online QD archive generation plus constrained RL
selection**:

1. A candidate generator maps public context to complete multi-UAV
   ViewPose/heading chains. It cannot see hidden target IDs or witness maps.
2. A QD archive stores immutable candidate/representation versions indexed by
   realized route, coverage, communication and safety descriptors. It must not
   archive intended descriptors as if they were outcomes.
3. A constrained RL selector retasks candidates using public map/belief, fleet,
   sensor, safety, communication and remaining-budget context. It learns only
   from N3-admitted physical receipts and their confirmation fraction, with
   preregistered penalties for false confirmation, collision, guard
   intervention, energy, duplicate sensing and timeout.

A true confirmation AUC requires an evaluator-admitted timestamped observation
series. The CPU scaffold deliberately does not accept a caller-supplied AUC
scalar that cannot be traced to receipt evidence.

QDAC (ICML 2024) supports separating quality from a task-provided realized
descriptor through value and successor-feature critics with an adaptive
constraint. RefQD (2024) shows that changing a shared representation can make
archived decision parts stale; therefore every online archive entry needs a
representation/version ID, re-evaluation event and resource accounting. The
current `qdr.py` is only a CPU-testable selector/archive scaffold: it is not a
trained candidate generator, native policy, or paper result.

Required causal arms are Q1R1, Q1R0, Q0R1, and Q0R0, plus context and
realized-versus-intended descriptor ablations. A VLA is not a substitute until
evidence shows language-conditioned perception or planning is the bottleneck.

## Gates

1. Scenario/Episode/Method independence and adversarially validated CLI/contracts,
   including content hashes, full headings, context and receipt/token binding.
2. Native SAR overlay, legal ViewPose convergence, and N2 calibration.
3. Target-free multi-agent waypoint-heading token lineage for 2/4/8 agents in
   native Isaac.
4. Perception-aware safety guard plus separate physical N4 and semantic/depth
   N5 evidence.
5. One real two-episode Q1R1 update with a changed next action, including an
   archive/version receipt and a changed realized descriptor.
6. Paired train-side causal arms and strong classical baselines.
7. Frozen validation, then one blind evaluation with complete funnel and
   failure/resource accounting.

The CPU-contract portion of Gate 1 passes the 2026-07-25 adversarial suite;
native multi-process isolation remains part of Gates 3-4. The repository does
not claim Gates 2-7 are complete.
