# Restructure Blueprint

This is the implementation blueprint derived from the root-cause audit. It is
deliberately narrower than a paper claim and is ordered to prevent benchmark
and method from validating each other.

Live status, experiment matrices, failure handling, and evidence-review
triggers are maintained in [LIVING_IMPLEMENTATION_PLAN.md](LIVING_IMPLEMENTATION_PLAN.md).

## Dependency Boundary

```text
scene -> TaskSpec -> taskgen -> private targets
scene -> legal ViewPose catalogue -> oracle
public TaskSpec + observations -> method -> action token
action token -> runtime/controller/guard/sensors -> receipt
private targets + receipts -> evaluator N0-N5
```

`taskgen` must never import `method`, candidate routes, policy output,
discovery outcome, or evaluator loss. `method` must never read target truth,
witness maps, oracle routes, or private loss sets. The repository checker keeps
these boundaries explicit.

## Task and Generator Contract

`TaskSpec` binds scene/layout/overlay hashes, seed, target count, density,
occlusion, vertical profile, fleet size/profile, recognition range, camera
pitch and horizontal/vertical FOV, time budget, communication mode plus
bandwidth/latency/loss/radio range, confirmation frames, split role, and
generator, ViewPose, controller, and guard versions. The hash is computed
before target generation. Runtime receipts must report realized communication
bytes, latency, packet loss, map staleness and connectivity edges; the mode
label alone is never a measurement.

The initial CLI grid is intentionally discrete: targets 8/16/32/48, fleets
2/4/8, recognition ranges 6/10/14 m, camera pitch 0/15/30 degrees, budgets
120/300/600 s, three density labels, three occlusion labels, and confirmation
frames 1/3/5. A production City-Lite release must calibrate these values with
N1/N2 rather than calling them easy, medium, or hard by assumption.

Targets must have obstacle clearance at least 0.75 m, relevant structural
distance 2-8 m, local occupied context, at least two legal ViewPose witnesses,
four nonempty height bands, 3-D separation, and region-height diversity. A
target cannot be selected because a proposed method route happens to see it.

## SAR Scene Work Still Required

The current fixture is a CPU support catalogue, not an Isaac asset release. The
native overlay still needs versioned search sectors, public entrances and
vertical access, collidable rubble/facade/roof hazards, no-fly or slow-flight
zones, target classes, occlusion strata, and separate collision/visual/task
validators. Decorative markers and reference routes must be absent from formal
episodes.

## Funnel and Receipts

N1 must converge as ViewPose position/yaw/pitch/camera sampling is densified and
must use range, FOV and line-of-sight geometry. N2 must use the exact runtime
fleet and time budget and report an optimality gap or a documented heuristic
bound; the current greedy scaffold is not an optimum. N3 is one compatible
multi-agent chain with waypoint-heading pairs, never a pool union.
N4 uses measured camera poses and frame timestamps. N5 uses semantic/depth
evidence, consecutive-frame confirmation, private matching, and deduplication.

The runtime lifecycle is immutable and ordered:

```text
selected -> admitted -> commanded -> guarded -> applied -> arrival
-> dwell -> frames -> observation
```

Guard modifications need a derived token with a parent and reason; they cannot
be silently reported as execution of the original route.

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
   from physical receipts and semantic/depth confirmation AUC, with
   preregistered penalties for false confirmation, collision, guard
   intervention, energy, duplicate sensing and timeout.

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

1. Benchmark independence and one validated CLI/TaskSpec, including measured
   communication and camera-FOV parameters.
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

The current repository has completed Gate 1's CPU contract portion only. It
does not claim Gates 2-7 are complete.
