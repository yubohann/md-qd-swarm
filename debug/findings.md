# 00803 XY Trajectory Investigation

## Symptom

The trace-derived XY audit panel from the real 40-second `00803-k1cupFYWXJ6` PhysX run appears to show unusual loops, crosses, and short paths. The question is whether this is a visual projection artifact, an assignment/candidate defect, a trace/replay defect, or controller tracking behavior.

## Observed conditions

- Source: `E:\\asset\\hm3d_p0_envelope_recovery_20260805\\video_00803_40s\\00803_physx_visual_source_seed20260805.json`
- Scene: `00803-k1cupFYWXJ6`; four UAVs; `frontier_3d`; `isaac-so3-feedback-v6`.
- Run-level evidence reports 39.9917 s physical execution, six decisions, eight feasible candidates per decision, zero collision and zero separation threshold violation.
- The displayed panel is explicitly XY-only; `z` is shown only at markers.

## Investigation log

### Iteration 0

Initialized falsifiable hypotheses before inspecting code or numerical trace data.

### Iteration 1: source-trace continuity and 3D-versus-XY test

Command used the required interpreter and read only the completed real PhysX
source record.  The trace was assembled exactly as the mosaic composer does:
bootstrap plus each decision at its recorded elapsed-time offset plus the
terminal tail.

Observations:

- All segment-boundary discontinuities were at most `0.002439 m`; rendering
  does not splice incompatible coordinate frames.
- UAV2 travelled `6.743 m` in 3D but only `1.739 m` in XY, with `5.238 m` of
  absolute vertical travel.  Its vertical `+1.745 m`, `-1.255 m`, `+0.994 m`,
  and `-0.506 m` commands are almost invisible in an XY-only display.
- UAV0, UAV1, and UAV3 still have real XY hooks and reversals, so projection
  alone is insufficient.

Result: H3 eliminated. H1 confirmed as a partial explanation only.

### Iteration 2: commanded-route and assignment test

The completed record contains 24 agent-transit commands across six decisions.

- All were short: `0.500--1.748 m`, with `21.478 m` total planned fleet path.
- Nine of 24 commands contain a `83.7--90.4 degree` voxel-path turn.
- Fifteen consecutive per-UAV decision endpoint changes are at least 90 degrees;
  several are nearly exact reversals (for example UAV1 at 179.7, 158.2, 165.0,
  170.6, and 160.6 degrees; UAV2 at 180.0, 180.0, and 180.0 degrees).
- At the time of this immutable v5 video, the route generator used bounded
  received-free, 6-connected voxel paths, preserved voxel turns, and retained
  route-prefix viewpoints. The selector independently re-ranked a new local
  assignment every decision. This is historical evidence for the visible
  reversals, not a description of the current v6/v1 production path, which
  uses 26-neighbour public-free paths and receipt-backed task reservations.

Result: H2 confirmed.  The visible hooks and crosses are primarily commanded
receding-horizon behavior, not a replay artifact.

### Iteration 3: controller-tracking differential test

The simplest real reproduction is decision 0, UAV0: a single straight
`0.649 m` command from `(-2.000, -1.500, -6.247)` to
`(-1.875, -2.125, -6.125)`.

- Reference arc length: `0.649 m`; actual arc length: `1.167 m` (`1.80x`).
- The vehicle overshot the target projection by `0.171 m` at `1.808 s`, then
  returned and settled with `0.004 m` final reference error.
- Across all 24 transits: planned length `21.478 m`; realised length
  `30.939 m` (`1.44x`).
- The source profile allows `0.8 m/s^2` reference acceleration but feedback
  authority up to `3.0 m/s^2`; D0/UAV0 reached `2.861 m/s^2` feedback and
  `3.653 m/s^2` desired acceleration without rotor saturation.  Its measured
  root acceleration peaked at `1.891 m/s^2`.
- The maximum tracking error remained below the frozen `0.20 m` envelope
  (`0.186 m` worst observed), so this is not a collision or failed-tracking
  event.  It is an efficiency and terminal-settling problem that matters
  disproportionately for half-metre routes.

The 40-second run also spends `30.867` fleet-agent-seconds in legitimate
post-arrival synchronization waits and ends with a `2.5 s` terminal budget
tail.  The screenshot at `t=39.25 s` is inside that terminal tail, so all four
markers being almost stationary at that instant is expected under the current
physical-budget rule, though it is still undesirable for exploration efficiency.

### Iteration 4: video-source identity and route-orientation differential

The source file used by the MP4 has a distinct top-level runtime hash because it
stores a 10 Hz visualization trace.  It is nevertheless the same physical
execution as the corresponding compact result: scene, controller, seed, reset,
candidate sequence, six manifests, six action durations, and all 24 canonical
controller-telemetry streams are identical.

Grouping the same source's 24 commanded route legs by command orientation gives
the missing differential result:

- Horizontal: `14.794 m` planned, `14.941 m` reference, `23.647 m` realised
  PhysX arc (`1.598x` planned); 23 of 24 primitive segments exhibit a measurable
  reverse projection after crossing the target direction, with `4.324 m` total
  backwards projection and `3.367 s` total terminal overrun.
- Mixed: `1.532 m` planned and `2.126 m` realised (`1.387x`).
- Vertical: `5.151 m` planned and `5.166 m` realised (`1.003x`); no reverse
  primitive segment and only `0.012 s` terminal overrun.

No horizontal controller sample reported rotor saturation or attitude/yaw
allocation down-scaling.  Some samples reached the feedback-acceleration and
tilt limits.  Thus the present evidence falsifies a renderer artifact,
reference-geometry artifact, and simple actuator-saturation explanation.  It
supports a short-horizontal-route closed-loop mismatch under the existing
feedback, tilt, and PhysX dynamics combination.  A fixed-length isolated A/B
test is still needed before attributing the mismatch to one individual control
parameter.

## Historical Root Cause (Confirmed for the v5 Video)

The strange-looking trace has a layered, confirmed cause:

1. The displayed XY panel hides most of UAV2's vertical exploration.
2. The v5 `frontier_3d` candidate mechanism was genuinely local and
   non-committal: it emitted short 6-connected/Manhattan route prefixes and
   allowed high-angle target reassignment on every decision. This is the
   primary source of the v5 loops, plus signs, and return motion.
3. The current SO(3) controller tracks the final pose safely but materially
   overshoots and pulls back on short horizontal routes, increasing realised
   path length and settling time.  It does not create the global reassignments.

## Evidence

The reproduction and aggregate values above derive from the immutable source
record `00803_physx_visual_source_seed20260805.json`, not from the rendered MP4.
The source's controller telemetry has been canonically matched to the
corresponding compact result for all 24 decision/UAV streams, so the values
describe the video flight despite the top-level visualization-record hash.
The v5 code path responsible for the primary issue is
`_public_frontiers_from_belief` / `_public_route_progress_points` in
`scripts/run_hm3d_p07_exploration_episode.py`, plus the bounded
`_feasibility_first_assignments` pool and repeated `frontier_3d` selection in
`src/aerocity_method/adapters/hm3d_baselines.py`.

## Historical Proposed Fix

Do not tune the controller first.  First add a method-neutral route-quality
contract to the common candidate pool:

1. Retain cluster observation poses and one access route that makes material
   forward progress; route-prefix fallback should be used only when no legal
   cluster observation route exists.
2. Penalize immediate endpoint reversal, recently visited-prefix return, and
   high-turn local paths in candidate construction or the transparent planner,
   while preserving the same legal pool for random, planning, and RL methods.
3. Add a small route simplifier that may shortcut a voxel turn only after the
   existing continuous static-clearance guard certifies the shortcut.  It must
   never use evaluator geometry as a planning oracle.
4. Then conduct an isolated short-route controller A/B calibration.  The
   acceptance metric is target overshoot / realised-to-reference arc ratio and
   settling time on direct horizontal, vertical, and 90-degree routes, not a
   visual preference.  Any controller-profile change creates a new evidence
   domain and requires fresh timing calibration.
5. Replace the XY-only panel with synchronized XY and XZ/YZ or a 3D trace view
   before using video for qualitative assessment.

## Historical Next Step

Run a small, paired route-quality diagnostic on the frozen 00803 reset: keep
the same controller and all safety margins, compare the current prefix-heavy
candidate pool with a cluster-observation-first pool, and measure planned
length, reversal rate, turn count, realised efficiency, moving-agent fraction,
and coverage. Then execute fixed short versus long horizontal routes under the
existing v6 profile and separately record overshoot and pullback. This separates
the primary candidate problem from controller behavior before changing either.

### Iteration 7: transit sensing contract audit

The P04 exploration contract permits sparse range sensing in
`reset_bootstrap`, `transit`, `observe`, and `dwell`. Both active real PhysX
executors nevertheless used `observation_start is None` as an exclusion
condition before forming a range receipt. During active transit that value is
necessarily `None`, so no moving frame could enter the public belief.

The minimal repair is a shared `_sparse_range_sampling_phase` function. It
permits only active transit and active dwell; it rejects failed execution,
completed dwell, and traffic-reservation waiting. Scalar and vectorized
executors call it and now write `frames_by_phase` into their sparse-range
receipt diagnostics. The focused P07/CF2X test suite passed under
`C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe`.

This changes observation availability, not flight dynamics, safety margins,
route scoring, coverage denominator, controller gains, or old pose traces.
Pre-change runs remain valid evidence for control, collision, throughput,
trajectory and dwell timing. Their public-map-dependent coverage and candidate
reachability must not be mixed with the repaired sensing domain.

## 00803 Current-Code Smoke: New Symptom

The current-code, 40 s `00803-k1cupFYWXJ6` P0 smoke did not complete and has
no final result JSON.  It progressed through decisions 0--2 (physical elapsed
`15.375 s`) and aborted while the decision-3 executor was collecting exact
static mesh distances for realised root-pose telemetry:

```
trimesh.proximity.closest_point
  -> _EvaluatorStaticClearance._exact_distances_m
  -> IsaacCF2XExecutionBackend.execute_manifest
```

The sole emitted artifact is the explicitly non-formal progress record
`E:\\asset\\hm3d_long_route_candidate_pool_diagnostic_20260805\\.00803_frontier3d_v6_long_route_candidate_pool_current_v2_seed20260805.json.progress.json`.
It is excluded from metrics, QD, replay, and performance tables.  The error is
a Windows native access violation, not a route or controller result.  The
following investigation starts with independent hypotheses H9--H11 in
`hypotheses.md` before any production change.

### Iteration 6: native closest-point concurrency reproduction

The required interpreter was used to construct one `trimesh` icosphere,
warm its `rtree` triangle index, and run identical `closest_point` batches.
The serial control completed eight calls. Four concurrent workers on the same
mesh then failed with:

```
OSError: exception: access violation reading 0x0000000000000000
  rtree.index.Index.intersection
  trimesh.proximity.nearby_faces
  trimesh.proximity.closest_point
```

This is a positive minimal reproduction of H9 using the exact installed
`trimesh==4.5.1` and `rtree` stack. It gives a narrow confirmed root cause:
the native `rtree.Index` backing `mesh.triangles_tree` cannot be queried
concurrently in this Windows environment. It does not by itself prove which
external worker overlapped the P07 query, but it proves the shared evaluator
must make its mesh/cache transaction mutually exclusive.

## Root Cause (Confirmed): Exact-Clearance Native Concurrency

`_EvaluatorStaticClearance._exact_distances_m` owns a shared `trimesh` mesh
whose lazily cached triangle `rtree` is unsafe for concurrent
`closest_point` calls under the required Windows Python environment. A native
access violation can abort an otherwise valid PhysX episode while it is merely
collecting post-execution telemetry.

## Proposed Fix

Give each `_EvaluatorStaticClearance` instance a private `threading.RLock` and
hold it across cache lookup, missing-key de-duplication, native closest-point
calls, cache writes, and the result readback. Preserve all points, exact
distances, caching semantics, and safety thresholds. Add a concurrent unit
test with a real small `trimesh` mesh; it must complete with equal distances
and no native exception. Then rerun the frozen 00803 smoke.

## Iteration 5: video completeness and camera-placement differential

The old global replay and its re-rendered local review both decode exactly
`400/400` frames at 10 Hz.  The local review's frame-content audit found no
near-uniform frame.  A representative rendered frame nevertheless visibly
shows thin, open, and discontinuous surface patches.  That is consistent with
the HM3D/Matterport scan mesh viewed from an exterior orbit: it is not a
watertight architectural shell, so it exposes scan holes and back faces.  It is
not evidence of lost PhysX data, broken trace assembly, or dropped video
frames.

The prior follow camera used an approximately `1.08 m` third-person offset.
The exact root-clearance evidence in the immutable source bounds the four
agents at `0.495302`, `0.538600`, `0.609992`, and `0.575968 m`; the old offset
therefore had no valid static-clearance certificate and could cross a wall.
The revised visual-only follow view uses a `0.16 m` radius and `0.02 m`
reserve, which lies inside each certified root-clearance ball.  The replay
manifest still needs to bind this certificate and the deterministic per-frame
time map before the composite video can be treated as a complete audit asset.

## Additional Root Cause (Confirmed)

The old global image is visually incomplete because an exterior camera is a
poor inspection camera for an open indoor scan mesh.  The old follow image can
be occluded by walls because its chase offset was never certified against the
realised clearance trace.  Neither defect changes the completed PhysX flight,
its controller telemetry, its collision count, or its coverage receipts.

## Video Fix

1. Preserve the old five MP4s as historical visual evidence; do not overwrite
   them or mix them with a later render.
2. Render a new local-global review and close follow views into a separate
   output directory.  Label any cutaway/transparent view as an audit
   visualization rather than a sensor image.
3. Write the source record hash, collision-asset hash, certified follow radius,
   minimum clearance, exact frame-time mapping, and output hash into every
   replay manifest.  The mosaic must reject inputs whose bindings disagree.
4. Use the white-background XYZ trajectory plot only as a supplemental
   geometric overview.  It must use actual root poses and retain equal aspect
   axes, grid, labels, and a source binding sidecar.

## Iteration 7: Public Route and Frontier-Utility Reproduction

Using the required IsaacLab interpreter and the repository source path, a
single diagonal received-free ray at `0.25 m` resolution was accepted by the
route planner only after its public connectivity changed from 6 to 26
neighbours. The path remains subject to the unchanged continuous static guard
and later PhysX execution checks, so this does not alter a clearance or
collision threshold.

Two independent two-agent candidate constructions confirmed the ranking defect:
two views from one frontier cluster previously matched the raw score of two
different clusters, and equal scores were resolved by generated candidate IDs.
The corrected implementation takes the best gain per public cluster, gives
unique-cluster assignments priority after participation and observation count,
and applies only public route formation semantics before an ID-free semantic
hash.

Focused regression command:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
& 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe' -m pytest \
  tests\unit\test_hm3d_belief.py \
  tests\unit\test_hm3d_public_baselines.py \
  tests\unit\test_hm3d_p07_exploration_runner.py \
  tests\unit\test_hm3d_cf2x_guard_diagnostics.py -q
```

Result: `134 passed`. The next falsifiable test is the same frozen 00803
40-second PhysX smoke: measure whether `no_public_free_path` failures become
admitted candidates or instead expose the separate interior-support limit.

### Iteration 8: Transit sensing result and route-pool differential

The repaired `00803-k1cupFYWXJ6` run used the unchanged reset, seed,
`isaac-so3-feedback-v6`, safety thresholds, candidate semantics and 40 s
physical budget. Its only declared change was allowing sparse range receipts
during active transit, as required by the P04 contract.

Observed result:

- v4 final coverage: `1.648%`; v5 final coverage: `4.224%`.
- v4 AUC-time: `1.397%`; v5 AUC-time: `2.767%`.
- v5 elapsed physics: `39.842 s`; six decisions; `24/24` transit completions.
- v5 collisions, out-of-bounds events and inter-agent separation violations:
  `0/0/0`.
- v5 planned fleet path: `15.356 m`; realised fleet path: `24.123 m`.
- UAV3 visited relative height bands `[-1, 0]`; two vertical tasks completed.

The result confirms H15 and preserves the old run's controller and safety
evidence. It does not yet prove a long-range access route or a floor crossing.

The v5 route-opportunity catalog gives the minimal route-pool reproduction:
individual non-reverse public edges exist in decisions 1--5, but the retained
team-feasible non-reverse count is zero for several agents/decisions. This is
evidence that the matching graph can be locally restrictive, but it does not
identify the selector's causal bottleneck.

An attempted fix added one continuity-minimal assignment to the existing
participation/observation/cluster tier. The paired v6 PhysX run changed the
candidate-pool hash but was byte-for-byte equivalent in selected decisions and
physical outcomes: six decisions, `4.224499%` final coverage, `2.766854%`
AUC-time, `15.356 m` planned path and `24.123 m` realised path, with zero
collision, out-of-bounds and separation violations. The patch was removed and
the corresponding unit test was deleted. It must not be described as a
remediation.

## Current M3 status

M3 remains unproven. The historical v5 facts show short, frequently reoriented
local routes, but they cannot identify the v6/v1 selector's causal bottleneck.
The runner now emits `hm3d-candidate-route-opportunity-catalog-v2` for every
current decision. It separates the selected edge from the longest individually
admitted and team-feasible public edges, including reservation-forward edges.

The remaining falsifiable alternatives are: (a) sparse public FREE plus
continuous clearance leaves no team-feasible route with material progress, (b)
the frontier/viewpoint extractor fails to represent such a route, or (c) a
represented team-feasible progress route loses to local scoring. Existing v5
receipts do not contain the v2 catalog and must not be relabelled to answer
this question.

## Current next test

The fresh current-code `00803` 40 s PhysX smoke has now run to the physical
budget, but its final receipt is an engineering failure (see Iteration 15).
First repair and test the transit-complete to observation-timing transition,
then rerun the same reset/seed in a fresh Isaac process. Only after a clean
two-scene smoke may 300-decision collection start. The rerun must still inspect
the v2 catalog: if a material `longest_team_feasible_edge` exists while the
selector repeatedly chooses a short `selected_edge`, add only a method-neutral
global-access/remaining-prefix lifecycle; if no such edge exists, repair
public cluster/viewpoint access or sparse-FREE/continuous-clearance support.
Do not impose a route-length target or relax the `0.50 m` physical threshold.

The retired two-scene route-opportunity plan is not a launch permit. Even if its
catalog contains an all-active candidate, that only documents an M4 opportunity;
it cannot override a failed M5 receipt or authorize training collection.

### Iteration 9: persistent public task identity repair

The active call chain was inspected after the v5/v6 route differential. The
runner reconstructed public frontiers every decision, but the state carried
only the previous route heading. A completed short public transit therefore
lost its task identity before the next assignment. This explains why local
frontiers could repeatedly win after a safe completion and why a new decision
could reverse direction even when the same public task was still observable.

The repair is deliberately narrower than route-length tuning:

- `PublicTaskReservation` is created only from a completed guarded public
  `observation` or `route_progress` transit;
- current public frontiers are re-associated by public anchor/normal evidence;
- the access path is regenerated from the current pose and passed through the
  unchanged static and joint guards;
- an unmatched reservation is released, while a matched forward-compatible
  reservation receives a bounded ranking preference;
- old manifests are never replayed, and holds/backtracks/failures never create
  exploration reservations.

The focused test command was rerun with the project interpreter:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
& 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe' -m pytest \
  tests\unit\test_hm3d_public_baselines.py \
  tests\unit\test_hm3d_p07_exploration_runner.py -q
```

Result: all tests in both files passed. The test suite now covers retained
forward tasks, materially better switches, opposite headings, backtrack
privilege exclusion, missing-current-frontier release, and route-catalog
reservation evidence.

This is code-level evidence only. The fresh fixed-code `00803` run has now
completed its physical budget but failed its final observation-timing contract,
so no new formal performance claim is made. The old v6/PhysX collision, speed,
tracking and throughput evidence remains valid; only the candidate/task schema
and route-continuity interpretation changed.

### Iteration 10: v6/v1 receipt semantic-domain separation

The task-identity repair changes the public candidate semantics from
`hm3d-public-candidate-pool-v5` to v6 and introduces
`hm3d-public-task-reservation-v1`. A pool hash by itself is not a sufficient
compatibility proof: a v5 record can carry a well-formed hash while lacking the
reservation lifecycle that v6 policies and QD analysis assume.

The active acceptance contract is therefore fail-closed. The P07 root receipt
must declare both schema versions plus the initial/sequence pool hashes and
runtime record hash. Every executed decision and downstream training transition
must repeat those schema versions and bind its decision ID, public context,
pool hash, selected manifest, next-state hashes, receipt hash and content hash.
Missing or mismatched fields reject the record from P07 formal comparison,
P08/QD, replay, SAC and MARL-IPP ingestion.

A valid runtime hash, candidate-pool hash or matching numeric candidate features
is not a substitute for the two schema fields and decision/transition bindings;
version compatibility cannot be inferred from payload shape.

This does not invalidate historical physical evidence. Pre-v6 records continue
to support controller completion, trajectory, speed, collision, throughput and
video diagnostics under their own recorded execution profile. They cannot be
reclassified as v6 by re-scoring coverage or copying version strings; a fresh
v6/v1 execution is required for learning or formal performance use.

### Iteration 11: active collector boundary audit

The production-path audit found one remaining weak point: the persistent
collection manifest previously checked only the worker's root schema. It could
therefore summarize a malformed decision or transition and defer the failure
until a later reader. The collector now checks every decision, the task
reservation object, and each present single-RL/MARL-IPP transition family
before indexing the worker; it explicitly rejects the retired MARVEL transition
family. The downstream readers still perform the complete feature, hash, split,
and receipt checks.

The project interpreter passed the complete HM3D unit set and `compileall` on
2026-08-06. This is a contract regression result, not a new flight result. The
next falsifiable test is the status/timing fix followed by a clean fresh-process
two-scene smoke; the failed `00803` receipt must not be silently reused.

### Iteration 12: route-catalog cache correction

The route-opportunity catalog also had a bookkeeping gap: it discarded
`cache_hit=true` guard rows. A cache hit is a repeated evaluation of an
already queried public path, not evidence that the path is absent. The active
catalog now retains cached rows, prefers a non-cache row when both describe
the same frontier, and records `route_guard_cache_hit` for auditability. This
does not change candidate ranking, safety, execution, reward or metrics.

The following file is explicitly retired historical material (not an active
or rerunnable collection entry):
`configs/experiments/hm3d_p07_route_opportunity_smoke_20260806.json`, with
outputs under `E:\\asset\\hm3d_p0_route_opportunity_smoke_20260806\\`. M3
remains open; its outputs distinguish a missing team-feasible route from a
longer route that exists but loses selection, but cannot be reused as training,
QD, replay or formal-comparison data.

### Iteration 13: repeated disconnected-component BFS repair

The `00626` run in the immutable route-opportunity plan completed with six
decisions and `39.5167 s` physics time. Its current-code result is stored in
`E:\\asset\\hm3d_p0_route_opportunity_smoke_20260806\\00626_frontier3d_v6_route_opportunity_seed20260806.json`.
It is engineering evidence only: it does not close M3, M4, or M5 and is not
training, QD, replay, or formal-comparison data.

The following persistent-process `00803` attempt did not emit a first decision
for more than the predeclared 20-minute limit after `00626` had completed in
the same Isaac process. The explicitly interrupted audit is
`E:\\asset\\hm3d_p0_route_opportunity_smoke_20260806\\00803_wall_limit_interruption_20260806.json`.
That attempt has no completed episode result and must not be represented as a
failed completed physical episode. This statement applies only to that old
persistent-process attempt; the separate fresh-process 40 s receipt is recorded
in Iteration 15 below and failed its final observation-timing contract.

Read-only inspection isolated a route-generation scalability defect independent
of the new route-opportunity catalog. Before final frontier pruning, the runner
could expand every frontier cluster/viewpoint/observation pose for all four
agents. For every bounded route-search miss, it then reran a full unbounded
26-neighbor BFS only to decide whether the target was disconnected or outside
the action horizon. On a sparse, fragmented belief this is approximately
`clusters * viewpoints * observation_poses * agents * free_component_size`.
The catalog itself only reads completed guard records and was excluded as the
cause.

The repair adds a decision-scoped `_PublicFreeReachabilityCache`. On the first
bounded miss from a source FREE component it records component membership once;
later misses from that source return the original
`public_free_component_disconnected` status without another flood. A target
inside that source component still receives the original
`path_exceeds_step_budget` status. The original bounded BFS, path reconstruction,
support check, candidate output, reward, physical guard, and safety thresholds
are unchanged. The runner records the cache flood count, labelled FREE voxel
count, and cached-disconnection count in every decision receipt.

Focused verification used the required interpreter:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
& 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe' -m compileall -q src scripts tests
& 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe' -m pytest \
  tests\unit\test_hm3d_p07_exploration_runner.py \
  tests\unit\test_hm3d_public_baselines.py -q
```

Result: `109 passed`. New tests prove cache/no-cache equality for admitted,
horizon-limited, disconnected, and support-missing routes, and prove that a
second disconnected target does not reflood the same source component.

The remaining competing root cause is the cross-stage lifecycle: the persistent
collector reuses one `SimulationApp` across `00626` and `00803`. That question
was separated by the fresh-process run below. No controller tuning, route-length
target, safety relaxation, or training launch is justified until the final
observation-timing failure is explained.

### Iteration 14: fresh-process 00803 first-pool result

The declared single-run plan
`configs/experiments/hm3d_p07_00803_fresh_first_pool_eligibility_20260806.json`
was launched with the required `env_isaaclab` interpreter and a fresh headless
Isaac process. It completed as `P07_START_ELIGIBILITY_AUDIT_COMPLETE`; its
immutable engineering-only output is:

```text
E:\asset\hm3d_p0_route_opportunity_smoke_20260806\
00803_fresh_first_pool_eligibility_seed20260806.json
```

Observed first-pool timings and cache audit:

- frontier extraction: `8.189 s`;
- candidate pool: `19.251 s`, including `18.898 s` for unique route guards;
- public FREE component floods: `3` over `201` cached FREE voxels;
- cached disconnected rejections: `3105`;
- public frontier count: `64`; feasible team candidates: `8`; an all-active
  four-agent candidate exists.

This falsifies the claim that `00803` intrinsically needs a 20-minute first
decision. It supports repeated unbounded component flooding as the dominant
performance amplifier in the previous persistent run. Cross-scene Isaac stage
reuse remains an unnecessary and unqualified risk, so the collector now
defaults to one scene per process and records any engineering-only override in
its manifest.

The result is a bootstrap/first-pool eligibility audit, not a 40-second
episode. It does not close M3 or M5, cannot enter training/QD/replay/formal
metrics, and cannot establish a route-quality claim. At the first pool, the
longest team-feasible edges were `0.215`, `1.883`, `2.132`, and `0.652 m` for
`uav0..uav3`; these values show that the remaining short-route question is
about public sparse-FREE access and continuous clearance, not a controller
stall. A full fresh-process `00803` run has since completed and failed at
observation timing; it is recorded below rather than treated as a missing run.

### Iteration 15: fresh 00803 full-run failure and status-contract repair

The fresh-process full smoke is stored at:

```text
E:\asset\hm3d_p0_route_opportunity_smoke_20260806\
00803_frontier3d_v6_route_opportunity_fresh_seed20260806.json
```

It ran `40.0 s` of PhysX with four decisions. The engineering measurements
remain useful: AUC `0.0328626`, final coverage `0.0546106`, confirmed free
volume `16.90625 m^3`, realised/planned fleet path `19.8639/13.1608 m`,
maximum speed `1.1411 m/s`, two vertical agents, and all four agents moving in
each decision. Collision, out-of-bounds and separation counts were `0/0/0`.

The episode is not a clean completion. Its final receipt has
`failed_fragment_count=1`, `terminal_outcome=executed_terminal_safety_failure`,
and stationarity violation `uav3:completed_transit_without_observation_timing`.
The old runner hardcoded the root status to `P07_EXECUTION_SMOKE_COMPLETE`, so
the persistent collector could incorrectly emit `COLLECTION_COMPLETE` with exit
code 0. This was a failure-accounting bug, not evidence that the timing contract
passed. The runner now emits `P07_EXECUTION_SMOKE_FAILED` unless the episode is
budget-exhausted with zero failed fragments, and the collector audits status,
terminal outcome and fragment count before marking a worker complete.

The receipt remains valid engineering evidence for control, path, speed,
vertical activity, collision and sensor diagnostics. It is excluded from formal
performance means, training transitions, QD history and replay until the timing
root cause is fixed and the same reset/seed produces a clean rerun. The minimum
next test is timestamp-level diagnosis of the transit-complete/observation-start
state transition, followed by the fresh-process two-scene smoke; do not change
controller gains, route length, or physical safety thresholds for that test.

### Iteration 16: evidence classification boundary repair

The first status-contract repair exposed a second boundary issue. The evidence
classifier treated any status other than `P07_EXECUTION_SMOKE_COMPLETE` as a
reason to discard *all* execution evidence. That would have thrown away valid
CF2X/PhysX controller, trajectory, speed, collision and sensor diagnostics from
the corrected `P07_EXECUTION_SMOKE_FAILED` receipt. The opposite failure was also
possible: the legacy `00803` JSON still said COMPLETE while its terminal outcome
and nested failed-fragment count already described a safety failure.

The classifier now separates physical execution presence from successful
scoreability. A receipt-backed COMPLETE or FAILED worker with real PhysX decision
receipts may qualify for `execution_dynamics` and engineering diagnostics. A
record enters coverage, formal performance, RL replay or QD history only when it
also has COMPLETE status, `terminal_outcome=budget_exhausted`, zero failed
fragments and admitted episode stationarity supervision. The classification
schema is `hm3d-p07-evidence-classification-v4`.

Regression tests cover both the corrected FAILED status and the legacy hard-coded
COMPLETE status masking a failed terminal receipt. The latter remains useful for
engineering diagnosis but is fail-closed for training, QD and formal metrics.

### Iteration 17: cold-start collision-envelope recovery and sorted-frontier fix

The fixed `00626` receipt showed a distinct failure mode: two vehicles were still
physically safe (`>=0.50 m`) but inside the normal planning envelope (`<0.90 m`),
and every ordinary joint candidate was rejected. Receipt-backed reversal was not
available at cold start. The public candidate authority now offers a geometric
recovery only after ordinary, traffic-reservation, hold and receipt-backed routes
all fail joint admission. It reuses a current public route only when its guarded
polyline is monotone non-converging to every stationary neighbour and its endpoint
increases at least one separation. The runtime guard remains authoritative for
continuous physical separation and endpoint restoration.

The first implementation used the append position of a synthetic recovery frontier
as its assignment index. `PublicSearchState` sorts all frontiers by stable ID, so a
recovery ID beginning with `collision-` could be resolved as an ordinary frontier.
That was a real candidate-authority bug, caught by the focused tests. The generator
now stores the synthetic ID and resolves its post-sort index after constructing the
temporary state. Recovery viewpoints are also accepted by the runner audit whitelist
while remaining explicitly outside exploration gain, coverage, QD and replay.

Focused validation with the project interpreter:

```text
C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe -m pytest \\
  tests\\unit\\test_hm3d_public_baselines.py \\
  tests\\unit\\test_hm3d_p07_exploration_runner.py
113 passed
```

This is a code-contract result, not a P0 pass. A clean fixed `00626` and fresh
`00803` 40-second PhysX rerun are still required; the current fresh `00803`
already reached the physical budget but failed its final observation-timing
contract. Until the clean reruns finish with zero failed fragments and admitted
observation timing, no recovery receipt may enter formal metrics or training
data.

### Iteration 18: envelope-recovery artifact boundary

The earlier envelope-recovery artifacts are preserved at
`E:\\asset\\hm3d_p0_envelope_recovery_20260805\\`:

- `00626_frontier3d_v6_envelope_recovery_p0eligible_r1_seed20260805.json`;
- `00803_frontier3d_v6_envelope_recovery_p0eligible_r1_seed20260805.json`;
- `p0_envelope_recovery_evidence_eligibility_audit_20260805.json`.

The audit routes these records to engineering dynamics, coverage diagnostics and
paired-method diagnostics, but marks formal performance, RL transitions and QD
history ineligible. The records are not 240-second frozen results. More
importantly, the per-decision `collision_avoidance_recovery` field is null in
both episodes: these runs qualified the recovery guard and collected a normal
route profile, but did not actually execute a recovery action. They must not be
described as evidence that the recovery path has flown successfully. A future
forced-deadlock smoke must produce a non-null admitted recovery receipt before
that claim is made; it will still be excluded from exploration gain and replay.

### Iteration 19: timing-contract extrapolation repair

Fresh-process `00803` ended with no collision, no out-of-bounds event and no
separation violation, but `uav3` completed a three-segment transit at `10.6000 s`
inside a `10.85 s` decision horizon. The candidate's public timing prediction
was `10.8303368 s` including the one-second dwell, leaving only `0.0197 s` in
the token. The required dwell could not complete, so the correct status was
`P07_EXECUTION_SMOKE_FAILED` and the receipt was excluded from formal metrics,
replay and QD history.

The timing calibration had only completed routes with at most two segments.
The timing model now records `calibrated_max_segment_count=2` and an explicit
`uncovered_segment_reserve_s`. The active v6 artifact uses `1.0 s` per segment
beyond that calibrated range. This reserve is derived from the observed
approximately `0.77 s` long-route residual, rounded upward for fail-closed
admission; it is not a route-length target, reward term, controller change or
safety-threshold relaxation. One- and two-segment routes preserve the previous
prediction. The artifact record hash was recomputed after the contract update.

The calibration script now accepts `--uncovered-segment-reserve-s`, derives the
maximum calibrated segment count from the completed receipts, and serializes
both values. Candidate receipts include the active values in
`candidate_reachability` for later auditing.

Focused tests passed with `env_isaaclab`; the direct model test verifies that a
three-segment route becomes inadmissible when the reserve would consume the
required observation dwell. The P0 gate remains open until fresh-process
`00626` and `00803` reruns both finish with budget exhaustion, zero failed
fragments and admitted stationarity supervision.

### Iteration 20: timing-v4 clean 00803 and constrained 00626 reset

The active timing artifact was checked in a fresh Isaac process rather than by
reusing the stale eligibility evidence. The `00803` eligibility audit passed
with an all-active first pool:

```text
E:\\asset\\hm3d_p0_timing_admission_smoke_20260806\\00803_start_eligibility_timing_v4_seed20260806.json
```

The full fresh `00803` smoke then completed as:

```text
E:\\asset\\hm3d_p0_timing_admission_smoke_20260806\\00803_frontier3d_v6_timing_admission_seed20260806.json
```

Receipt-backed facts are `status=P07_EXECUTION_SMOKE_COMPLETE`,
`terminal_outcome=budget_exhausted`, `elapsed_physics_s=39.25`, 40 receipts,
zero failed fragments, zero collisions, zero out-of-bounds events and zero
inter-agent separation violations. Stationarity supervision is admitted with
no violations. The engineering metric reports AUC `0.0324722036`, final
confirmed coverage `0.0512163731`, 18.9886 m realised fleet path and one
agent crossing a relative height band. This validates the timing-admission
repair and one clean M5 execution, but it is not a formal holdout result.

The same active-profile audit did not find a four-active first pool for the
current `00626` quartet. `uav3` had zero continuous-clearance-admitted edges;
all first-pool rows held it as `no_reachable_viewpoint`. Replacing the fourth
pre-registered candidate with `candidate-15` and `candidate-03` reproduced the
same result. These records are engineering diagnostics only:

```text
E:\\asset\\hm3d_p0_timing_admission_smoke_20260806\\00626_start_eligibility_timing_v4_seed20260806.json
E:\\asset\\hm3d_p0_timing_admission_smoke_20260806\\00626_start_eligibility_timing_v4_swap15_seed20260806.json
E:\\asset\\hm3d_p0_timing_admission_smoke_20260806\\00626_start_eligibility_timing_v4_swap03_seed20260806.json
```

This is a start/reset and continuous-clearance limitation, not evidence of a
controller crash or a reason to lower physical safety thresholds. The clean
pair gate is still open: either a different pre-registered `00626` reset must
provide an all-active first pool, or `00626` must remain a constrained-route
diagnostic while another pre-registered multi-layer scene supplies the second
clean smoke. No 300-decision, RL, QD or formal metric ingestion is authorized
from the single clean `00803` episode.

### Iteration 21: fail-closed status and stationarity admission

The active evidence boundary now distinguishes physical usefulness from
scoreability in code as well as in the written contract. `P07ProbeRecord` accepts
both `P07_EXECUTION_SMOKE_COMPLETE` and `P07_EXECUTION_SMOKE_FAILED` so a failed
or timeout episode can remain in the explicit denominator, but it rejects a
`COMPLETE` status when the terminal outcome or fragment counts show a failure.
This closes the old runner bug in which a failed fragment could be serialized as
`COMPLETE` and reach the P07 matrix path.

The evidence classifier also requires
`EPISODE_STATIONARITY_SUPERVISION_ADMITTED` for coverage, formal-performance and
trainable-receipt use. A missing or non-admitted stationarity audit remains
eligible only for execution-dynamics/engineering diagnosis. No failure record
was deleted or hidden; the change prevents an incomplete receipt from crossing
the replay or formal-score boundary.

Validation used the project interpreter, not the Inkscape Python:

```text
C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe -m pytest -q \
  tests/unit/test_hm3d_p07_matrix.py \
  tests/unit/test_hm3d_single_rl_training.py \
  tests/unit/test_hm3d_p07_persistent_collection.py \
  tests/unit/test_hm3d_p07_exploration_runner.py \
  tests/unit/test_hm3d_transit_timing.py \
  tests/unit/test_hm3d_public_baselines.py \
  tests/unit/test_hm3d_safety.py
```

The focused suite passed. This is a contract repair, not a P0 pass; the clean
two-scene fresh-process smoke and the `00626` constrained-start decision remain
the next experimental boundary.

### Iteration 22: stale timing artifact and unexercised recovery boundary

The active P07 loader now requires the long-route extrapolation fields
`calibrated_max_segment_count` and `uncovered_segment_reserve_s` in the
serialized v4 `time_model`, and checks that the duplicated artifact summary
matches those values. A pre-reserve v4 file can no longer be accepted through
the model's old zero-reserve defaults. This is a production-input guard, not a
change to the calibrated v6 controller or to physical safety thresholds.

The envelope-recovery outputs at
`E:\\asset\\hm3d_p0_envelope_recovery_20260805\\` contain no non-null
`collision_avoidance_recovery` execution record. They therefore show only that
the guard was admitted/available in the route profile; they do not show that a
recovery action was flown. Their dynamics and collision evidence remain useful,
but their coverage, formal, RL, QD and RFG eligibility remains false. A future
forced-deadlock smoke must exercise the path and emit an admitted recovery
receipt before that narrower implementation claim is made.

The runner and timing tests passed with `env_isaaclab`. The P0 gate remains
open until the clean two-scene fresh-process smoke is complete.

### Iteration 23: reset inventory is not an admission

The pre-registered asset inventory was checked before selecting another smoke
scene. `00459-Ze6tkhg7Wvc` has a reset-candidate JSON but no matching current
P03/P04/P06 contract rows, so it is not a drop-in P0 reset. `00821-eF36g7L6Z9M`
has P03 geometry and evaluator-only position candidates, but its available
`reset_aba_b.json` records one physical instance and the older
`hm3d-cf2x-real-reset-probe-v1` schema. It is not a four-agent P07 reset
manifest.

Neither file may be substituted for `00626` without a new deterministic
four-agent reset manifest, contract hashes, clearance witness and first-pool
eligibility audit. This prevents a convenient but scientifically unqualified
reset from closing M5. No PhysX episode was launched from either asset during
this audit.

### Iteration 24: persistent-collection completion is fail-closed

The persistent collector now derives its final manifest status from the
worker summaries as well as the failure counter. `COLLECTION_COMPLETE` is
emitted only when every planned run has a validated output, every summary has
`completed=true`, and `failed_episode_count=0`. A missing output, malformed
summary or aborted run produces `COLLECTION_HAS_FAILURES` and a non-zero exit
code even if a stale caller supplied a zero failure count. The manifest also
records `clean_worker_count` and a `completion_audit` so downstream tools can
distinguish an in-progress manifest from a genuinely complete collection.

This is a bookkeeping boundary repair. It does not promote the existing
single clean `00803` smoke, does not alter P07 execution, and does not permit
300-decision collection while the second fresh-process M5 smoke is absent.
