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
- The route generator uses bounded received-free, 6-connected voxel paths,
  preserves voxel turns, and explicitly retains route-prefix viewpoints.  The
  current frontier selector then independently re-ranks a new local assignment
  every decision.  It has no route-continuity, frontier-cluster commitment, or
  global-access-path term to penalize returning to an already visited nearby
  prefix.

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

## Root Cause (Confirmed)

The strange-looking trace has a layered, confirmed cause:

1. The displayed XY panel hides most of UAV2's vertical exploration.
2. The active `frontier_3d` P0 candidate mechanism is genuinely local and
   non-committal: it emits short 6-connected/Manhattan route prefixes and
   allows high-angle target reassignment on every decision.  This is the
   primary source of loops, plus signs, and return motion.
3. The current SO(3) controller tracks the final pose safely but materially
   overshoots and pulls back on short horizontal routes, increasing realised
   path length and settling time.  It does not create the global reassignments.

## Evidence

The reproduction and aggregate values above derive from the immutable source
record `00803_physx_visual_source_seed20260805.json`, not from the rendered MP4.
The source's controller telemetry has been canonically matched to the
corresponding compact result for all 24 decision/UAV streams, so the values
describe the video flight despite the top-level visualization-record hash.
The code path responsible for the primary issue is
`_public_frontiers_from_belief` / `_public_route_progress_points` in
`scripts/run_hm3d_p07_exploration_episode.py`, plus the bounded
`_feasibility_first_assignments` pool and repeated `frontier_3d` selection in
`src/aerocity_method/adapters/hm3d_baselines.py`.

## Proposed Fix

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

## Next Step

Run a small, paired route-quality diagnostic on the frozen 00803 reset: keep
the same controller and all safety margins, compare the current prefix-heavy
candidate pool with a cluster-observation-first pool, and measure planned
length, reversal rate, turn count, realised efficiency, moving-agent fraction,
and coverage. Then execute fixed short versus long horizontal routes under the
existing v6 profile and separately record overshoot and pullback. This separates
the primary candidate problem from controller behavior before changing either.
