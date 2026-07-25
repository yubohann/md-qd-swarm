# Search3D Recall Fix, 2026-07-25

This is the current evidence supplement to the living implementation plan. It
records what was actually fixed for the historical symptoms: too few targets,
2-D collapse, overly regular targets, and the invalid native `found=0` score.

## What the generator now guarantees

- `generate_targets(scenario, catalogue)` has no method, route, policy, episode
  sensor, or evaluator-result input. N0 is frozen by `scenario_hash`.
- Targets are sampled in a continuous 3-D volume around frozen structural
  supports. `dispersed` uses a three-dimensional hard-core farthest-point
  process; `clustered` uses independent structural cluster centres and a
  three-dimensional radius; `mixed` combines both processes.
- Heights use continuous `low-heavy`, `balanced-3d`, and `high-access` priors.
  Formal profiles require at least three altitude bands. `stratified-4` remains
  a diagnostic profile, not the only benchmark distribution.
- Minimum target separation, structural clearance, local structural occupancy,
  and geometry-derived eligible/blocked ViewPose evidence are validated again
  when a manifest is read. No target is copied to fill a failed quota.
- A 64-target pure cluster defaults to a 6 m radius because the 4 m radius and
  1.75 m minimum separation do not have enough legal capacity. Explicitly
  requesting the infeasible combination still fails closed.

The frozen matrix with target counts `8/16/24/32/48/64`, spatial patterns
`dispersed/mixed/clustered`, and occlusion `low/medium/high` is now `54/54`.
Every case produced the requested number of unique z coordinates and at least
three occupied altitude bands. This proves generation legality and distribution
diagnostics; it does not prove a native search result.

## Why targets appeared too few

The failure has two separate causes and they must not be merged:

1. The old generator accepted targets through route-dependent visibility. That
   made N0 depend on the method and could remove targets before the experiment.
   The new generator cuts this dependency and reports N0 independently.
2. Even an independent N0 can be too hard for a particular episode sensor
   contract. A reproduced 64-target task has `N1=48/64` at 10 m range, 15 deg
   pitch, and the episode FOV. The CLI now rejects such a bundle by default
   unless `N1/N0 >= 0.90` and N1 covers at least three altitude bands. A
   diagnostic/overload study must explicitly pass `--min-n1-ratio 0
   --min-n1-altitude-bands 1`; the chosen threshold is stored and recomputed.

This prevents invisible targets from being counted as algorithm misses while
preserving deliberately hard tasks as labeled diagnostics.

## Why the historical native result is not N5

The reference `rivermark_benchmark/isaac_capture.py` computed
`objects_found_count` from the minimum distance between UAV root positions and
private target positions. Its outcome calls this
`minimum physical root-to-object distance`. It archived RGB, depth, semantic
segmentation, camera poses, and intrinsics, but did not use those frames for the
score. In r34, the result reported four objects and zero found even though the
semantic archive contains the `search_target` label in 235 frames, with a
178-frame consecutive run. The private manifest was not released, so those
pixels cannot be mapped to evaluator target IDs after the fact; r34 remains
non-admitted evidence.

## Implemented N4/N5 core

`src/md_qd_swarm/runtime/perception.py` now provides the evaluator-side core:

1. Convert IsaacLab world-camera axes (+X forward, +Y left, +Z up) to ROS
   optical axes (+Z forward, +X right, +Y down).
2. Project private target points with measured camera pose and intrinsic matrix.
   In-image, positive-depth, range-valid points are N4 candidates.
3. Require a semantic search-target pixel in a small projected neighbourhood and
   depth consistency with the projected optical depth for one-frame evidence.
4. Union synchronized fleet cameras, then require the configured number of
   consecutive timestamps for N5 confirmation. Missing frames reset the streak.
5. `ReceiptBuilder.observe_perception` copies the evaluator snapshot into the
   episode/token-bound receipt; the method still receives counts only.

The core has unit tests for projection orientation, behind-camera rejection,
depth occlusion, synchronized fleet union, consecutive-frame confirmation,
timestamp monotonicity, and receipt binding. It is not yet a native result:
  the Isaac executor still needs to feed current taskgen-4 manifests, measured frames,
semantic ID mapping, and ActionToken lineage into this core.

## Remaining blocker

Do not train or claim contextual online QD+RL results yet. The next executable
vertical slice is one frozen 8/16-target task in Isaac:

`ScenarioSpec -> private manifest -> public route proposal -> ActionToken ->
controller/guard -> camera pose + RGB/depth/semantic frame -> perception core ->
ReceiptBuilder.observe_perception -> evaluator N0-N5 report`.

The native report must include N1/N0, N2/N1, N3/N2, N4/N3, N5/N4, target IDs in
the private evaluator record, frame timestamps, and failures. A proximity-only
`objects_found_count` is forbidden.
