# Native Target-Free Smoke Evidence

Date: 2026-07-25
Artifact: `target-free-smoke-mdqd-20260725/isaac_smoke_receipt.json`
Receipt SHA-256: `4283980c7db3e86b3afa0143cc917a9b7be30ab15285dad1fa20bb6f7677dd62`

This receipt is a bounded native Isaac compatibility check. The raw receipt
remains outside the repository; only its hash and claim boundary are recorded
here.

## Reproduced command shape

The run used a clean checkout of the external public `rivermark-benchmark`
source at revision `8f90789c064426c454d0944501f0eeb69ea78cc5`, the locked
IsaacLab/Isaac Sim 5.1 runtime, the approved City-Lite v1_r2 scene authority,
the hash-bound CF2X asset, `--steps 8`, and `--headless`. The Isaac-free
preflight was valid before AppLauncher creation.

## Receipt facts

- Schema: `org.rivermark.benchmark.target-free-isaac-smoke.v1`.
- Status: `passed`; eight agents and eight physics steps.
- Scene: `RIVERMARK_CITY_LITE_v1`, 19,311 active static prims and 13 collision
  proxies.
- Sensor streams were present for RGB, depth, semantic, LiDAR, IMU, and
  contact; the receipt retains hashes, not raw sensor payloads.
- The recorded step order was
  `command_write -> simulation_step -> state_update -> safety_contact_read ->
  camera_pose_update -> render -> rgbd_lidar_imu_read -> retained_contact_read
  -> storage` for every step.
- Peak observed system commit was 47.623%, below the 85% abort guard.
- `search_target_prim_count=0`.

## Claim boundary

The receipt proves runtime loading, sensor wiring, physics stepping, and
resource accounting for a target-free scene. It does not prove target
generation, native support domains, N0, N1 convergence, N2 reachability, N3
projection, N4 physical target entry, N5 semantic/depth confirmation, safety
under a search route, communication behavior, or any QD/RL result. Its own
claim boundary declares `formal_episode=false`, `benchmark_score=false`,
`private_targets_present=false`, and `evaluator_truth_used=false`.

The next native experiment must attach an independently frozen 8-target
manifest and legal ViewPose resolution sweep. The smoke receipt cannot be
reused as a search episode or method baseline.
