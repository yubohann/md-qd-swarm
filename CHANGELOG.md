# Changelog

## Unreleased - 2026-07-25

### Audit

- Added the tracked 2026-07-27 terminal-validity audit. It records confirmed
  blockers in native backend ownership, result identity binding, non-zero exit
  handling, freeze/blind-test sealing, native N1/N2, baselines, realised QD,
  and receipt-backed online RL. No queue, freeze, package version, or native
  result was changed; the formal queue remains blocked.

### Changed

- Corrected the frozen matrix so adverse visibility is an executed factor, not
  only a sensor API: haze is the main condition, clear is the positive control,
  and smoke is the severe stress arm under identical N0/route/camera/physics.
  All non-clear jobs now require a native multi-target, multi-distance visual
  admission. The strongest validation baseline must remain within 0.40--0.60
  N5/N2, preventing both near-zero and saturated tasks. Replaced the primary
  80%-of-N2 time endpoint with N5/N2 time-curve area and time to 50%; 80% is
  clear-only. The deduplicated queue is now 534 jobs (60/294/180), freeze hash
  `3a22f5bc41b0a6bd9092435ee080e20db28b69b3767c7cda9146294012d3f9f5`,
  queue hash `67808f9ec49789a645f28bbac026944e4078f92ec8cb97976980caf47fe3b14e`.
- Corrected the planned/realised QD descriptor coordinate mismatch: both now
  measure successful communication-event load per realised route sample, and
  complete execution has an exact descriptor-identity regression. A 16-seed,
  1/2/4/8-UAV asymmetric pressure audit retained at least five realised cells
  in all 576 CPU rows; native applied-pose evidence remains open.
- Replaced the non-nested `12/6/4 m` N1 diagnostic with nested `16/8/4 m`
  horizontal grids and independent `2/4/8` vertical interval counts. This
  addresses the measured 8.9--15.0 m vertical under-sampling without changing
  any existing schema, tool, representation, or package version string.
- Fixed native collision discovery so authored `collisionEnabled=false` takes
  precedence over an applied collision schema. Added a native PhysX six-axis
  structure-domain audit that does not spawn N1 AABB collision proxies.
- Fixed a native evidence configuration bug: IsaacLab scene-query support is
  now explicitly enabled in both collision and N1 tools. The first zero-hit
  collision artifact is retained as an invalid diagnostic and is not used as
  evidence.
- Expanded the proxy-free native collision audit from six AABB centre rays to
  preregistered 5x5 horizontal cross-sections plus a 4 m whole-flight-volume
  scan, with source collision ancestry and actual hit prims. Corrected the N1
  claim boundary so its AABB-proxy raycasts are never labelled native collider
  evidence.
- Ran the clean nested 32-target N1 diagnostic at commit `9567075`. Rendered
  membership was `23/32 -> 28/32 -> 32/32`; the 0.125 medium-to-fine delta
  fails the 0.02 convergence Gate, and the best fine-lattice height covered
  `26/32`, failing the then-current `<0.80` and the stricter current `<2/3`
  effective-2-D Gate. This is retained as a non-admitted diagnostic, not a
  method result.
- Confirmed that all nine provisional imported facade support prims and their
  ancestors lacked collision, while all four rubble controls passed 100/100
  dense local PhysX rays. The public SAR overlay now freezes those nine
  existing Cube/Mesh paths and authors collision on their real geometry during
  composition. This changes the scene-content hash and invalidates older scan
  and manifest bindings without changing package or schema versions.
- Verified the collision repair natively at clean commit `f27e402`. A 21x21
  cross-section audit produced within-domain PhysX hits for all 13 support
  domains. The earlier 5x5 follow-up missed four sparse triangle meshes, so 21
  is now the audit default; no collider, benchmark threshold, or version was
  changed to obtain the result.

- Added a machine-readable 48-job validation-screening admission builder. It
  verifies the frozen centre condition, all six paired scenario/physics groups,
  complete N0-N5 retained/loss IDs, native applied-pose QD provenance, strong
  baseline eligibility, method headroom, and paired RL non-degradation before
  either blind-test Gate can become true. Missing/invalid results fail closed;
  failed episodes remain in the aggregate with zero N5.
- Bound generated queues to the exact canonical experiment-freeze SHA-256.
  Validation admission now rejects a changed freeze, including post-hoc quality
  thresholds, and ignores any globally registered strong baseline that was not
  actually included in the frozen paired screen.
- Fixed native N1 semantic matching to require both `class=search_target` and
  the evaluator-private unique `target_id`; another target's semantic pixel can
  no longer establish the current target's witness. Added a clean-run A-B-A
  camera-pose differential mode that records USD/Fabric closure, per-instance
  semantic pixels and RGB/depth/semantic hashes before the full sweep is rerun.
  The probe-only control flow now writes its artifact and reports its own
  completion schema instead of indexing full-sweep resolution rows.
- Ran the clean native A-B-A camera probe at commit `8c0c776`; its target
  instance pixels were `31,0,31` with current USD/Fabric pose closure. This
  clears the renderer-timing blocker for the instance-specific N1 rerun, but
  remains a non-formal diagnostic rather than a search result.
- The first instance-specific 32-target N1 rerun retained `32/32` at the 4 m
  lattice but exposed a material `26/32 -> 32/32` medium-to-fine delta. This
  rejects the old class-wide medium result and keeps N1 non-admitted pending a
  fixed-N0 6 m-to-4 m convergence check.
- Rechecked the visual-limited framing against FALCON (T-RO, pinned commit
  `312eb4d32c6c7af1a482f94a0a204aa2bb150cca`) and FIReStereo (RA-L 2025,
  pinned commit `54cb48b606e4f5b84219931ca6322a70264367ce`). Finite FoV/range and
  modality-specific degraded perception are supported; an all-angle camera or
  post-hoc visibility probability is not. Package version remains `0.1.0`.
- Replaced the permissive `0.80` effective-2-D diagnostic with one shared strict
  `<2/3` Gate before formal admission. Added hash-bound `clear/haze/smoke`
  Episode profiles, deterministic depth-dependent RGB attenuation, local RGB
  contrast evidence, and fail-closed instance semantic matching. The normal N1
  sweep remains RGB-free for resource stability; the explicit A-B-A native
  probe records paired atmospheric evidence. Native pilot evidence remains open.
- Fixed the first native visual-probe integration failure by copying CUDA RGB
  tensors to host memory before NumPy conversion and validating the singleton
  RGB/RGBA image ABI. The failed artifact remains non-evidence.
- Made the native A-B-A probe fail closed when a ray-clear candidate has no
  rendered instance pixels. It now screens one deterministic candidate per
  frozen target and emits profile evidence only after rendered A-B-A closure.
- Added an eight-frame same-pose native stability sample with contrast ranges
  and three-frame confirmation rates at 0.02/0.05/0.10; the first valid native
  probe showed that smoke straddles 0.05, so the threshold is not post-hoc
  frozen from two frames.
- Ran that stability probe at clean `cd09906` on the unchanged 32-target
  scenario. All eight frames retained the target and preserved
  `clear > haze > smoke`. At approximately 5 m, smoke contrast ranged from
  `0.0354` to `0.0602`: 4/8 frames and only 2/6 rolling three-frame windows
  passed 0.05. This admits the attenuation implementation as native evidence,
  but keeps the main non-clear profile and threshold open pending a
  multi-target, multi-distance validation pilot.

- Repaired native clustered-target selection: bounded deterministic retries now
  avoid false capacity failures caused by a random greedy assignment dead end,
  without changing clearance, separation, or target-count rules. Clean-scan
  train/validation seeds admit the frozen 32-target mixed centre through an
  explicit `mixed:32` (`8` clusters, `6 m`, `0.5` fraction) override. Some
  64-target mixed/clustered rows remain fail-closed capacity boundaries;
  package version remains `0.1.0`.

- Repaired target height generation so each target is sampled inside the
  selected support site's vertical envelope. The CPU City-Lite fixture now
  exposes 11/18/6/3 m facade/roof/alley/rubble-edge supports; a 63-row
  structure-conditioned audit passed (`debug/structure_conditioned_generation_audit_20260726.json`,
  SHA-256 `1e3bc55c1052c908eae970ba908ec3c37a8211ae4239ca47585c261823302e8`).
  This is a benchmark-geometry repair, not native search or QD evidence, and
  package version remains `0.1.0`.

- Native/CLI Episode defaults and the frozen centre queue now bind the tested
  `60x45` degree camera. The same N0 at the prior 90x60 arm had 28/32 targets
  visible from one height; 60x45 retained 32/32 fine N1 and reduced that
  single-height fraction to 24/32. This fixes an effective-2-D sensor risk
  without changing target generation or package version.
- Recorded the visual-limited SAR framing and the literature/GitHub boundary:
  FOV, range, geometric occlusion and confirmation frames are evidence-backed
  factors; fog/smoke remains blocked until native RGB/depth receipts exist.

- Added a native descriptor provenance guard: applied-pose descriptors require
  positive samples and a SHA-256 evidence digest, while missing descriptors
  must remain empty. Added a public route-prefix spread audit and an effective
  single-height 2-D diagnostic threshold (`0.80`) for native target richness.
- Expanded the QD execution-pressure replay to 16 candidate seeds per fleet.
  The artifact contains one 8-UAV, 50%-completion collapse from five planned
  cells to three realised cells; planned occupancy is therefore not a stable
  realised claim.

- Added applied-pose QD execution-pressure diagnostics. The CPU replay records
  a real 8-agent three-cell collapse case at 50% completion; planned 4--10
  cell counts are no longer treated as stable realised evidence.
- Added explicit RL validation admission/disable state with checkpointed reason
  and paired Q1R1/Q1R0 and Q0R1/Q0R0 degradation checks. Added a regression
  proving public candidate digests do not depend on private target seeds.

- Ran the clean-source native 32-target mixed/balanced-3d/medium N1
  falsification at commit `25cb66c`. With the frozen 10 m, 15-degree-down,
  90-by-60-degree camera, rendered N1 was 24/32 at coarse resolution and 32/32
  at medium/fine resolution with zero medium-to-fine target-membership change.
  The diagnostic rules out centre-task N1 scarcity but remains non-formal and
  does not establish N2, N4/N5, baseline headroom, or QD benefit.
- Connected the QD richness pilot to a target-free planning catalogue derived
  from the frozen native City-Lite mesh/voxel scan. The native 32-target probe
  now separates true 3-D/structural richness from CPU fixture statistics and
  rejects the clustered/high condition's single-structure collapse. Baseline
  metadata also prevents static candidate generators from being reported as
  native strong comparators before online receipts exist.
- Added a reproducible 32-target QD richness pilot and a fail-closed planned
  diversity audit. Target-free nested fleet starts, public-LoS route
  construction, bounded geometry mutation, and four vertical route families
  now supply 32 unique candidates for 1/2/4/8 UAVs without changing N0 or any
  version string. That initial fixture pilot remains CPU-only and cannot replace
  realised native descriptor/N4/N5 evidence.
- Added an explicit baseline registry: independent 3-D coverage is a diagnostic
  lower bound, three cumulative cooperative/FOV/communication-safety methods
  are intended primary comparators, and the evaluator-private bounded oracle
  cannot be executed as a method baseline.
- Frozen the five-day queue at 522 deduplicated physical jobs (train 60,
  validation 282, test 180) and added batch-backend execution as the formal
  default. Queue ordering now keeps each episode-1/episode-2 online pair
  adjacent, and complete hash-validated results are adopted without rerun.
  The experiment freeze and package version remain unchanged (`0.1.0`).
- Updated the final prompt, frozen execution plan, living plan, and innovation
  positioning with the current queue/freeze hashes and explicit claim
  boundaries. CPU gates pass; native N1-N5 and method conclusions remain open.

- Made N0 target generation sensor-independent (`taskgen-4`): scenario identity
  no longer contains a generation camera/range, while episode sensor settings
  affect N1-N5 only. Added actual-coordinate vertical-span/band checks so forged
  altitude labels cannot hide a thin 2-D target layer.
- Strengthened multi-agent route admission against forward/reverse translated
  copies, local detour evasion, and duplicate commanded work. Added a separate
  continuous-time CPU action preflight for route duration, energy, collision,
  return, bandwidth/latency, contact intervals, and all-source temporal packet
  propagation. These checks remain `formal=false` until native traces exist.
- Fixed nested 1/2/4/8 bounded-oracle inheritance so the final unresolved set is
  recomputed from the selected route evidence; stale greedy failures can no
  longer overlap reachable targets. Continuous relative motion now replaces
  one-second collision sampling for CPU collision rejection.
- Bound QD/RL learning to a versioned route-geometry digest instead of reusable
  candidate names. Archive cells are representation-versioned, and a new
  representation must earn fresh receipt-backed entries. The default receipt
  builder now rejects direct target-ID injection outside explicit test fixtures.
- Corrected `exact-single-agent-v1` to `formal=false`. It is exact only inside
  the CPU catalogue/dynamics model and is not native N1/N2 evidence.

- Verified the adapter v4 material-closure subgate natively from clean source
  `1805e34`. The v3 scanner reports 8 policy-neutralized CityTask Gprims, 2/2
  repaired approved static-local Looks, zero unexpected/residual bindings, and
  zero composition diagnostics. The hashed log contains no material-scope or
  material-binding warnings. This does not close the indirect-asset inventory,
  SAR-overlay diversity, N1 convergence, or benchmark admission gates; older N1
  artifacts have a different scene hash and cannot be reused.

- Prepared a minimal, auditable repair for the City-Lite selective-composition
  material-scope failure (F-038). The v2 adapter leaves valid source materials
  alone and replaces only unresolved `/World/Materials/...` direct bindings
  inside approved static roots with one project-owned neutral material. It does
  not import the old task's materials, Mission, route, or target hierarchy.
  Native scan artifacts now record missing, rebound, and remaining unresolved
  static material-binding counts; a nonzero remainder fails closed. This has
  passed CPU verification and awaits a clean-commit native scan, so it is not a
  layer-closure or benchmark-admission claim.

- The first clean native falsification of that repair failed as intended and
  exposed a second known closure class: some building references lose local
  `Looks` targets that are still beneath the approved static tree. Adapter v3
  classifies missing targets as excluded world materials, approved static-local
  looks, or unexpected paths. It may neutralize only the first two; unexpected
  paths and any residual unresolved binding still fail closed. The failed
  artifact remains ignored and is not geometry evidence.

- A second native run exposed a zero-count trap: USD logs and discards
  out-of-reference relationship targets before `GetTargets()` returns, so an
  artifact can report no unresolved target while stdout still proves a broken
  source binding. Adapter v4 therefore makes neutral-material roots explicit in
  the hashed scene contract and binds those Gprims before reading source
  relationships. Configured roots must remain inside approved support roots.
  The v3 artifact is retired diagnostic output, not N1 input.

- Strengthened project scan binding so material-closure counts are mandatory
  evidence rather than optional telemetry. The validator requires a positive
  neutral-policy count, one rebound for each missing-binding Gprim, and zero
  unexpected or residual targets. Missing/non-integer fields fail closed. The
  native generator version is now `project-native-geometry-scan-v3`.

- Closed the first project-owned native geometry-scan failure: structural-domain
  extraction now admits only Mesh/Cube prims consumed by the voxel scanner, and
  an Isaac-free supervisor validates the worker artifact so Kit shutdown cannot
  turn a failed scan into exit code 0. Failure artifacts are written before Kit
  closes and incomplete artifacts fail closed.

- Replaced the native tools' runtime dependency on the separate
  `rivermark-benchmark` repository with a project-owned, fail-closed City-Lite
  adapter. The small tracked contract binds the later local v3.3 static asset
  files, selective static prims, flight bounds, provisional SAR overlay, and a
  project scene-content hash. Native artifacts are restricted to the ignored
  `debug/native_runs` tree, and geometry/N1 must bind the same scene identity.
  The adapter remains `formal_admission=false` until the complete indirect USD
  layer closure and native gates are frozen.

- Retired all `E:\rivermark-runs` v1-v14 artifacts and the external target-free
  smoke from this project's admission and paper evidence. Their discovered
  failure modes remain useful history, but their counts and hashes cannot be
  inherited. Added a repository rule rejecting future runtime imports of
  `rivermark_benchmark`.

- Fixed native N1 target authoring to preserve each evaluator-private
  `target_id` in the semantic manifest. Previously the sweep omitted that key
  before calling the target spawner and would fail during scene construction.

- Upgraded the native N1 position sampler to schema v3. Its three-dimensional
  lattice now includes both bounds on every axis, preventing coarse City-Lite
  sweeps from silently collapsing the `8.9..15.0 m` flight interval to one
  altitude. The CLI accepts explicit coarse/medium/fine position steps and
  stores target-independent ViewPose counts and hashes. Public witness IDs no
  longer contain target indices. Native collection now fails on a dirty source
  tree and records the Git revision and tool hash. Historical v2 artifacts stay
  readable but cannot inherit the corrected sampling claim.

- Added a target-free multi-agent cooperation audit. Methods with the hash-bound
  `cooperation_requirement=required` now reject N3 route sets
  that become similar after translation-only alignment, give an agent no
  exclusive route work, or hide a copied sweep behind a small local detour.
  Potential static contacts are diagnostic only; time-aligned contact is checked
  separately by action preflight. CPU oracle diagnostics expose the same
  geometry checks and do not change the physical N2 reachable set. This is not
  a native claim that agents communicated or adapted online. Explicit
  `diagnostic-only` baselines remain scoreable but cannot receive a cooperation
  claim.

- Added the evaluator-private `exact-two-agent-partition-v1` CPU diagnostic and
  `--solver exact-two-partition`. It reuses per-agent Pareto subset caches,
  checks disjoint assignments jointly for time, per-agent energy, collision,
  return, and communication constraints, and records both route lineages. It is
  deliberately `formal=false`: a CPU partition diagnostic is not a native
  multi-agent N2 optimum.
- Added exact-single and exact-two infeasible-energy regressions so unresolved
  target IDs cannot disappear when no non-empty route fits. Added the 100-item
  historical failure review, with confirmed, guarded, and open risks separated.
- Replaced the stale native N1 v1 contract. The v2 diagnostic normalizer now
  treats PhysX raycasts as candidate generation, keeps rendered depth/semantic
  witnesses as the accepted subset, records unchecked and rejected candidates,
  and reports target-level medium-to-fine convergence. A diagnostic report is
  always `formal=false`; the strict receipt path rejects it until position,
  yaw, pitch, public-ViewPose coverage, and surface/occlusion evidence are all
  independently complete.

### Verification

- 160 CPU pytest cases pass in the pinned `env_isaaclab` interpreter, and the
  repository checker covers 40 Python files. External comparison artifacts are
  retired failure-history context only and are not project evidence.

- Added an explicit episode energy budget to private and public episode
  identities, including a CLI override and a deterministic default. Added the
  evaluator-only `bounded-oracle-v1` planner: it emits one coherent multi-agent
  route with waypoint/target assignments, arrival times, return-to-base,
  kinematics, time/energy, static geometry, collision, communication topology,
  packet/latency accounting, makespan, optimistic lower bound, executable upper
  bound, and explicit unresolved targets. The result remains `formal=false`;
  the legacy distance-only `capacity-proxy-v1` is unchanged and remains a
  diagnostic only.
- Added `exact-single-agent-v1`, a bounded-size Pareto dynamic-programming
  cross-check for one-agent instances (up to 12 targets). It exhausts target
  subsets and legal witness ViewPoses under the same versioned CPU model and
  reports `formal=false`, with exactness recorded only in solver metadata; it
  is not a native Isaac N2 admission or a multi-agent optimum. The CLI selects it with
  `bounded-oracle --solver exact-single`; a fixed state budget makes oversized
  instances fail closed instead of silently truncating the exact search.

- Added `tools/native_n1_sweep.py`, a non-admitted native City-Lite diagnostic
  that independently regenerates N0, runs PhysX raycasts at coarse/medium/fine
  3-D ViewPose lattice resolutions, and checks bounded rendered depth plus
  semantic `search_target` IDs. USD camera closure is authoritative while
  stale Fabric pose is retained as a diagnostic field. IsaacSim cleanup skips
  the Replicator wait that can deadlock bounded headless runs. The sweep remains
  `formal=false` and cannot close N1 convergence or any N2-N5 gate.
- Added CPU regression tests for semantic target-ID extraction, 3-D lattice
  sampling, and vertical FOV filtering.
- Added explicit native sweep fields for incomplete render coverage and
  rejected witnesses, and corrected semantic observation accounting so metadata
  IDs are not reported as observed pixels. A frozen budget-4 rerun showed that
  the budget-1 witness set is not a stable N1 approximation; formal convergence
  remains open.
- Completed a full-candidate native render diagnostic on the same frozen N0;
  it retained 104 fine-resolution witnesses versus 22 at budget 4, confirming
  render-budget sensitivity without changing the non-admitted claim boundary.
- Upgraded the native N1 diagnostic schema to v2: yaw is now sampled from a
  target-independent public grid and fixed yaw/pitch FOV admission replaces the
  previous per-target look-at orientation. Added CPU coverage for yaw wrapping,
  pitch-aware camera forward vectors, and invalid yaw spacing.
- Added fail-closed pinhole FOV aspect validation. The native diagnostic now
  derives vertical FOV from the render dimensions when it is omitted and rejects
  an explicit aspect-inconsistent pair before Isaac Kit allocation; a compatible
  native smoke confirmed the measured intrinsics.
- Reran the calibrated v2 sweep with a full candidate render budget. The new
  artifact covers all `21/44/405` coarse/medium/fine candidates and retains
  `6/24/203` depth/semantic-positive witnesses; it remains explicitly
  non-admitted while ViewPose convergence and N2-N5 are open.

- Added the Isaac-only `native-geometry-scan` tool and regression coverage. It
  reads the composed City-Lite USD `Cube`/`Mesh` prims, binds mesh hashes and
  protected geometry, and computes bounded triangle-surface voxel occupancy.
  The scanner avoids unstable Kit descendant/AABB-transform/solid-fill paths
  and remains explicitly non-formal until N1 raycast/depth convergence and the
  N2-N5 chain are complete.
- Added a fail-closed native N0/N1 evidence adapter and CLI. Native geometry scans
  must carry native mesh/voxel occupancy, protected geometry, and content hashes;
  the separate N1 diagnostic must carry a complete collider-candidate to
  rendered-depth/semantic partition. Raycast and rendered witness IDs are not
  required to be equal because they represent different evidence stages.
  The scan validator rejects the ray-dependent N1 evidence kind, so a geometry
  scan cannot self-attest ViewPose visibility.
  AABB-only fixtures are rejected and every generated artifact remains explicitly
  non-formal until native admission.
- Bound native target IDs and reproducible private manifests to both the scenario
  hash and generation seed. Manifest validation now regenerates coordinates and
  checks the target hash instead of trusting submitted rows.
- Required N1 diagnostic coarse/medium/fine resolution IDs, one row per target
  at each resolution, complete render accounting, and target-level convergence
  within the declared tolerance. Unconverged evidence fails closed; the
  diagnostic evaluator remains non-admitted until yaw/pitch and visibility
  surface statistics are also measured.

- Constrained the development `build` extra below 1.4 so editable installation
  does not replace IsaacLab's required `packaging==23.0`.
- Added explicit `benchmark_admission` and `geometry_evidence_kind` fields to
  contract-fixture envelopes so CPU bundles cannot be mistaken for native
  benchmark admissions.
- Replaced radius-only density sampling with continuous three-dimensional
  dispersed, mixed, and clustered point processes. Added bounded cluster,
  separation, clearance, and vertical-profile parameters to `ScenarioSpec`.
- Replaced target-index occlusion labels with CPU geometry evidence containing
  eligible/blocked ViewPoses, occlusion ratio, visible azimuth span, and nearest
  witness distance. Bundles now include a private N0-to-N1 visibility audit.

- Replaced the mixed-identity `TaskSpec` with private/public `ScenarioSpec` and
  `EpisodeSpec`; target IDs and manifests now depend only on scenario identity.
- Moved method identity and QD/RL treatment arms out of physical `EpisodeSpec`
  into `MethodSpec`, so paired arms share one episode and N2 identity.
- Split method proposals from runtime authorization and private physical receipts
  from public method outcomes.
- Reworked N3 as evaluator-private ViewPose geometry projection and marked the
  current N2 capacity proxy explicitly non-formal.
- Replaced the legacy task bundle with separately validated public/private
  scenario and episode records, deterministic manifest regeneration, and
  ViewPose tamper checks.
- Conditioned QD archive and RL value state on reusable public context cells,
  rejected replayed updates, and removed the hard-coded eight-target denominator.

### Fixed

- Bind scenario identity to a canonical catalogue-content hash and reject
  mismatched layout/overlay content, invented occupancy floors,
  incomplete heading chains, forged public context, and invalid or
  cross-episode receipts.
- Prevent the method package from importing private scenario, target, token, or
  receipt contracts.
- Remove evaluator target IDs from method outcomes and require N3-admitted
  receipt evidence before a public online-learning outcome can be projected.
- Bind descriptor/context bin counts into `method_hash`, bind each action's
  remaining time into its token, and derive the current online reward from the
  admitted confirmation count instead of accepting an unbound caller value.
- Make N1 and target witness generation use the same controllable-yaw universe
  as route execution, while N3 continues to score the commanded heading.
- Reject method-side private imports through package, aggregation, absolute,
  relative, or common literal dynamic-import routes; this remains a static CI guard.
- Reject altered evaluator manifests, forged JSON envelopes, N2 reachability
  claims outside N1, and over-budget receipts before online outcome projection.
- Canonicalize identity-bearing numeric values and defensively freeze caller-owned
  sequences and sets before hashing or retaining evidence.

### Verified

- Eighty-one CPU contract/adversarial pytest cases, repository boundary checks,
  Ruff lint, CLI build/validation, and bundle tamper tests.
- Distribution regression tests verify 3-D altitude coverage, distinct spatial
  pattern statistics, monotonic occlusion strata, and deterministic manifests.
  CPU geometry remains a fixture and does not admit native Isaac N4/N5.

## 0.1.0 - 2026-07-24

### Added

- One validated TaskSpec and `rivermark-task` command line.
- Method-independent 3D target generation from a public scene/ViewPose catalogue.
- Evaluator-only ideal-fleet result and N0-N5 funnel contracts.
- Contextual online QD+RL transaction and immutable execution receipts.
- CI, repository boundary checks, contribution rules, and retirement policy.
- Canonical root-cause audit and restructure blueprint moved into tracked `docs/`.

### Removed

- Historical MARVEL, S4/S5, C3, Candidate, Stage-E/Stage-G and one-off experiment runners.
- Route-conditioned target generation and its downstream final-task pipeline.
- Historical plans, mutable status monoliths, generated receipts, stale configs, and debug artifacts.
- Legacy environment adapters and learning prototypes not used by the current architecture.

All removed source remains recoverable from Git history. It is not supported by the current release.
