# Ship Log

## 2026-07-27 terminal validity audit

The formal 534-job queue was not started. A command-backed audit at revision
`fc6df130176ea1ccf757a613b1286f05606dd9c3` confirmed that the project still
lacks a tracked native batch backend, result identity/frame/token binding,
non-zero-exit fail-closed handling, a non-resettable blind seal, formal native
N2, native strong baselines, realised QD receipts, and a receipt-backed online
double episode. It also reproduced a missing-backend path that strands a job in
`running`, a queue accepted under a different `freeze_sha256`, and marker-only
failed results.

The detailed evidence is tracked in
`docs/TERMINAL_VALIDITY_AUDIT_2026-07-27.md`; CPU tests, Ruff, repository check,
and build pass but do not unlock the queue. Package/schema version strings,
freeze, queue, and native artifacts were not changed.

## 2026-07-26 visual-limited matrix correction

The formal centre task now uses haze rather than clear. Clear remains the
positive control and smoke the severe stress arm; the three profiles keep the
same Scenario/N0, target IDs, route, camera geometry and physics seed. Every
non-clear job requires `gate:native-visual-limited-calibration`, based on at
least four native targets in each of the 3--6, 6--10 and 10--14 m bins. The
frozen confirmation bands are clear N5/N4 >= 0.70, haze 0.20--0.65 and smoke
<= 0.35. These are benchmark-usefulness gates, not method-specific tuning.

The strongest validation baseline must have N5/N2 in 0.40--0.60. The primary
time endpoints are now N5/N2 time-curve area and time to 50% N2; time to 80%
N2 is clear-only because adverse visibility can make it right-censored. The
queue now has 534 jobs (train 60, validation 294, test 180), freeze SHA-256
`3a22f5bc41b0a6bd9092435ee080e20db28b69b3767c7cda9146294012d3f9f5`, and
queue SHA-256
`67808f9ec49789a645f28bbac026944e4078f92ec8cb97976980caf47fe3b14e`.
Package and schema version strings remain unchanged.

## 2026-07-26 strict-3-D and adverse-visibility pre-native gate

The effective-2-D Gate is now one shared strict `<2/3` constant; the historical
`0.80` threshold is no longer admissible. `clear/haze/smoke` are hash-bound
Episode sensor profiles that leave Scenario/N0 unchanged. Depth-dependent RGB
attenuation, instance-specific semantic matching, local target contrast, and
continuous-frame evidence hashes are retained through the final action receipt.
Haze/smoke fail closed when any perception frame lacks RGB evidence.

The normal N1 sweep remains RGB-free to preserve render stability. Its explicit
A-B-A native probe now records same-pose profile images, transmission,
contrast and hashes. CPU verification passed 125 focused tests and all 269
tests, Ruff, the 73-file repository checker, isolated build, editable install
and `git diff --check`. Package and schema version strings remain unchanged.
The atmospheric arm is not native evidence until the clean probe is run.

## 2026-07-26 confirmed facade-collision root cause and repair

The clean proxy-free audit at `0993f39` used 100 local cross-section rays per
domain plus 288 whole-flight rays. All nine imported facade domains had zero
collision-enabled source/ancestor paths and zero hits. All four project rubble
controls had one enabled source path, 100/100 local hits, and 8--14 whole-flight
hits. File SHA-256 is
`B60E8ED60B27E2FE40CA64F98A895887BA918B3505F30130A59F29D1ED56C813`;
internal artifact SHA-256 is
`f764460bc435e5b0035fdead32a8fe4155cf6bde6028003b4cd7c2ff51d06f2c`.

The SAR overlay now freezes those nine visible geometry paths and applies
collision to the actual Cube/Mesh prims during composition; Mesh paths use
their triangle geometry, not AABB proxies. The new adapter contract hash is
`fe4b7dd1f7f4359740e964b6100489309b80ee2b5cac7ae7cc573d530d6d1a35`
and scene-content hash is
`ad16a181402dc3fc57488d5e51d5802b625a97b4415dd54bf52178c4ff5e84ed`.
Old scans/manifests are intentionally invalid across this boundary. Native
verification at clean commit `f27e402` then passed all 13 domains with 21x21
cross-sections. The artifact file SHA-256 is
`A44862954B2A42F0B3961172CB2E5DB617C6AB9285EF77E33934D5D180496FE2`;
internal SHA-256 is
`fddfdafdd91219e9baac3db87d383fe8793311e58e6a434e500cf32c7e9ce859`.
Each domain has one collision-enabled source path; facade meshes produce
138--302 local hits, facade Cubes 1,758--1,764, and rubble controls 1,764.
The 5x5 probe had missed four sparse meshes, so 21 is frozen as the audit
default. Package and existing schema versions remain unchanged.

## 2026-07-26 nested N1 failure and facade collision audit

The clean `9567075` nested N1 run used the fixed 32-target manifest, `60x45`
camera, 10 m range, 15-degree pitch, 45-degree yaw, `16/8/4 m` horizontal
spacing and `2/4/8` vertical intervals. All raycast candidates were rendered.
Rendered membership was `23/32`, `28/32`, and `32/32`; the medium-to-fine
symmetric difference is four targets (`0.125`), so the frozen `0.02`
convergence Gate remains false. A single fine-lattice height covers `26/32`
targets (`0.8125`), so it fails both the historical `<0.80` diagnostic and
the current shared strict `<2/3` effective-2-D Gate. Observation SHA-256 is
`1DE8489A11623DAE70BEE89AAD2EEEBC92B485235508580784B5D0C5A9A3A165`;
diagnostic-report SHA-256 is
`94A2319D442B96E54299FF1DE91A648AF5EAB0262EBC4D7FA863DB5344D2A984`.

This result is complete and useful even though it failed; it will not be rerun
with the same resolution. The next position experiment is `8/4/2 m` with
`4/8/16` vertical intervals, but only after the proxy-free facade collision
boundary is decided. The N1 sweep uses 13 conservative AABB proxies and now
labels them explicitly as diagnostic, not native collision evidence. The
proxy-free collision audit is expanded to dense local cross-sections and a
whole-flight scan. Package and all existing schema/tool versions remain
unchanged.

## 2026-07-26 descriptor, N1 lattice, and collision pre-run audit

The planned and realised QD descriptors now use the same communication-load
coordinate. Full execution is regression-tested for exact identity. The
16-seed asymmetric CPU pressure artifact contains 576 rows over 1/2/4/8 UAVs;
the minimum realised occupancy is five cells and its SHA-256 is
`103F00683A03496EB0A52963309E6F41DBEB8464A76AA2923D2618491D0BB37D`.
This is not native QD evidence.

The N1 diagnostic now separates nested `16/8/4 m` horizontal refinement from
`2/4/8` vertical intervals. The change targets a measured omission in the
8.9--15.0 m slab; it does not change N0 or claim convergence before a clean
native rerun. Collision discovery also rejects explicitly disabled collision
schemas, and a proxy-free PhysX domain audit is ready for native execution.

Focused/full pytest, Ruff, the 69-file repository checker, editable install,
isolated sdist/wheel builds, and `git diff --check` pass. Package version stays
`0.1.0`; all pre-existing schema, representation, and tool version strings are
unchanged. Native collision, N1, N2, N3-N5, strong-baseline, QD and RL claims
remain open.

The first clean collision audit returned zero PhysX hits despite 4,811 USD
collision prims. Root-cause inspection found IsaacLab scene-query support was
left at its default false value in both native tools. That artifact is invalid,
the tools now enable scene queries explicitly, and the collision/N1 reruns are
bound to the next clean commit. Package version remains `0.1.0`.

## 2026-07-26 validation admission and native camera differential probe

The frozen validation-screening block now has an executable admission path:
`tools/build_validation_admission.py` consumes all 48 centre-task results
(three validation scenarios, two physics repeats, four factor arms and four
baselines) and writes the two booleans required by blind-test jobs. It verifies
paired N0-N2 identity, full retained/loss sets, formal native evidence,
`native-applied-pose-v1` QD descriptors, strong-baseline status, Q1R1 headroom,
and paired RL degradation. An empty-results end-to-end probe produced both
admissions as `false`, with 48 missing job IDs; it did not unlock test.
The public 342-job train/validation queue is now bound to freeze SHA-256
`2fcb21338b6502e69fe0bfe63440a276ab34cc7141ab0fd039791a5f6002d9ff`;
the bound empty-results admission artifact has SHA-256
`ec87ee5b3c058ef1175304b224b0c4d51cc75486621a6ee08c89a0eab1289b77`.
Post-hoc threshold changes and unfrozen strong-baseline registrations fail
closed.

Native N1 now matches the current evaluator-private `target_id`, not any object
with the `search_target` class. A new `--pose-differential-probe-only` mode
renders a warmed A-B-A look sequence and records USD/Fabric pose closure,
target-instance pixels and frame hashes. Its native execution is pending a
clean commit; the old 6,376-render artifact remains non-admitted until this
probe resolves Fabric image timing and the instance-fixed sweep is rerun.
Preflight also repaired a probe-only control-flow error that would have skipped
artifact writing and then indexed full-sweep resolution rows.

The clean native A-B-A probe then passed at commit `8c0c7764175d5aa4f9b833a4749849a42d5df6d0`.
Artifact `debug/native_runs/n1/camera_pose_aba_8c0c776.json` has SHA-256
`71d19af84c3e8f687a66cecf3191603f11be55e42651db21d16a2cf4a71030ce` and
records target-instance pixels `31,0,31`, valid USD closure and a maximum
Fabric position residual below `4e-7 m`. This is the required evidence to
rerun N1 with instance-level semantics; it is not formal N1 or N5 evidence.

The first instance-specific N1 rerun at commit `15fe1ed` produced rendered
counts `21/32`, `26/32`, `32/32` at 12/8/4 m. The fine result proves the centre
manifest has no immediate visibility scarcity, but the six-target 8 m-to-4 m
delta fails the 2% convergence gate. This is a measured sampling-resolution
blocker, not permission to change N0, weaken the baseline, or claim recall.

Focused and full pytest runs, Ruff, the 66-file repository checker, editable
installation, and isolated sdist/wheel builds passed. The package version
remains exactly `0.1.0`; no five-day method experiment, QD gain, RL gain,
smoke result, or strong-baseline result is claimed here.

## 2026-07-26 structure-conditioned target geometry

The target generator no longer samples heights from the whole scene before
choosing a support. It samples inside the selected support's vertical envelope,
and the CPU City-Lite fixture now has grounded facade/roof/alley/rubble-edge
heights of 11/18/6/3 m. This closes the historical low-structure/high-target
bug without changing package version `0.1.0` or using routes to generate N0.

The 63-row audit (54 balanced-profile count/pattern/occlusion combinations plus
nine 32-target vertical-profile rows) passed with no failures. Artifact:
`debug/structure_conditioned_generation_audit_20260726.json`, file SHA-256
`1e3bc55c1052c908eae970ba908ec3c37a8211ae4239ca47585c261823302e8`.
The current catalogue hash is
`245c9a297236af5b7b194a6b80afbd85ede6f711643813974c917dc2cfa38c50`.
CPU center N1 was `31/32`; a deliberately short-range horizontal diagnostic
was `56/64`. These remain non-formal until native N1 convergence and N2-N5
receipts exist. Old manifests bound to the former catalogue hash are invalid.

## 2026-07-26 realised-QD pressure and RL safety gate

The applied-pose CPU pressure artifact
`debug/qd_execution_pressure_20260726.json` has SHA-256
`b86ebcbf971ad414813173a32c9355be80a1b8f1090cc08dac9df3c87573b6a9`. It
contains a reproducible 8-agent, 50%-completion case where five planned QD
cells become three realised cells. The artifact is diagnostic only and cannot
admit native QD.

The selector now persists an explicit RL admission decision and can fail closed
after paired validation without changing Q1R1/Q0R1 factor identity. Public
candidate generation is regression-tested against different hypothetical
private target seeds. Package version remains exactly `0.1.0`.

## 2026-07-26 effective-3D sensor freeze

The clean-source native comparison held the 32-target N0, geometry, range,
pitch, position lattice and yaw lattice fixed. Wide 104x72.9 and contract-old
90x60 cameras let one height see 29/32 and 28/32 targets respectively. The
frozen 60x45 camera retained 32/32 fine N1 and reduced best-single-height
coverage to 24/32. Artifact hashes and non-admission boundaries are recorded
in the deleted historical plan recoverable with
`git show 112601cfc461cc97b462ce881664c193659c22b7:docs/LIVING_IMPLEMENTATION_PLAN.md`;
no native method claim is made.

EpisodeSpec, CLI, native N1 defaults and queue admission identity now carry the
60x45 sensor explicitly. Package version remains exactly `0.1.0`. The visual
limited framing uses FOV/range/occlusion/confirmation factors; atmospheric
fog/smoke is not added without native raw-frame evidence.

## 2026-07-26 descriptor provenance and 16-seed QD stress

The expanded CPU pressure artifact
`debug/qd_execution_pressure_20260726_seed16.json` has SHA-256
`00d066413584492dafa23a9a73e13bf410fbdc5209018e6f10da6c3fec4d30ef`.
It covers 16 candidate seeds per fleet and reproduces one 8-UAV, 50%-completion
collapse from five planned QD cells to three realised cells (ratio `0.6`).
This is diagnostic only and keeps native QD admission open.

Receipt construction now fails closed when a native applied-pose descriptor has
no positive sample count or evidence digest, and missing descriptors cannot
carry zero-looking values as a substitute. The native richness audit also
rejects an effective single-height visibility fraction at or above `0.80` when
the N1 diagnostic provides that measurement. The old complete N1 artifact
measured `28/32` at one rendered height; the current capacity-calibrated
manifest must be rescanned before this becomes a benchmark decision.

The current-manifest native sweep was attempted before commit and was rejected
by the clean-source guard. No result from that attempt is admitted.

## 2026-07-26 native 32-target N1 diagnostic

Published source `25cb66c` regenerated the frozen 32-target
mixed/balanced-3d/medium manifest and ran a real Isaac rendered sweep at
`8/4/2 m` position steps, `45 deg` yaw, `15 deg` down pitch, `10 m` range,
`90 x 60 deg` FOV, and `104 x 60` pixels. Raycast N1 was 32/32 at every
resolution. Rendered N1 was 24/32 coarse and 32/32 medium/fine; target
membership was unchanged from medium to fine. Manifest, sweep, and report
SHA-256 values are respectively `2A2F70189FD093F8D839CF903A844F6E65441EC69B5E010A19A3189A93BA6324`,
`7DE02D813A3155BFCF92388AC4006CB394D4A8F28AB021DFC8CE52411BC43D8B`,
and `66A240D92E6164663C7C7F609FE1DE7E92780A55EE8F21B9D2CD764C1F1CC522`.
This is non-formal N1 diagnostic evidence only. Fine rendering left six
raycast candidates unchecked, and yaw/pitch/full-ViewPose/surface-area gates
remain open. Package version remains `0.1.0`.

## 2026-07-26 native QD richness and baseline admission boundary

The CPU/native catalogue mismatch was confirmed and repaired for planning.
`catalogue_from_native_scan()` now derives target-free public planning geometry
from the native mesh/voxel scan. The native-planning pilot artifact has SHA-256
`CA1CD74A061A695714C66226FE57C8C43A79A1DF9848C5BE22E5AF7C57B0F5FC`.
All 1/2/4/8 fleets supplied 32 unique routes and occupied 12/11/9/7 planned
descriptor cells. The mixed 32-target centre passed 3-D/structural richness;
the clustered/high condition failed structural richness because all 32 targets
landed on facade support. No noise was added. Planned baseline pools remain
non-claim-eligible until native online receipts prove the named algorithms.
Full pytest, Ruff, repository checker, package build, editable dev install,
experiment-freeze validation, and `git diff --check` passed in the frozen
IsaacLab Python environment. Package version remains exactly `0.1.0`.

## 2026-07-26 QD richness and baseline-strength audit

The first fixed 32-target pilot exposed a real candidate-supply defect: the
old single-UAV pool could not satisfy the frozen 32-route budget, and larger
fleets occupied only 1--3 planned descriptor cells. The repair uses target-free
nested farthest-point starts, public-LoS closed route chains, bounded seeded
geometry mutation, and low/balanced/high/vertical route families. It does not
change `0.1.0`, N0, the experiment freeze, target coordinates, or the 522-job
queue.

The CPU artifact `debug/qd_richness_pilot_20260726.json` has SHA-256
`69BE9224256845F0FE7AF1FFE6BA7AA7437EDDC46CD4A456B200EA206BB6CF3E`.
All 1/2/4/8 fleets produced 32 unique routes; planned QD cell counts were
10/6/4/6 and route-family counts were 5/5/6/20. The registry now marks
independent coverage as a diagnostic lower bound, keeps three intended primary
comparators, and prevents the evaluator-private oracle from being launched as
a method. These are CPU planned-geometry results only; native realised
descriptors, N4/N5, baseline headroom, and QD/RL gains remain open.

## 2026-07-25 historical five-day freeze and batch queue audit

At that time, before the structure-conditioned catalogue repair, the freeze
remained package version `0.1.0`. The generated queue had
522 deduplicated physical jobs: train 60, validation 282, and test 180. Its
queue hash was
`44f6630d7d05ec921350a5591a0a0f58bf492af9f9a77a8faf4e92fdbddae8c9`, bound to
freeze hash
`279d542cc30d923b215aa0b3b7718365eb126c5453061cf9bd8d5140fc928267`.
Episode pairs are adjacent in deterministic queue order. Formal execution uses
one batch backend invocation per ready batch and adopts complete existing
results after schema, job, queue, and evidence validation; it does not rerun a
successful episode only because an optional log is absent.

The final prompt and five-day plan now state the fixed order, no-redesign rule,
the 522-job count, and the claim boundaries for fleet scaling and online QD+RL.
The project interpreter completed 187 pytest cases, repository checker (54
Python files), Ruff, build, editable install, and diff-check. These are CPU and
software gates only. Native N1 convergence, N2 admission, N3-N5 execution, and
QD/RL ranking remain open and are not represented as completed results.

Two `git push origin main` attempts on 2026-07-25 failed before authentication
or remote negotiation because this environment could not connect to
`github.com:443`. The local commit is valid; the repository has not been
published remotely. No force push or alternate remote was attempted.

## 2026-07-25 N0, fleet, action, and learning-boundary correction

Current source work makes N0 independent of episode camera/range parameters,
checks actual z coordinates against hidden 2-D collapse, rejects translated or
reverse-translated fleet routes, and separates geometry diversity from
continuous-time packet-contact preflight. The CPU preflight is explicitly
non-formal and cannot establish actual communication or intelligent retasking.

The bounded oracle now recomputes the final unresolved set after adopting a
nested 1/2/4/8 fleet incumbent. This closes the reproduced 8-agent failure in
which one target appeared in both reachable and unresolved sets. QD/RL state is
bound to a versioned route-geometry digest rather than a reusable candidate ID,
and archive state from a changed representation is not silently reused. The
default receipt builder accepts evaluator perception snapshots; direct target-ID
injection requires an explicit test-only switch.

Verification used
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`: 187 pytest
cases, the repository checker over 54 Python files, Ruff, wheel/sdist build,
editable install, and `git diff --check` all exited 0. The commit containing this
entry is the publication unit; Git and `origin/main` are checked immediately
after push. These are CPU/software gates only. Native N1 convergence, N2
certification, N3-N5 execution, packet-driven retasking, and QD/RL ranking
remain open.

## 2026-07-25 project-owned City-Lite boundary correction

Current authority is this repository's
`examples/citylite_native_adapter_v1.json` and
`src/md_qd_swarm/citylite_adapter.py`. `E:\rivermark-runs` is output from a
different immature dataset, and the separate `rivermark-benchmark` repository
is reference material only. Their v1-v14 files, smoke receipt, domain counts,
witness counts, and hashes are retired from this project's Gate and paper
evidence. Historical sections below remain a failure log, not current status.

### Verified native subgate: F-038/F-039/F-040 material closure

The initial project-native scan exposed unresolved absolute material bindings on
the four static collapse obstacles and four warning lights. Text audit confirms
that the selected `CityTaskObstacles` root contains only those eight static
objects; old Mission routes, pads, and targets are elsewhere and remain
excluded. Adapter v2 now replaces only missing `/World/Materials/...` direct
bindings beneath approved static roots with a local neutral material and records
missing/rebound/residual counts in every scan. It does not reference
`/World/Materials` or `/World`, so no old task hierarchy enters the scene.

The first clean native run at `2216ac1` failed as intended: a building prim had
an unresolved local `Looks` target below the approved static tree. This is now
F-039 and proves that the original eight-object assumption was incomplete.
Adapter v3 separately counts excluded world-material targets, approved
static-local Looks, and unexpected paths. It may neutralize only the first two;
unknown or residual bindings fail closed.

The adapter v3 native run at `14b7617` produced a scan artifact but failed the
log-level criterion. The artifact counted two approved local Looks and zero
unknown/residual targets, while Isaac still logged eight CityTask targets being
dropped outside reference scope. This is F-040: zero after USD discards a target
is not proof of clean composition. The ignored v3 artifact is retired from N1.
Adapter v4 moves the CityTask neutralization policy into the hashed contract and
applies it before any source-binding query; the next clean native run must also
have warning-free stdout.

The scan-binding validator now makes every composition/material counter
mandatory and rejects missing fields, a zero policy count, unmatched repair
counts, unexpected targets, or residual bindings. This changes the artifact
generator version to v3 and requires one more clean native scan; the previous
artifact cannot be edited or inherited.

The final clean scan at source `1805e34` passed: policy Gprims 8, repaired local
Looks 2/2, unknown/residual 0/0, composition diagnostics 0, and no material-scope
or material-binding warning in the hashed log. Its internal scan hash is
`5803ea92...1548`; artifact/log file hashes are `cce2d07a...ea24` and
`8d3cd1e4...9997a`. F-038/F-039/F-040 are closed only for this material
subgate. Full indirect asset inventory, SAR-overlay diversity, N1 convergence,
and benchmark admission remain unpassed.

The project reuses the valid N0 contracts, inclusive three-dimensional lattice,
public ViewPose hashes, raycast/render partitions, and route-cooperation Gate.
It replaces the external scene/capture imports with a project-owned adapter,
restricts native output to `debug/native_runs`, binds geometry/N1 to the same
scene content hash, and fixes missing target IDs in native semantic authoring.

Current native status: a project-owned, non-admitted adapter-v4 geometry scan
exists. The older N1 diagnostic has a different scene hash and cannot be reused.
N1 convergence, N2, N3-N4
execution, N5, benchmark admission, and QD/RL results remain unpassed. The next
action is to close the native layer/overlay and N1 coverage blockers, not to train.

Pre-push verification for this boundary correction:

- PASS: 147 full CPU tests; adapter/native-tool/repository tests repeated
- PASS: Ruff, 38-file repository checker, `git diff --check`, wheel/sdist build,
  editable install, README/install/quickstart, license, and project asset resolver
- PASS: no production `TODO`/`FIXME`/`PLACEHOLDER`/`TBD` and no credential-like
  assignments found by the repository source scan
- WARNING: neither `pip-audit` nor `safety` is installed, so no vulnerability-
  database claim is made
- WARNING: shared `env_isaaclab` `pip check` reports four pre-existing tool/runtime
  conflicts (`hatchling`/`wheel` versus Isaac's `packaging==23.0`, OpenAI versus
  `typing-extensions`, and OpenCV versus NumPy). The project has no runtime Python
  dependencies; tests and isolated build pass. Do not upgrade Isaac's packaging
  lock merely to hide these warnings.
- Version remains pre-alpha `0.1.0`; this is a `main` source update, not a package
  registry release.

First project-owned geometry-scan attempt (not passed):

- Command used the committed `5e8895d` source and the local adapter contract only.
- Isaac composed the stage and reported 22 candidate domains, then stopped on a
  `RectLight` under a building path because it had no triangle mesh.
- The old process returned exit code 0 without a failure artifact when Kit closed;
  this is recorded as F-034/F-035 and is fixed in committed revision `d14b582`.
- No native geometry scan, N0, N1, or benchmark evidence was admitted from this run.

Latest project-owned geometry diagnostic (still non-admitted):

- Geometry scan source `1805e34`, scene `RIVERMARK_CITY_LITE_MDQD_v1`, internal
  scan hash `5803ea9251e44f8ab1f168074f32c01ea8b68acf1a5e64756d928b2775503c05`;
  13 Mesh/Cube domains (`facade=9`, `rubble_edge=4`), 4,811 native collision
  prims, and positive voxel occupancy for every domain (`0.02..0.5833`).
- Capacity smoke regenerated 8/16/24/32/48/64 method-independent candidates
  from the scan, but 64 is dominated by the four rubble domains and the overlay
  has no roof/entrance/alley support. This is geometry capacity, not admitted SAR
  target capacity.
- N1 diagnostic artifact `debug/native_runs/n1/n1_8targets_steps8_4_2.json` uses
  the same scan, scenario hash, seed, and clean source. Coarse/medium rendered
  all 100/627 candidates; fine had 4,153 candidates but only 2,048 checked and
  2,105 unchecked. Fine rendered 8/8 target IDs, but this cannot establish
  convergence while the fine partition is incomplete.
- Measured FOV was `104.0000016 x 87.6591124` degrees against the declared
  `104 x 87.6591`; the artifact records stale Fabric pose separately and uses
  USD pose closure as the render-facing source of truth.
- Isaac emitted material-binding relationships outside the selective reference
  scope for CityTaskObstacles. They did not abort this diagnostic, but complete
  indirect layer closure is still unverified, so `formal_admission=false` remains.

## 2026-07-25 native N1 three-dimensional lattice correction

The old native v2 lattice used `floor(extent / spacing) + 1` samples and did
not append the upper bound. City-Lite's frozen flight volume is only `6.1 m`
high (`z=8.9..15.0 m`), so the old 12 m and 8 m levels each contained only
`z=8.9 m`. Those artifacts remain useful raycast/render diagnostics but cannot
support a three-dimensional position-convergence claim.

Schema v3 includes both axis endpoints, accepts explicit position steps,
records target-independent public ViewPose counts/hashes, and removes target
indices from witness IDs. It also refuses native capture from a dirty tree and
binds the artifact to a Git revision and tool hash. The next frozen-N0 run is
`8/4/2 m` with yaw fixed at 45-degree spacing. It is not yet a yaw-convergence,
surface/occlusion, N2, or formal-admission result.

## 2026-07-25 multi-agent route cooperation guard

N3 admission and CPU multi-agent oracle evidence now reject translated copies
and routes without per-agent exclusive work. Later corrections extended this to
reverse traversal, robust overlap, and small-detour evasion. Static contact
counts remain diagnostic; `cpu-action-preflight-v2` separately checks
continuous-time, bandwidth/latency-feasible all-source packet opportunities.
The report keeps `formal_cooperation_evidence=false`. These audits do not change
N2, because N2 is a physical reachability bound rather than a method-style
score.

This change does not close Gate G or prove intelligent cooperation. Native N4
must still bind route timing, actual camera/vehicle poses, packet traces,
relay/rendezvous events, guard changes, and realized non-duplicated coverage to
the action token.

## 2026-07-25 exact-two diagnostic and historical failure review

The current publication baseline is the single `main` branch. The exact-two
CPU partition diagnostic, its infeasible-budget regressions, and the 100-item
historical failure review are being shipped in this update. The diagnostic is
explicitly `formal=false`; it does not admit native N2 or any QD/RL result.
Git is the authority for the current commit SHA and publication state. Older
publication-blocker entries in this file are historical records and are not the
current remote state.

Verification for this update must use the absolute IsaacLab interpreter
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe`, then check
`HEAD == origin/main` and that only `main` exists.

## Current verification: N1 lattice, cooperation guard, exact-two, and history review

- PASS: 143 CPU pytest cases in the pinned `env_isaaclab` interpreter
- PASS: repository checker over 38 Python files
- PASS: Ruff over `src tests tools`
- PASS: wheel/sdist build and editable install with `build<1.4`
- PASS: `git diff --check`
- PASS: exact-single and exact-two infeasible-budget regressions
- RETIRED: external v14 normalization remains failure-history context only;
  none of its counts or hashes are project evidence
- NOT PASSED: native N1 convergence, native N2, N3-to-N4 execution, N5
  semantic/depth confirmation, formal benchmark admission, and QD/RL ranking

## Scenario, episode, method, and evidence boundaries

Date: 2026-07-25
Branch: `main`
Status: native geometry scan implemented; N1/N2/N3-N5 and formal admission remain blocked

## 2026-07-25 N1 evidence-contract correction

The previous adapter required the raycast witness ID set and rendered-depth
witness ID set to be identical. That was the wrong contract: raycast is a
coarse candidate filter, while rendered depth plus semantic labels are the
accepted visibility evidence. It also expected fields (`visible_area_fraction`
and `occlusion_ratio`) that the native v2 sweep did not produce.

The new `normalize_n1_diagnostic_sweep` and
`evaluate_n1_diagnostic_sweep` APIs validate every candidate partition:
`raycast = checked + unchecked` and `checked = rendered-positive + rejected`.
They retain the raycast-only target IDs and report target-level medium-to-fine
membership convergence. The strict `validate_n1_observations` path refuses to
mint a receipt from a diagnostic artifact.

Applied to the external calibrated v14 artifact
(`AB9BA2CFE88646286E04201275194D274ADCE03B55AFF64A1C9EEB8617AB4D49`), using
the artifact's actual eight target IDs, the CPU contract report is:

- fine rendered target set: `7/8` (`N1/N0 = 0.875`);
- medium-to-fine symmetric difference: one target (`0.125` of N0), above the
  declared `0.02` tolerance;
- raycast/rendered witness totals: coarse `21/6`, medium `44/24`, fine
  `405/203`, with all candidates rendered and the remainder explicitly rejected;
- formal blockers: position membership not converged, full public ViewPose
  universe not established, yaw and pitch not swept, and surface/occlusion
  statistics absent.

This is a diagnostic re-analysis, not a new native run and not a formal N1
admission. The v14 JSON remains outside the repository under `E:\rivermark-runs`.

## 2026-07-25 bounded N2 oracle contract

The CPU evaluator now freezes an episode-level total energy budget (with a
versioned default and CLI override) into the public/private episode hashes. A
new `bounded-oracle-v1` planner greedily constructs a single route chain for
the complete fleet, uses static geometry checks, finite speed/yaw/dwell costs,
return-to-base, per-agent energy, sampled collision clearance, communication
range, latency, bandwidth, and expected packet retries, then removes only
explicitly unresolved assignments when the joint route is not executable.
Each artifact stores per-agent route evidence, target assignments, arrival
times, makespan, optimistic lower bound, executable upper bound, relative gap,
resource/communication accounting, and loss IDs. The funnel rejects bounded
evidence that lacks matching executable route evidence.

This closes a CPU-level N2 evidence gap but does not close Gate F: the planner
is not an optimum, uses the CPU catalogue, has no native Isaac dynamics or
rendered N1 convergence, and always reports `formal=false`. No training,
ranking, or paper claim is authorized.

The next falsifiable check is now executable: `exact-single-agent-v1` uses a
Pareto dynamic program over all target subsets and witness ViewPoses for one
agent (maximum 12 targets), with zero optimality gap under the same CPU model.
On the frozen 8-target fixture, it retained all 8 in about 27.03 s while the
greedy bounded planner retained all 8 in about 38.06 s. This validates that the
bounded route is feasible but not optimal; it does not validate native N2.

## Historical verification: bounded/exact CPU contracts

Implementation commit: `6a12f69` (`Add auditable bounded N2 oracle`)

- PASS: 111 CPU pytest cases (`pytest -q`) at the time of that historical commit
- PASS: repository checker over 34 Python files
- PASS: Ruff over `src tests tools`
- PASS: wheel/sdist build and editable install with `build<1.4`
- PASS: `git diff --check`
- PASS: frozen bundle CLI validation, `bounded-oracle`, and
  `--solver exact-single`
- NOT PASSED: native N1 convergence, native N2, N3-to-N4 execution, N5
  semantic/depth confirmation, formal benchmark admission, and QD/RL ranking

## Historical publication status (superseded)

Local implementation commits `6a12f69` and `4824b18` are present on the only
local branch `main`. Two `git push origin main` attempts and a read-only
`git ls-remote` check failed because the GitHub connection on port 443 was
unreachable/reset. The remote `origin/main` therefore remains `11d3352`.
This is a network blocker, not a code or merge conflict; no force push was
attempted.

## 2026-07-25 native N1 diagnostic sweep

The first native sweep exposed a camera ABI error: a directly USD-authored
camera was checked against a stale Fabric pose and failed at `49.477268 m`.
The sweep now checks USD world pose/optical-axis closure, records Fabric staleness
separately, and matches semantic pixels only to renderer metadata labelled
`search_target`. The latest v7 artifact is outside the repository:

- File: `E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v7.json`
- SHA-256: `D6E4953B63ED49A5F0974658A548627233F89DA816D0FBC09CA6773D73C34F3B`
- Native USD closure: `0.0 m`, forward cosine `1.0` for checked witnesses
- Raycast candidates: coarse/medium/fine `8/18/171`; rendered checks `19`,
  depth/semantic-positive witnesses `14`
- Claim boundary: diagnostic only, `formal=false`, not N1 admission

The Kit shutdown path is now bounded with
`app.close(wait_for_replicator=False)` after simulation callback/context
cleanup; the v7 process exited without a residual Python process. Gate E formal
convergence remains open because the lattice and render budget are intentionally
bounded for diagnosis.

## 2026-07-25 N1 render-budget sensitivity

The same frozen N0 was rerun with `--max-render-checks 4` after the v7 budget-1
diagnostic. Artifact:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v8_budget4.json`
with SHA-256
`D603D6B8E1D1327F7ADA73125A361CD9ADB627F0D9850B4F0418D5799B54B149`.
Raycast candidate totals stayed `8/18/171`; render checks were `8/18/32` and
positive depth/semantic witnesses were `5/12/22`. The 14 budget-1 positives
were all retained, but budget 4 added 25 witnesses, so budget 1 is not a stable
visibility estimate. The fine pass remains incomplete (`32/171` candidates
rendered). The artifact now records complete/unchecked/rejected witness IDs,
and only an actually accepted semantic pixel contributes to the observed-ID
field. Formal N1 convergence remains open.

## 2026-07-25 full-candidate render check

The budget was then raised to `256`, which covers every raycast candidate in
the fixed coarse/medium/fine lattice. Artifact:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v9_fullcandidate.json`
with SHA-256
`50C5017E17CBE38A93F242496C13BBABBA887F689CD334D2BC31CFD7C023FE87`.
All candidates were rendered (`8/18/171`); positive depth/semantic witnesses
were `5/12/104`, and rejected rendered candidates were `3/6/67`. The v8
positive set was fully retained, while 82 additional witnesses appeared. This
confirms that the earlier low counts were partly a render-budget artifact, but
the result remains a non-admitted diagnostic because the public ViewPose
lattice has not converged over position, yaw and pitch.

## 2026-07-25 target-independent ViewPose orientation

The v1 sweep's per-target `look_at` orientation was a target-information leak,
so the native diagnostic is now schema v2. It samples a public yaw grid and
uses fixed yaw/pitch FOV admission before rendering. The budget-1 smoke was
`n1_sweep_v10_yaw45_budget1.json` (SHA-256
`090A03FCA9FB10591D7C1A696CED7541B32B40A94215393F5ABDD15874D206A9`) with
candidate totals `19/42/383` and USD pose closure `0.0 m` for all rendered
witnesses. The full-candidate run was
`n1_sweep_v11_yaw45_fullcandidate.json` (SHA-256
`DF5291D8B40A872385FA32B43BE39787F600038DA31389DB825911C4255C95AC`): all
`19/42/383` candidates rendered and `3/7/65` passed depth/semantic. This is
still diagnostic evidence only; yaw/pitch resolution convergence and N2-N5
remain open.

## 2026-07-25 FOV aspect calibration guard

The v12 attempt intentionally failed closed because the requested `104 x 74`
degree FOV was incompatible with the `96 x 72` pinhole render aspect. Isaac
measured `104.000 x 87.659` degrees, so the failed artifact was
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v12_yaw45_fovcal_budget1.json`
with SHA-256 `8C950BDCCE97B111D318541E472B59514D773EC95A0B6F9742583476371833E1`.

The CLI now derives the aspect-consistent vertical FOV when omitted and rejects
an explicit mismatch before Kit starts. The compatible v13 budget-1 smoke used
the same geometry, scenario hash, target seed, `96 x 72` image and public
45-degree yaw grid:

The explicit-mismatch preflight was also retained as a failed artifact at
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_fov_preflight_reject.json`
with SHA-256 `20777DBC691A2912210F01D3DB023623B9E11CDDB2C7016D14E013B03EE1B5B0`;
it returned exit code `1` without allocating Isaac Kit.

- File: `E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v13_yaw45_aspect_budget1.json`
- SHA-256: `6EC4DE542D7E755701B33D61C6CDCA69E1B63FA78422F01A422E383A7CA470FE`
- Requested/resolved FOV: `104.0 x 87.6591108` degrees
- Measured FOV: `104.0000016 x 87.6591124` degrees
- Candidate totals coarse/medium/fine: `21/44/405`; budget-1 render checks: `6/6/8`;
  accepted depth/semantic witnesses: `2/5/4`
- Claim boundary: `formal=false`; calibration/runtime diagnostic only, not
  converged N1 and not N2-N5 evidence.

## 2026-07-25 calibrated full-candidate diagnostic

The compatible FOV was rerun with a render budget of `512`, covering every
candidate in the public 45-degree yaw grid. Artifact:
`E:\\rivermark-runs\\native-n1-diagnostic-20260725\\n1_sweep_v14_yaw45_aspect_fullcandidate.json`
with SHA-256
`AB9BA2CFE88646286E04201275194D274ADCE03B55AFF64A1C9EEB8617AB4D49`.
All coarse/medium/fine candidates were rendered (`21/44/405`), and the
depth/semantic-positive witness counts were `6/24/203`. The measured FOV was
`104.0000016 x 87.6591124` degrees. This is still a non-admitted diagnostic:
the public ViewPose universe has not converged and N2-N5 remain unimplemented.

## 2026-07-25 native geometry scan (retired external diagnostic)

At that historical point, `tools/native_geometry_scan.py` composed the external
City-Lite authority and reads native USD geometry directly. The implementation
uses stage traversal instead of the unstable `Prim.GetDescendants` binding,
`UsdGeom.XformCache` instead of the crashing BBox transform path, and bounded
triangle-surface voxel sampling instead of `trimesh.fill` on thin facade meshes.
The external artifact contains 13 domains and 13 protected prims:

- File: `E:\rivermark-runs\native-geometry-scan-20260725\geometry_scan_final_clean.json`
- File SHA-256: `941a8a2a00fb958f71a0107d6a25df5438464f4c3881ea76660852df89d6b28d`
- Internal scan SHA-256: `c9e40e5ee8d9f30f34bf8ee152b2ed2e82f5111e49fc0037ec9e184ca2b29bee`
- Geometry evidence kind: `native-mesh-voxel-v1` (mesh/voxel only; N1 raycast/depth is separate)

`NativeGeometryScan.from_payload()` passed, and the native target adapter
generated 8/16/24/32/48/64 candidates from the same frozen scan. This is
retired external diagnostic only. It is not project geometry/N0 evidence and does not establish N1 visibility, N2
reachability, physical N4/N5, or a formal benchmark admission.

The follow-up Isaac API probe confirmed that `PhysXSceneQuery` exposes
`raycast_closest`, `raycast_all`, and `raycast_any`. It did not cast against the
composed City-Lite stage or create an N1 artifact; Gate E remains open.

This publication separates hidden scenario identity, physical episode identity,
method treatment identity, public proposals, private action authorization, and
physical evidence. It also closes the adversarial manifest, N2, JSON envelope,
mutable-hash, online-outcome, and method-import boundary failures documented in
`docs/CONTRACT_RESTRUCTURE_AUDIT_2026-07-25.md`.

## Verification

- PASS: 103 CPU contract/adversarial pytest cases (`pytest -q`)
- PASS: repository boundary checker over 34 Python files
- PASS: Ruff lint over `src tests tools`
- PASS: wheel and sdist build with isolated build dependencies
- PASS: editable install after constraining `build<1.4` for Isaac packaging compatibility
- PASS: contract fixtures expose and validate explicit non-admission metadata
- PASS: bounded 8-step native target-free smoke; receipt is compatibility-only
- PASS: tracked Markdown links and `git diff --check`
- PASS: native evidence adapter tests cover seed-bound IDs, manifest regeneration,
  required resolution IDs, convergence, and the raycast-to-render partition

These checks do not admit a formal benchmark. Native City-Lite assets, true
spatial/occlusion distributions, certified N2, and physical Isaac N4/N5 remain
open before training or method ranking.

## Publication

- Previous published baseline: `6864202`
- Published commit: `d6e1a7b`
- Remote: `origin/main`; branch audit confirms only `main` remains. No force push
  or history rewrite was used.

## 2024-2026 evidence review and contract correction

Date: 2026-07-24
Branch: `main`
Status: verified locally; publication recorded by the commit containing this entry

The downloaded paper/source corpus and pinned GitHub implementations are
recorded in the deleted historical review recoverable with
`git show 112601cfc461cc97b462ce881664c193659c22b7:docs/LITERATURE_REVIEW_2024_2026.md`.
The review corrected
distance-only visibility, communication labels, route-pool unions and
single-chain action tokens without claiming native Isaac N3-N5 completion.

## Verification

- PASS: 10 CPU unit tests
- PASS: 81-case density/range/pitch/fleet parameter sweep
- PASS: method-independent 32-target CLI build and validation
- PASS: repository boundary checker
- PASS: Ruff lint
- PASS: wheel and sdist build
- PASS: `git diff --check`

## 0.1.0 local reconstruction

Date: 2026-07-24
Branch: `cleanup/stage-e-forward-20260723`
Status: published to the single remote `main` branch

This snapshot retires the route-conditioned benchmark chain and introduces the
method-independent TaskSpec, 3-D target generator, public ViewPose catalogue,
N0-N5 evaluator contracts, contextual online QD+RL core, and immutable action
receipts. It is a benchmark reconstruction, not a paper-result release.

## Verification

- PASS: repository boundary checker
- PASS: 4 CPU unit tests
- PASS: 8/16/32/48 targets across all density and recognition-range settings
- PASS: public/private CLI bundle validation
- PASS: Ruff lint
- PASS: wheel and sdist build
- PASS: `git diff --check`

## Publication

- Published commit: `d367ca5`
- Remote: `origin/main`
- Retired remote branch: `cleanup/stage-e-forward-20260723`
- Remote branch count after cleanup: one (`main`)
## 2026-07-26 current freeze and queue rebinding

The structure-conditioned City-Lite repair changed the catalogue content hash,
so the previous queue could not be reused. The current authority is catalogue
`245c9a297236af5b7b194a6b80afbd85ede6f711643813974c917dc2cfa38c50`, freeze
SHA-256 `5cd62606d195b670e0aec59d73978fcbccd0f6ae113c0b26aa48a9d36101d45c`, and
queue SHA-256
`628a89ccc9f5f7d8150da2331a02d659d32103f2dd4826b580c828455b58f896`.
The queue still contains 522 deduplicated jobs (train 60, validation 282,
test 180). The older `279d542...` / `44f663...` pair remains below as a
historical pre-repair audit and is not executable.

## 2026-07-26 post-capacity recalibration

Commit `ab3a946` repaired the native clustered-target random dead-end and added
the explicit `mixed:32` override (`8` clusters, `6 m`, `0.5` clustered
fraction). The freeze and queue were regenerated without changing package
version `0.1.0`:

- freeze SHA-256: `2fcb21338b6502e69fe0bfe63440a276ab34cc7141ab0fd039791a5f6002d9ff`
- queue SHA-256: `c3309b52b2f76a929be40ba3b56ec2f526137a350aa1447cdfe8b617953ad071`
- queue size: 522 jobs (train 60, validation 282, test 180)

The clean native scan and capacity artifacts remain diagnostic. 64-target
mixed/clustered rows that fail capacity are not admitted or silently relaxed.

## 2026-07-26 native adverse-visibility stability evidence

Commit `cd09906` added and passed an eight-frame same-pose camera stability
probe without changing package or schema versions. The clean native run used
the unchanged 32-target scenario and produced 8/8 target-positive frames with
strict `clear > haze > smoke` contrast ordering. Smoke crossed 0.05, passing
4/8 frames and 2/6 three-frame windows, so neither 0.05 nor smoke is promoted
post hoc to the main paper condition. Artifact SHA-256:
`1B04AEECA0112C5463DE3A6C9253B5BF1C170BBED8EFC8093BBE1CCBA2E7FEEB`.

Verification before the probe: 269 tests, Ruff, the 73-file repository
checker, build, and `git diff --check` passed. The artifact is native visual
evidence but remains `formal=false` and `benchmark_admission=not-admitted`.
