# C3 Return-Supervised Selector

Status: active

## C3-Sensor-1 — low-cost semantic-viewpoint and fresh-confirmation repair (2026-07-17)

**Decision and prediction.** The expensive full-time semantic-camera path and
the confirmation reuse of a previous camera frame are material observation
contract defects: the latter can confirm without a new public observation and
the former makes routine screens unnecessarily costly. Replace them with one
publicly scheduled ViewPose dwell mechanism. Prediction: pure-compute checks
will permit zero transit frames, exactly three bound dwell frames and a
separate three-frame confirmation chain; a real empty-stage renderer will show
the target class and finite depth only in front of the camera.

**Read set.** `method/t32_qd_rl/camera_semantic_discovery.py`,
`method/t32_qd_rl/sensor_duty_cycle.py`,
`scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py`,
`scripts/s4_s5_city_rescue_sensor_mounts.py`,
`scripts/smoke_t32_public_sensor_duty_cycle.py`,
`scripts/smoke_t32_camera_viewpoint_sensor_runtime_contract.py`,
`scripts/smoke_t32_semantic_marker_spawner_contract.py`, and the two prior
semantic marker ABI artifacts in `debug/t32_c3_semantic_marker_renderer_abi_20260717_00[1-2]/`.

**Write set.**

- `method/t32_qd_rl/camera_semantic_discovery.py` — public-measurement-bound
  confirmation ViewPose and coordinate-free audit payload.
- `method/t32_qd_rl/sensor_duty_cycle.py` — exact dwell scheduler and
  transient local-LiDAR safety reduction with no map state.
- `scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py` — route/yaw-gated
  semantic rendering, fresh confirmation frames and low-frequency LiDAR
  protection; no candidate ranking, target sampler, controller or reward edit.
- `scripts/s4_s5_city_rescue_sensor_mounts.py` — semantic/depth-only camera,
  explicit update flags and current LabelsAPI marker annotation.
- `scripts/smoke_t32_public_sensor_duty_cycle.py` — duty-cycle/LiDAR CPU
  assertions.
- `scripts/smoke_t32_public_confirmation_camera_protocol.py` — new public
  confirmation CPU assertions.
- `scripts/smoke_t32_camera_viewpoint_sensor_runtime_contract.py` — static
  runner assertions.
- `scripts/smoke_t32_semantic_marker_spawner_contract.py` and
  `scripts/smoke_t32_semantic_marker_renderer_abi.py` — marker ABI checks.
- `debug/t32_c3_low_cost_camera_sensor_revision_20260717_001/camera_sensor_confirmation_stage_result.json`
  — compact stage evidence only; no city log, target manifest or checkpoint.

**Command/output set.** Run `py_compile`, the four listed CPU/static smokes,
`git diff --check`, then exactly one IsaacLab-launched empty-stage renderer
command. Parallelism is one only for the empty stage; retry is zero; no city,
vehicle, route, seed, target manifest or C3 result is allowed. The deciding
artifacts are the renderer result and the stage-result envelope above.

**Acceptance and stop rule.** Pass only if front semantic pixels and finite
depth are present, rear/edge/occluded are absent, RGB is absent, transit has no
semantic frame, a bound dwell has exactly three frames, missing public bindings
fail closed, confirmation has a fresh same-agent three-frame chain, and local
LiDAR does not retain a map. Any failure permits one source-backed repair of
the failing mechanism only; it does not authorize a city rerun.

**After-action record.** Passed. Empty-stage live rendering produced 492 front
pixels at 4.748946666717529 m and zero rear/edge/occluded pixels; peak CUDA
allocation was 8,856,576 bytes and elapsed renderer time 1.566 s. All CPU and
static checks passed. The old U10 authorization (`2026071712`) is stale and
retired. The only released action is construction of one fresh short City-Lite
viewpoint-discovery plan; four-seed U150, collection, training and C4--C6 stay
closed.

## Authoritative execution slice -- 2026-07-17

### Superseding v3 camera viewpoint route revision

The earlier static-yaw G0D U150 entry is retired diagnostic history and must
not be executed or reused. `camera_semantic_viewpoint_route_v3` is now the
only active C3 route/observation mechanism: one public fleet plan supplies the
same calibrated ViewPose route to target sampling, candidate regret and the
physical runner. Each role binds eight public starts, route cells, body yaw,
camera optical yaw, dwell, route/yaw hash and coverage-contract hash. The
runner rejects competing route authority and cannot substitute a timed-out
route. The target sampler excludes the complete bound default camera sweep,
including start-to-first-pose and pose-to-pose motion.

CPU preflight passed route-order/transition hash, camera frustum, fleet
plan/execution ordering, calibration mismatch fail-closed, transit-sweep
exclusion and calibrated CandidateSet extrinsics checks. The calibration repair
also binds its front/rear/edge marker audit to a real post-reset, pre-route
TiledCamera pose; the 90-degree rotated-start CPU fixture fails closed. The
stale unrun plan/seed `2026071710` is retired after its runner source binding
was rejected before Isaac. The first U10 and its repaired successor are
recorded below. Target sampling, U150, collection, training, C4/C5, validation,
blind, sealed-final and full City stay closed.

The first calibrated U10 (`2026071711`) is immutable runtime-failure evidence,
not a C3 outcome: the real post-reset camera/yaw projection was correct but the
manual post-spawn schema tag never appeared in TiledCamera `idToLabels`.
`framework_owned_semantic_marker_spawner_v1` replaces only that marker-label
creation path with IsaacLab `SphereCfg.semantic_tags`; its source, plus the
semantic parser, is now execute-hash-bound. The fresh plan is seed
`2026071712`, SHA-256
`d4e71901eddad4b735e0dac20327c7ab28ebfc72a96a0e0f11fd9c1fc953af02`.
Execute this U10 once and inspect real semantic mapping before coverage/fleet
construction; it does not authorize targets, U150, labels or training.

The active protocol is `city_lite_sparse_3d_camera_semantic_viewpoint_route_v3_stress`.
This supersedes the historical C3-S5 execution narrative below without deleting
its negative evidence. The U50 transport canary (seed `862516353`) established
the repaired prefix-curve supervision, and the fresh U150 target-free reference
(seed `643824124`) now completed validly: 150/150 updates, parent-observed
child exit 0, complete semantic TiledCamera trace, no target events or policy
hidden-manifest load, zero collision/contact, and `U10...U150=0` with future
points null. It is reference evidence only.

The actual reference trace has generated and frozen the G0D sparse-3D
camera-semantic off-default bundle. Its SHA-256 is
`83d1b8083f30d47601faf83a074b613de4fd90a8b6ffbed9476e12a075cd659e` and it
binds the same control seed, 32 evaluator-only targets, zero default
camera-frustum exposure, every target's non-default camera/confirmation
witness, the manifests, runner, scene and source hashes. No source, target,
route or output substitution is permitted.

The target-bearing U50 actor-off discovery prefix from that bundle has passed
its integrity audit: 50/50 updates, parent-observed exit 0,
`process_exit_ready`, initial CandidateSet `39e4217c4d9a8462` and selected U24
replay CandidateSet `6b7936b0bf72110e`, semantic-camera v2,
three-frame continuity, no LiDAR target semantics, policy hidden-manifest=false,
zero contact/collision, bound-route match and empty outer stderr. Its
`U0,U10,...,U50` curve is zero because this is the intentionally target-free
default trajectory; this has no opportunity-performance or training-label
meaning. Its four-action slate is complete and the route-bound stochastic
opportunity is action `a6`, public cell 167, route hash `a84af80b268fdb13`
over seven graph cells.

The first source-bound U50 paired-diagnostic plan was never executed. A real
executor gap was found before Isaac launch: it unconditionally invoked both
actions even if the default's integrity failed. The sole repair is
`sequential_default_integrity_interlock_v1`, which structurally returns before
opportunity launch unless default `execution_valid=true`. Its CPU smoke passed
both falsifiable branches (invalid default: one call; valid default: ordered
two calls), without touching target geometry, manifests, routes, selectors,
scene, controller, reward or metrics.
Every fresh command-only plan also binds the executor SHA and execution rejects
an executor drift before it can start Isaac.

The executor-bound U50 paired run is complete: fixed default and the exact
seven-cell opportunity route both pass all forced-binding, physical-response,
safety, leakage, curve and durable-completion checks, but both have zero
semantic discovery, `confirmed@U50=0` and `AUC-confirmed@U50=0`. This is an
honest noninformative short-horizon result, not a method loss or a target change.

The target-bearing U150 discovery has completed validly, binding its U24
CandidateSet `6b7936b0bf72110e` and U10...U150 zero control curve. The sole
next action is one executor-bound paired U150 plan. The later sequence remains U150 → four-seed
U120 screen → collection → selector → disjoint development gate. No target
regeneration, collection, selector label, C4/C5, validation, blind,
sealed-final, or full-City work is authorized now.

## C3-S5 -- efficient stochastic-route admission and negative-label collection

**Decision.** Implement one compact method revision before any further Isaac
run.  The legacy internal source name `diffusion_route_proposal` remains only
to avoid a broad ABI migration; its honest generator semantic is
`stochastic_four_step_route_sampler_v1`, not learned diffusion.  CandidateSet
construction, forced-label role selection, and public CPU audit must share one
unweighted Pareto/lexicographic route ranking: executable, U500 public
non-regression, nondominated gain-per-update/regret/U220 coverage, then route
length and heuristic tie-break.  A valid scientific loss is retained as a
negative selector label; only incomplete, execution-invalid, route-invalid, or
hidden-leaking evidence may stop later label collection.

**Observed trigger and prediction.** The latest semantic canary selected a
141.13 m route with expected travel 79 updates and public route regret 98.74,
while fresh U50 marked all 17/17 stochastic candidates screen-positive,
including regret above 118.  Historical diffusion remained mean
`delta AUC@U220=-33.25`; the latest bound-route canary was `-7` with equal U500.
Prediction: the CPU fixture demotes an equal-gain high-regret route; the fresh
U50 public audit reports a strict Pareto subset rather than treating every
candidate as positive; valid negative family labels continue through
descriptor and F9 without weakening execution or leakage checks.

**Read set.**

- `method/t32_qd_rl/contracts.py`
- `method/t32_qd_rl/public_route_regret.py`
- `method/t32_qd_rl/closed_loop_labels.py`
- `scripts/build_t32_candidate_action_dataset.py`
- `scripts/analyze_t32_c3_candidate_public_headroom.py`
- `scripts/audit_t32_city_lite_c3_paired_cohort.py`
- `scripts/build_t32_city_lite_c3_dispatch.py`
- `RUN_C3_UNTIL_TERMINAL.py`
- `scripts/smoke_t32_public_route_regret_contract.py`
- `scripts/smoke_t32_candidate_source_route_quota.py`
- `scripts/smoke_t32_c3_early_efficiency_contract.py`
- `scripts/smoke_t32_c3_staged_family_execution.py`
- `scripts/smoke_t32_city_lite_pipeline.py`
- `debug/t32_c3_v7_visibility_discovery_u50_semantic_20260716/u50_discovery_semantic_smoke_result.json`

**Write set.**

- `method/t32_qd_rl/route_candidate_selection.py` -- complete shared ranking
  implementation and honest legacy-source semantics.
- The listed builder, selector, route contract, auditor, dispatch, runner, and
  smoke files -- only the corresponding ranking/admission logic and the
  source-bound synthetic fixture required by the stricter contract.
- `debug/t32_c3_s5_cpu_revision_20260716/*.json` -- fresh CPU-only smoke and
  public-headroom outputs; no runtime log or label.

**Command/output set.** Use the current source-bound Python for `py_compile`,
the public-route-regret smoke, source-route-quota smoke, early-efficiency
contract smoke, staged-family execution smoke, City-Lite pipeline smoke, and
the public headroom analyzer on the completed fresh U50 semantic result. Finish
with `git diff --check`.
No Isaac/Kit process, live authorization, seed, target rewrite, scene,
controller, reward, or physical runner is permitted in C3-S5.

**Acceptance and stop rule.** GO when syntax passes; all CPU smoke checks are
true; high-regret dominated routes are demoted; hidden/invalid rows fail label
admission; valid negative rows remain admissible; the analyzer consumes only
the public CandidateSet and reports Pareto dominance plus generator semantics.
Any failure is repaired only in this write set.  Completion releases a short
fresh method-facing pilot, not a multi-hour full cohort or a C3 PASS claim.

**After-action record.** Completed CPU-only.  `py_compile`, route-regret,
source-route-quota, early-efficiency, staged-family, and the 38-check City-Lite
pipeline smoke all passed; no Isaac process started.  The route fixture proves
an equal-gain high-regret route is Pareto dominated, while hidden leakage still
fails label admission and a valid U500-regressing scientific loss remains an
admissible negative label.  On the immutable fresh U50 public CandidateSet,
the new audit reduced the old `17/17` screen-positive result to `8/17`
Pareto-nondominated candidates.  Replaying the old and new public ordering on
that same state changes the first route from regret `118.013`, gain/update
`0.1356`, projected U220 coverage delta `+17`, to regret `22.013`, gain/update
`0.1525`, projected delta `+8`; public regret falls by `96.000` without target
coordinates or realized outcomes.  The old fixture correctly reports legacy
unlabeled generator/ranking semantics because it predates this revision; the
new contract smoke proves current CandidateSet hashes bind
`stochastic_four_step_route_sampler_v1` and the v2 shared ranking policy.

## C3 effectiveness-first execution ledger (2026-07-16)

This section implements the global `Effectiveness-First Execution Doctrine`
in `00_INDEX_AND_AUTHORITY.md` and overrides any lower section that would keep
a low-materiality diagnostic open.  C3 must seek a clear realized-return
advantage, not optimize for audit completeness.

### Closed route-contract diagnostic

**Decision and prediction.** The U50 observation established that the
target-free reference and candidate-discovery commands differed in
`--coverage-curriculum-alpha` and
`--enable-distance-aware-public-route-timeout`, and the old candidate U50
fixture recorded one discovery/confirmation.  This is insufficient evidence
that the difference materially explains default performance or changes the
route-regret mechanism.  Prediction: treating it as a blocker will not improve
the method margin.

**Read set.**

- `scripts/build_t32_city_lite_target_free_reference_inputs.py`
- `scripts/run_t32_c3_candidate_discovery.py`
- `scripts/build_t32_c3_u50_discovery_semantic_smoke.py`
- `debug/t32_c3_v6_discovery_u50_prerequisite_20260716_174000/**`
- `debug/t32_c3_v6_discovery_u50_semantic_20260716_174500/**`

**Write set and command/output set.** None.  No parity-only code edit, new
U50 Isaac run, seed consumption, dispatch, or result directory is permitted
for this diagnostic.

**Acceptance and stop rule.** The discrepancy is retained as historical
context and is non-blocking.  Reopen it only if a later method-facing result
already demonstrates a material directional reversal, observation-boundary
failure, or multi-event effect as defined by the global materiality rule.
Otherwise the next C3 step must concern a method mechanism with a predicted
clear advantage.

### Required ledger for the next C3 method screen

Before any new source edit or live run, append one concrete entry here with:
the mechanism prediction; the complete read/write/command/output file lists;
the U10--U500 curve artifact; and a numerical GO/NO-GO criterion that measures
method-versus-default margin.  The entry may use CPU/U50 screening first, but
it must terminate after that screen rather than accumulating auxiliary
diagnostics.  Only a screen that predicts a clear advantage may release a
multi-hour paired wave.

### C3-S1 -- public route-regret mechanism screen

**Decision and prediction.** `public_counterfactual_team_route_regret_v1`
must reject endpoint-only/source-owner substitutions and retain a real bound
diffusion chain when a descriptor shares its endpoint.  It must also compute
public rejoin/overlap/workload costs without turning unknown duplicate
telemetry into zero.  Prediction: all contract checks pass; a failure rejects
this mechanism before any Isaac time is consumed.

**Read set.**

- `method/t32_qd_rl/public_route_regret.py`
- `method/t32_qd_rl/contracts.py`
- `method/t32_qd_rl/closed_loop_labels.py`
- `scripts/build_t32_candidate_action_dataset.py`
- `scripts/run_t32_c3_candidate_discovery.py`
- `scripts/smoke_t32_public_route_regret_contract.py`
- `debug/c3_public_route_regret_bug_hunt_20260716/**`

**Write set.**

- `debug/t32_c3_effectiveness_screen_20260716/public_route_regret_contract_smoke.json`
  -- immutable result for this CPU-only mechanism screen.

**Command/output set.** Run the current environment Python on
`scripts/smoke_t32_public_route_regret_contract.py` with the listed output.
No Isaac/Kit process, seed, target manifest, authorization, dispatch, or
runtime output is allowed.  Expected duration: under two minutes;
parallelism=0; retry=0.  The listed JSON is the sole deciding artifact.

**Acceptance and stop rule.** GO only when every check is true and the smoke
reports `pass_public_route_regret_contract_smoke`.  NO-GO on any false check:
edit only the failing route-regret/source-binding file(s), rerun C3-S1 once,
then stop; do not start a physical screen from a failing result.  A pass proves
mechanism integrity, not a performance claim, and releases only the next
pre-registered short method-facing screen.

**After-action record.** Completed with no Isaac process and no source change.
`debug/t32_c3_effectiveness_screen_20260716/public_route_regret_contract_smoke.json`
reported `pass_public_route_regret_contract_smoke`: all 13 checks are true,
including bound-route reuse, altered-route rejection, owner separation,
same-endpoint source separation, and unknown-telemetry preservation.  The
current mechanism is executable; its return margin remains unproven.  The
single next action is C3-S2 source review and pre-registration of a short,
method-facing paired screen.

### C3-S2 -- real-public-state route-headroom screen

**Decision and prediction.** A long forced replay is unjustified unless the
current route-regret mechanism has at least one executable diffusion candidate
with strictly positive projected team-unique public coverage through U220 and
nonnegative projected public coverage through U500, compared with its bound
default counterfactual.  Prediction: the completed U50 CandidateSet contains
at least one such candidate.  This uses no target coordinate or realized
outcome and does not reinterpret the U50 fixture as a performance result.

**Read set.**

- `method/t32_qd_rl/public_route_regret.py`
- `method/t32_qd_rl/contracts.py`
- `scripts/run_t32_c3_candidate_discovery.py`
- `scripts/analyze_t32_c3_candidate_public_headroom.py`
- `debug/t32_c3_v6_discovery_u50_semantic_20260716_174500/u50_discovery_semantic_smoke_result.json`

**Write set.**

- `scripts/analyze_t32_c3_candidate_public_headroom.py` -- immutable parser
  for public CandidateSet route-regret fields; it must reject hidden/evaluator
  fields and must not load the target manifest.
- `debug/t32_c3_effectiveness_screen_20260716/u50_real_public_headroom.json`
  -- one immutable CPU-only decision artifact.

**Command/output set.** Run the current environment Python with the analyzer,
the listed U50 semantic result and the listed JSON output.  No Isaac/Kit
process, new seed, manifest, dispatch, authorization, or replay is allowed.
Expected duration: under two minutes; parallelism=0; retry=0.

**Acceptance and stop rule.** GO only if the output is public-only and has at
least one `screen_positive` diffusion action.  NO-GO if it has none: do not
launch a forced replay and do not tune weights; select exactly one new
route-proposal or task-condition mechanism for a separate screen.  Either
result ends C3-S2 after this one artifact.

**After-action record.** Completed with no Isaac process.  The output reports
19 diffusion candidates, 18 `screen_positive` candidates, and no hidden-state
use.  The selected diffusion action has projected `delta U220=+40` public
cells but route regret `89.741959...`.  Source review established that this
projection is only a radius-neighbour count (`_coverage_cells`), while the
actual target evaluator uses range, vertical FOV, and line-of-sight.  Therefore
the result is GO for a single visibility-utility revision, not evidence of a
realized return advantage.

### C3-S3 -- visibility-aware public route utility

**Decision and prediction.** Replace the route-regret coverage proxy used for
candidate ranking from radius-only public-cell overlap to a cacheable,
public-scene visibility relation: evaluator range, vertical-FOV and public
collision-box line-of-sight between route viewpoints and public query cells.
This is one route-utility mechanism; it does not change targets, scene,
controller, reward, ABI, return horizon or baseline.  Prediction: an occluded
or FOV-incompatible detour loses public utility to a line-of-sight-visible
candidate even when the old radius proxy rated the detour higher.

**Read set.**

- `method/t32_qd_rl/public_route_regret.py`
- `scripts/build_t32_candidate_action_dataset.py`
- `scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py`
- `scripts/t32_city_lite_legal_free_space_targets.py`
- `scripts/smoke_t32_public_route_regret_contract.py`
- `scripts/analyze_t32_c3_candidate_public_headroom.py`
- `debug/t32_c3_effectiveness_screen_20260716/u50_real_public_headroom.json`
- `https://github.com/Robotics-STAR-Lab/STAR-Searcher` (visibility-based
  viewpoint clustering and history-aware path planning)
- `https://github.com/HKUST-Aerial-Robotics/FUEL` (frontier information and
  local-viewpoint utility)

**Write set.**

- `method/t32_qd_rl/public_route_regret.py` -- consume an optional public
  visibility relation for every coverage/debt/overlap projection.
- `scripts/build_t32_candidate_action_dataset.py` -- pass the relation into
  CandidateSet route-contract construction without changing ABI-106.
- `scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py` -- create/cache the
  relation from public cells, evaluator sensor constants and public collision
  boxes only.
- `scripts/smoke_t32_public_route_regret_contract.py` -- add a synthetic
  occlusion/FOV counterexample and a nearby-visible retained candidate.
- `scripts/analyze_t32_c3_candidate_public_headroom.py` -- report the utility
  mode so old radius-only screens cannot be confused with the revised method.
- `debug/t32_c3_visibility_utility_screen_20260716/*.json` -- immutable CPU
  smoke and current-public-state analysis results.

**Command/output set.** Run `py_compile`, the revised route-regret smoke, and
the revised public-headroom analyzer.  These are CPU-only, use no seed, and
start no Isaac/Kit process; expected duration under five minutes,
parallelism=0, retry=0.  A new U50 discovery semantic smoke is permitted only
after all CPU artifacts pass and is the next, separately registered step.

**Acceptance and stop rule.** GO only when the new synthetic counterexample
proves visibility utility changes the ordering in the predicted direction,
the nearby visible opportunity remains eligible, the CandidateSet remains
public-only, and the current public-state report names the visibility mode.
NO-GO on any failure: fix only the listed route-utility write set once; do not
alter target placement or manually adjust distance/regret weights.  A pass
releases one fresh U50 discovery semantic smoke, not a long paired wave.

**After-action record.** Completed CPU-only on source revision
`70b9082 + C3-S3`.  `py_compile` passed for all five listed Python files.
`debug/t32_c3_visibility_utility_screen_20260716/public_route_regret_visibility_contract_smoke.json`
reported `pass_public_route_regret_contract_smoke`; all 15 checks passed.  Its
public synthetic counterexample measured radius-only detour/nearby utility
`5/4`, but public range/FOV/LoS utility `1/3`: the far detour loses the
ordering exactly because its high point violates the +20 degree FOV and its
side point is public-box occluded.  The nearby visible route remains executable
and eligible.  The revised analyzer wrote
`debug/t32_c3_visibility_utility_screen_20260716/u50_legacy_public_headroom_utility_mode.json`;
it correctly marks all 19 historical U50 candidates
`radius_only_legacy`, so its old 18/19 screen positives are not new-method
headroom evidence.  No target manifest was opened and no Isaac scene or
rollout was started by these planned commands.  This is a mechanism-integrity
pass only.

### C3-S4 -- fresh U50 visibility-route discovery semantic smoke

**Decision and prediction.** Exercise the revised live CandidateSet path on
one fresh, isolated U50 semantic smoke before any paired action.  Prediction:
the generated CandidateSet carries
`public_range_vertical_fov_line_of_sight_v1` plus a nonempty visibility-relation
hash for every route contract; U10...U500 is present with an honest U50
completion marker; route/source/hash/hidden-isolation checks remain valid.
This does not predict or measure a return advantage.

**Read set.**

- `method/t32_qd_rl/public_route_regret.py`
- `scripts/build_t32_candidate_action_dataset.py`
- `scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py`
- `scripts/build_t32_target_free_reference_u50_smoke.py`
- `scripts/supervise_t32_target_free_reference.py`
- `scripts/build_t32_c3_u50_discovery_semantic_smoke.py`
- `scripts/run_t32_c3_u50_discovery_semantic_smoke.py`
- current City-Lite scene contract, runtime-admission stage and source-bound
  seed exclusion ledger selected by the current builders.

**Write set.**

- `debug/t32_c3_v7_visibility_discovery_u50_20260716/target_free_reference_u50_smoke_bundle.json`
  and its isolated `run/` result files -- one new target-free prerequisite,
  generated before authorization.
- `debug/t32_c3_v7_visibility_discovery_u50_semantic_20260716/u50_discovery_semantic_smoke_bundle.json`
  and `u50_discovery_semantic_smoke_result.json` -- one same-seed
  target-bearing semantic result in the builder's separate immutable output
  root; neither is a label.
- `debug/t32_c3_visibility_utility_screen_20260716/u50_v7_visibility_public_headroom.json`
  -- immutable public-only analysis of the fresh CandidateSet.

**Command/output sequence.** First run command-only builders and parsers,
record the selected fresh seed and verify it is absent from all consumed,
retired, partial and historical ledgers.  Then run exactly one detached,
parent-supervised target-free U50 default prerequisite (`parallelism=1`,
`retry=0`); wait for durable completion rather than terminating a healthy
child.  Only if it passes, run exactly one target-bearing U50 discovery
semantic smoke using that bound trace (`parallelism=1`, `retry=0`), then run
the revised public-headroom analyzer.  Expected live time is under thirty
minutes per U50 action; every result must emit U10...U500, with U60...U500
explicitly incomplete rather than fabricated.  No default/opportunity label,
descriptor/F9, paired wave, collection or training is permitted.

**Acceptance and stop rule.** GO only if target-free completion, discovery
completion, public-only isolation, route/source bindings, all curve keys and
visibility utility hashes pass, and the fresh CandidateSet reports only
`public_range_vertical_fov_line_of_sight_v1`.  NO-GO on an execution/contract
failure: retire the new seed, preserve its artifacts, repair only the
demonstrated execution/visibility mechanism, and do not start a paired wave.
Regardless of pass, this C3-S4 smoke ends after one CandidateSet and releases
only a separately registered targeted physical canary or a new diagnosis;
it never releases performance claims.

## Current V5 target-free default-reference repair (2026-07-16)

The first V5 target-free reference wave was terminated at U169--170/500 after
static inspection found a deterministic matrix-gate mismatch: the mode
intentionally has no candidate action, yet the gate required one. These four
cancelled seeds and the four unopened seeds in
`city_lite_v5_target_free_reference_4d96d21e60e45a9a` are all permanently
retired. They are neither baseline labels nor scientific outcomes.

The sole repair makes `target_free_default_reference` require the same complete
fixed-public-default route execution as admission. The V5 paired-input builder
now independently rejects any reference without that mode identity, complete
fixed-default record, no candidate action, U10--U500 all-zero target-free
curve, durable completion, and trace binding. CPU contract smoke (9/9) and
reference-to-dispatch pipeline smoke (5/5) pass; Isaac was not started. The
new command-only V5 target-free reference bundle is now frozen as
`city_lite_v5_target_free_reference_16537f6e1f227c3c`; its first four seed
references are the only authorized live wave. No C3 labels,
opportunity actions, training, C4/C5, validation, sealed-final or blind action
is open.

## Active target/observation contract v4 (2026-07-16)

The active task contract is now
`city_lite_c3_opportunity_visibility_targets_v4`; the preceding v3 target
contract is immutable history. v4 excludes targets from the eight neutral
fixed-default public assignments bound before discovery, while requiring each
target to retain a non-default public range/FOV/LoS sensor witness and a
collision-clear confirmation witness. This changes the task condition only;
scene, controller, reward, candidate ranking, baseline implementation, U220,
U500 and ABI-106 are unchanged.

Target discovery is explicitly an evaluator range/vertical-FOV/LoS proxy, not
a raw LiDAR semantic classifier. The runner records an evaluator-only,
coordinate-free actual-pose sensor-tube audit. A forced `heuristic_default`
label fails closed if a target is actually visible along that trajectory.
This planned/actual distinction prevents calling a static route proxy proof of
real default exclusion. The target 22/22, actual-audit 9/9 and pipeline 38/38
CPU smokes pass. Live remains closed; the only next action is fresh v4
source-bound command-only bundle construction.

All complete C3/C4/C5/C6 results must emit `U10,U20,...,U500` from the earliest
unique `target_confirmed_release_agents` event per target, alongside
`AUC-confirmed@U220` and terminal `confirmed@U500` from the same source.
For C3, this is also a strict-label requirement: each label binds the candidate,
same-seed default and delta curves at every point, plus source/curve hashes;
an incomplete curve fails closed before it can become training evidence.

## Diffusion route-regret repair gate (2026-07-16)

The current G0 diffusion gate is FAIL. The completed results were
`(+59,-3)`, `(-101,0)`, `(-168,+2)`, and `(+77,-3)` for
`(delta AUC@U220, delta U500)`, with routes roughly six times the matched
default length. They are valid negative labels but the entire cohort
`city_lite_paired_cohort_688b303f0d39df21` is retired after diagnosis.

Candidate discovery must now fail closed unless every diffusion action carries
a CandidateSet-hash-bound public route chain, route hash, stable semantic route
report, exact heuristic-default counterfactual, graph rejoin, team overlap,
workload imbalance, projected unique U220/U500 coverage and route regret.
Diffusion ranking is lexicographic: executable, U500 public non-regression,
U220 team-unique coverage, gain per expected update, minimum regret, heuristic
tie-break. Forced replay must execute the bound route chain; endpoint
substitution is invalid. Unknown duplicate coverage is `null`, remains
zero-weight, and cannot be reported as measured zero. Descriptor/F9/G1,
collection and training remain closed until a fresh preregistered cohort is
released after source and CPU gates. The source-route quota, early-efficiency,
parser and dedicated public-route-regret CPU smokes now pass; the latter covers
same-endpoint source separation, owner/mode rejection and missing-F9
fail-closed behavior. No live process ran. This section supersedes the
2026-07-15 prepared-cohort execution permission below.

## Staged opportunity release contract (2026-07-16)

The C3 executor now performs an immutable, source-bound family screen after
every diffusion wave and before descriptor is authorized. It screens the
complete predeclared seed set using matched defaults, strict-positive
`AUC-confirmed@U220` majority, positive mean, and per-seed U500
non-regression. A diffusion screen loss terminates the cell before descriptor
or F9; a descriptor screen loss terminates it before F9. Only after both
screens pass may F9 launch and the complete four-action auditor run. The
dedicated CPU smoke covers both stop branches and the only valid release order.
This changes C3 control flow only; it does not alter candidate scoring, target,
scene, controller, reward, ABI, split, or any gate threshold.

## Current physical prerequisite (2026-07-16)

The current-source City-Lite same-contract physical smoke passed on permanently
consumed seed `467248984` with four Isaac processes/workers, `cuda:0`,
`retry=0`, 24 updates and all nine runtime checks. It is a generic scene,
safety and control prerequisite only: the block had no CandidateSet and did
not execute a bound diffusion route. It must never be reported as a
forced-diffusion route-semantic canary. The single allowed follow-up is an
isolated canary builder plus CPU contract smoke which creates one fresh seed
for discovery → matched default → bound-route diffusion only; descriptor,
F9, G1, collection and training remain closed until its independent semantic
result is complete and valid.

## Isolated forced-diffusion semantic canary (2026-07-16)

The explicit fresh G0T1 canary input is CPU-verified on seed 552641472.
It preserves the production K=4 CandidateSet but permits only discovery, the
same-seed heuristic default, then the diffusion opportunity. Descriptor and F9
are structurally absent; action indices 2/3 fail closed. The command-only
discovery plan, public/no-hidden-coordinate contract, route-hash requirement
and one-action authorization contract passed. The sole live permission is now
one discovery action. A valid discovery releases a separate default action;
only a valid default releases a separate diffusion action. No canary outcome
is a cohort label or headroom evidence.

## Canary execution quarantine (2026-07-16)

The first isolated discovery on seed 552641472 was cancelled by the foreground
orchestration timeout while the child was still running at U223/500. It emitted
no durable CandidateSet result, so it is quarantined and permanently retired,
not interpreted as a scientific outcome. The only permitted process change is
detached durable supervision of one explicitly authorized action; it does not
alter the task, route-regret mechanism, target, controller, reward, ABI,
metric, split or gate. The replacement canary must use a fresh seed and begins
again with discovery only.

The detached launcher CPU preflight derives only the immutable discovery command
and rejects action 2 before authorization consumption; it launches no Isaac
process. The replacement action will be monitored from its durable launch
record and result rather than a foreground tool timeout.

## Recovery semantic canary (2026-07-16)

Fresh seed `417608416` now has a new isolated G0T1 canary bundle, dispatch and
CPU contract pass. The builder re-execs with its contract-bound Isaac Python
after removing only the foreign Inkscape DLL root, which fixes the documented
CPU OpenUSD load failure without changing the scene or runtime contract. The
only released action is one detached discovery; discovery/default/diffusion
retain their strict order, and descriptor/F9 remain fail-closed.

The recovery discovery has completed validly. Its K=4 CandidateSet is bound to
public-state hash `2856e354e6d5d1f4`; the selected diffusion family action is
the eight-cell public graph route `161525f5b740dbf2`, not an endpoint-only
substitution. The sole next action is the same-seed fixed default under a new
one-time authorization; diffusion remains closed until that durable default
result passes all integrity checks.

## Current C3 protocol override — early efficiency (2026-07-15)

The former literal-U500 paired gate is retired for future execution because
the completed legal-free-space pilot has two 32/32 defaults and thus cannot
produce the required majority of strict positive endpoint deltas. Its labels,
losses and cancelled shards remain immutable diagnostics and may not be reused.

For the fresh source-bound cohort `city_lite_paired_cohort_fbbab2698e0530b0`,
the sole headroom primary is `delta AUC-confirmed[0,U220]` versus the same-seed
fixed default. Each opportunity must still have `confirmed@U500 >= default`,
plus existing route, safety, lineage and no-leakage checks. Families require a
strict-positive majority and strictly positive paired mean; deterministic
paired-bootstrap intervals are reported, not tuned. F9 is retained for every
seed but excluded from selector ranking and family aggregation. This changes
only the return/gate estimand: target geometry, scene, controller, reward,
candidate lineage, route and safety are unchanged. The prepared eight-seed
G0/G1 dispatches are CPU-validated; no new Isaac action has started.

## Publication-First Supreme Execution Directive (2026-07-15)

C3 is one gate in the complete QD+RL mainline, not its endpoint.
`RIVERMARK_CITY_LITE_v1` is the current runtime benchmark. Generate the
complete CLI/JobManifest from the current entrypoint parser, current source,
current machine contracts, and explicit stage inputs. A historical version must
never start by accident. At live admission and after a contract-affecting
change, compare each opportunity family with the same-contract default on a
predeclared paired cohort before collection or selector training. Retain every
individual loss, repair one falsifiable mechanism, and do not lower a threshold
or inspect sealed-final data.

Invariant wording: Generate the complete CLI/JobManifest from the current entrypoint parser; A historical version must never start by accident; Compare every opportunity family with the same-contract default on a predeclared paired cohort.

## Mandatory Same-Contract Smoke Gate

## Mandatory Multi-Process Execution (2026-07-15)

All new live C3 blocks use four independent Isaac processes, one worker per
process, retry zero, and explicit parallelism. The matching four-process
physical smoke passed on consumed seed `684383137` with all nine runtime checks
for each worker. Discovery runs may use three concurrent processes for the
three predeclared G0 seeds; default remains ordered before post-default actions,
while independent shards may use the four-process limit.

Before every long Isaac/Kit process, including an admission replay, paired
action, collection block, training rollout, evaluation rollout, or a smoke that
itself exceeds the current short-smoke budget, run two ordered checks. First run
the current-source CPU smoke. It validates parser ABI, hashes, seed/output
isolation, command construction, and fail-closed guards only; it cannot admit
physics or runtime. Then run one fresh-process physical smoke on a distinct,
non-cohort seed with the exact same current source/parser, scene USD, target and
geometry contracts, controller, route/safety contract, runner, GPU/worker,
retry=0, and cancellation boundary as the proposed long process.

The physical-smoke envelope must record successful launch, scene load, spawn,
LiDAR/visibility, route execution, collision/clearance, safety, no hidden
leakage, durable completion, and explicit cancellation behavior. It is not a
paired label or performance result. Only its matching hash-bound pass may
authorize exactly one subsequent long process. A source or contract change,
failed physical smoke, invalid default, or partial result closes the permission;
no opportunity or automatic follow-up action may start.

## Current C3 State (2026-07-15)

City-Lite runtime admission has passed and seed `803501962` is consumed permanently.
The passed G0T1 fixed-public-default U500 replay recorded all nine admission
checks, no hidden leakage, one Isaac process, retry zero, and a parent-witnessed
clean exit after final payload. It is runtime admission only, not an
opportunity label, paired headroom result, collection, selector result, RL, QD,
development, validation, sealed-final, or full-Rivermark result.

The sole allowed next action is source-bound construction and CPU validation of
a fresh City-Lite paired-input bundle: a locked cohort, public/evaluator-hidden
target manifests, explicit G0/G1 geometry contracts, current checkpoint
bindings, and command-only dispatch shards. No paired live action is open until
that bundle has passed its own machine contract. Historical R13/R14/V14 seeds,
paths, outputs, manifests, labels, checkpoints, and partial runs remain
immutable diagnostics and cannot be reused.

## Ownership

C3 owns paired realized-return admission, strict label collection, and
return-supervised ranking. It does not own true RL updates or online QD.

## Inputs

Inputs are an admitted City-Lite runtime contract, fresh target/adapter and
seed-allocation inputs, a newly generated public CandidateSet, the frozen base
flight/safety/return contract, and the C1b checkpoint only at selector-training
time. R13/R14 payloads, paths, seeds, labels, and partial runs are diagnostic
history, never training or development inputs.

## Entry Conditions

Generate current-source City-Lite G0T1 manifests for the predeclared paired
cohort with four-process capacity, one worker per process, and `retry=0`.
Each seed's default must complete before its opportunity actions; default,
diffusion-origin opportunity, descriptor-origin opportunity, and F9 remain
separate episode-start shards. A failed or partial default is quarantined and
releases no opportunity label. All roles must be endpoint- and source-family-
distinct where required; the default is fixed before discovery results are
inspected.

R13 proves only the previous candidate contract failed: 16 strict labels were
healthy but 2 of 8 opportunity rows were positive, with duplicated positive
opportunities. R14 proves only that a repaired four-role set could be generated
and default replayed; its first opportunity stopped at U24, so it is neither a
label nor headroom evidence. Neither branch releases the next run.

### Active recovery canary

The retired cohort `city_lite_paired_cohort_688b303f0d39df21` remains immutable
negative evidence. The only live authority is the fresh isolated City-Lite
semantic canary on seed `417608416`: its discovery and same-seed fixed default
completed with source-bound durable results. The bound diffusion action has
public route hash `161525f5b740dbf2` and is the sole permitted next live
action. It must be independently authorized, detached, and compared to that
default; descriptor and F9 remain closed. This canary tests route semantics and
execution integrity only, never paired-family headroom or any downstream C3
stage.

If command-only validation rejects a source-bound action, do not issue its
authorization or run it under a stale dispatch. Retire the canary seed,
preserve completed predecessor evidence, repair the one contract defect, and
build a fresh isolated canary. The current recovery preflight followed this
rule: action 1 lacked the immutable `opportunity_family` field even though
discovery carried the required lineage. The repair is restricted to that plan
field; its fresh canary must again complete discovery then default before any
diffusion action can be considered.

The lineage-fixed fresh canary has passed its CPU-only dispatch smoke: action 1
now carries `opportunity_family=diffusion_opportunity`, and action indices 2/3
remain rejected. The sole current live permission is its detached discovery;
the staged default and bound diffusion action require separate predecessor
results and one-time authorizations.

The current lineage-fixed discovery passed with a K=4 public CandidateSet. Its
diffusion proposal is an executable bound graph chain, not an endpoint alias;
the observed route-regret metadata is retained without post-hoc weighting. The
only permitted successor is the same-seed fixed default. A diffusion replay may
open only after that result passes all execution checks.

That fixed default now has a complete valid U500 result. The only eligible
successor is the independently authorized bound diffusion replay; no
descriptor/F9 action, paired gate, or collection may run from this canary.

### Lineage-fixed canary completion

The independently authorized bound diffusion replay on fresh seed `840020112`
completed cleanly. CandidateSet and public-state bindings matched, the bound
multi-cell proposal route was physically executed without endpoint-only
substitution, safety passed and hidden leakage was false. Its realized values
were `AUC-confirmed@U220=2254` and `confirmed@U500=31`, versus the matched
default's `2261` and `31`; this is a route-semantic pass, not headroom evidence
or a diffusion-success claim. All live C3 permissions are closed before the
next CPU-only dense-observation contract revision. That revision must preserve
the U220 primary estimand and U500 non-regression while emitting the complete
`U10,U20,...,U500` curve for every future C3–C6 rollout.

### v4 fresh paired bundle

The current v4 task contract is bound to a fresh command-only paired bundle
after a matching non-cohort four-process physical smoke passed. The bundle has
eight frozen paired seeds and 16 independently hashed G0/G1 dispatches. It
uses `city_lite_c3_opportunity_visibility_targets_v4`,
`public_counterfactual_team_route_regret_v1`, and the one-source
`U10,U20,...,U500` confirmation curve. No candidate discovery, forced return,
authorization, label, collection or training has occurred under this bundle.
The only permitted successor is one separately authorized G0T1 discovery
action; it cannot release default, diffusion, descriptor or F9 by itself.

The first frozen `767738385/G0T1` discovery now passed its runtime stage. Its
four-role CandidateSet is hash-bound, its diffusion proposal is a non-endpoint
eight-cell public route, and the coordinate-free confirmation curve is complete
from U10 through U500. This establishes only discovery integrity. The required
next action is the same-seed fixed default; no opportunity action can be
authorized until that default has a durable valid result.

## C3 Repair Loop

For each predeclared paired cohort, first classify parser/hash/scene/target/
route/safety or cancellation failure. If execution is valid and an opportunity
loses, retain that label and test one candidate mechanism: public state
insufficiency, source/endpoint complementarity, detour cost, physical
reachability, event support, or return decomposition. Promote a family only when
its cohort-level paired headroom is positive under the frozen gate; a single
stochastic loss does not trigger seed deletion. The paired gate seeds are
non-gradient evidence: a complete, execution-valid G0T1/G1T1 slate releases
only construction of a split-disjoint fresh train collection, even when the
paired family headroom is negative. Headroom remains required for a method
promotion or C3 claim, not for preserving evidence or preparing the fresh
train-side data flow. Preserve the historical support condition that every
paired seed has at least one positive opportunity family as a method-evidence
diagnostic, while never requiring every family row to win. A mechanism revision
consumes the next unopened train-side diagnosis cohort and never searches for a
favorable seed. Do not change scene, controller, reward, and candidate logic
together.

## Collection And Training

After G0T1 and G1T1 each have a complete execution-valid slate, a separately
authorized, split-disjoint fresh train collection may be constructed; neither
paired gate seed may become a gradient example. The paired headroom result is
retained as method evidence and may fail without deleting labels or censoring
the train-side collection. Each block keeps its episode-start replays isolated;
partial actions are quarantined. F9 is retained in the two admission canaries
and then sampled at a fixed sparse train-side quota rather than in every
collection block. Formal training uses fresh train labels only, including both
realized wins and losses, loads the exact C1b ABI/hash, trains the ranking head
before any controlled unfreeze, and selects checkpoints on disjoint within-
City-Lite development seeds. C3 comparison is named
`learned-selector-vs-fixed-default`; actor-on/off is reserved for C4.

## Outputs

Export the promoted runtime admission, paired-cohort labels, failure
classification, collection and split health, C1b-bound checkpoints,
learned-selector-vs-fixed-default paired results, and a C3 gate.

## Exit Conditions

C3 passes only when source-bound family-level paired headroom is stable across
G0T1/G1T1, individual labels and failures are retained, a reloadable selector
improves on disjoint development seeds without route substitution or safety
regression, and all results are within-City-Lite.

## Stop Rules

Stop for a partial action, stale source, wrong scene/split/seed, hidden leakage,
missing default, candidate duplication, route mismatch, safety regression,
selector collapse, execution/lineage failure, or weak family-level headroom.
C4, C5, and sealed-final evaluation remain closed until a passing C3 gate exists.
