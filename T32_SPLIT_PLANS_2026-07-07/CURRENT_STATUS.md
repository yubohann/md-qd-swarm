# MD-QD-Swarm Current Status

Updated: 2026-07-17 Asia/Shanghai

## Authoritative current C3 execution -- 2026-07-17

**Current low-cost sensor revision supersedes the old U10 authorization.**
`public_viewpoint_dwell_sensor_duty_cycle_with_fresh_confirmation_v1` passed
its CPU contracts and a real one-camera/one-marker empty-stage Isaac renderer
check at
`debug/t32_c3_low_cost_camera_sensor_revision_20260717_001/`. The live check
found 492 front semantic pixels with finite 4.749 m depth, and zero pixels for
rear, edge and occluded placements; it requested semantic/depth only (no RGB),
used 8.86 MB peak CUDA allocation and took 1.566 s. This is renderer evidence,
not a City-Lite return or opportunity result.

Transit now renders no semantic camera frame. Arrived public ViewPoses receive
exactly three frames; local LiDAR remains a fixed-cadence, no-map safety ring
that reports nearest range/direction and requests slow/hover protection. A
semantic discovery binds a new confirmation ViewPose from its public quantized
bearing/elevation/range; confirmation must pass a separate same-agent fresh
three-frame render ledger with actual camera yaw validation. It cannot reuse a
discovery or transit image. Seeds `2026071710`, `2026071711` and `2026071712`
are retired; the old U10 authorization is revoked because its source binding
predates this contract. The sole next action is to build a fresh, source-bound
short City-Lite viewpoint-discovery plan; it may run only after its exact
parser/source/hash/seed-exclusion preflight. U150, paired screening,
collection, training and C4--C6 remain closed.

**Superseding v3 revision.** The prior G0D U150 plan is retired for new work:
it had route-cell binding but no executable eight-agent ViewPose/yaw plan. The
only current mechanism is `camera_semantic_viewpoint_route_v3`, recorded in
`debug/t32_c3_camera_semantic_viewpoint_route_v3_20260717_001/` (CPU gate
pass). It hash-binds public starts, public-grid ordering, ordered ViewPose
routes, body/camera yaw, dwell and calibration-derived camera extrinsics for
both `fixed_default` and `off_default_survey`. The same contract now drives
candidate scoring, target sampling and runner execution. Default target
exclusion includes camera transit from each start and between viewpoints, not
only route endpoints; a CPU counterexample confirmed that an endpoint-only
audit would miss such an exposure. The U10 calibration preflight now binds the
real post-reset/pre-route camera pose: a 90-degree start-yaw fixture is rejected
instead of being misreported as a mount failure. The unrun seed `2026071710`
is retired after its stale runner binding was rejected before Isaac started.
The first U10 execution and its perception-ABI classification are recorded
below; fleet-plan building, target generation and U150 remain closed.

That U10 (seed `2026071711`) then started and exited cleanly, but is an
execution-invalid perception result: the real camera geometry passed (front
in-frame; rear/edge rejected; camera/body yaw aligned), while the renderer's
`idToLabels` omitted `rescue_target`. The seed is retired. The single repair
uses IsaacLab's documented `SphereCfg.semantic_tags` spawner path and hash-binds
both the marker-mount and semantic-parser sources into the fresh evaluator-only
U10 plan: seed `2026071712`, SHA-256
`d4e71901eddad4b735e0dac20327c7ab28ebfc72a96a0e0f11fd9c1fc953af02`.
Its sole authorized action is one execution; no stress target, C3 action or
U150 may start first.

This section supersedes every earlier “current C3” narrative below; those
entries remain immutable history. C3 now uses only the **City-Lite sparse-3D
camera-semantic viewpoint-route v3 stress protocol** and
`camera_semantic_discovery_v2`. It retains the same hidden manifest for every
default/opportunity/selector comparison, uses real TiledCamera semantic
observations rather than the retired 360-degree range proxy, binds stochastic
route chains rather than endpoints, and reports one confirmation event source
at `U0,U10,...,U500`. Future horizons of a prefix run are `null`, never zero.

The semantic protocol source is `df820315`; the completion-validator repair is
`1700055`. A fresh U150 target-free semantic-camera reference (seed
`953761284`) completed its child payload but is retired as a transport failure:
its old parent validator attempted `float(null)` for U160...U500 and therefore
never observed/promoted the child exit. It creates no target or C3 label.

The one permitted single-mechanism repair makes parent supervision require
numeric zero at observed prefix points and `null` at future points. CPU checks
passed: parent supervision 7/7, confirmed-return curve 15/15, target-free
contract 9/9, syntax, and `git diff --check`. The fresh non-cohort
target-free U50 canary (seed `862516353`) then passed: 50/50 updates,
`process_exit_ready`, parent-observed child exit 0, all route/safety checks,
empty stderr, U10...U50=0, and U60...U500=`null`. It is transport evidence
only; it has no targets, label, or method-comparison result.

The source-bound U150 plan has now completed validly: seed `643824124`,
150/150 updates, parent-observed clean child exit, complete eight-drone
TiledCamera pose/intrinsics trace, collision count zero, no policy hidden
manifest load, and `U10...U150=0` with `U160...U500=null`. It is a target-free
reference, not a method result.

From that actual trace, a CPU-only **frozen G0D sparse-3D stress bundle** now
exists at `debug/t32_c3_g0d_sparse_3d_u150_stress_20260717_004/` with bundle
SHA-256 `83d1b8083f30d47601faf83a074b613de4fd90a8b6ffbed9476e12a075cd659e`.
It binds 32 evaluator-only targets, four height bands/sectors, zero actual
default camera-frustum exposure, a non-default camera and confirmation witness
for every target, and no LiDAR target semantics. Reusing seed `643824124` is
the intentional paired-control rule: the frozen target-bearing task must share
the deterministic target-free default trajectory, not create a second random
reference.

That target-bearing U50 actor-off candidate-discovery prefix is now complete
and integrity-valid: 50/50 updates, `process_exit_ready`, parent-observed
child exit 0, initial CandidateSet `39e4217c4d9a8462`, and selected U24 runtime
retask replay CandidateSet `6b7936b0bf72110e`, semantic-camera v2 with actual
TiledCamera pose/intrinsics and three-frame continuity, no LiDAR target
semantics, policy hidden-manifest=false, contact force 0, collision segments
0, bound route match, and empty outer stderr. Its curve is
`U0,U10,U20,U30,U40,U50=0`, with `U60...U500=null`; this is the expected
actor-off fixed-default control under the off-default construction, not an
opportunity loss or a C3 label. The frozen four-action slate is complete,
including the seven-cell route-bound stochastic opportunity at public cell 167.

The initial CPU-only paired plan was deliberately **not executed**. Code review
found that its executor unconditionally iterated over default and opportunity,
so an invalid default could still consume the opportunity action. The single
repair adds `sequential_default_integrity_interlock_v1`: the opportunity is
structurally not started unless the same-manifest default returns
`execution_valid=true`. A CPU smoke passed both falsifiable cases: invalid
default calls only default; valid default calls default then opportunity. No
Isaac process started and no target, route, manifest, score or metric changed.
The executor itself is now also SHA-bound into every new command-only plan and
is verified again before execution, so a later code drift fails before Isaac.

The executor-bound U50 paired run is complete and both actions are valid:
default and the exact seven-cell stochastic route passed forced-hash, route,
physical-response, safety, hidden-isolation, curve and durable-completion
checks. Both nevertheless finished with zero semantic discovery, zero
`confirmed@U50` and zero `AUC-confirmed@U50`; this is a noninformative short
prefix, not a method loss and not permission to change targets.

The target-bearing U150 discovery has completed validly: 150/150, all semantic,
curve, four-action, hidden-policy and durable checks pass; U10...U150=0, while
the source-bound U24 CandidateSet is `6b7936b0bf72110e`. The sole next action
is one executor-bound U150 paired plan from that result. Target regeneration, U50 repeat,
premature paired U150 action, parallel actions, retry/resume, descriptor/F9,
collection, selector training, C4/C5, validation, blind, sealed-final, and full
City remain closed.

## Current C3-S3 visibility-route utility revision

The current source revision replaces radius-only public route coverage with a
cached public range/vertical-FOV/line-of-sight relation.  This changes only
route utility: target geometry, scene, controller, reward, ABI-106,
`AUC-confirmed@U220`, terminal U500 non-regression, baseline and split remain
unchanged.  A missing live visibility relation now rejects candidate-route
selection rather than silently using the legacy radius proxy.

The CPU contract smoke passed 15/15.  Its public synthetic counterexample
shows the intended directional correction: radius-only utility rates the
occluded/FOV-invalid detour versus nearby route as `5/4` cells; the same
public range/FOV/LoS relation rates them `1/3`.  The nearby opportunity remains
eligible.  The historical U50 CandidateSet analysis identifies all 19
diffusion candidates as `radius_only_legacy`; its historical `18/19` positive
screen count is not evidence for the revised method.  No target manifest,
scene rollout or paired action was used for this CPU decision.

The only next action is C3-S4: create a fresh isolated target-free U50
prerequisite, then one same-seed target-bearing discovery semantic smoke and
its public-only headroom report.  It must emit U10...U500 with an explicit U50
completion marker and cannot release a paired wave, label, collection,
training, C4/C5, validation, sealed-final or blind work.

## Current V5 target-free reference repair

The first four target-free V5 default-reference shards were stopped at
U169--170/500 before they could consume more runtime. This was a deterministic
contract failure, not a physical or scientific outcome: target-free mode
correctly disables candidate actions, but its matrix gate still required a
candidate-action decision. All eight seeds in
`city_lite_v5_target_free_reference_4d96d21e60e45a9a` are retired, including
the unopened second wave. They cannot be reused.

The single repair aligns target-free gating with the fixed-public-default
contract and makes the V5 materializer independently require that completed,
no-candidate default record. CPU syntax, target-free contract (9/9), and
reference-to-dispatch pipeline (5/5) checks pass. No Isaac process remains.
Fresh command-only inputs now exist for cohort
`city_lite_v5_target_free_reference_16537f6e1f227c3c`; its first four seeds
are `602971563`, `758344744`, `823107327`, and `599049362`. The authorized
next action is exactly that four-process target-free first wave (U500,
retry=0). Paired labels, opportunity actions, collection, training, C4/C5,
validation, sealed-final and blind remain closed.

The current G0 diffusion family gate failed on four execution-valid City-Lite
replays. Diffusion routes averaged about 97.3 m versus 16.2 m for the matched
defaults. The observed `(delta AUC@U220, delta U500)` values were `(+59,-3)`,
`(-101,0)`, `(-168,+2)`, and `(+77,-3)`. These are retained scientific
negative results, not physical, safety, leakage, or cancellation failures.

The root cause is a route-semantics mismatch: diffusion sampled a multi-step
public route but retained only its distant endpoint; selection omitted the
abandoned default-route debt, rejoin cost, overlap with the other seven drones,
and team workload imbalance; the executor then replanned only to that endpoint.

The complete cohort `city_lite_paired_cohort_688b303f0d39df21` is retired,
including its four unrun seeds. Descriptor, F9, remaining G0 actions, G1,
collection, selector training, C4, C5, validation, sealed-final and blind are
closed. The only implemented revision is
`public_counterfactual_team_route_regret_v1`: CandidateSet now hash-binds the
public proposal route chain and semantic route report; diffusion ranking uses
projected team-unique U220 coverage, U500 public non-regression, gain per
expected update and route regret; forced replay must consume the same bound
route; unknown duplicate coverage remains `null`, not a fabricated zero.

The route-contract revision is now CPU-verified: syntax checks, source-route
quota smoke, early-efficiency contract smoke, parser loading and the dedicated
public-route-regret smoke all pass. That smoke proves hash binding, altered
route rejection, same-endpoint diffusion/descriptor separation, source-owner
validation, required F9 rejection and `duplicate_coverage_delta=null`; it did
not launch Isaac. `RUN_C3_UNTIL_TERMINAL.py` also now refuses to choose a
retired paired bundle merely because it has the newest timestamp.

The executor is also CPU-verified to enforce the required staged release:
complete diffusion is screened against its same-seed defaults before any
descriptor action can start; complete descriptor is screened before F9 can
start. A valid family loss stops the cell and retains its evidence. The staged
screen checks the same strict-positive AUC@U220 majority, positive mean, and
per-seed U500 non-regression as the full family check, but it cannot replace
the final four-action paired audit. The pipeline smoke now supplies a bound
multi-cell diffusion route fixture, so this coverage exercises the current
fail-closed contract rather than an obsolete endpoint-only fixture.

The new same-contract four-process physical smoke passed on consumed seed
`467248984`: 4 Isaac processes/workers on `cuda:0`, `retry=0`, 24 updates,
and all nine checks (scene, spawn, LiDAR, route, collision, safety, no hidden
leakage, durable completion, cancellation) passed with clean exits. This is a
generic safety/control prerequisite only: it had no CandidateSet and did not
execute a bound diffusion proposal route. It is therefore not the forced-
diffusion semantic canary and releases only construction plus CPU validation
of an isolated canary; G0, G1, collection, training, C4/C5, validation,
sealed-final and blind remain closed.

An isolated fresh canary is now CPU-verified: seed 552641472, G0T1,
CandidateSet K=4, and the immutable action order is discovery → same-seed
fixed default → diffusion only. Descriptor and F9 are fail-closed. Its input
bundle, canary dispatch and command-only discovery preflight are hash-bound;
the smoke also rejects action indices 2/3 and verifies that the public manifest
contains no target coordinates. Exactly one independently authorized discovery
action is now open. Default remains closed until discovery has a valid durable
result; diffusion remains closed until the matched default does. This is not a
paired headroom result or selector label.

The first canary discovery (seed 552641472) is quarantined, not scored. The
foreground orchestration shell timed out at 720 seconds while its authorized
child was still at U223/500 and no durable discovery result existed. Both
verified orphan processes were terminated; the one-time authorization is
consumed and the seed is permanently retired. This is an execution-integrity
failure, not a diffusion result. The only follow-up is a fresh isolated canary
using detached, durable one-action supervision; retry, continuation, default,
diffusion, descriptor and F9 on this seed are prohibited.
The detached launcher has passed its CPU-only discovery preflight and rejects
action 2 before it can consume an authorization or start Isaac.

The replacement isolated canary is CPU-verified on fresh seed `417608416`.
Its builder now re-execs with the bound Isaac Python and strips the unrelated
Inkscape DLL root before CPU-only OpenUSD loading; the scene, target, route,
controller, reward, ABI, metric and split remain unchanged. Its K=4
CandidateSet contract, public-manifest target hiding, discovery command-only
preflight, action-2 rejection and discovery/default/diffusion-only order all
pass. Exactly one detached discovery authorization is the sole open action;
default and diffusion remain closed until their predecessors complete durably.

That discovery is now complete and valid at U500 with no stderr, no hidden
leakage and one Isaac process. The immutable K=4 slate binds diffusion action
`RIVERMARK_CITY_LITE_v1|d0|a1|p290|diffusion_route_proposal` to public route
hash `161525f5b740dbf2` over eight graph cells; it is not endpoint-only.

The same-seed fixed default has now also completed validly at U500: its
`AUC-confirmed@U220=2539`, `confirmed@U500=31`, route execution, safety,
hidden-leakage, durable-completion, and activation checks all pass; duplicate
coverage remains `null`/unknown. This releases exactly one independently
authorized detached diffusion action against that immutable default and bound
CandidateSet. Descriptor and F9 remain closed, and this isolated canary is not
paired-family headroom, collection, training, C4/C5, validation, sealed-final,
or full-City evidence.

That action-1 command-only preflight then exposed a source-contract defect
before authorization or Isaac launch: the canary plan declared the expected
`diffusion_opportunity` role but omitted its `opportunity_family` field, while
the shared runner correctly requires that field to validate source-family
lineage. The repair adds that missing immutable plan field only. Because the
existing dispatch binds the prior runner/plan source, seed `417608416` is now
retired rather than executed under stale bindings. Discovery and default stay
as immutable execution evidence; the only open step is to construct a fresh
isolated canary, run CPU contract smoke, and then repeat the staged
discovery/default/diffusion sequence. No target, scene, controller, reward,
metric, ABI, split, descriptor, or F9 logic changed.

The lineage-fixed replacement canary is now CPU-verified on fresh seed
`840020112`. Its immutable plan contains the required
`opportunity_family=diffusion_opportunity` for action 1; the smoke passes with
descriptor/F9 still fail-closed and zero Isaac launches. Exactly one detached
discovery authorization is now the only open action. Default and diffusion
remain closed until their direct predecessors have durable valid results.

That discovery has now completed at U500 on seed `840020112` with clean exit,
empty stderr and no hidden leakage. The selected diffusion action is bound to
the public graph chain `91→176→263→272→281→290→299→298` and route hash
`bdb626b02e9e3dc7`; all source-family and route-contract checks pass. Its
public route regret is retained as audit metadata, not tuned against this one
seed. The only next action is the independently authorized same-seed fixed
default; diffusion, descriptor and F9 remain closed.

The matched fixed default is now complete at U500 with
`AUC-confirmed@U220=2261`, `confirmed@U500=31`, route execution and safety
passing, hidden leakage false, and duplicate coverage still explicitly
unknown/null. The bound diffusion action is now the sole open successor;
descriptor and F9 remain closed.

That bound diffusion replay has now completed cleanly. It used the immutable
CandidateSet/public-state binding and the same bound multi-cell route with no
endpoint-only substitution; route execution, physical response, safety and all
hidden-leakage checks pass. Its `AUC-confirmed@U220=2254` and
`confirmed@U500=31`, versus the matched default's `2261` and `31`, establish a
route-semantic canary only—not paired headroom or diffusion success. All live
permissions are closed. The next CPU-only revision adds the full
`U10,U20,...,U500` confirmed-return curve to every future C3–C6 experiment
while retaining U220 as the primary estimand and U500 as terminal
non-regression.

The current user-authorized target/observation revision is CPU-verified and
live-closed. `city_lite_c3_opportunity_visibility_targets_v4` excludes direct
range/vertical-FOV/LoS exposure only from the eight neutral fixed-default
public assignments bound before discovery. It does not make targets invisible:
every target retains a non-default public sensor witness and a collision-clear
confirmation witness. G0/G1 each generated 32 legal targets with zero planned
default-tube detections. The planned tube has eight initial route cells;
G0's nearest/median target distances are `8.06 m` / `14.16 m`, and G1's are
`6.91 m` / `15.39 m`. Distance alone is not the exclusion rule: the bound
range/FOV/LoS predicate is.

Discovery is explicitly an evaluator geometric visibility proxy, not raw
LiDAR semantic classification. LiDAR still supplies obstacle/map observations.
Before detection the policy receives no target coordinates; after detection it
receives only the quantized estimate and still must complete the configured
confirmation hold to score. The live runner now writes a coordinate-free
actual-pose sensor-tube audit; a forced `heuristic_default` label fails closed
if any target becomes visible on its real trajectory.

Every future C3鈥揅6 complete result now emits `U10,U20,...,U500` from one
evaluator event source: each target contributes once at its earliest
`target_confirmed_release_agents` update. The same coordinate-free curve also
supplies `AUC-confirmed@U220` and terminal `confirmed@U500`; U220 remains the
primary estimand and U500 remains terminal non-regression. Curve, target,
pipeline, and public-route-regret CPU smokes all passed. No live target-v3
canary or paired rollout has been authorized or run.

The strict C3 label no longer collapses that evidence to a few checkpoints:
it now binds candidate, same-seed default, and candidate-minus-default curves
for every `U10...U500` point, with a coordinate-free source/curve hash for
each side. Missing even one intermediate point (for example `U490`) fails
closed. The new curve/label smoke passes 11/11 and the City-Lite pipeline
smoke passes 38/38; no Isaac process or authorization was used.

Superseding the v3 target paragraph above: v3 is immutable historical CPU
evidence only. v4 is the sole active target contract. Every future C3/C4/C5/C6
complete result emits `U10,U20,...,U500` from the same unique confirmation
event source, and v4's actual-pose audit must remain coordinate-free. Target
22/22, actual-audit 9/9 and pipeline 38/38 checks passed.

The v4 runner changed its evaluator curve and actual-pose audit, so the former
physical-smoke runner hash was correctly rejected rather than reused. A new
non-cohort four-process physical smoke passed on consumed seed `527003546`:
U24, `cuda:0`, `retry=0`, clean stderr, no hidden leakage, and all nine
scene/spawn/LiDAR/route/collision/safety/completion/cancellation checks. It is
runtime-contract evidence only, not a label or headroom result.

The fresh source-bound paired cohort is
`city_lite_paired_cohort_2bd87b3fa1d867f1`, with frozen paired seeds
`767738385, 690711164, 545551084, 312933814, 466293163, 495107709,
685985612, 605695469`. Its v4 public/hidden evaluator bindings and all 16
G0/G1 dispatches are command-only and hash-audited; no Isaac discovery,
default, opportunity, authorization, label, collection or training has run.
The sole next action is authorization of one fresh G0T1 discovery shard.

That first frozen shard, `767738385/G0T1`, is now complete and valid: U500,
clean stderr, no hidden leakage, zero out-of-bounds events and zero trajectory
collisions. Its complete curve has `AUC-confirmed@U220=2164` and
`confirmed@U500=31`; these discovery values are not a default/opportunity
comparison. The immutable slate binds the four roles and a diffusion public
route chain `13->98->262->271->280->289->299->290` with route hash
`4e41047d1b27412b`; source-lineage, route-regret, U10--U500 and actual-pose
non-leakage checks pass. Only same-seed default command-only preflight and a
new one-action authorization may follow.
