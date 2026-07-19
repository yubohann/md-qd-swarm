# MD-QD-Swarm Fast QD+RL Core Authority

Status: sole forward authority, corrected core revision 2026-07-19

This file supersedes all earlier forward launch plans. Older C3/C4/C5 plans,
versioned artifacts, retired seeds, and integration rehearsals remain immutable
history and diagnostic evidence. They cannot authorize a new run.

## 1. Paper claim

The paper tests whether a behaviorally diverse repertoire of feasible
eight-drone 3D search routes, coupled online to a public-context high-level
actor-critic through real semantic/depth search return, improves City-Lite
search and rescue under one fixed execution and sensing contract.

The novelty is the coupled loop, not MAP-Elites, actor-critic, the camera, or
the low-level controller in isolation:

```text
one frozen public start layout + public static geometry
-> behaviorally diverse feasible team-route catalogue
-> at U0/U34/U67: QD ask builds an archive/emitter slate
-> high-level actor and team-level public value baseline select one route segment
-> fixed safe eight-drone execution of that segment
-> same-ViewPose three-frame semantic/depth verification
-> incremental normalized confirmed AUC return
-> same real-return transaction updates actor/value baseline and QD elite quality
-> next macro ask uses the updated phase-specific archive
```

The scientific claim is limited to the rendered-semantic-marker City-Lite
task. It is not a claim about full City, real disasters, online mapping, SLAM,
or low-level learned flight control.

## 2. Non-negotiable novelty contracts

### 2.1 Public controllable behavior descriptor

The archive uses two axes derived only from route geometry and predicted team
execution, never target outcomes:

1. `spatial_3d_coverage = mean(altitude_coverage, spatial_dispersion)`;
2. `team_efficiency = mean(team_nonoverlap, workload_balance,
   route_time_efficiency)`.

All five components are saved for audit. The descriptor is fixed before any
performance run. Discovery count, confirmation count, target coordinates,
return, seed, outcome, runtime, and GPU data are forbidden descriptor inputs.

### 2.2 Real-return coupled QD+RL

A valid `tell` is one U0/U34/U67 macro segment bound to an outstanding `ask`,
the selected and executed route hash, route-lineage and realized-descriptor
trace hashes, an execution-complete and execution-valid real artifact, and
incremental normalized confirmed AUC. The same transaction updates the
actor/value baseline and QD archive in Q1R1. Synthetic data may test
serialization only and can never train.

Required machine evidence:

- archive hash or elite quality changes after a QD-enabled real tell;
- actor parameter hash and action probabilities change after an RL-enabled
  real tell;
- the next QD ask is computed from the updated archive;
- after a QD tell, a public safe-route emitter produces a new route hash from
  an elite's public ViewPose tokens, and a later QD decision executes it;
- save/reload preserves actor distribution, archive, ABI, and generation;
- Q0R0, Q1R0, Q0R1, and Q1R1 share starts, routes, executor, camera, U100,
  safety limits, and resource accounting.

### 2.3 Hidden evaluator isolation

Decision features use an exact hash-bound allowlist. Hidden target, manifest,
seed, current discovery/confirmation, outcome, reward/return, wall time, GPU,
or evaluator fields fail closed. Target manifests are frozen before methods
select routes. Historical execution-valid return may enter only as archive
quality or actor training evidence, never as current task state.

### 2.4 Hierarchical execution boundary

RL selects a high-level team route segment from a finite public CandidateSet at
U0, U34 and U67. Its value baseline consumes only a public eight-agent fleet
state summary, executed public volume, remaining budget, route state and
safety state; it is not described as a centralized critic beyond that evidence.
It does not learn thrust, rotors, attitude, continuous collision avoidance,
camera control, or target coordinates. All methods use the same fixed
low-level safe executor.

## 3. Active code and current evidence

The final high-level core is
`method/t32_qd_rl/qdr_high_level_core.py`; its focused CPU test is
`scripts/smoke_t32_qdr_high_level_core.py`. The test is serialization and state
transition evidence only. It does not create training labels or a paper result.

The v3.3 unit-scale source scene and its actor-binding audit remain candidate
execution infrastructure. CPU audit passed; no v3.3 Isaac canary has passed yet.
Do not claim C3 execution validity from a static audit.

## 4. Work removed from the paper

The following work is closed unless a new paper claim explicitly requires it:

- rotor/attitude/continuous-control RL;
- a separate supervised selector beside the actor;
- routine U150, U220, and U500 runs;
- continued patching of v2/v3/v3.1/v3.2/v3.3 scientific artifacts;
- separate confirmation detours and target-specific confirmation routes;
- single-frame multi-target admission, fixed directional witness partners,
  multi-position witness counts, and other stacked target gates unrelated to
  the claim;
- hand-tuned `prior_only` and `team_opportunity` score families;
- online semantic mapping, SLAM, point-cloud synchronization, RGB, GP,
  Gaussian Splatting, VLM, diffusion, imitation, and demonstration training;
- full external repository reproduction;
- full City, blind, sealed-final, multiple-map generalization, and U500
  non-regression;
- large classical baseline matrices, generic long smokes, and repeated
  ceremonial process gates.

The historical files remain readable evidence. Do not delete them merely
because they are out of scope.

## 5. Final task and execution contract

Create one fresh final task ID. Do not reuse a v2-v3.3 task, manifest, plan, or
seed. The final task keeps:

- eight unit-scale CF2X actors;
- public starts frozen before targets and identical across methods;
- 32 hidden targets sampled before route selection;
- four height bands with 8 targets each and four public XY regions with 8
  targets each;
- global 3D separation at least 9 m;
- at least one robust public-catalogue ViewPose per target under the frozen
  12 m semantic/depth camera contract;
- collision-clear reachability and legal command-height envelope;
- same-ViewPose three consecutive pose-validated semantic/depth frames for
  confirmation;
- one hidden evaluator event source for discovery, confirmation, and AUC.

Do not force fixed-default invisibility, multi-target frames, a nonuniform
region-height matrix, two witnesses per target, or target-specific confirmation
travel. Those constraints do not test QD+RL.

Spawn decision:

1. Try exactly one target-free v3.3 unit-scale U20 canary using the audited
   existing-prim binding.
2. If direct binding fails before a valid route begins, stop repairing the
   historical source-bound chain. Use a fresh final task with standard
   IsaacLab runtime spawn, with starts authored in the environment config,
   hash-frozen before targets, identical for all methods, and verified after
   reset. Post-settle relocation remains forbidden.
3. This fallback changes engineering ownership of spawn, not the scientific
   initial-state contract.

The final U20 must execute real XY motion and three height stops, produce real
yaw plus three semantic/depth frames, and have zero collision, zero height
violation, and no persistent guard. One trace-directed vertical-control fix is
allowed. Global horizontal slowing is not.

## 6. Candidate repertoire

Generate 12-24 collision-clear team routes only from public starts, static
geometry, the public 3D ViewPose catalogue, and U100 route budget. Every route
binds all eight agent route chains, predicted route time, public volume
coverage, overlap, workload, descriptor components, source hashes, and the
shared resource contract.

Use a 6 x 6 two-dimensional archive. Run at least two complete real
`ask -> rollout -> tell -> next ask` generations. Do not attempt to fill all
36 cells. Stop QD expansion after 24 distinct execution-valid routes or when
12 consecutive asks add neither a new cell nor a better elite.

Archive keys include `decision_phase` as well as the two descriptor cells.
Initial QD asks may use the static public catalogue, but an archive-driven ask
must use `elite -> public ViewPose mutation -> public safety repair -> U100
budget check -> novel route SHA-256`; a later QD action must execute at least
one such emitted route. Archive quality is never globally averaged across the
three macro phases.

## 7. RL contract and training budget

Use a low-capacity discrete categorical actor with a team-level public value
baseline. Its algorithm is not the novelty; its online coupling to the
repertoire is. The actor sees only frozen public context features, candidate
public route features, the two behavior axes, and historical archive
quality/count.

Use one verified start layout only. The three macro decision phases are the
public state variation: public fleet pose summary, executed public volume,
remaining budget, route state and safety state. No additional start layout may
be introduced without a new frozen task and a source/runtime spawn audit.

Training cap: 16-20 execution-valid physical U100 episodes, producing 48-60
macro-decision transitions across two or more QD generations. Save every old
action probability, advantage, actor/value-baseline hash before/after, archive
before/after, route lineage, realized descriptor trace, and checkpoint reload
audit. No synthetic return, rotor-level policy, MLP, or separate selector.

## 8. Required methods

The causal factorial is mandatory:

| Method | Candidate mechanism | Selector |
| --- | --- | --- |
| Q0R0 | static public catalogue | deterministic public scorer |
| Q1R0 | QD archive/emitter slate | the same deterministic public scorer |
| Q0R1 | the same static public catalogue | RL actor |
| Q1R1 | QD archive/emitter slate | the same RL actor |

`fixed_default` is a diagnostic control, not Q0R0. Add only these formal
comparisons:

- matched-budget random route;
- IJRR-2025 submodular-lite: greedy public 3D coverage under route/partition
  constraints, adapted from DOI `10.1177/02783649251379517`;
- MAGICIAN-lite: public 3D pose lattice, cumulative coverage, route-time cost,
  and shallow beam search, adapted from arXiv `2603.22650` and the official
  `github.com/shiyao-li/MAGICIAN`; exclude Gaussian prediction and training.

ROAM, RayFronts, RAVEN, HALO, DARE, TAC distributed consensus, frontier/fuel
families, and complete external stacks are related work, not required physical
baselines.

## 9. Experiment stages

### Stage A: CPU core admission

Run py_compile, the focused coupled-core smoke, the CandidateSet adapter smoke,
route/feature ABI checks, and `git diff --check`. The CPU catalogue audit must
cover 12-24 routes, descriptor axis spans, occupied cells and Pearson
correlation; `abs(r) > 0.85` fails this gate. Pass only if all novelty
contracts in section 2 are machine-demonstrated. No Isaac.

### Stage B: one execution canary

Run exactly one target-free U20. If it passes, freeze the final executor and
camera hashes. If it fails, make at most one trace-supported execution fix and
repeat once with a retired canary seed. A second root-cause failure closes that
spawn path; use the predeclared runtime-spawn fallback rather than extending
the historical C3 chain.

### Stage C: task and route CPU build

Build one diagnostic final manifest and the 12-24 route catalogue within 60
seconds. Report target spacing/layers/regions, catalogue visibility, route
safety, descriptor distribution/correlation/cells, single-layout phase context,
and all hashes. If infeasible, stop and report geometry capacity; do not
seed-shop or tune after physics.

### Stage D: rehearsal and descriptor execution continuity

Run one fixed and one random U100 on the same retired rehearsal manifest in
separate processes. Validate return variation, event curves, camera evidence,
resource accounting, and artifact ingestion. These two runs are not training
or paper evidence.

Then execute four cross-cell short routes only to prove
`intended descriptor -> route hash -> executed route -> realized descriptor`.
Each must carry a distinct realized-descriptor trace; a planner/guard route
substitution or collapsed trace stops this version before training. Rehearsal
artifacts remain ineligible for `tell` and for headroom admission.

### Stage E: real CandidateSet headroom admission

On one retired, target-bearing headroom manifest, run exactly four to six
cross-cell U100 candidate actions under the frozen executor. Training may begin
only when all records are execution-valid, their selected and executed route
hashes match, at least two distinct nonzero returns exist, at least one
candidate beats the deterministic public scorer, and route-lineage evidence is
present. Otherwise classify the task as `no_candidate_headroom` and stop; do
not spend the training budget trying to force a result.

### Stage F: coupled training

Freeze the one start layout, phase contexts, manifests, seeds, candidate
generator, descriptor, metric, and budget. Collect 16-20 real U100 episodes
for 48-60 macro transitions. Execute at least two complete Q1R1
`ask -> rollout -> tell -> next ask` generations, including one later emitted
route execution. Read every result before the next tell. Invalid execution is
never converted to zero return and never updates RL or QD.

### Stage G: formal paired evaluation

Freeze eight paired evaluation seeds under the one start layout. Run the seven
required methods, single GPU, serial, retry=0, independent reset process. This
is exactly 7 methods x 8 paired seeds x U100 = 56 actions. Use the same hidden
target manifest across methods within each seed pair. Do not change methods
after the first formal run.

Primary metric: normalized confirmed AUC[0,U100]. Secondary metrics: U100
confirmed count, four-layer discovery, contributing agents, route completion
time, public behavior descriptor, collision/height/guard events, camera frames,
wall time, and peak GPU memory.

### Stage H: analysis and paper

Report paired effect sizes and confidence intervals, per-context results,
failure counts, archive coverage/QD score, actor learning curve, and QD-RL
interaction. The proposed claim requires Q1R1 to beat both Q1R0 and Q0R1 on
the primary metric without safety or resource regression. If it does not, the
honest conclusion is that the coupling did not add value under this task.

## 10. Stop and anti-tuning rules

- One physical action at a time; read its evidence before the next.
- Single GPU, serial, retry=0.
- U100 is the only performance horizon.
- No seed replacement, target movement, threshold/camera/reward changes,
  baseline weakening, or extra resource after observing method results.
- Pure parser/hash/ABI bugs may receive one focused fix without literature.
- A scientific mechanism change requires a Research Decision Gate: question,
  falsifiable hypothesis, minimum evidence, resource cap, precise 2025-2026
  search terms, verified venue metadata, official code boundary, local
  telemetry, one change, and frozen success/failure criteria.
- Literature cannot justify post-hoc tuning.

## 11. Immediate next action

Finish Stage A by integrating the corrected core with the public team-route
CandidateSet schema and its CPU adapter smoke. Then run the one target-free
unit-scale U20 canary. Do not start target-bearing U100, headroom pilots,
training, or formal baselines before both gates pass.
