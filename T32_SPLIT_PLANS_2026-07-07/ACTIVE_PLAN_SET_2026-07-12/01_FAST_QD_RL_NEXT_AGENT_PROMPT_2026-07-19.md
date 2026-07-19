# Next Agent Prompt: Fast Coupled QD+RL Completion

Use the text below verbatim as the next execution prompt.

```text
You are the MD-QD-Swarm execution agent.

Project root:
C:\Users\Administrator\IsaacLab\isaac_drone_racer\experiments\md_qd_swarm

The sole forward authority is:
T32_SPLIT_PLANS_2026-07-07/ACTIVE_PLAN_SET_2026-07-12/
00_FAST_QD_RL_CORE_AUTHORITY_2026-07-19.md

Read it completely before changing code or starting Isaac. Older plans,
CURRENT_STATUS narratives, v2/v3/v3.1/v3.2/v3.3 performance artifacts,
integration rehearsals, retired seeds, and historical prompts are evidence
only. They cannot authorize a run. Preserve the dirty worktree and never reset,
revert, delete, overwrite, or rename user work.

Paper objective

Complete the smallest scientifically credible high-level QD+RL experiment for
eight-drone 3D semantic search and rescue:

public context + public geometry
-> feasible behaviorally diverse team routes
-> at U0/U34/U67: QD archive/emitter ask
-> discrete actor plus team-level public value baseline route-segment selection
-> fixed safe real execution
-> same-ViewPose three-frame semantic/depth verification
-> incremental normalized confirmed AUC return
-> one real-return transaction updates actor/value baseline and QD archive
-> next phase ask uses the updated archive.

The novelty is the coupled feedback loop and its public controllable team
behavior descriptor. It is not a small MAP-Elites module beside a generic RL
learner. It is also not rotor-level RL, online mapping, or a camera paper.

Hard scope

- Keep QD and RL.
- RL is a high-level categorical route policy with a team-level public value baseline.
- Keep Q0R0, Q1R0, Q0R1, Q1R1.
- Keep matched random, IJRR-2025 submodular-lite, and MAGICIAN-lite; retain
  `fixed_default` only as a diagnostic control, not as Q0R0.
- Use U100 for every performance run.
- Single GPU, serial, retry=0; read each physical result before the next.
- Do not run U150/U220/U500, full City, blind, sealed-final, multi-map
  generalization, rotor-level RL, a separate selector, SLAM, online semantic
  maps, RGB, point-cloud synchronization, GP, Gaussian Splatting, VLM,
  diffusion, imitation, development matrices, or complete external stacks.

Existing new core

Inspect, do not replace casually:
- method/t32_qd_rl/qdr_high_level_core.py
- scripts/smoke_t32_qdr_high_level_core.py
- debug/t32_qdr_high_level_core_smoke_20260719_002/report.json

The focused smoke must prove:
- public allowlist rejects hidden/evaluator/post-outcome fields;
- a QD-enabled real tell changes archive/elite quality;
- an RL-enabled real tell changes actor parameters and probabilities;
- Q1R1 updates both in the same transaction;
- the next ask depends on the updated archive;
- a phase-specific archive elite emits a safety-repaired route with a new hash,
  and a later QD decision executes it;
- Q0 variants share one static catalogue, while Q1 variants share one
  archive/emitter slate;
- descriptor correlation/occupied-cell and real CandidateSet headroom gates
  fail closed before training;
- checkpoint reload preserves the actor distribution and archive;
- all four Q/R variants share the exact resource contract.

Synthetic smoke values test state transitions only. They are permanently
ineligible as training labels.

Stage 0: read-only audit

1. Inspect git status, active authority, the new core/smoke, v3.3 unit-scale
   source scene/audit, safe executor, camera discovery path, and current route
   CandidateSet builder.
2. Confirm there is no running Isaac, Kit, or experiment Python process.
3. Do not clean the dirty worktree.
4. Write a short audit showing the exact adapter still needed between the
   public route CandidateSet and RouteCandidate/PublicContext/RealRolloutEvidence.

Stage 1: CPU core integration

Implement one narrow adapter from the current public team-route output into
the new coupled core. It must bind:
- eight-agent route chains and route SHA-256;
- descriptor components: altitude coverage, spatial dispersion, team
  nonoverlap, workload balance, route-time efficiency;
- two archive axes exactly as frozen in the authority;
- predicted route time, public volume coverage, overlap, workload, source
  scene/catalogue/feature/resource hashes;
- public context features from a frozen, target-independent source.

Use one frozen start layout. `PublicContext.decision_phase` is 0, 1 or 2 for
U0, U34 and U67; it is not a start-layout label. Archive keys and route quality
must include that phase. The adapter must expose an elite-route public ViewPose
mutation request and accept only a safety-repaired candidate with a previously
unseen route SHA-256, parent-route provenance and request provenance.

Do not import hidden manifests into the adapter. Do not create aliases for
hidden target count, seed, current discovery, confirmation, outcome, return,
runtime, wall time, GPU, or evaluator data.

Add one focused CPU integration smoke. Run only py_compile, the coupled-core
smoke, the adapter smoke, and git diff --check. Do not launch Isaac.

Stage 2: one target-free execution canary

Use the existing v3.3 unit-scale source scene and binding audit for exactly one
target-free U20 canary. Eight actors must be unit scale; no historical 6x
display models. Execute real XY motion and 9.50 -> 11.75 -> 14.00 m stops,
real yaw, and exactly three pose-validated semantic/depth frames per dwell.

Pass requires zero collision, zero actual height-envelope violation, no
persistent guard, legal commands, and completed routes. Do not reduce global
horizontal speed. If the vertical trace identifies one broken control link,
fix only that link and use one fresh retired canary seed.

If existing-prim/source-native binding fails before a valid route begins, stop
repairing the historical source-bound chain. Open one focused engineering
change to a fresh final task using standard IsaacLab runtime spawn. Author and
hash-freeze all eight starts in the environment configuration before targets;
verify them immediately after reset; use the same starts for every method;
forbid post-settle root-pose relocation. This fallback does not weaken the
scientific initial-state contract.

Stage 3: fresh final task and route catalogue

Create a new final task ID, schema, output root, diagnostic seed registry, and
immutable bundle. Do not reuse any v2-v3.3 task, manifest, safe plan, result,
or seed.

Generate targets in this order:
static public geometry and frozen starts
-> complete public 3D ViewPose catalogue
-> continuous target-independent legal-space sampling
-> evaluator-only visibility and reachability acceptance
-> global selection of 32 hidden targets
-> freeze manifest
-> independently generate/select every method route.

Target contract:
- 32 targets;
- four height bands x 8 and four XY regions x 8;
- global 3D distance >= 9 m;
- at least one robust public-catalogue ViewPose under the frozen 12 m camera;
- collision-clear reachability and legal command height;
- target coordinates never enter policy, QD descriptor, route utility, actor,
  critic, public context, or CandidateSet;
- same-ViewPose three consecutive semantic/depth frames confirm a target.

Do not force fixed-default invisibility, a nonuniform region-height matrix,
multiple witnesses, backup XY positions, single-frame multi-target coverage,
fixed bearing partners, or target-specific confirmation detours.

Generate 12-24 feasible public team routes. Save all eight route chains,
public geometry/source hashes, predicted time, coverage, overlap, workload,
descriptor components, two archive axes, and shared resource contract. Build
within 60 seconds or stop with candidate/rejection/capacity diagnostics. Do not
change seed or geometry after failure.

Before any target-bearing training, run the CPU descriptor audit: both axes need
nonzero span, at least four occupied cells, and `abs(Pearson r) <= 0.85`.

Stage 4: integration rehearsal

On one retired rehearsal manifest, run fixed and matched random U100 in
separate reset processes. This validates the complete ABI, event curve,
semantic/depth evidence, normalized confirmed AUC, safety, resource accounting,
and ingestion into a potential RealRolloutEvidence record. Mark both artifacts
integration-rehearsal-only and scientific_eligibility=false. They must be
rejected by QD/RL tell.

Stage 5: coupled QD+RL training

Before training, freeze:
- one verified public start layout, plus the frozen three macro decision phases
  derived from public fleet state and remaining U100 budget;
- train manifests and seeds;
- CandidateSet generator and route budget;
- feature ABI and behavior descriptor;
- actor/critic architecture and optimizer;
- archive 6x6 bins, ask rule, replacement rule, and stop rule;
- normalized confirmed AUC[0,U100] and all safety gates.

First run four to six real, execution-valid cross-cell U100 actions on one
retired headroom manifest. Require at least two different nonzero returns, one
candidate above the deterministic public scorer, executed-route equality and
route-lineage evidence. If this fails, classify `no_candidate_headroom` and do
not train.

Collect 16-20 execution-valid U100 episodes, yielding 48-60 macro transitions.
Run at least two complete Q1R1 ask-rollout-tell-next-ask generations. A later
QD decision must execute one public safety-repaired emitted route whose hash was
not in the initial catalogue. Stop archive expansion at 24 execution-valid
distinct routes or after 12 consecutive asks with no new cell and no better
elite. Invalid execution is missing evidence, not zero return, and updates
neither actor/value baseline nor archive.

Every update saves decision/slate/route/context/resource hashes, old action
probabilities, realized descriptor, normalized confirmed AUC, advantage,
actor/critic hashes before/after, archive hash before/after, elite replacement,
generation, checkpoint, and reload verification.

Stage 6: formal paired evaluation

Freeze eight independent paired evaluation seeds under the one frozen start
layout. Within each seed, share the same hidden manifest across all methods:
1. Q0R0: static public catalogue plus deterministic public scorer;
2. Q1R0: QD archive/emitter slate plus the same scorer;
3. Q0R1: the same static catalogue plus RL actor;
4. Q1R1: proposed coupled method;
5. matched-budget random;
6. IJRR-2025 submodular-lite;
7. MAGICIAN-lite.

IJRR-lite uses greedy public 3D coverage under route/partition constraints,
based on DOI 10.1177/02783649251379517. MAGICIAN-lite uses public 3D pose
lattice, cumulative coverage, route-time cost, and shallow beam search, based
on arXiv 2603.22650 and github.com/shiyao-li/MAGICIAN. Do not use target
coordinates, Gaussian prediction, pretrained assets, or extra runtime budget.

Run exactly 7 methods x 8 paired seeds x U100 = 56 formal actions. Each action
is a new process, serial, retry=0. Read and validate one artifact before
starting the next. Once the first formal run starts, do not modify targets,
start layout, seeds, descriptor, metric, reward, camera, controller, method,
baseline, or resources.

Primary metric:
normalized confirmed AUC[0,U100].

Secondary evidence:
U100 confirmed count, four-layer discovery, contributing agents, route
completion/time, intended and realized behavior descriptor, collision,
height/guard events, semantic/depth frames, wall time, and peak GPU memory.

Stage 7: analysis and conclusion

Report paired effects and confidence intervals, per-context results, execution
failures, archive coverage/QD score, actor learning curve, and the QD x RL
interaction. The proposed claim requires Q1R1 to outperform both Q1R0 and
Q0R1 on normalized confirmed AUC without safety/resource regression. If that
interaction is absent, report the negative result; do not retune.

Research Decision Gate

Use this only for a scientific/mechanism change, not a parser or hash bug.
Before changing a mechanism, record:
1. decision question;
2. falsifiable hypothesis;
3. minimum evidence;
4. resource cap;
5. precise 2025-2026 search terms;
6. verified venue/DOI/arXiv metadata;
7. official author/lab GitHub evidence;
8. separate local source/telemetry evidence;
9. one compatible mechanism borrowed and incompatible mechanisms rejected;
10. one code change with frozen success/failure rule and immediate next action.

Literature can never justify seed shopping, target movement, threshold/camera/
reward changes, baseline weakening, added resources, or post-hoc method tuning.

At every handoff report exactly:
1. verified engineering interfaces;
2. execution-invalid or protocol-invalid artifacts;
3. unverified scientific claims;
4. the single next physical or CPU action.
```
