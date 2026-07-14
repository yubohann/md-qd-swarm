# Operations, Artifacts, Video And Paper

Status: active

## Publication-First Supreme Execution Directive (2026-07-15)

Publication-ready evidence is the primary objective, and schedule urgency is a
binding design constraint. Every stage must take the shortest source-bound path
to a defensible paper result. Audits and smoke runs are minimal discriminating
gates, not open-ended documentation work. Speed never permits leakage, invented
evidence, threshold lowering, wrong-version execution, or validation/blind
tuning.

Only these eight active plans and current source-bound machine artifacts have
execution authority. Every other plan, README, handoff, status narrative, old
command, and historical manifest is inactive for execution: it cannot block or
authorize work and cannot supply a parameter, path, default, or fallback. A
prose-only blocker has no authority; only a current machine gate bound to the
intended source and inputs may block execution.

For every stage, including unit, CPU, command-only, and live smoke:

1. Generate the complete CLI/JobManifest from the current entrypoint parser,
   current source, current machine contracts, and explicit stage inputs. Never
   copy strongly coupled arguments from prose or a historical command.
2. Verify entrypoint/source hashes, parser compatibility, required fields,
   isolated outputs, and the absence of historical paths or implicit fallbacks
   before launch. A historical version must never start by accident.
3. Compare every opportunity action with the same-contract default using fresh
   train-side paired evidence before scale-up or downstream release. If an
   opportunity loses to the default or stable headroom is absent, stop, classify
   execution/lineage faults first, identify one falsifiable mechanism cause,
   make the smallest justified correction, and rerun the minimum fresh paired
   test. Repeat until the gate passes; no failing stage is released downstream.
4. Do not manufacture a pass by lowering thresholds, deleting bad seeds,
   changing multiple mechanisms, or inspecting validation/blind. If the
   mechanism cannot be repaired, preserve the negative evidence and reduce the
   paper claim instead of launching a knowingly invalid next stage.

## Runtime Parameter Authority

For every stage, executable parameters are generated from explicit CLI inputs
and a versioned dispatch/JobManifest whose payload and source hashes are
verified immediately before launch. Active plans, `CURRENT_STATUS` and the
registry are audit indexes only: they must not supply runtime defaults, mutate
an already frozen manifest, or block a source-bound execution because their
narrative/status text changed. Historical documents and manifests are never
used as implicit fallbacks.

## Ownership

This document owns long-job safety, compute use, artifact completeness, visual
QA, reproducibility, paper evidence and handoff. It does not define scientific
thresholds owned by machine contracts.

## Inputs

- bound JobManifests and machine contracts;
- source, asset, checkpoint and data hashes;
- stage results/gates and the active registry;
- renderer/replay, statistics and paper build tooling.

## Entry Conditions

An operation starts only after its upstream gate permits it and the preflight
artifact proves that the exact command, inputs and isolated outputs are bound.

## Long-Budget Preflight

## City-Lite Artifact Boundary (2026-07-15)

Every new artifact lives under an isolated City-Lite root and binds
`RIVERMARK_CITY_LITE_v1`, the official source USD/hash, derivation script/hash,
ordered keep/remove/disable inventories, final USD/hash, zero-active-unresolved
reference report, retained-structure/collision/LiDAR/visibility admission,
target/adapter generator sources, public/hidden manifests, fresh seed, and
output isolation.

Full-City, L0--L9, V6--V14, and R13/R14 artifacts are immutable historical
provenance. They must never be overwritten, selected as a fallback, represented
as a City-Lite execution, or used as gradient/development data or launch
authorization. A new run must not be named `continue V14` or `resume R14`.

Before training, rollout, replay, inference or multi-seed execution:

1. report task, parallelism, GPU policy and wall-clock estimate to the user;
2. generate the CLI/JobManifest from the current entrypoint parser/source and
   explicit stage inputs, then read every field, including scene/version, split,
   seed, G/T, retry,
   budget and output path;
3. inspect entry-point defaults, parameter bridge, source/manifest hashes,
   output isolation, and explicit rejection of historical scene IDs, paths,
   manifests and fallbacks;
4. run same-contract command smoke and smoke-field audit;
5. write preflight, field list, estimate and bindings as a machine artifact;
6. start only if schema, hashes, smoke and isolation pass.

No long job may rely on an implicit default for seeds, layout, scenario,
checkpoint, output root or evaluation budget.

For City-Lite, preflight also verifies the exact Isaac/Kit executable, required
application/module launch order, current entrypoint/parser hashes, final
City-Lite USD/hash, zero active unresolved references, fresh scene/target/
dispatch versions, and scoped authorization hash. An environment discovery
record must separate a missing runtime from a scene or algorithm failure. No
fallback to an unbound Python environment, source City USD, historical runner,
or historical asset root is permitted.

## RTX 4090 Policy

Measure one-task VRAM, utilization and wall time before choosing concurrency.
Up to four nonrendering jobs may run only with stability evidence. Rendering
concurrency is lower. Use AMP, batch size and workers from measurement, not
assumption.

Each seed has an independent JobManifest, log and output directory. One row may
retry once for execution failure. OOM, PhysX crash, NaN, utilization collapse or
artifact collision triggers recorded backoff.

## Work During Long Jobs

Do not idle while GPU/Isaac jobs run. Advance CPU work such as source and
artifact audits, statistics, adapters, archive tests, plots, status, registry
and paper evidence. Check long jobs at reasonable intervals for process health,
GPU use, loss/metrics, artifact growth, traceback, OOM, NaN, native exit and
output conflict.

## Artifact Standard

Every run records config, command, code hash, manifest hash, split, seed,
layout, scenario/method cell, checkpoint lineage, start/end time, wall time,
GPU-hours, VRAM peak, retry history, stdout/stderr, result, gate and failure
class. Results are immutable; summaries bind their inputs by hash.

Every smoke, including command-only and one-row smoke, is a release gate under
the same version and opportunity/default contract. If an opportunity loses its
paired default, stop after execution/lineage classification, repair one
falsifiable cause, and rerun the minimum fresh paired test. A smoke failure can
never be waived because a historical run passed.

Use durable completion checkpoints before fragile Isaac shutdown/postprocessing.
CPU finalizers may validate and assemble existing facts but may not infer or
invent missing measurements.

## Video And Visual QA

Paper and review videos must use fresh-process replay bound to the executed
trace. Require the machine-contracted nonblank frames and keyframes, correct
camera, visible task context,
finite trajectories, no target/building/drone penetration, and consistent
contact/clearance telemetry. Static screenshots never substitute for flight.

## Paper Evidence

Every table/figure cell binds to a machine result and analysis version. The
paper clearly separates feasibility, C3 supervised selection, C4 RL, C5 QD and
formal QxR interaction. Negative results, exclusions, execution failures and
external-fidelity limitations are disclosed.

The final package includes configs, manifests, seeds, checkpoints permitted for
release, code hashes, the City-Lite source/derivation/keep-remove/final-USD
provenance chain, tables, plots, videos, statistical scripts, compute report,
README and handoff. The paper explicitly says `RIVERMARK_CITY_LITE_v1` is a
task-specific lightweight version of the official scene and limits every claim
to that scene.

## Handoff

`CURRENT_STATUS.json` states what is true now. The registry resolves logical
artifact names. This plan set explains what each stage must do. Handoff text may
summarize but may not create new authority.

## Operational Stop Rules

Stop a job for stale binding, wrong split, wrong seed/layout, output collision,
unexpected fallback, missing lineage, native crash without durable completion,
or resource instability. Do not reinterpret an operational failure as an
algorithm result.

## Outputs

Export preflight and resource records, immutable artifact indices, visual QA,
reproducibility package, paper evidence map and final handoff.

## Exit Conditions

The project is operationally complete only when every claim resolves through
the registry to reproducible artifacts and the paper/handoff adds no new facts
or permissions outside machine authority.
