# MD-QD-Swarm Current Status

Updated: 2026-07-15 Asia/Shanghai

`RIVERMARK_CITY_LITE_v1` runtime admission passed on consumed seed `763441267`.
The replay completed U500 with all nine admission checks, no hidden leakage,
one Isaac process, retry zero, and durable parent-witnessed clean-exit evidence.
It found 28 of 32 targets and confirmed 27 by U500. This is admission only, not
opportunity headroom, C3 selector evidence, C4, C5, validation, sealed-final,
or a claim about full official Rivermark City.

The prior paired-input bundle at
`debug/t32_city_lite_c3_paired_inputs_20260715_093000` is unexecuted but
retired after a runner parser ABI change. Its reserved seeds `639983569`,
`689051400`, and `724921301` must never be run or reused. Current-source CPU
evidence is `35/35` command/lineage checks and `12/12` physical-builder plus
paired-control bridge checks; neither started Isaac. The unexecuted physical
manifest on seed `829023456` is retired because it lacked an explicit GPU
binding and must never be run or reused.

Physical-smoke seed `866498260` cleanly exited after its 24-update, one-process
run and passed scene, route, clearance, safety, leakage, and durable-completion
checks. It remains quarantined and cannot be retried because cancellation was
incorrectly read from `gate_decision`; its owner is `live_run_status`. The
current 12/12 physical-builder CPU regression verifies that corrected ownership
and rejects a follow-up action. This is a checker repair, not C3 evidence and
not a valid physical-smoke pass.

The paired-input builder now references the physical smoke's original
`runtime_control_contract.json` directly and cannot copy equivalent content to
a different path. GPU is explicitly bound as `cuda:<ordinal>` from physical
smoke through paired input, dispatch, and discovery command. A new physical smoke is needed only when runtime behavior
changes: runner/parser, scene, target/geometry, controller, route/safety,
resources, retry, or cancellation boundary. Documentation, registry, audit, and
other non-runtime metadata edits do not retire a valid smoke or cohort.

Every long Isaac/Kit process requires a preceding fresh-process physical smoke
on a distinct non-cohort seed, with the exact runtime contract. It records scene
load, spawn, LiDAR/visibility, route execution, collision/clearance, safety, no
hidden leakage, durable completion, and cancellation behavior. Its hash-bound
pass authorizes one long process only. A failure, partial result, or runtime
contract change closes permission.

No paired live action is open. The next allowed action is to build, validate,
then execute exactly one new non-cohort physical smoke from current source.
Only a pass may create the fresh paired-input bundle, directly bound to that
smoke's runtime-control source. Collection, C3 training, C4, C5, validation,
and sealed-final remain closed.
