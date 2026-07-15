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

Physical-smoke seed `866498260` remains quarantined: it cleanly exited, but the
old checker read cancellation from `gate_decision` rather than
`live_run_status`. The current 12/12 CPU regression fixes that ownership.
Fresh non-cohort seed `738190045` then passed all nine physical checks in
39.014 seconds: 24/24 updates, retry zero, `cuda:0`, no hidden leakage, no
safety regression, and parent-witnessed clean exit. It found five targets and
confirmed four in the short smoke; this is neither a C3 label nor performance
evidence.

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

No paired live action is open. The passed smoke authorizes exactly one C3
process only after a fresh paired-input bundle directly binds its original
`runtime_control_contract.json`, then a single-use default-only authorization
is created. Collection, C3 training, C4, C5, validation, and sealed-final
remain closed.
