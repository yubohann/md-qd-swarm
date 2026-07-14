# C4 True Actor-Critic RL

Status: active

## Publication-First Supreme Execution Directive (2026-07-15)

C4 is the true-RL stage of the complete QD+RL paper, not a name for C3
supervision. `RIVERMARK_CITY_LITE_v1` is the current runtime benchmark. Generate
the complete CLI/JobManifest from the current entrypoint parser, current source,
current machine contracts, and explicit stage inputs. A historical version must
never start by accident. Compare every opportunity action with the
same-contract default before scale-up. Preserve failed C3/C4 evidence, change
one mechanism, and never lower thresholds or use validation/blind feedback.

Invariant wording: Generate the complete CLI/JobManifest from the current entrypoint parser; A historical version must never start by accident; Compare every opportunity action with the same-contract default.

## Ownership

C4 owns live transition collection, actor/critic targets, optimizer updates,
checkpoint changes, and post-update executed-action lineage. It does not own
descriptor-axis admission, archive closure, or final statistics.

## Inputs

Inputs are a passed C3 checkpoint and contract, frozen public observation and
CandidateSet ABI, frozen safety/route/return contracts, and a current generated
City-Lite C4 JobManifest. Historical actor-critic reports, offline rankers, and
inference-only E8g identifiers are excluded.

## Entry Conditions

Formal C4 starts only after C3 passes. In parallel, CPU implementation may build
the minimum live chain: transition record with action probability, critic/value,
return or advantage, before/after parameter hashes, optimizer update, checkpoint
reload, and a later decision whose selected and executed route is bound to the
updated checkpoint.

## Minimum Implementation Sequence

1. Implement and unit-test masked candidate log-probability, value target,
   advantage, and actor/critic optimizer steps outside frozen legacy runners.
2. Run a CPU/surrogate transition smoke proving a nonzero parameter change and
   reload equality.
3. After C3, run one fresh City-Lite live update with before/after hashes and
   paired actor-off safety/route evidence.
4. Use disjoint development seeds for checkpoint selection, then expand only
   after stable policy, critic, entropy, action-authority and safety gates.

## Outputs

Export source-bound transition shards, returns/advantages, actor and critic
checkpoints, update hashes, learning curves, executed-action lineage, paired
actor-on/off metrics, resource records, and a C4 gate.

## Exit Conditions

C4 passes only if live optimizer updates alter the deployed policy, later
actions and routes reflect that policy rather than a heuristic bypass, and
within-City-Lite development evidence improves without safety degradation.

## Stop Rules

Stop for missing live transitions, nonfinite/zero updates, collapsed entropy,
uncalibrated critic, candidate-mask drift, heuristic bypass, reward/metric
divergence, dominant safety override, or loss of C3 opportunity headroom.
