# City-Lite Runtime Admission Root-Cause Investigation

## Symptom

Three fresh U500 fixed-default City-Lite admission attempts were quarantined:
`352781178` after a collision contract failure, `365252940` after a flight
envelope failure, and `899169874` after durable-completion evidence failed.
The later seed `763441267` passed admission with 28 discovered and 27 confirmed
of 32 targets.

## Observed Conditions

- The three quarantined rows remain immutable negative execution evidence and
  cannot become C3 labels.
- The valid row is runtime admission only, not paired opportunity evidence.
- No historical seed will be rerun during this investigation.

## Root Cause (Confirmed)

The three quarantines had three independent, deterministic mechanisms:

1. Seed `352781178`: the old default route emitted one trajectory segment that
   intersected City-Lite collision geometry. This was a route/clearance error,
   not a presentation-drone contact: presentation collision isolation was
   applied and maximum contact force was 0 N. Commit `d98d9e1` introduced the
   public-cell route planner and clearance-first vertical-climb/lateral-detour
   behavior. The next seed passed the trajectory collision gate.
2. Seed `365252940`: commands at the exact physical limits amplified normal
   dynamics into a 0.037 m lower undershoot and 0.584 m upper overshoot. Commit
   `53c9786` made the physical envelope immutable at 9--15 m while constraining
   commands to the interior 9.25--14.25 m band. Subsequent rows remained inside
   the physical envelope.
3. Seed `899169874`: the process completed at U500 with return code 0 and
   `matrix_row_complete`, but the old stage checker demanded a later runner
   status that the clean shutdown cannot durably emit. Commit `f6dce64` added a
   parent-observed clean-exit witness for the final `payload_written_close_pending`
   payload. The next seed passed with that witness.

## Historical Analogue

The route failure is consistent with the prior clearance investigations in
`debug/fpv_costmap_inflation_20260704`: a zero-contact row can still have an
unsafe planned segment, so trajectory geometry rather than contact force is the
decisive signal. The completion issue is the same lifecycle boundary fixed by
`f6dce64`; it must be evaluated from both runner payload and parent exit, not
from a single post-close status field.

## Reproduction Cases

- Unbounded City-Lite commands at 9.0--15.0 m reproduce the observed-envelope
  failure when physical response exceeds the command bound.
- A runner that ends with `matrix_row_complete`, U500, return code 0, and
  `payload_written_close_pending` reproduces the old durable-completion false
  negative if the parent witness is omitted.
- A direct default segment through a blocking box reproduces the collision
  failure even with zero contact force and presentation-drone isolation.

## Repair and Prevention

The current source retains the three fixes. The new same-contract smoke must
check the exact command guard band, clearance route, collision geometry, and
parent-witnessed completion before any long C3 process. Every future execution
or safety failure must first be matched against this historical ledger before
changing a mechanism; the repair may change one mechanism only and uses a new
seed only after the old row is quarantined.

## Physical-Smoke Cancellation Predicate (Confirmed 2026-07-15)

Seed `866498260` completed its 24-update, single-process physical smoke with
return code 0, `matrix_row_complete`, clean parent witness, no candidate mode,
and status-owned `candidate_action_decision_count=0`. Scene, spawn,
LiDAR/visibility, route, collision/clearance, safety, leakage, and completion
all passed. The only failed field was cancellation behavior because the checker
looked for `candidate_action_decision_count` in `gate_decision`; physical mode
does not emit that field there. This is a checker-ownership false negative, not
a runtime, safety, or opportunity result.

The repair reads the status-owned decision count, requires physical mode and
candidate mode disabled, and keeps the declared no-follow-up cancellation
boundary. A CPU regression asserts both the zero-decision pass and one-decision
failure. Seed `866498260` remains quarantined and is never retried.
