# Current Validity Status

Last reviewed: 2026-07-28

## Decision

Do not start the formal experiment matrix. The repository has meaningful
implementation and diagnostic progress, but it does not have an admitted
native benchmark or paper-grade method result.

## Confirmed Corrections

- Public rolling context now carries cumulative spatial/vertical coverage,
  anonymous confirmation progress, remaining budget, and surviving-fleet state.
- The candidate-level neural selector receives a realised-QD archive branch
  under `Q1`; it is not restricted to the former `R1/R0` decision.
- Incremental confirmation is evaluator-side and episode-scoped, preventing a
  previously confirmed anonymous target from being rewarded again in a later
  horizon.
- The executor is rolling, with legal terminal conditions instead of a fixed
  two-horizon limit. Partial-team safe holds avoid stopping every vehicle when
  one public belief state is temporarily stranded.
- The local occupancy fusion, out-of-bounds endpoint handling, macro-direction
  candidate portfolio, and applied-state connector checks have regression
  coverage.
- CF2X root USD dependencies are now content-addressed and copied with the
  artifact. A coordinator-equivalent staging audit and a staged-USD Isaac
  layer-stack audit both passed on 2026-07-28; old root-only diagnostics remain
  invalid evidence.
- A five-seed public toy SMDP probe demonstrates that the selector can learn a
  known candidate ranking. It is not evidence of native SAR performance.

## Still Blocking Formal Claims

1. The staged CF2X asset has passed dependency and USD composition checks, but
   reset, camera, contact, and applied-route health checks remain required.
2. Strict, converged native three-dimensional N1 and bounded native N2 must be
   admitted for the same frozen scenario identity.
3. N3--N5 must be computed from action-bound applied trajectory, camera frames,
   dynamic contact, and evaluator-side confirmation rather than method reports.
4. The closure-complete rolling diagnostic produced nine non-formal horizons
   (`N4=11`, `N5=7`) but terminated with 123 seconds left because all four
   applied terminal poses failed the next-horizon 1 m public-clearance test.
   The terminal pose must reserve the 0.35 m arrival tolerance; v55 is the
   targeted regression. These values are diagnostic only and cannot be quoted
   as performance.
5. Realised-QD must be measured from native applied poses, coverage, packets,
   safety interventions, and receipts; planned archive occupancy is insufficient.
6. At least one strong target-free native comparator and all planned matched
   budget ablations must use the same candidate ABI, guard, physics, sensor,
   communication, and time budgets.
7. RL admission requires default-config multi-seed learning curves, held-out
   contexts, policy/action change, critic calibration, and native receipt gains.
8. Formal blind evaluation still needs an external append-only seal. Local
   hash-chain integrity does not prevent an actor with full filesystem control
   from rewriting a self-consistent local bundle.

## Claim Boundaries

- Visibility degradation currently changes RGB contrast/confirmation, not
  physical camera FOV. Exact depth is still used for development navigation.
- The task is known static geometry with hidden targets. It is not yet a fully
  unknown-disaster SLAM claim.
- All native work discussed above is diagnostic and `formal=false` until the
  blocking items close. Failed or invalid runs must remain auditable.

## Latest Diagnostic

The non-formal v54 rolling diagnostic completed on 2026-07-28 against the
frozen 32-target haze/delayed-communication condition. It executed nine
horizons, accumulated 11 physically in-frustum targets and seven unique
evaluator confirmations, then stopped with 123 seconds remaining. At horizon
10 all four current poses were observed-free but their connector clearance to
the next voxel centre was 0.55--0.97 m, below the frozen 1 m rule. The failure
receipt is valid; it exposes a cross-horizon safety invariant violation rather
than a task result.

The targeted v55 diagnostic preserves target manifest, FOV, haze,
communication, time budget and nominal clearance. It adds a terminal reserve
equal to the admitted waypoint arrival tolerance (1.00 + 0.35 m) in both
candidate generation and evaluator-side N3 admission. Its only question is
whether a route can continue safely without the `no_legal_candidate` early
termination. It remains non-formal regardless of outcome.
