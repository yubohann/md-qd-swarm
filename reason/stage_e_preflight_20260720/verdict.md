# Verdict: Stage E Must Be Built as One H-Aware Sidecar

Rounds completed: 2
Convergence: yes

## Decision

Do not launch Stage E yet. Retain the `_015` bundle and every Stage-D artifact
as immutable evidence. Implement one narrow Stage-E path around them instead
of extending a rehearsal script or rebuilding the task three times.

The path has four implementation units, not a new approval stack:

1. **Identity and inputs.** Create an H-independent master public identity
   from `_015` (scene, geometry, starts, camera, feature ABI, and frozen
   ViewPose rows). Materialize evaluator-only, disjoint manifests against that
   identity. Each H-specific CandidateSet binds both the master identity and
   `ResourceContract(H)`; the same hidden layout can therefore be paired across
   H without exposing targets to the selector.

2. **Actual H budget.** Add a compact `SearchExecutionBudget(H)`:
   H100/H200/H300 map to 3/6/9 ViewPoses per agent per phase, 9/18/27 semantic
   and depth frames, and 40/80/120 m per-agent segment caps. Every ViewPose
   retains exactly three pose-validated semantic/depth frames, and the existing
   three route-height bands cycle rather than collapse the task into 2-D.

3. **One real episode runner.** Extract only the verified live segment motion,
   camera, safety, and evaluator loop from Stage D. Leave the Stage-D wrapper
   semantically unchanged. A new runner performs three H-bound selections,
   materializes phase 1/2 from measured public terminal cells, and stores
   evaluator-private curve rows as update/phase, delta-confirmed,
   cumulative-confirmed, and opaque state hash. It computes a genuine
   normalized confirmed AUC[0,H]; the three segment increments must sum to the
   episode AUC.

4. **Fair selectors and evidence.** Place one named public deterministic
   scorer in a shared module and use it for Q0R0, Q1R0, and the headroom anchor.
   Make submodular-lite carry only public covered voxels across phases.
   Make MAGICIAN-inspired-lite materialize a hypothetical next public
   catalogue for its look-ahead, then replan from actual public state at each
   phase. It remains an inspired-lite control, not a full reproduction.

## Stage E Runtime Order

1. CPU-build the Stage-E master identity, H-specific public artifacts, and
   compact immutable split index. The index has `calibration=2`, `headroom=1`,
   `train=16`, `validation=4`, `test=8`, `target_profile_ood=4`, and
   `post_formal_extended=4`; each row binds profile, target-generator hash,
   manifest hash, public identity hash, and runtime seed without serializing
   target coordinates into the public path.

2. CPU-smoke the complete three-phase runner seam, true-AUC arithmetic,
   H-specific source materialization, phase-aware baselines, and headroom
   provenance. This is the only pre-runtime check set needed.

3. Run calibration: two disjoint calibration manifests x three informative,
   nonlearning reference methods x H100/H200/H300 = 18 independent episodes.
   Those references are Q0R0, MRSM-style-lite, and MAGICIAN-inspired-lite.
   `matched_random` belongs in the later seven-method table, not this
   calibration, because random zero return cannot identify a saturated search
   budget. A failed execution is excluded, not converted to a zero return.
   Freeze H using the rule in `rounds.md`.

4. Run headroom only after H is frozen: one scorer anchor plus four
   predeclared, descriptor-cross-cell candidates on the disjoint headroom
   manifest. Require four realized cells, at least two nonzero true AUCs, and
   at least one candidate strictly above the shared scorer. Do not update
   actor, value baseline, or archive.

5. Only after the selected-H headroom result passes may Stage F begin. H400 is
   a post-formal extended-budget recovery curve, not a target ceiling and not
   a horizon-selection input.

## Scientific Boundary

Stage E establishes that the task, budget, and public route repertoire can
produce a fair later test. It cannot make Q1R1 win. A later negative
interaction remains an honest result, not evidence that targets or baselines
should be retuned. The claim must stay narrower than existing QD-RL work such
as QDAC (ICML 2024) and DCRL (TELO 2025): this project tests an auditable
public-information, phase-materialized, real-execution coupling in eight-drone
3-D semantic search, rather than claiming the generic QD-plus-RL loop itself.

## Confidence

High for the engineering conclusion because the blocking hard-coded paths are
directly observable in current source. Medium for the eventual scientific
effect because no target-bearing learning or formal result exists yet.
