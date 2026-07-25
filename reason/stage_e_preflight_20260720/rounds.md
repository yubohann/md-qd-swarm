# Stage E Preflight Review

Question: What is the smallest Stage E implementation that can select a common
search horizon and establish real CandidateSet headroom without re-opening
Stages A-D, leaking evaluator data, or turning Stage E into an unbounded
engineering rewrite?

Scope: read-only review of the active authority, `_015`, the high-level core,
the Stage-D rehearsal path, and the public lite baselines. No Isaac process or
target-bearing episode was started.

## Round 1 - Positions

`ARG-6B17`: Treat `ResourceContract(H)` and H-bound route hashes as sufficient;
reuse the Stage-D phase-0 runner and execute the existing route source at H100,
H200, and H300.

`ARG-93C4`: Rebuild a whole final task bundle, public catalogue, evaluator
manifest, runner, and baseline implementation independently for every H and
every method.

`ARG-DF28`: Preserve `_015` unchanged. Introduce one immutable Stage-E master
public geometry/ViewPose identity, H-specific public CandidateSets, one
three-phase episode runner built from the verified segment executor, and a
compact manifest index that keeps evaluator-only target layouts independent of
H and method.

## Round 1 - Blind Critiques

`ARG-6B17` assumes an H hash changes physical opportunity. It does not: the
current builder and source adapter fix three ViewPoses per agent, nine camera
frames, and a 40 m cap. The Stage-D runner explicitly rejects non-phase-0
execution and marks every result `scientific_eligibility=false`. This would
compare labels, not H-bound searches. Logical strength: 1/10.

`ARG-93C4` protects provenance, but it creates a worse confound: evaluator
layouts would be regenerated for H, so paired H differences could include task
differences. It also reimplements proven static geometry, camera, and safety
logic three times. Logical strength: 4/10.

`ARG-DF28` correctly separates invariant geometry from H-dependent route
resources, but its first form needs two refinements: it must calculate a real
event-time AUC rather than reuse the Stage-D diagnostic proxy, and strong
baselines must be phase-aware rather than choosing from a stale same-phase
catalogue. Logical strength: 8/10.

## Round 1 - Rebuttals

`ARG-6B17` cannot rebut the fixed three-ViewPose/40 m implementation evidence.
It is rejected.

`ARG-93C4` concedes that fresh per-H target generation violates the desired
paired comparison. Its only remaining benefit, source isolation, is supplied
by a sidecar identity plus H-specific route bindings.

`ARG-DF28` narrows its claim: only route length, dwell count, and route-cost
cap vary with H; source scene, starts, camera, master ViewPose rows, target
generator, evaluator manifest, and public feature ABI do not. The runner
retains evaluator-private event data and writes only opaque cumulative curve
rows needed for AUC.

## Round 1 - Judgment

| Judge | ARG-6B17 | ARG-93C4 | ARG-DF28 | Strongest |
| --- | ---: | ---: | ---: | --- |
| Logic and consistency | 1 | 4 | 8 | ARG-DF28 |
| Evidence and falsifiability | 1 | 5 | 8 | ARG-DF28 |
| Practical applicability | 2 | 3 | 9 | ARG-DF28 |

No convergence: the selected path still needs a precise horizon rule and an
unambiguous headroom provenance model.

## Round 2 - Refined Positions

`ARG-6B17`: Interpret a zero or near-zero H100 result as no CandidateSet
headroom and stop before implementing longer-H execution.

`ARG-93C4`: Use H400 to discover the target ceiling first, then select the
best H and run all Stage-E screens at that H.

`ARG-DF28`: First run a nonlearning, paired calibration at independent H100,
H200, and H300 episodes. Freeze H using only Q0R0, MRSM-style-lite, and
MAGICIAN-inspired-lite; exclude random from calibration because it supplies no
useful saturation signal. Then run one
selected-H headroom screen on a disjoint manifest: one deterministic scorer
anchor plus four predeclared cross-cell public candidates. Neither calibration
nor headroom updates an actor, critic, or archive. H400 is only a post-formal
extended-budget recovery curve.

## Round 2 - Blind Critiques

`ARG-6B17` confounds an insufficient budget with a weak CandidateSet. A zero
at H100 is not evidence that H200/H300 lack return variation. Logical strength:
1/10.

`ARG-93C4` turns an exploratory saturation study into an adaptive horizon
selection procedure. H400 has no predeclared saturation criterion and would
increase both cost and tuning opportunity. Logical strength: 3/10.

`ARG-DF28` is falsifiable and bounded if the rule is explicit. Each H must be
an independent episode, not a prefix; invalid output is missing evidence, not
zero. H100 is selected only when it has nondegenerate reference discovery and
the largest two-manifest mean paired H100-to-H200 endpoint increment across the
informative references is at most 2/32. H200 is selected only under the
analogous H200-to-H300 condition; otherwise H300 is selected. The two
manifests are an engineering calibration pair, not six independent statistical
replicates. Logical strength: 9/10.

## Round 2 - Rebuttals

`ARG-6B17` concedes that it cannot identify budget insufficiency.

`ARG-93C4` concedes H400 should not drive primary horizon selection.

`ARG-DF28` adds the final provenance requirement: every headroom record binds
the evaluator-manifest hash, H resource hash, runtime seed, metric definition,
candidate route lineage, shared scorer route, and result hashes. It accepts
only `headroom_pilot_real`, never a formal-training record.

## Round 2 - Judgment

| Judge | ARG-6B17 | ARG-93C4 | ARG-DF28 | Strongest |
| --- | ---: | ---: | ---: | --- |
| Logic and consistency | 1 | 3 | 9 | ARG-DF28 |
| Evidence and falsifiability | 1 | 3 | 9 | ARG-DF28 |
| Practical applicability | 2 | 4 | 9 | ARG-DF28 |

Converged after two rounds. No argument has an unanswered rebuttal.

## Local Evidence Used

- `method/t32_qd_rl/qdr_high_level_core.py`: H-derived macro boundaries exist,
  while `CandidateHeadroomRecord` currently lacks selected-H and manifest
  provenance and accepts a formal-training class.
- `method/t32_qd_rl/qdr_final_phase_source.py`: three-ViewPose, 24-token
  blueprints are currently hard-coded.
- `scripts/run_t32_qdr_final_phase_rehearsal.py`: the verified runner is
  phase-0-only and its AUC is diagnostic rather than an integral.
- `method/t32_qd_rl/qdr_public_baseline_inputs.py`, `qdr_submodular_lite.py`,
  and `qdr_magician_lite.py`: H100 cost normalization and same-phase planning
  are currently hard-coded.
- `method/t32_qd_rl/qdr_final_phase_catalogue.py`: the existing ViewPose hash
  contains a resource-contract hash, requiring a new H-independent identity
  for paired evaluator manifests.
