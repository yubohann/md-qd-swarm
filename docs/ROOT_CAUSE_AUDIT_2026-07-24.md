# Root-Cause Audit: Rivermark Search3D/SAR

Date: 2026-07-24

Correction recorded 2026-07-25: the original call for a "single hashed
TaskSpec" correctly identified scattered configuration, but the proposed
single hash mixed hidden target generation with experimental resources. The
current decision is two linked contracts, `ScenarioSpec` and `EpisodeSpec`, as
specified in [LIVING_IMPLEMENTATION_PLAN.md](LIVING_IMPLEMENTATION_PLAN.md).

This document is the canonical repository copy of the root-cause audit. It
records design evidence and boundaries; it is not a claim that native Isaac
episodes or paper-grade results already exist.

## Main Finding

The primary failure was benchmark circularity, not a demonstrated weakness of
QD or RL. The retired workflow was effectively:

```text
method route -> accepted hidden targets -> evaluation of that method
```

Changing route width, thresholds, or the policy family cannot repair a test
whose hidden task changes with the method being tested. Target generation must
be method-independent and frozen before method execution.

## Confirmed Causes

1. **Route-conditioned targets.** The old generator accepted targets only when
   a supplied public camera route witnessed them. That made the legal target
   pool depend on the evaluated route family.
2. **Coverage was treated as opportunity.** Target-free voxel/probe coverage
   does not imply continuous visibility of a target, arrival, dwell, frustum
   entry, or semantic/depth confirmation.
3. **One episode was confused with a route-pool union.** A union of candidate
   opportunities cannot be executed by one compatible chain under one budget.
4. **No unified task model.** Count, fleet, sensing, camera, budget, density,
   and occlusion were spread across runners and fixed assumptions. The first
   correction put all fields in one hash; the 2026-07-25 counterexamples showed
   that target scenario identity and episode resource identity must instead be
   separate but linked contracts.
5. **City-Lite was an urban scene, not yet a complete SAR benchmark.** A SAR
   overlay needs explicit zones, hazards, access semantics, collidable rescue
   geometry, occlusion strata, and validators for collision versus decoration.
6. **Splits varied maps but not all difficulty factors.** Map-disjoint splits
   do not establish causal effects for target count, density, occlusion, fleet,
   range, communication, camera, or time budget.
7. **Evidence was not reproducible enough.** A content hash without the source,
   evaluator, dependency, command, and funnel snapshots cannot reproduce a
   published count after code drift.

## Boundaries and Non-findings

- The audit does not prove that QD or RL is ineffective; no qualifying
  target-bearing learning artifact was available for a fair falsification.
- Native semantic/depth confirmation and measured camera poses are valid
  evidence mechanisms when their receipts are present. They are not replaced
  by private truth during policy execution.
- The r34 capture supports native eight-CF2X synchronized sensing and a
  15-degree downward camera candidate. It used four objects, found none, and
  was not formal benchmark admission, so it is not a search result.
- The reference `rivermark-benchmark` repository is useful for contracts,
  Observation ABI, public/private separation, validation, and failure ledgers.
  Its formal episode count was zero during this audit.

## Correct Funnel

All layers must bind one ScenarioSpec, one EpisodeSpec, the private manifest,
the episode camera/fleet/budget contracts, a versioned ViewPose approximation,
source hashes, token digest, and evaluator version.

| Layer | Meaning | Current contract |
| --- | --- | --- |
| N0 | Generated hidden targets, stable across episode conditions | `ScenarioSpec` + private `TargetManifest` |
| N1 | Targets visible under the EpisodeSpec sensor in a converged public 3-D ViewPose approximation | evaluator-private witness mapping + uncertainty |
| N2 | Ideal target-aware fleet under the same budget | `IdealFleetResult` |
| N3 | Private projection of one target-ID-free compatible geometric route chain | evaluator route projection |
| N4 | Actual rendered camera-frustum entry | episode/token-bound evaluator receipt |
| N5 | Semantic/depth confirmation, private matching and deduplication | evaluator-private confirmation record |

Counts alone are insufficient. The evaluator must emit loss sets for N0->N1,
N1->N2, N2->N3, N3->N4, and N4->N5 so that generation, budget, repertoire,
execution, and perception failures cannot be conflated.

## Current Implementation Mapping and 2026-07-25 Qualification

The following files are CPU scaffolds, not validated contracts. Adversarial
checks subsequently showed that one TaskSpec mixes scenario and resources,
scene content hashes are not checked, empty headings and forged PublicContext
are accepted, ActionReceipt can be directly forged, N3 consumes target IDs,
and evaluator accounting does not enforce receipt completeness or token/
episode binding. Gate 1 is therefore open.

- Current task and public/private hash scaffold:
  `src/md_qd_swarm/contracts.py`.
- Frozen public SAR support and sparse CPU ViewPose fixture:
  `src/md_qd_swarm/scene/catalogue.py`.
- Method-independent 3-D target generation with clearance, structural context,
  four height bands, spacing, density and witness checks:
  `src/md_qd_swarm/taskgen/generator.py`.
- Evaluator-only ideal fleet result:
  `src/md_qd_swarm/oracle/contracts.py`.
- Nested N0-N5 report and explicit loss sets:
  `src/md_qd_swarm/evaluator/funnel.py`.
- Ordered builder lifecycle plus a directly constructible, currently unsafe receipt:
  `src/md_qd_swarm/runtime/receipts.py`.
- Context-conditioned QD archive/selector scaffold and physical confirmation reward:
  `src/md_qd_swarm/method/qdr.py`.
- Reproducible CLI bundle with public mission and private evaluator files:
  `src/md_qd_swarm/cli.py`.
- Literature-driven CPU safeguards: FOV/line-of-sight witness checks,
  resolved communication assumptions and receipt metrics, per-agent action
  chain fields, and rejection of N3 route-pool unions. See
  `LITERATURE_REVIEW_2024_2026.md` for evidence and remaining limits.

## Still Open

The current release is CPU-contract infrastructure. Native Isaac collision and
renderer validation, converged geometric frustum ViewPose approximation, exact
N2 calibration, N3 route replay, physical N4/N5 execution, and paired
Q1R1/Q1R0/Q0R1/Q0R0 experiments remain required before scientific claims.
