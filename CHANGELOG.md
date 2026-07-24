# Changelog

## Unreleased - 2026-07-25

### Changed

- Replaced the mixed-identity `TaskSpec` with private/public `ScenarioSpec` and
  `EpisodeSpec`; target IDs and manifests now depend only on scenario identity.
- Moved method identity and QD/RL treatment arms out of physical `EpisodeSpec`
  into `MethodSpec`, so paired arms share one episode and N2 identity.
- Split method proposals from runtime authorization and private physical receipts
  from public method outcomes.
- Reworked N3 as evaluator-private ViewPose geometry projection and marked the
  current N2 capacity proxy explicitly non-formal.
- Replaced the legacy task bundle with separately validated public/private
  scenario and episode records, deterministic manifest regeneration, and
  ViewPose tamper checks.
- Conditioned QD archive and RL value state on reusable public context cells,
  rejected replayed updates, and removed the hard-coded eight-target denominator.

### Fixed

- Bind scenario identity to a canonical catalogue-content hash and reject
  mismatched layout/overlay content, invented occupancy floors,
  incomplete heading chains, forged public context, and invalid or
  cross-episode receipts.
- Prevent the method package from importing private scenario, target, token, or
  receipt contracts.
- Remove evaluator target IDs from method outcomes and require N3-admitted
  receipt evidence before a public online-learning outcome can be projected.
- Bind descriptor/context bin counts into `method_hash`, bind each action's
  remaining time into its token, and derive the current online reward from the
  admitted confirmation count instead of accepting an unbound caller value.
- Make N1 and target witness generation use the same controllable-yaw universe
  as route execution, while N3 continues to score the commanded heading.
- Reject method-side private imports through package, aggregation, absolute,
  relative, or common literal dynamic-import routes; this remains a static CI guard.
- Reject altered evaluator manifests, forged JSON envelopes, N2 reachability
  claims outside N1, and over-budget receipts before online outcome projection.
- Canonicalize identity-bearing numeric values and defensively freeze caller-owned
  sequences and sets before hashing or retaining evidence.

### Verified

- Sixty-seven CPU contract/adversarial pytest cases, repository boundary checks,
  Ruff lint, CLI build/validation, and bundle tamper tests.
- All 54 combinations of 8/16/24/32/48/64 targets, three density labels, and
  three occlusion labels generate in the CPU catalogue. This is a capacity
  check, not validation of distribution semantics.

## 0.1.0 - 2026-07-24

### Added

- One validated TaskSpec and `rivermark-task` command line.
- Method-independent 3D target generation from a public scene/ViewPose catalogue.
- Evaluator-only ideal-fleet result and N0-N5 funnel contracts.
- Contextual online QD+RL transaction and immutable execution receipts.
- CI, repository boundary checks, contribution rules, and retirement policy.
- Canonical root-cause audit and restructure blueprint moved into tracked `docs/`.

### Removed

- Historical MARVEL, S4/S5, C3, Candidate, Stage-E/Stage-G and one-off experiment runners.
- Route-conditioned target generation and its downstream final-task pipeline.
- Historical plans, mutable status monoliths, generated receipts, stale configs, and debug artifacts.
- Legacy environment adapters and learning prototypes not used by the current architecture.

All removed source remains recoverable from Git history. It is not supported by the current release.
