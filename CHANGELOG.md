# Changelog

## Unreleased - 2026-07-25

### Changed

- Bound camera horizontal/vertical FOV and resolved communication conditions
  into TaskSpec and the CLI.
- Replaced distance-only CPU witnesses with FOV, camera-pitch and conservative
  support-geometry line-of-sight checks.
- Required one waypoint/heading chain per agent and added realized communication
  fields to runtime receipts.
- Rejected candidate-route pool unions at N3.
- Made the four QD/RL factor arms causally distinct in selection and updates;
  renamed realized descriptor fields to match the evidence they contain.
- Added the 2024-2026 literature/GitHub evidence review and revised build gates.
- Added the living A-J implementation and experiment plan with explicit status,
  N0-N5 admission gates, failure criteria, reflection triggers, and evidence
  updates for fleet/target redesign and native 3-D SAR calibration.

### Verified

- Eleven CPU tests, an 81-case parameter sweep, repository boundary checks,
  Ruff lint, CLI build/validation, and wheel/sdist build.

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
