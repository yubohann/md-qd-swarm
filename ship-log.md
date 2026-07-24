# Ship Log

## 0.1.0 local reconstruction

Date: 2026-07-24
Branch: `cleanup/stage-e-forward-20260723`
Status: locally verified; not pushed

This snapshot retires the route-conditioned benchmark chain and introduces the
method-independent TaskSpec, 3-D target generator, public ViewPose catalogue,
N0-N5 evaluator contracts, contextual online QD+RL core, and immutable action
receipts. It is a benchmark reconstruction, not a paper-result release.

## Verification

- PASS: repository boundary checker
- PASS: 4 CPU unit tests
- PASS: 8/16/32/48 targets across all density and recognition-range settings
- PASS: public/private CLI bundle validation
- PASS: Ruff lint
- PASS: wheel and sdist build
- PASS: `git diff --check`

## Publication gate

Remote publication is intentionally pending explicit user confirmation. The
required confirmation phrase is `SHIP IT`; until then this branch remains a
local review artifact.
