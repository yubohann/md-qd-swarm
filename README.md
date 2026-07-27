# MD-QD-Swarm

Execution-grounded quality-diversity reinforcement learning for target-free,
joint multi-UAV 3-D search. The research question is whether an archive built
from *realised* execution, combined with receipt-grounded constrained RL, can
adapt better than planned-only diversity under uncertain map priors, limited
visual confirmation, communication limits, and faults.

This repository is an active research implementation, not a completed
benchmark or a source of paper-ready performance claims. Formal experiments
are blocked until the native admission and comparator conditions in
[Current Validity Status](docs/CURRENT_VALIDITY_STATUS.md) are satisfied.

## What Is Implemented

- evaluator-private target generation and public method inputs;
- route-token admission, complete receipt identities, and failure receipts;
- rolling public belief, cumulative progress, anonymous confirmation ledger,
  partial-team hold recovery, and target-free macro-direction candidate pools;
- realised-behavior QD features and a constrained candidate-level RL path;
- native artifact dependency closure and project-owned batch/backend tooling;
- regression tests and focused reproducibility audits.

Implementation is not equivalent to scientific validation. In particular,
current native diagnostics are `formal=false`; previous root-only CF2X runs
are invalid for physical, collision, perception, or performance conclusions.

## Research Boundary

The default task is *known static geometry, hidden targets*. It is not a claim
that a deployed UAV already knows a changed disaster scene. The planned
prior-uncertainty study separates `no-prior`, error-corrupted coarse GIS/satellite
prior, and `oracle-map` upper-bound inputs. A method never receives target
coordinates, target IDs, target count, the N2 oracle route, or evaluator-only
witness data.

Visibility limitation currently means distance-dependent RGB contrast and
confirmation calibration. It does not change physical camera FOV. Local
navigation has used exact depth in development diagnostics, so it must not yet
be described as fully perception-limited navigation.

## Current Documents

- [Strong Research Execution Plan](docs/STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md)
- [Current Validity Status](docs/CURRENT_VALIDITY_STATUS.md)
- [Literature Review: 2025--2026 RL Core](docs/LITERATURE_REVIEW_2025_2026_RL_CORE.md)
- [Experiment Execution Policy](docs/EXPERIMENT_EXECUTION_POLICY.md)
- [Repository Governance](docs/REPOSITORY_GOVERNANCE.md)

Superseded audits, plans, and reasoning records were removed from the current
tree on 2026-07-28. They remain reachable in Git history only and are not
current experimental authority.

## Install And Verify

Python 3.11 or newer is required.

```powershell
python -m pip install -e ".[dev]"
python tools/check_repository.py
python -m pytest
```

For the full RL test set, install the project `rl` extra. Native Isaac commands
require the pinned Isaac environment and may only be run against a clean,
content-addressed diagnostic slice.

## Claim Rule

No diagnostic is promoted to a paper result merely because it completes. A
method claim requires strict native N1/N2, N3--N5 receipt evidence, matched
budget native comparators, realised-QD evidence, multi-seed RL learning and
held-out evaluation. Failed episodes remain visible and remain in the
denominator.
