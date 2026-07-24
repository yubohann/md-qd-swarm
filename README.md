# MD-QD-Swarm

Research foundations for a method-independent Rivermark City-Lite search-and-rescue benchmark and a context-conditioned online quality-diversity archive plus constrained reinforcement-learning selector. The shorter "contextual online QD+RL" label remains a hypothesis until native paired episodes establish it.

## Current Status

This repository is at the benchmark-reconstruction stage. It does **not** contain an admitted formal dataset, a completed Isaac benchmark, or paper-grade method results. Earlier MARVEL, S4/S5, C3, Candidate, Stage-E/Stage-G, and route-conditioned target pipelines were retired from the current tree on 2026-07-24. Git history remains the archive for that work.

The confirmed design fault was circular benchmark construction: an evaluated route family influenced which hidden targets were accepted. The current code forbids method inputs in task generation and separates:

1. public scene and task contracts;
2. evaluator-private target generation;
3. a complete public ViewPose catalogue;
4. contextual online QD+RL using public context only;
5. immutable physical action receipts;
6. evaluator-only N0-N5 accounting.

The binding design decision is [docs/RESTRUCTURE_DECISION_2026-07-24.md](docs/RESTRUCTURE_DECISION_2026-07-24.md). The detailed audit is [docs/ROOT_CAUSE_AUDIT_2026-07-24.md](docs/ROOT_CAUSE_AUDIT_2026-07-24.md), the architecture sequence is [docs/RESTRUCTURE_BLUEPRINT_2026-07-24.md](docs/RESTRUCTURE_BLUEPRINT_2026-07-24.md), and current work, gates, failures, and review triggers are tracked in the [living implementation plan](docs/LIVING_IMPLEMENTATION_PLAN.md). Repository rules are in [docs/REPOSITORY_GOVERNANCE.md](docs/REPOSITORY_GOVERNANCE.md).

The 2024-2026 literature and GitHub evidence review is [docs/LITERATURE_REVIEW_2024_2026.md](docs/LITERATURE_REVIEW_2024_2026.md). It records the downloaded corpus, pinned implementation commits, reproducible CPU tests, and the revised three-dimensional visibility, communication, safety, heterogeneous-fleet, and generalization requirements.

## Install

Python 3.11 or newer is required.

```powershell
python -m pip install -e ".[dev]"
```

No NVIDIA assets, generated USD files, checkpoints, datasets, or run artifacts are committed.

## Quickstart

Build the small contract fixture. It exercises the real CLI and validation rules but is not a formal City-Lite benchmark episode.

```powershell
rivermark-task build `
  --catalogue examples/citylite_sar_contract_fixture.json `
  --layout fixture-l0 --seed 2026072401 `
  --target-count 8 --density mixed --occlusion medium `
  --vertical-profile stratified-4 --fleet-size 8 `
  --recognition-range-m 14 --camera-pitch-deg 15 `
  --time-budget-s 300 --communication full `
  --output task_bundle

rivermark-task validate --bundle task_bundle
```

The public mission is safe for a method to read. The private target manifest and N0-N5 loss sets are evaluator-only.

## Repository Layout

```text
src/md_qd_swarm/contracts.py     Shared immutable task, target and ViewPose contracts
src/md_qd_swarm/scene/          Public SAR scene/support catalogue validation
src/md_qd_swarm/taskgen/        Method-independent 3D target generation
src/md_qd_swarm/oracle/         Evaluator-only ideal-fleet result contracts
src/md_qd_swarm/method/         Contextual online QD+RL core
src/md_qd_swarm/runtime/        Executable tokens and physical receipts
src/md_qd_swarm/evaluator/      N0-N5 funnel validation
tests/                           Unit and boundary tests
tools/check_repository.py       Stale-code, import-boundary and repository checks
```

## Verification

```powershell
python tools/check_repository.py
python -m pytest
python -m build
```

CI runs the same repository and test checks. A change that reintroduces method-conditioned task generation, obsolete stage runners, missing local imports, hardcoded workstation paths, or generated artifacts fails closed.

## Claim Boundary

The current code establishes contracts and CPU-testable mechanisms only. Contextual online QD+RL becomes a research contribution only after independent tasks pass N0-N2 admission, native Isaac execution closes N3-N5, and held-out paired Q1R1/Q1R0/Q0R1/Q0R0 experiments demonstrate causal gains.
