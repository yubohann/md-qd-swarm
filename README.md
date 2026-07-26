# MD-QD-Swarm

Research foundations for a method-independent Rivermark City-Lite search-and-rescue benchmark and a context-conditioned online quality-diversity archive plus constrained reinforcement-learning selector. The shorter "contextual online QD+RL" label remains a hypothesis until native paired episodes establish it.

## Current Status

This repository is at the benchmark-reconstruction stage. It does **not** contain an admitted formal dataset, a completed Isaac benchmark, or paper-grade method results. Earlier MARVEL, S4/S5, C3, Candidate, Stage-E/Stage-G, and route-conditioned target pipelines were retired from the current tree on 2026-07-24. Git history remains the archive for that work.

The confirmed design fault was circular benchmark construction: an evaluated route family influenced which hidden targets were accepted. Contract v2 now separates:

1. evaluator-private `ScenarioSpec` identity and a seed-free public projection;
2. method-independent `EpisodeSpec` physics/resources and a seed-free public projection;
3. public `MethodSpec` treatment identity, separate from the paired episode;
4. route-independent targets bound only to `scenario_hash` plus the generation seed;
5. public method proposals authorized into private runtime action tokens;
6. complete episode/token-bound receipts projected to count-only method outcomes
   only after evaluator-private N3 admission;
7. evaluator-only geometric N0-N5 accounting.

This closes the CPU-testable identity and evidence-chain defects. It does not
make the current cylinder fixture a formal SAR benchmark: spatial-pattern and
the CPU fixture now uses continuous 3-D point processes and geometry-derived
occlusion evidence, but it is still not a formal City-Lite benchmark. N2 now
has an evaluator-private `bounded-oracle-v1` diagnostic with explicit route,
kinematics, return, energy, collision, communication, makespan, and bound
evidence; the older distance-only capacity proxy remains non-formal. Native
Isaac N1 convergence and N3-N5 remain open, so no method result is admitted.

The binding design decision is [docs/RESTRUCTURE_DECISION_2026-07-24.md](docs/RESTRUCTURE_DECISION_2026-07-24.md). The detailed audit is [docs/ROOT_CAUSE_AUDIT_2026-07-24.md](docs/ROOT_CAUSE_AUDIT_2026-07-24.md), the architecture sequence is [docs/RESTRUCTURE_BLUEPRINT_2026-07-24.md](docs/RESTRUCTURE_BLUEPRINT_2026-07-24.md), and current work, gates, failures, and review triggers are tracked in the [living implementation plan](docs/LIVING_IMPLEMENTATION_PLAN.md). Runtime freeze, no-rerun, five-day deadline, and version-string rules are in the [experiment execution policy](docs/EXPERIMENT_EXECUTION_POLICY.md). Repository rules are in [docs/REPOSITORY_GOVERNANCE.md](docs/REPOSITORY_GOVERNANCE.md).

The 2024-2026 literature and GitHub evidence review is [docs/LITERATURE_REVIEW_2024_2026.md](docs/LITERATURE_REVIEW_2024_2026.md). It records the downloaded corpus, pinned implementation commits, reproducible CPU tests, and the revised three-dimensional visibility, communication, safety, heterogeneous-fleet, and generalization requirements.

The current recall/3-D fix ledger is [docs/SEARCH3D_RECALL_FIX_2026-07-25.md](docs/SEARCH3D_RECALL_FIX_2026-07-25.md). It records the 63-case structure-conditioned generation audit, the N1 admission rule, and the remaining native Isaac N4/N5 wiring boundary.

The five-day execution is frozen in [docs/FINAL_FIVE_DAY_PROMPT.md](docs/FINAL_FIVE_DAY_PROMPT.md)
and [docs/FIVE_DAY_FROZEN_EXECUTION_PLAN.md](docs/FIVE_DAY_FROZEN_EXECUTION_PLAN.md). The current
queue is 534 deduplicated physical jobs (train 60, validation 294, test 180); formal execution
uses the batch protocol in `tools/run_experiment_queue.py`. A valid existing result is adopted
after hash/evidence validation, so a missing optional log does not trigger a rerun. This queue,
the version string `0.1.0`, and the claim boundaries are frozen for the run window.

The formal centre task is visual-limited: `haze` is the main profile, `clear`
is the positive control, and `smoke` is the severe stress arm. They reuse the
same Scenario/N0, route, camera geometry and physics seed. Every non-clear job
is blocked on `gate:native-visual-limited-calibration` until a native pilot
covers at least four targets in each of the 3--6, 6--10 and 10--14 m bins.
The primary time endpoints are the N5/N2 time-curve area and time to 50% N2;
time to 80% N2 is clear-only because haze/smoke may be legitimately censored.

Blind test jobs additionally require two machine-readable validation admissions.
After all 48 frozen validation-screening results exist, build them with:

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/build_validation_admission.py `
  --queue artifacts/five-day/queue.json `
  --freeze examples/five_day_experiment_freeze.json `
  --results-dir artifacts/five-day/results `
  --base-admissions artifacts/five-day/admissions-pre-validation.json `
  --output artifacts/five-day/admissions.json
```

The command fails closed on a missing or malformed result, a non-formal N0-N5
funnel, changed paired N0-N2 IDs, non-native QD descriptors, absent strong
native baselines, or paired RL degradation. Failed episodes remain in the
screening and contribute zero N5; they are never deleted or silently rerun.
The queue also carries the canonical experiment-freeze SHA-256, so changing a
quality threshold after queue creation invalidates validation admission.

For a frozen CPU contract bundle, the evaluator-only bounded planner can be
run without exposing target truth to the method:

```powershell
rivermark-task bounded-oracle `
  --bundle .\artifacts\contract-bundle `
  --output .\artifacts\bounded-n2.json
```

The JSON is private evidence, not a public method observation. It contains one
coherent route per fleet member, target assignments, arrival times, return and
resource checks, communication accounting, an optimistic lower bound, and the
realized executable upper bound. Its `formal` field is always `false` until a
native N1/N2 admission gate exists.

For a one-agent bundle with at most 12 targets, add
`--solver exact-single` to run the exhaustive CPU cross-check. Its zero gap is
scoped to that explicit model and does not certify native Isaac dynamics or
multi-agent optimality.

For a two-agent diagnostic bundle with at most 10 targets, use
`--solver exact-two-partition`. It exhaustively combines cached per-agent CPU
routes and checks the pair jointly, but remains `formal=false`: a solo Pareto
partition is not a proof of a native multi-agent optimum.

Methods whose hash-bound `cooperation_requirement` is `required` are
fail-closed at N3 unless public geometry shows that pairwise trajectory shapes
are not copies after a pure translation in either traversal direction and each
agent has a substantial fraction of spatially exclusive route work. A separate
CPU action preflight then requires continuous-time route feasibility and enough
time-aligned radio contact for a fixed packet to propagate from every agent to
every other agent. Static path crossings are diagnostic only. Neither preflight
uses target IDs or proves cooperation: native receipts must still prove actual
packet exchange, handoff/retask, relay or rendezvous, realized route diversity,
and non-duplicated coverage.
Classical non-cooperative baselines may use the explicit `diagnostic-only`
setting so they remain scoreable without being mislabeled as cooperative.
They are not the main comparison. The planned primary comparator candidates
are cooperative region/frontier allocation, FOV-aware region allocation, and
the cumulative communication/rendezvous/safety planner; none is claim-eligible
until online native receipts prove the named behaviour. The evaluator-private
bounded oracle is a theoretical N2 reference only. A target-free 32-target
native-planning richness diagnostic can be reproduced from a current ignored
geometry scan with:

```powershell
$python = 'C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe'
& $python tools/run_qd_richness_pilot.py `
  --native-geometry debug/native_runs/geometry/<scan>.json `
  --output debug/qd_richness_native_planning.json
```

This derives public planning poses from native mesh/voxel AABBs and checks
planned route families, descriptor occupancy, and target-distribution
richness. It is not realised QD, N4/N5, or strong-baseline evidence and does
not admit the benchmark.

A clean-source native diagnostic at commit `3eff91b` compared the same frozen
32-target mixed/balanced-3d/medium N0 under three camera geometries. The old
104-by-72.9-degree diagnostic admitted 31/32 targets at fine resolution but one
height saw 29/32 (0.90625), and the contract-default 90-by-60-degree camera
still saw 28/32 (0.875) at one height. The frozen 60-by-45-degree camera saw
32/32 at fine resolution while its best single-height coverage was 24/32
(0.75). That improves the old camera but still fails the current strict `<2/3`
Gate, so it is not an effective-2-D fix. All three sweeps remain non-formal
until full ViewPose/yaw/pitch convergence, rendered surface/occlusion, N2 and
N3-N5 gates pass.

The 100-item historical failure review is tracked in
[docs/HISTORICAL_FAILURE_REVIEW_2026-07-25.md](docs/HISTORICAL_FAILURE_REVIEW_2026-07-25.md).
It separates confirmed reproductions, current guards, and open risks; open risks
must not be converted into paper claims.

The project-owned native scene adapter and its explicit non-admission boundary are recorded
in [docs/NATIVE_CITYLITE_ASSET_AUDIT_2026-07-25.md](docs/NATIVE_CITYLITE_ASSET_AUDIT_2026-07-25.md).
The separate external target-free runtime smoke is retained only as a historical reference in
[docs/NATIVE_TARGET_FREE_SMOKE_2026-07-25.md](docs/NATIVE_TARGET_FREE_SMOKE_2026-07-25.md);
it is not evidence for this benchmark or any N0-N5 gate.

## Install

Python 3.11 or newer is required.

```powershell
python -m pip install -e ".[dev]"
```

The development extra constrains `build<1.4` because IsaacLab/Isaac Sim require
`packaging==23.0`; installing newer build tooling in the Isaac environment can
silently break that runtime.

No NVIDIA assets, generated USD files, checkpoints, datasets, or run artifacts are committed.

## Quickstart

Build the small contract fixture. It exercises the real CLI and validation rules but is not a formal City-Lite benchmark episode.

```powershell
rivermark-task build `
  --catalogue examples/citylite_sar_contract_fixture.json `
  --seed 2026072401 --episode-seed 7 `
  --target-count 8 --spatial-pattern mixed --occlusion medium `
  --vertical-profile balanced-3d --cluster-count 4 --cluster-radius-m 4 `
  --cluster-fraction 0.5 --fleet-size 1 `
  --recognition-range-m 14 --camera-pitch-deg 15 `
  --time-budget-s 300 --communication full `
  --min-n1-ratio 0.9 --min-n1-altitude-bands 3 `
  --output task_bundle

rivermark-task validate --bundle task_bundle
```

The public mission is safe for a method to read. The private target manifest and N0-N5 loss sets are evaluator-only.

The default `ReceiptBuilder` accepts only evaluator-produced perception
snapshots. Direct target-ID injection is available only behind an explicit
test-only flag and cannot be used accidentally by a native runner.

The Isaac-only native geometry scanner is a separate, non-admission step. It
validates the small project-owned adapter contract, selectively composes only
the static City-Lite and SAR-obstacle prims, reads USD mesh/cube prims, and
writes diagnostics under this repository's ignored `debug/native_runs` tree:

```powershell
$isaacPython = "$env:USERPROFILE\anaconda3\envs\env_isaaclab\python.exe"
& $isaacPython tools/native_geometry_scan.py `
  --scene-contract examples\citylite_native_adapter_v1.json `
  --output debug\native_runs\geometry\geometry_scan.json `
  --voxel-resolution-m 0.75 --headless
```

A completed project-owned scan is evidence for native geometry and candidate
N0 support domains only;
raycast/depth ViewPose convergence, N2, and physical N3-N5 are still required
before training, ranking, or formal benchmark admission.

The current adapter v4 contract explicitly neutralizes only the approved
`CityTaskObstacles` material root and repairs missing static-local Looks without
importing old Mission, route, or target prims. The latest non-formal scan records
8 policy-neutralized Gprims, 2 repaired local Looks, and 0 unexpected or
unresolved bindings; its saved log has no material-scope warning. This closes a
composition-material subgate, not the complete indirect-asset, SAR-overlay, N1,
or benchmark-admission gates.

For the next diagnostic layer, `tools/native_n1_sweep.py` consumes one already
frozen private N0 manifest, samples a bounded public 3-D flight-volume lattice at
coarse/medium/fine spacing, and records PhysX raycasts plus bounded rendered
depth/semantic checks. The command remains explicitly non-admitted:

```powershell
& $isaacPython tools/native_n1_sweep.py `
  --geometry debug\native_runs\geometry\geometry_scan.json `
  --scene-contract examples\citylite_native_adapter_v1.json `
  --manifest debug\native_runs\manifest\private_manifest.json `
  --output debug\native_runs\n1\n1_sweep.json `
  --position-steps-m 16 8 4 --vertical-intervals 2 4 8 `
  --max-render-checks 4096 `
  --yaw-step-deg 45 --headless
```

The native diagnostic defaults to the frozen `60x45` degree camera and a
`96x69` render aspect. An explicitly supplied vertical FOV must match that
pinhole-camera aspect relation within `0.5` degrees; inconsistent pairs are
rejected before Isaac Kit starts. This prevents the public FOV filter from
disagreeing with the rendered camera calibration.

The diagnostic uses USD camera pose closure as the render-facing source of
truth, retains any stale Fabric pose as a separate field, and accepts a
semantic pixel only when renderer metadata binds both the `search_target`
class and the current evaluator-private target instance ID.
Yaw is sampled from a target-independent public ViewPose grid and targets are
admitted only when they fall inside that fixed yaw/pitch FOV; the tool does not
turn the camera toward each target. Render rows explicitly separate complete,
rejected, and not-yet-rendered candidates.
The v3 sampler includes both ends of every flight-volume axis and independently
refines horizontal spacing (`16/8/4 m`) and vertical intervals (`2/4/8`). This
matters for City-Lite's `8.9..15.0 m` vertical interval: a previous 6 m step
sampled only `8.9/14.9/15.0 m` and omitted interior decision-relevant heights.
The old non-nested `12/6/4 m` and `12/8/4 m` artifacts therefore remain root-
cause diagnostics, not convergence evidence. V3 also hashes every
target-independent position/yaw ViewPose set, uses target-free ViewPose IDs,
and refuses native collection from an uncommitted or dirty source tree.
The v1-v14 files produced through another repository and stored in
`E:\rivermark-runs` are explicitly excluded from this project's authority,
admission, and paper evidence. They may only explain historical failure modes.
The corrected project-owned adapter has produced a non-admitted geometry scan
and a bounded, non-admitted N1 diagnostic. They do not establish converged N1,
N2, native execution, N5 confirmation, or any QD/RL result. The live status is recorded in
[`ship-log.md`](ship-log.md) and [`docs/LIVING_IMPLEMENTATION_PLAN.md`](docs/LIVING_IMPLEMENTATION_PLAN.md).

The N1 diagnostic currently spawns conservative AABB collision proxies for its
coarse PhysX filter. It reports that fact and must not be cited as native city
collision evidence. `tools/native_collision_audit.py` is the proxy-free audit;
formal N1 remains blocked until imported facade collision support is resolved.

The proxy-free audit subsequently confirmed that the nine selected imported
facade prims had no collision-enabled source or ancestor. The project SAR
overlay now lists those exact existing Cube/Mesh paths and applies static
collision to the real geometry during composition. Because the list is bound
into the scene-content hash, every pre-repair geometry scan and target manifest
is automatically stale; no prior N1 result is promoted across that boundary.

To inspect a completed diagnostic without accidentally minting an N1 receipt,
use the separate evaluator command with the same frozen native scan and private
manifest. The manifest path below is a local placeholder; private manifests
are never committed:

```powershell
& $isaacPython tools/native_n0_n1.py evaluate `
  --geometry debug\native_runs\geometry\geometry_scan.json `
  --manifest debug\native_runs\n1\private_manifest.json `
  --observations debug\native_runs\n1\n1_sweep.json `
  --output debug\native_runs\n1\n1_diagnostic_report.json
```

The report keeps raycast candidates, rendered positives, rejected checks, and
unchecked candidates separate. The strict `validate` subcommand rejects both
historical v2 and current v3 diagnostics until position/yaw convergence is
shown for each fixed Episode camera-pitch configuration and rendered
surface/occlusion evidence is complete.

## Repository Layout

```text
src/md_qd_swarm/contracts.py     Scenario, episode, and independent method contracts
src/md_qd_swarm/citylite_adapter.py  Project-owned native City-Lite boundary
src/md_qd_swarm/scene/          Public SAR scene/support catalogue validation
src/md_qd_swarm/taskgen/        Method-independent 3D target generation and audits
src/md_qd_swarm/oracle/         Evaluator-only reachability evidence and non-formal proxy
src/md_qd_swarm/method/         Contextual online QD+RL core
src/md_qd_swarm/runtime/        Method-bound tokens, private receipts, safe outcomes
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
