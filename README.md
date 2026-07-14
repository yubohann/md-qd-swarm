# CityLite Swarm QD

Private, publication-oriented Isaac Lab research code for task-specific
City-Lite multi-UAV search, diverse route-candidate generation, paired return
supervision, and quality-diversity learning.

## Scope

The active environment is `RIVERMARK_CITY_LITE_v1`, a task-specific derivative
of NVIDIA's Rivermark City scene for an eight-UAV, 32-target urban search task.
The repository does not claim results on the complete official Rivermark City.

City-Lite retains roads, buildings, parking structures, curbs, and core
collision geometry. Foliage, grass, decorative street assets, and named clutter
that do not participate in the task contract are explicitly removed. Official
NVIDIA assets, checkpoints, generated USD files, experiment logs, and datasets
are intentionally not committed.

## Current Gate

The corrected local build revision `v1_r2` passes the final-location static
composition gate:

- 20,316 active prims;
- 276 used layers;
- zero unresolved active references;
- 184 clean retained structural instances;
- zero stale `.staging-*` arcs.

The City-Lite dispatch CPU smoke passes 21 checks. Runtime collision,
LiDAR/visibility, target legality, route execution, safety, runtime stability,
paired opportunity headroom, collection, and C3 training are not yet admitted.

## Repository Layout

```text
method/t32_qd_rl/                 Core candidate, return, route, and QD contracts
scripts/derive_t32_*.py           City-Lite derivation and final-location validation
scripts/build_t32_city_lite_*.py  Fail-closed paired-dispatch construction
scripts/run_t32_c3_*.py           Candidate discovery and forced-return labeling
isaaclab_high_fidelity_scenes/    Versioned keep/remove inventory only
T32_SPLIT_PLANS_2026-07-07/       Active publication and execution boundaries
```

## Local Requirements

- Windows with Git and PowerShell
- Isaac Sim 5.1 / Isaac Lab environment
- Python 3.11 used by the local Isaac Lab environment
- A locally installed official Rivermark asset package
- An explicit short source alias to avoid Windows path-length failures

No official asset path is inferred. The derivation command requires the source
USD, short alias, task USD, inventory, and a new output directory explicitly.

## CPU Verification

After producing a local City-Lite artifact, validate its immutable contract:

```powershell
python scripts/derive_t32_rivermark_city_lite.py validate `
  --contract <city-lite-output>/rivermark_city_lite_scene_contract_v1.json
```

Run the fail-closed pipeline smoke with a new output path:

```powershell
python scripts/smoke_t32_city_lite_pipeline.py `
  --output debug/city_lite_pipeline_cpu_smoke_local.json
```

Neither command authorizes or starts a C3 rollout. The derivation/validation
path uses CPU/OpenUSD only and does not start `SimulationApp`.

## Execution Rules

1. Generate commands from current parsers and explicit machine inputs.
2. Never load R13/R14 or old collection dispatch schemas through the current loader.
3. Use one fresh paired job, one Isaac process, and `retry=0` at the first gate.
4. Evaluate default, diffusion opportunity, descriptor opportunity, and F9 from independent episode starts.
5. If either opportunity fails to beat the same-contract default, stop before G1, collection, or training.
6. Change one evidenced mechanism at a time; never lower thresholds or inspect validation/blind data.

## Data Policy

This private repository tracks source code, compact contracts, active plans,
and small audit receipts. It excludes official NVIDIA assets, model weights,
large datasets, runtime logs, screenshots, videos, caches, environments,
third-party checkouts, and historical experiment directories.
