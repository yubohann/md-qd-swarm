# MD-QD Swarm: QD + RL Research Code

Private, publication-oriented research code for the complete MD-QD-Swarm
quality-diversity and reinforcement-learning project. The current GitHub name
is a legacy City-Lite working label; the repository scope is the full QD + RL
stack, including algorithms, environments, baselines, learning components,
experiment builders, evaluation tools, and the City-Lite execution contract.

## Current Paper Mainline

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
algorithms/                        MD-QD-Swarm search implementation
baselines/                         QD and multi-objective comparison methods
configs/                           Versioned algorithm and mission configs
envs/                              Mission contracts and simulator adapters
mdqd/                              Archive, descriptors, operators, and metrics
method/                            QD-RL policies, safety, and T32 contracts
rl/                                RL learner interfaces and implementations
scripts/                           Builders, runners, training, and analysis tools
isaaclab_high_fidelity_scenes/     Versioned City-Lite inventory only
T32_SPLIT_PLANS_2026-07-07/        Active publication and execution boundaries
```

The `scripts/` tree includes historical experiment code for reproducibility.
Historical fixed paths, seed ranges, and dispatch builders are not current
launch authority. New execution commands must be generated from the current
parser and an explicit manifest; do not resume R13/R14 or a full-City dispatch.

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

This private repository tracks the complete self-authored QD + RL Python source,
compact configs and contracts, active plans, and small audit receipts. It
excludes official NVIDIA assets, model weights, generated USD files, large
datasets, runtime logs, screenshots, videos, caches, environments, generated
source bundles, third-party checkouts, and historical experiment directories.
