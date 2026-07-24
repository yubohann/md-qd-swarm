# Literature Review and Three-Dimensional Search Decision

Date: 2026-07-24

This review was performed after the benchmark-independence audit. The local
corpus is outside this repository at
`C:\Users\Administrator\mdqd_literature_20260724`. For every entry below, the
PDF and the available arXiv source archive were downloaded. The TeX source was
extracted and read section by section, then checked against the PDF metadata.
The corpus includes 11 papers and their source trees; it does not turn an
arXiv preprint into a peer-reviewed result.

## Evidence status

| Paper | Status | What it actually establishes | Boundary relevant to this project |
| --- | --- | --- | --- |
| Latif and Parasuraman, "Communication-Efficient Multi-Robot Exploration Using Coverage-Biased Distributed Q-Learning," RA-L 2024, DOI `10.1109/LRA.2024.3358095` | peer-reviewed | Selective Q-value/frontier sharing can reduce communication and computation in 2-D occupancy-grid exploration. | Three/six robots, Gazebo indoor maps, full Wi-Fi assumptions in the reported setup; intermittent harsh wireless is listed as future work. Coverage is not semantic target confirmation. |
| Chen et al., "Communication-Constrained Multi-Robot Exploration with Intermittent Rendezvous," IROS 2024, DOI `10.1109/IROS58592.2024.10802343` | peer-reviewed | A DEC-POMDP plus rendezvous scheduling models opportunistic map exchange under communication constraints. | The rendezvous schedule, waiting/connectivity and completion time must be explicit; a categorical communication label is insufficient. |
| Sun et al., "Safe Multi-Robot Exploration using Symbolic Control," ICRA 2024, DOI `10.1109/ICRA57147.2024.10610520` | peer-reviewed | Symbolic distance-function controllers can enforce obstacle and inter-robot safety. | Safety must be a checkable constraint and metric, not only a receipt field. |
| Tang and Ma, "Multi-Robot Connected Fermat Spiral Coverage," ICAPS 2024, DOI `10.1609/ICAPS.V34I1.31520` | peer-reviewed | Smooth connected 2-D coverage paths optimize makespan, curvature and overlap in polygonal workspaces. | This is a target-free 2-D coverage baseline, not a 3-D camera/FOV or semantic-search baseline. |
| Tang and Ma, "Large-Scale Multi-Robot Coverage Path Planning via Local Search," AAAI 2024, DOI `10.1609/AAAI.V38I16.29707` | peer-reviewed | Graph local search scales 2-D multi-robot coverage to very large grids. | Its coverage percentage cannot be compared directly with N5 confirmed targets. |
| Kim et al., "TaskExp: Enhancing Generalization of Multi-Robot Exploration with Multi-Task Pre-Training," ICRA 2025, DOI `10.1109/ICRA55743.2025.11128456` | peer-reviewed | Decision imitation, map prediction and location estimation reduce overfitting to maps and fixed starts. | Held-out maps alone are not enough; starts, fleet, sensors and task factors must also be held out. |
| Li et al., "A Multi-Robot Exploration Planner for Space Applications," RA-L 2025, DOI `10.1109/LRA.2025.3532158` | peer-reviewed | A local grid/graph plus a global sparse graph supports hierarchical planning and periodic synchronization. | We need map/pose consistency and synchronization metrics in addition to route length. |
| Tang et al., "Heterogeneous Multi-Robot Graph Coverage with Proximity and Movement Constraints," AAAI 2025, DOI `10.1609/AAAI.V39I14.33605` | peer-reviewed | Heterogeneous capability, proximity and movement constraints can be represented formally. | A homogeneous CF2X-only claim is too narrow for search-and-rescue; heterogeneous capability is a required extension. |
| Bai et al., "Realm: Real-Time Line-of-Sight Maintenance in Multi-Robot Navigation with Unknown Obstacles," ICRA 2025, arXiv:2502.15162 | peer-reviewed | Point-cloud visibility, a time-varying connectivity graph and its Fiedler eigenvalue can enforce continuous line-of-sight connectivity in unknown environments. | Gazebo uses 2-D 360-degree LiDAR; the Tello demonstration uses simulated 2-D laser. It supports an LoS/connectivity baseline, not camera-based target confirmation. |
| Kim et al., "MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View multi-robot Exploration in Large-scale environments," arXiv:2502.20217 | preprint | Graph-attention MARL with information-driven waypoint-heading pruning improves 2-D constrained-FOV exploration. | It assumes perfect communication/shared map, 2-D occupancy and a fixed start region; the paper explicitly leaves full 3-D for future work. Use as a 2-D method baseline, not as 3-D evidence. |
| Kim et al., "SEAMLiS: Visibility-Aware Safety for Perception-Limited Multi-Robot Exploration," arXiv:2607.09959 | preprint | A gatekeeper plus CBF execution layer preserves braking-distance visibility under finite FOV and limited communication. | The benchmark is planar; Crazyflie hardware uses fixed `z=1 m` and geometrically modeled sensing from Vicon rather than onboard camera evidence. It motivates a separate safety layer, not N5 semantic search. |
| Nguyen et al., "A Hierarchical Region-Based Approach for Efficient Multi-Robot Exploration," arXiv:2503.12876 | preprint | Region graphs and asynchronous center/client replanning preserve region-level unknown-space structure. | The evaluation is 2-D with perfect communication; region-level allocation is structural inspiration, not a 3-D result. |
| "Multi-Robot System for Cooperative Exploration in Unknown Environments: A Survey," arXiv:2503.07278 | survey/preprint | The stack separates mapping/localization, target generation, allocation, motion and communication; stale/conflicting maps degrade planning. | The benchmark needs layer-specific metrics and should not collapse all failure into final target count. |
| "Enhancing Multi-Robot Exploration Using Probabilistic Frontier Prioritization with Dirichlet Process Gaussian Mixtures," arXiv:2604.03042 | accepted RA-L preprint | Probabilistic frontier priorities improve 2-D exploration across clutter, team size and communication settings, with a dual-drone demonstration. | It is frontier information gain, not hidden-object semantic confirmation; uncertainty must be measured rather than inferred from geometry. |
| "PRoID: Predicted Rate of Information Delivery in Multi-Robot Exploration and Relaying," arXiv:2604.10433 | preprint | Explore-versus-relay decisions and failure-aware predicted information delivery matter under mission time limits. | Return, relay, base-station delivery and failure accounting should be optional benchmark factors. |
| "COMRES-VLM: Coordinated Multi-Robot Exploration and Search using Vision Language Models," arXiv:2509.26324 | preprint | A centralized VLM can assign high-level waypoints from 2-D topological/semantic inputs and language priors. | It uses 2-D grids, six robots at most and simulated object search; VLM is an ablation after geometric and physical bottlenecks are measured, not a replacement for the benchmark. |

## GitHub implementations inspected

The repositories were cloned outside the project and pinned to the following
commits. Their READMEs and relevant source/configuration files were inspected.

| Repository | Commit | Finding |
| --- | --- | --- |
| `reso1/MCFS` | `6d46424156bf90169c5ad0eeea07ac3106e0c90b` | ICAPS 2024 connected Fermat-spiral 2-D coverage implementation. |
| `reso1/LS-MCPP` | `bb06f1d0121c745ad1fd31dca5bf62e443b2826d` | AAAI 2024 graph/grid 2-D coverage implementation. |
| `herolab-uga/cqlite` | `8423b0563215bc29e3ccf6bad17d5ad2b3732f3d` | ROS occupancy-grid/frontier pipeline; map merging and communication topics are explicit, but no 3-D camera contract. |
| `DuangZhu/TaskExp` | `3e7198d8ac3547939ed1951ce81e8cf4560e9965` | Multi-task pretraining workflow and held-out map evaluation support the generalization split. |
| `tkkim-robot/seamlis` | `ed9a280027e26866bf49541322e47f0dad58cafb` | Runtime safety gatekeeper/CBF implementation and benchmark scripts; planar sensing and unknown-obstacle safety are explicit. |
| `marmotlab/MARVEL` | `318c2a6016d0f2d1dbb0dd08b3f8f8224b361e4c` | Code confirms 2-D map sensing, fixed drone height and discrete waypoint-heading candidates despite horizontal/vertical FOV parameters. |
| `bairuofei/LoS_constrained_navigation` | `cc67f16a5f6de093722cd919e20b6b0a9fe564ec` | ICRA 2025 Realm implementation; communication-radius and LoS connectivity constraints are explicit. |

## Tests run before and after the review

The first test exposed a tooling problem: the default `python` is the Inkscape
interpreter and has no pytest. The project was then tested with
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe` (Python 3.11):

```text
python -m pytest -q             10 passed
python tools/check_repository.py REPOSITORY CHECK PASSED (21 Python files)
```

The CLI test used a fixture-only, method-independent task with 32 targets,
the implemented homogeneous CF2X profile, 90/60 degree camera FOV, delayed communication,
256 kb/s bandwidth, 400 ms latency, 15% packet loss and 30 m radio range. The
bundle built and validated with one identical task hash. A separate deterministic
test generated the same manifest twice, found all four altitude bands, checked
clearance and valid 3-D witnesses, changed density, and inspected
`generate_targets(task, catalogue)` to confirm there is no route input surface.

These are CPU contract tests, not native Isaac episodes. No N3-N5 paper result
is claimed by them.

## Three-dimensional search audit

The reconstruction is directionally correct but the original plan was not yet
scientifically sufficient:

1. **Visibility was too weak.** Distance plus altitude-band equality is not a
   camera model. The CPU contract now checks horizontal and vertical FOV,
   camera pitch, range and conservative support-cylinder line of sight. Native
   Isaac must replace this with rendered depth/raycast convergence tests.
2. **The single-route condition was not enforced.** Taking a union of several
   candidate route opportunities creates an impossible episode. N3 now rejects
   more than one route object; the native route record must contain all agent
   chains and their heading commands.
3. **N2 is only an upper-bound scaffold.** The current greedy distance oracle is
   not an optimal multi-agent time-dependent planner and does not model collision,
   communication, acceleration or return-to-base. It cannot be reported as an
   ideal optimum until an exact or bounded oracle is implemented.
4. **Communication was a label, not a condition.** TaskSpec now hashes bandwidth,
   latency, packet loss and range. Receipts additionally record bytes, latency,
   loss, map staleness and connectivity edges. Rendezvous/relay scheduling and
   packet traces remain native-runtime work.
5. **Safety was under-specified.** The execution contract needs braking-distance
   visibility, unknown-obstacle tests, guard interventions and collision metrics.
   SEAMLiS is the appropriate safety-layer baseline; its planar evidence must not
   be called 3-D semantic confirmation.
6. **A route was not yet a multi-agent action.** Action tokens now carry
   per-agent pose and heading chains, and method selection requires exactly one
   chain per fleet member. Native admission must preserve the full
   selected/admitted/commanded/guarded/applied lineage.
7. **Coverage is not search.** N0-N5 must report map quality, overlap, makespan,
   path/energy, communication resources, safety, semantic precision/recall and
   target deduplication separately. MCFS/LS-MCPP/CQLite are classical coverage or
   mapping baselines only.
8. **The four method arms were not causally distinct.** The former selector
   added an archive-size constant to every candidate and updated value estimates
   even for `R0`, so some nominal ablations had identical behavior. The CPU core
   now gates archive selection/update on `Q1` and value selection/update on `R1`.
   This repairs the experiment contract; it is still a scaffold, not a trained
   paper-grade QD/RL model.
9. **A heterogeneous label is not a heterogeneous fleet.** A temporary
   `heterogeneous` CLI label was removed because it had no per-agent capability
   vector. The current contract honestly supports only homogeneous CF2X. The
   heterogeneous Gate requires explicit per-agent sensing, speed, energy and
   radio capabilities before it can be enabled.

## Revised implementation order

1. Freeze the public City-Lite SAR overlay and replace the CPU cylinder
   approximation with native colliders, no-fly/slow zones, access semantics,
   target classes and a ray/depth-backed ViewPose catalogue.
2. Implement an evaluator-only N2 planner with per-agent trajectories, dynamics,
   communication topology and a documented optimality gap or exact bound.
3. Implement one multi-agent action token with waypoint-heading pairs, region
   subtask IDs, communication/rendezvous events and immutable execution receipts.
4. Add the perception-aware guard/safety baseline and hidden-obstacle trials;
   keep N4 physical frustum entry separate from N5 semantic/depth confirmation.
5. Add region-level asynchronous allocation and heterogeneous fleet profiles.
   Use MCFS, LS-MCPP, CQLite, frontier/DP-GMM, MARVEL-style heading pruning and
   SEAMLiS-style safety as separate baselines, with their dimensional limits
   stated in every table.
6. Build TaskExp-style splits over map, start pose, fleet, sensor, density,
   occlusion, communication and budget. Only then run paired Q1R1/Q1R0/Q0R1/Q0R0
   contextual online QD+RL episodes and archive realized descriptors.
7. Consider COMRES-VLM or another VLM only as a high-level semantic-prior
   ablation after the geometric, communication and execution bottlenecks are
   measured. It is not a substitute for a valid benchmark.

The immediate conclusion is therefore **not** that multi-agent 3-D search is
invalid. The conclusion is that the former version measured a mixture of
coverage opportunity, route-pool union and sensor assumptions. The revised
version can be a valid contextual online QD+RL study only if N1-N5 and resource
conditions are independently instantiated and reported.
