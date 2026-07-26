# Literature Review and Three-Dimensional Search Decision

Date: 2026-07-24

Incremental review: 2026-07-25. The operational consequences of this evidence
are tracked in [LIVING_IMPLEMENTATION_PLAN.md](LIVING_IMPLEMENTATION_PLAN.md).

This review was performed after the benchmark-independence audit. The local
corpus is outside this repository at
`C:\Users\Administrator\mdqd_literature_20260724`. Full text was lawfully
downloaded and reviewed for 17 entries; available arXiv source archives were
also extracted and checked section by section against the PDF metadata. Three
peer-reviewed entries could not be obtained lawfully and are used only at the
level of DOI metadata and published abstracts. The evidence labels below keep
that distinction explicit and do not turn an arXiv preprint into a
peer-reviewed result.

A 2026-07-25 supplemental audit downloaded and page-marked the full texts of
FlightBench, CARIC, BEHAVIOR-1K and MARVEL into the ignored
`debug/research_2024_2026/literature_github_20260725` evidence cache. It also
fixed the official source revisions listed below. This cache is research
evidence only and is not a project runtime or a source of copied code.

## Evidence status

| Paper | Status | What it actually establishes | Boundary relevant to this project |
| --- | --- | --- | --- |
| Latif and Parasuraman, "Communication-Efficient Multi-Robot Exploration Using Coverage-Biased Distributed Q-Learning," RA-L 2024, DOI `10.1109/LRA.2024.3358095` | peer-reviewed | Selective Q-value/frontier sharing can reduce communication and computation in 2-D occupancy-grid exploration. | Three/six robots, Gazebo indoor maps, full Wi-Fi assumptions in the reported setup; intermittent harsh wireless is listed as future work. Coverage is not semantic target confirmation. |
| Da Silva et al., "Communication-Constrained Multi-Robot Exploration with Intermittent Rendezvous," IROS 2024, DOI `10.1109/IROS58592.2024.10802343` | peer-reviewed | A DEC-POMDP plus rendezvous scheduling models opportunistic map exchange under communication constraints. | The rendezvous schedule, waiting/connectivity and completion time must be explicit; a categorical communication label is insufficient. |
| Sun et al., "Safe Multi-Robot Exploration using Symbolic Control," ICRA 2024, DOI `10.1109/ICRA57147.2024.10610520` | peer-reviewed; abstract/metadata only | The published abstract reports symbolic distance-function controllers for obstacle and inter-robot safety. | This supports making safety a checkable constraint and metric, but no implementation detail or quantitative claim from the unavailable full text is relied upon. |
| Tang and Ma, "Multi-Robot Connected Fermat Spiral Coverage," ICAPS 2024, DOI `10.1609/ICAPS.V34I1.31520` | peer-reviewed | Smooth connected 2-D coverage paths optimize makespan, curvature and overlap in polygonal workspaces. | This is a target-free 2-D coverage baseline, not a 3-D camera/FOV or semantic-search baseline. |
| Tang and Ma, "Large-Scale Multi-Robot Coverage Path Planning via Local Search," AAAI 2024, DOI `10.1609/AAAI.V38I16.29707` | peer-reviewed | Graph local search scales 2-D multi-robot coverage to very large grids. | Its coverage percentage cannot be compared directly with N5 confirmed targets. |
| Kim et al., "TaskExp: Enhancing Generalization of Multi-Robot Exploration with Multi-Task Pre-Training," ICRA 2025, DOI `10.1109/ICRA55743.2025.11128456` | peer-reviewed | Decision imitation, map prediction and location estimation reduce overfitting to maps and fixed starts. | Held-out maps alone are not enough; starts, fleet, sensors and task factors must also be held out. |
| Li et al., "A Multi-Robot Exploration Planner for Space Applications," RA-L 2025, DOI `10.1109/LRA.2025.3532158` | peer-reviewed; abstract/metadata only | The published abstract reports a hierarchical local-grid/global-sparse-graph planner with periodic synchronization for space exploration. | This motivates measuring map/pose consistency and synchronization, but no implementation detail or quantitative claim from the unavailable full text is relied upon. |
| Tang et al., "Heterogeneous Multi-Robot Graph Coverage with Proximity and Movement Constraints," AAAI 2025, DOI `10.1609/AAAI.V39I14.33605` | peer-reviewed | Heterogeneous capability, proximity and movement constraints can be represented formally. | The current core is intentionally homogeneous CF2X; it must not make a general heterogeneous-SAR claim. Heterogeneity is a later extension after the native N0--N5 loop. |
| Yu et al., "FlightBench: Benchmarking Learning-based Methods for Ego-vision-based Quadrotors Navigation," IEEE RA-L 2025, DOI `10.1109/LRA.2025.3573167`, arXiv:2406.05687v3 | peer-reviewed; Crossref metadata, full arXiv text and official code verified | Ten 3-D quadrotor tests across five scenario families use traversability obstruction, view occlusion and angle-over-length to calibrate difficulty. It compares learned, optimization and privileged baselines with success, progress, speed, computation, acceleration, jerk and curvature, each averaged over ten runs. | Reuse geometry-difficulty calibration, latency and all-trial flight-quality reporting. Its success is goal arrival without crash, so it is not N4 or N5 and its GPL-3.0 code is reference-only. |
| Li et al., "BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation," arXiv:2403.09227v1 | full arXiv text and official repository verified; preprint | Formal initial/goal predicates, structure/semantic provenance, randomized instantiation, separate success and efficiency metrics, and categorized sim-real failures make benchmark state and claim boundaries explicit. | Reuse frozen task semantics, provenance, held-out structures and failure taxonomy. It is a single embodied-robot benchmark, not a multi-UAV SAR or N5 rule; its repository has no API-declared license and is reference-only. |
| Cao et al., "Cooperative Aerial Robots Inspection Challenge (CARIC)," IEEE Robotics & Automation Magazine, DOI `10.1109/MRA.2025.3584341`, arXiv:2501.06566v2 (Crossref currently lists publication in June 2026) | peer-reviewed metadata, full arXiv text, official project page and author baseline source verified | Closest external multi-UAV 3-D reference: gimballed cameras, 3-D voxel maps, LoS-gated communication, task allocation, receding-horizon replanning and separate FOV/LoS, blur and resolution visual scoring. | Reuse packet-gated cooperation, ViewPose/surface-work allocation and visual-quality diagnostics. Preserve N5 semantic/depth/multi-frame confirmation; CARIC surface score and five-run maximum ranking are not suitable final SAR statistics. Its GPL-2.0 baseline is reference-only. |
| Bai et al., "Realm: Real-Time Line-of-Sight Maintenance in Multi-Robot Navigation with Unknown Obstacles," ICRA 2025, arXiv:2502.15162 | peer-reviewed | Point-cloud visibility, a time-varying connectivity graph and its Fiedler eigenvalue can enforce continuous line-of-sight connectivity in unknown environments. | Gazebo uses 2-D 360-degree LiDAR; the Tello demonstration uses simulated 2-D laser. It supports an LoS/connectivity baseline, not camera-based target confirmation. |
| Kim et al., "MARVEL: Multi-Agent Reinforcement Learning for constrained field-of-View multi-robot Exploration in Large-scale environments," arXiv:2502.20217 | preprint | Graph-attention MARL with information-driven waypoint-heading pruning improves 2-D constrained-FOV exploration. | It assumes perfect communication/shared map, 2-D occupancy and a fixed start region; the paper explicitly leaves full 3-D for future work. Use as a 2-D method baseline, not as 3-D evidence. |
| Kim et al., "SEAMLiS: Visibility-Aware Safety for Perception-Limited Multi-Robot Exploration," arXiv:2607.09959 | preprint | A gatekeeper plus CBF execution layer preserves braking-distance visibility under finite FOV and limited communication. | The benchmark is planar; Crazyflie hardware uses fixed `z=1 m` and geometrically modeled sensing from Vicon rather than onboard camera evidence. It motivates a separate safety layer, not N5 semantic search. |
| Nguyen et al., "A Hierarchical Region-Based Approach for Efficient Multi-Robot Exploration," arXiv:2503.12876 | preprint | Region graphs and asynchronous center/client replanning preserve region-level unknown-space structure. | The evaluation is 2-D with perfect communication; region-level allocation is structural inspiration, not a 3-D result. |
| "Multi-Robot System for Cooperative Exploration in Unknown Environments: A Survey," arXiv:2503.07278 | survey/preprint | The stack separates mapping/localization, target generation, allocation, motion and communication; stale/conflicting maps degrade planning. | The benchmark needs layer-specific metrics and should not collapse all failure into final target count. |
| Devassy et al., "Enhancing Multi-Robot Exploration Using Probabilistic Frontier Prioritization with Dirichlet Process Gaussian Mixtures," IEEE RA-L 2026, DOI `10.1109/LRA.2026.3703222`, arXiv:2604.03042v2 | peer-reviewed; Crossref publication metadata and full arXiv text verified | Probabilistic frontier priorities improve 2-D exploration across clutter, team size and communication settings, with a dual-drone demonstration. | It is frontier information gain, not hidden-object semantic confirmation; uncertainty must be measured rather than inferred from geometry. |
| "PRoID: Predicted Rate of Information Delivery in Multi-Robot Exploration and Relaying," arXiv:2604.10433 | preprint | Explore-versus-relay decisions and failure-aware predicted information delivery matter under mission time limits. | Return, relay, base-station delivery and failure accounting should be optional benchmark factors. |
| "COMRES-VLM: Coordinated Multi-Robot Exploration and Search using Vision Language Models," arXiv:2509.26324 | preprint | A centralized VLM can assign high-level waypoints from 2-D topological/semantic inputs and language priors. | It uses 2-D grids, six robots at most and simulated object search; VLM is an ablation after geometric and physical bottlenecks are measured, not a replacement for the benchmark. |
| Grillotti et al., "Quality-Diversity Actor-Critic: Learning High-Performing and Diverse Behaviors via Value and Successor Features Critics," ICML 2024, arXiv:2403.09930 | peer-reviewed (ICML 2024) | QDAC uses a task-provided feature/skill descriptor, successor-features critic, value critic and adaptive Lagrange constraint to learn high-return, diverse policies; it reports few-shot adaptation to perturbed dynamics. | It is single-agent continuous control with no 3-D camera, communication or semantic target confirmation. We borrow the explicit descriptor/quality separation and constrained update, not its locomotion result. |
| Wang et al., "Quality-Diversity with Limited Resources," arXiv:2406.03731 | preprint | RefQD shares a representation across archive decision parts and uses periodic re-evaluation, a deep decision archive, top-k re-evaluation and representation learning-rate decay to limit memory/GPU cost and reduce archive mismatch. | Our online archive needs immutable representation/version IDs, re-evaluation receipts and resource metrics; an old descriptor or fitness record cannot silently survive a changed policy representation. |
| Han et al., "Collaborative Task Allocation and Optimization Solution for Unmanned Aerial Vehicles in Search and Rescue," *Drones* 2024, 8:138, DOI `10.3390/drones8040138` | peer-reviewed | The paper formulates a homogeneous multi-UAV rescue mission as a routing problem with time windows, load capacity, flight range and return-to-base constraints, and compares a PSO/GWO hybrid against PSO and GWO. Its target locations and demands are known before planning. | This is a useful allocation/capacity baseline, not a search benchmark: it assumes fixed inter-target paths, static known targets, constant speed, no communication failure, no camera FOV, and no semantic/depth confirmation. We must not count a visited task point as an observed victim. |
| Tan et al., "4CNet: A Diffusion Approach to Map Prediction for Decentralized Multi-Robot Exploration," arXiv:2402.17904 (later IEEE T-RO version) | preprint | 4CNet conditions a consistency-model map predictor on partial maps and nearby robots' communicated trajectories, and trains a confidence map to steer exploration toward uncertain regions. The experiments vary 2--6 robots, energy budgets and communication success probability, with 2-D heightmaps and hardware demonstrations. | The contribution belongs in the public belief/context layer: record communication success, trajectory staleness, prediction confidence and prediction error. It is not a 3-D UAV/camera or object-recognition result; trajectories are aggregated into a 2-D binary image, so N4 frustum entry and N5 semantic confirmation remain independent. |
| "Sharing three-dimensional occupancy grid maps to support multi-UAVs cooperative navigation systems," *Journal of Field Robotics* 2024, DOI `10.1002/rob.22333` | peer-reviewed; abstract/metadata only | The abstract/metadata describe sharing 3-D occupancy-grid maps to support cooperative multi-UAV navigation. | The result supports treating map-version consistency and 3-D map exchange as explicit benchmark state. The publisher copy returned 403 during this audit, so no full-text implementation or quantitative claim is used. |

## Experiment-design audit

The following details were checked in the local full text/source, not inferred
from abstracts. They are the concrete experimental-design precedents used by
the living plan.

| Work | Experimental unit and scale | Comparisons and metrics | Consequence for MD-QD-Swarm | Claim boundary |
| --- | --- | --- | --- | --- |
| QDAC, ICML 2024 | Walker, Ant and Humanoid tasks with four task-feature/descriptor families; 10 random seeds; distance and return for each requested skill estimated with 10 rollouts | QD evolutionary, QD-RL and ablation baselines; interquartile mean and estimated 95% confidence intervals; descriptor error and return are separate | Report descriptor/opportunity attainment separately from quality; make Q1R1/Q1R0/Q0R1/Q0R0 behaviorally distinct; use robust episode-level summaries and intervals | Single-agent Brax locomotion provides no evidence for multi-robot communication, 3-D camera execution or semantic N5 |
| Communication-Constrained MRE, IROS 2024 | 20 city maps; four robots; 10 runs per condition; random clustered starts; 50,000 steps; five-cell observation and four-cell communication diameter | Base-station and one/two-relay baselines; completion time, area/time, distance, reward, standard deviation/IQR; separate two-run Gazebo proof-of-concept | Freeze map/start/communication/trial pairing; report waiting, rendezvous, map exchange and completion time separately; do not use proof-of-concept runs as the statistical main result | Planar grid exploration and map coverage are not 3-D hidden-target confirmation |
| Probabilistic Frontier Prioritization, RA-L 2026 | Four `50 m x 50 m x 2 m` forests; clutter `0.10/0.15/0.20 trees/m^2` plus mixed; fleets `1/3/4/6/8/10`; 10 runs per condition; communication `10/20/30 m` | FAME, FroShe and RACER plus hard/soft clustering; exploration time, path overlap, total distance and computational load; dual-drone `18 m x 36 m x 3 m` real test repeated three times with 95% coverage threshold | Pre-register fleet x clutter and fleet x communication interactions; measure redundancy, saturation and compute, not only speed | Coverage and three real runs establish feasibility, not hidden-object N5 or strong hardware statistics |
| SEAMLiS, 2026 preprint | `1/2/3` robots; 100 randomized environments per setting; 10-15 known and 5-25 hidden obstacles; methods within a trial share obstacles and initial states | Four attitude policies and two allocators; success, collision, unknown-overlap violation and successful-only time; representative Isaac and Crazyflie demonstrations | Pair safety trials on identical hidden obstacles/starts; retain distinct failure types; show successful-only timing beside all-trial failure rates | The hardware fixes `z=1 m` and models finite FOV geometrically from Vicon; it is not onboard-camera 3-D N5 evidence |
| PRoID, 2026 preprint | KTH floor-plan train/test split; five test maps x five starts = 25 configurations per fleet; `2/3/4/5` robots; horizon 1000; communication range 10 m | Two failure settings; periodic relay at `100/200/300` and final-only baselines; trajectory sharing, handoff and threshold ablations; final coverage delivered to base station | Separate target scenario, start, fleet and failure factors; record discovered, buffered, relayed and delivered information as distinct states | The domain is 2-D occupancy information delivery, not semantic target confirmation |
| FlightBench, RA-L 2025 | Five scenario families and ten 3-D start-to-goal tests; three independent task-difficulty measures; each metric averaged over ten runs; calibrated dynamics, depth camera and ROS latency | Three optimization, three learning and two privileged baselines; arrival success, progress after collision, speed, compute, acceleration, jerk and curvature; latency and real-world/HITL analyses | Calibrate obstacle clearance, view occlusion and turn demand before comparing methods; report partial progress and dynamics when success is low; randomize measured latency during RL training | Single-agent navigation success is not target visibility or semantic confirmation; difficulty metrics need independent City-Lite validation |
| CARIC, RA Magazine 2025 | Three genuinely 3-D inspection scenarios with `1/2` explorer and `2/3` photographer roles, hidden runtime work regions, LoS-only communication and strict `240/600 s` budgets | FOV/LoS, motion-blur and image-resolution score; task allocation, 3-D voxel mapping, surface ViewPose planning and receding-horizon execution; competition used maximum of five runs | Allocate by realised ViewPose/surface workload instead of box volume; require packet-linked map handoff, role-exclusive work and replanning; include gimbal pose and image quality in execution receipts | Surface interest points are not hidden SAR identities; discard max-of-five ranking and collision-based score deletion in favor of all paired episodes |
| BEHAVIOR-1K, 2024 preprint | 1,000 predicate-defined activities, 50 diverse scenes and over 9,000 annotated objects; randomized scene instantiation; three example RL tasks plus sim-real failure study | Task success and efficiency are separate; distance, time and disarrangement accompany categorized planning, grasping, perception and policy failures | Treat ScenarioSpec/target provenance as semantic task data; freeze held-out structures and record every physical/perception failure rather than one aggregate N5 | Single mobile manipulation and household activities provide benchmark-governance evidence, not aerial collaboration evidence |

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
| `adaptive-intelligent-robotics/QDAC` | `91bee025c23da6bd8598d05adc23bc2b7efd1c39` | Code exposes task feature functions, skill-conditioned actor, value/successor-feature critics, Lagrange update and QD metrics; its environments are Brax locomotion, not multi-UAV SAR. |
| `lamda-bbo/RefQD` | `f40929ba64931a846c26852d05223e08c4d9553d` | Code implements shared representation, deep decision archive and periodic/top-k re-evaluation on QDax/Atari; it does not provide an Isaac or 3-D search runtime. |
| `thu-uav/FlightBench` | `af88801836c4a21c3e80f8a3e2182961afcb73a1` | Official 3-D quadrotor navigation benchmark. Its GPL-3.0 license prevents direct source reuse here; only its published difficulty/metric design is reused. |
| `ntu-aris/caric_baseline` | `4fcf27914731e30abc03c8a0dc5778a0fd949033` | Author-linked CARIC baseline confirmed from the official project page. It is GPL-2.0 and task-specific, so it is evidence for allocation/replanning interfaces, not code to copy. |
| `StanfordVL/BEHAVIOR-1K` | `3602f5130e41db2f1c20b2272cea1989f7fb9a6e` | Official benchmark repository; API metadata declares no license, so it is documentation/experiment-design evidence only. |

Paper-specific GitHub searches for the Han *Drones* paper and the 4CNet
preprint did not yield an author-linked, reproducible repository that could be
verified against the paper metadata. They are therefore represented by their
lawfully downloaded PDFs and not by an unpinned third-party implementation.

## Incremental evidence audit on 2026-07-25

Crossref DOI lookups verified the formal metadata of SPACE (IEEE RA-L 2025,
DOI `10.1109/LRA.2025.3627118`), the cellular-enabled SAR planning paper
(ICRA 2024, DOI `10.1109/ICRA57147.2024.10611179`), the multi-UAV SAR task
allocation review (2024, DOI `10.3390/jsan13050047`), and communication-
restricted frontier rendezvous (IROS 2024, DOI
`10.1109/IROS58592.2024.10802343`). These records support 3-D mapping,
explicit network conditions, allocation baselines, and rendezvous experiments;
none establishes semantic N5 confirmation.

The author repository `herolab-uga/SPACE-MAP` was verified at commit
`a96cd9e42eae23f6956e05edb3d2e4614edffeea`. Its README exposes RTAB-Map,
Kimera-Multi, RGB-D synchronization, dynamic-robot filtering, spatial map
merging and 3-D/2-D frontiers. It is therefore a mapping/coverage reference,
not a drop-in aerial SAR or semantic-search baseline. The communication
sandbox is now `multirobotplayground/Noetic-Multi-Robot-Sandbox` and was
verified at commit `50e0d2079ca2abc56f8cea64932e0eb61f52b269`; its README marks
the Noetic repository as a legacy sandbox and recommends the ROS 2 successor.
Use it as a reproducibility reference for rendezvous experiments, not as a
maintained runtime dependency.

The Cooperative Aerial Robot Inspection Challenge record was subsequently
verified beyond its arXiv version: its IEEE Robotics & Automation Magazine DOI
is `10.1109/MRA.2025.3584341`; the official project page identifies
`ntu-aris/caric_baseline` as its baseline repository, fixed in the local
evidence cache at `4fcf27914731e30abc03c8a0dc5778a0fd949033`. The source is
GPL-2.0 and is therefore not copied into this repository. It supplies evidence
for 3-D ViewPose allocation, LoS-gated communication and visual-quality
diagnostics only.
OpenAlex broad searches were high-noise (3,144, 745, and 11,021 results for
the three recorded query families); only manually verified records were added.
Semantic Scholar returned HTTP 429 in the earlier incremental audit and was
recorded rather than silently treated as an empty result. On 2026-07-25 an
arXiv `id_list` retry succeeded for `2604.03042v2`, `2604.10433v1` and
`2607.09959v1`; Crossref exact DOI queries confirmed
`10.1109/LRA.2026.3703222` and `10.1109/IROS58592.2024.10802343`.

Exact online verification endpoints used on 2026-07-25 were Crossref
`/works/10.1109%2FLRA.2026.3703222`, Crossref
`/works/10.1109%2FIROS58592.2024.10802343`, and arXiv
`/api/query?id_list=2604.03042,2604.10433,2607.09959&max_results=3`.

## Incremental search on 2026-07-26: visual limitation and 3-D mapping

The OpenAlex query `multi-robot 3D exploration` (publication dates
2024-01-01 through 2026-12-31) returned a high-noise set; the manually
relevant record was “Cooperative 3D Exploration and Mapping using Distributed
Multi-Robot Teams,” ICARSC 2024, DOI `10.1109/icarsc61747.2024.10535925`.
It supports distributed map fusion and cooperative 3-D exploration as a
comparison family, but its metadata did not expose a verified open full text
or a native semantic-search protocol. Semantic Scholar returned HTTP 429 for
the corresponding query, and arXiv returned zero results for the exact quoted
`multi-robot` plus `3D exploration` query; neither response is treated as a
negative literature result.

The public GitHub API search identified three useful implementation references:

| Repository | Evidence read | Boundary for this project |
|---|---|---|
| `herolab-uga/SPACE-MAP` at `a96cd9e42eae23f6956e05edb3d2e4614edffeea` | ROS RTAB-Map/Kimera RGB-D synchronization, spatial map merging, dynamic-robot filtering, and separate 3-D/2-D frontier topics | Mapping and frontier-belief design only; ground robots and no N4/N5 semantic SAR contract |
| `luigifreda/3dmr` | GitHub metadata/README description: 3-D multi-robot exploration, patrolling and navigation | Relevant benchmark vocabulary; shallow clone failed with a network reset, so no source claim or code reuse |
| `LTU-RAI/FRAME` | GitHub metadata/README description: robust autonomous 3-D point-cloud map merging for egocentric multi-robot exploration | Map-merging reference only; shallow clone failed due transient GitHub connection failure |

The resulting design choice is conservative: use measured RGB/depth/semantic
receipts and public map/communication context as the visual-limited benchmark
core. FOV, range, occlusion and confirmation frames are already contract
factors. Clear/haze/smoke should become an additional factor only after a
native renderer extension records its profile, attenuation, seed and raw
frames; unstructured post-hoc noise would not be acceptable evidence.
An OpenAlex full-text search for `multi robot exploration`, filtered to
2024-01-01 through 2026-07-25 and sorted by citation count, returned 85,361
records whose top results were mostly unrelated LLM/health papers. That raw
result is evidence that broad hit counts must not be treated as a screened
robotics corpus; only exact-title/DOI records and read full text inform the plan.

## Tests run before and after the review

The first test exposed a tooling problem: the default `python` is the Inkscape
interpreter and has no pytest. The project was then tested with
`C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe` (Python 3.11):

```text
python -m pytest -q             11 passed
python tools/check_repository.py REPOSITORY CHECK PASSED (21 Python files)
python -m ruff check .          All checks passed
python -m build                 sdist and wheel built successfully
```

This was the pre-adversarial baseline. Its CLI test used a fixture-only task with 32 targets,
the implemented homogeneous CF2X profile, 90/60 degree camera FOV, delayed communication,
256 kb/s bandwidth, 400 ms latency, 15% packet loss and 30 m radio range. The
bundle built and validated with one identical legacy task hash. A separate deterministic
test generated the same manifest twice, found all four altitude bands, checked
clearance and valid 3-D witnesses, changed density, and inspected
`generate_targets(scenario, catalogue)` to confirm there is no direct route input surface.

These are CPU contract tests, not native Isaac episodes. No N3-N5 paper result
is claimed by them. The legacy 81-case density/sensor sweep is retained only as
historical evidence; it was superseded by the taskgen-3 matrix over target
count, spatial pattern, and geometric occlusion. The historical taskgen-3
matrix is 54/54 and its representative 32-target task hash was
`41d93f66e53e4d000c32891b612bb50219461153b67acd91257931508461b778`.
Those green checks did not cover identity or evidence-boundary falsifiers and
the legacy hash is retired. The 2026-07-25 contract audit now has 81 adversarial/unit
pytest cases and a historical 54-case generation-capacity matrix under separate ScenarioSpec,
EpisodeSpec and MethodSpec identities; these remain CPU checks, not paper results.

## Search and evidence audit

The online search was run on 2026-07-24 against OpenAlex works search,
Semantic Scholar paper search, Crossref works/DOI lookup, Unpaywall DOI lookup,
and the arXiv Atom API. Queries covered `multi robot exploration 3D search
rescue`, `multi-UAV semantic object search`, `communication constrained
multi-robot exploration field of view`, `quality diversity reinforcement
learning robotics`, `contextual quality diversity`, and `online quality
diversity reinforcement learning`, filtered to 2024-01-01 through 2026-07-24.
OpenAlex returned 3,144 broad matches for the first query, 353 for
communication-constrained exploration, and zero exact matches for the quoted
phrase `contextual quality diversity` plus robotics. The exact QD-RL search
found QDAC (arXiv:2403.09930) and RefQD (arXiv:2406.03731); Crossref verified
the journal/conference DOI records in the table, while the arXiv Atom records
verified the two QD preprints and their versions.
The corpus contains the lawful PDFs and pinned GitHub snapshots listed above;
the three metadata-only records are intentionally not described as fully read.
GitHub repository and code searches for `4CNet`, `multi-UAV SAR task
allocation`, and the corresponding paper titles were also attempted on
2026-07-24; no author-linked repository was verified for those two additions.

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
3. **N2 is only a non-formal capacity proxy.** The current greedy distance routine is
   not an optimal multi-agent time-dependent planner and does not model collision,
   communication, acceleration or return-to-base. It cannot be reported as an
   upper bound, lower bound, or ideal optimum until an exact or bounded oracle
   is implemented.
4. **Communication was a label, not a condition.** EpisodeSpec now hashes bandwidth,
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
    MethodSpec now keeps treatment identity outside the shared physical EpisodeSpec.
    This repairs the experiment contract; it is still a scaffold, not a trained
   paper-grade QD/RL model.
9. **A heterogeneous label is not a heterogeneous fleet.** A temporary
   `heterogeneous` CLI label was removed because it had no per-agent capability
   vector. The current core benchmark intentionally supports only homogeneous
   CF2X fleets at `1/2/4/8`; it must not make a general heterogeneous-SAR
   claim. Explicit per-agent sensing, speed, energy and radio capabilities are
   a later extension, not a blocker for the native homogeneous N0--N5 loop.
10. **A public outcome must not be evaluator truth.** Method updates now receive
    N4/N5 counts only after the private receipt is admitted against N3. Hidden
    target IDs stay in evaluator evidence; a later detector-track ABI must use
    sensor-side track IDs rather than re-exporting ground-truth identity.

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
5. Add region-level asynchronous allocation for the homogeneous `1/2/4/8`
   CF2X fleet. Use MCFS, LS-MCPP, CQLite, frontier/DP-GMM, MARVEL-style heading
   pruning and SEAMLiS-style safety as separate baselines, with their
   dimensional limits stated in every table. Defer heterogeneous fleet profiles
   until after the native N0--N5 loop, not before it.
6. Build TaskExp-style splits over map, start pose, fleet, sensor, density,
   occlusion, communication and budget. Define the method as **context-conditioned
   online QD archive generation plus constrained RL selection** until a native
   implementation and paired causal study justify the shorter label
   "contextual online QD+RL". The context must be public; descriptors must be
   realized route/coverage/communication/safety/confirmation outcomes, never
   hidden target coordinates. Run paired Q1R1/Q1R0/Q0R1/Q0R0 episodes and store
   archive/version/re-evaluation receipts.
7. Consider COMRES-VLM or another VLM only as a high-level semantic-prior
   ablation after the geometric, communication and execution bottlenecks are
   measured. It is not a substitute for a valid benchmark.

The immediate conclusion is therefore **not** that multi-agent 3-D search is
invalid. The conclusion is that the former version measured a mixture of
coverage opportunity, route-pool union and sensor assumptions. The revised
version can be a valid contextual online QD+RL study only if N1-N5 and resource
conditions are independently instantiated and reported.

## 2026-07-26 exact re-verification for the richness decision

Crossref exact DOI lookups reconfirmed FlightBench
(`10.1109/LRA.2025.3573167`), CARIC (`10.1109/MRA.2025.3584341`), and
Probabilistic Frontier Prioritization (`10.1109/LRA.2026.3703222`). GitHub HEAD
lookups reconfirmed the previously inspected source snapshots without silently
updating local design evidence:

- `thu-uav/FlightBench` at `af88801836c4a21c3e80f8a3e2182961afcb73a1`;
- `ntu-aris/caric_baseline` at `4fcf27914731e30abc03c8a0dc5778a0fd949033`;
- `bairuofei/LoS_constrained_navigation` at
  `cc67f16a5f6de093722cd919e20b6b0a9fe564ec`;
- `adaptive-intelligent-robotics/QDAC` at
  `91bee025c23da6bd8598d05adc23bc2b7efd1c39`;
- `lamda-bbo/RefQD` at `f40929ba64931a846c26852d05223e08c4d9553d`.

The resulting design decision is narrow. FlightBench supports measured
difficulty and latency perturbations; CARIC supports genuine 3-D ViewPose
allocation and LoS-gated cooperation; Realm supports time-varying LoS
connectivity; the RA-L 2026 study supports explicit fleet x clutter and fleet x
communication tests; QDAC/RefQD support descriptor/quality separation and
archive versioning. None supports adding arbitrary decorative noise to create
QD headroom, and none turns a planned route archive into realised N4/N5
evidence.

The metadata was independently checked through exact Crossref work endpoints.
Semantic Scholar resolved FlightBench to paper ID
`4cf6110f748dc540e6aad7b5a553e34ba0d1f3c7`; OpenAlex resolved the 2026
probabilistic-frontier paper to work `W7164550236`. A broad OpenAlex full-text
query returned unrelated high-citation papers and was discarded rather than
treated as evidence. Exact DOI/title verification and inspected repositories,
not search ranking, therefore justify experiment arms.

A repository name also cannot turn a static route sampler into a strong
baseline. Cooperative frontier allocation needs online belief/frontier
updates; FOV-aware allocation needs measured camera geometry; and
communication/rendezvous/safety needs packet, topology, guard, and collision
receipts. Until those exist, the implementations are planning prototypes and
cannot support a comparison claim.

The 2026-07-26 API recheck used exact Crossref endpoints for FlightBench and
CARIC, an exact OpenAlex DOI endpoint for the RA-L 2026 probabilistic-frontier
paper, and exact OpenAlex arXiv-DOI records for QDAC/RefQD. Semantic Scholar
returned HTTP 429 for the two arXiv identifiers, so no new Semantic Scholar
metadata was inferred. OpenAlex broad title search for RefQD was noisy and was
discarded in favour of exact DOI `10.48550/arxiv.2406.03731`. The five GitHub
HEADs above remained unchanged. This reinforces exact identifier and pinned
source verification rather than search-ranking evidence.

The earlier `54/54` wording in the historical taskgen-3 discussion refers to
the pre-repair CPU matrix. The current structure-conditioned audit is the
`63/63` artifact recorded below; old representative hashes remain historical
and must not be mixed with the current catalogue hash.

## 2026-07-26 targeted search and implementation consequence

I ran exact-date OpenAlex searches for `multi-robot 3D exploration mapping`,
`UAV search and rescue multi-agent 3D`, and `quality-diversity reinforcement
learning robotics`, plus the GitHub repository search for `3D multi robot
exploration mapping`. The relevant records were checked by title/DOI and are
not treated as full-text evidence unless the paper or repository was actually
read:

- **Cooperative 3D Exploration and Mapping using Distributed Multi-Robot Teams**,
  ICARSC 2024, DOI `10.1109/ICARSC61747.2024.10535925`, OpenAlex
  `W4398544580`. The record supports distributed map fusion and 3-D exploration,
  but the closed proceedings record does not justify importing its metrics into
  this benchmark. It is consistent with our requirement to report per-agent
  trajectories and fused public belief, not hidden target truth.
- **A Review of Multi-UAV Task Allocation Algorithms for a Search and Rescue
  Scenario**, JSAN 2024, DOI `10.3390/jsan13050047`, OpenAlex `W4401806049`.
  Its design guidance is to compare allocation under time, energy, fleet and
  communication constraints and state allocation assumptions explicitly. It
  does not validate our N4/N5 perception chain.
- **A Survey on UAV Control with Multi-Agent Reinforcement Learning**, Drones
  2025, DOI `10.3390/drones9070484`, OpenAlex `W4412196054`. This supports
  keeping RL as a constrained policy-selection component with explicit safety,
  communication and scalability ablations; it is not evidence that RL will
  improve this benchmark before paired native episodes.
- **SPACE-MAP**, `herolab-uga/SPACE-MAP`, GitHub default branch `main`, inspected
  commit `a96cd9e42eae23f6956e05edb3d2e4614edffeea`. Its README/source use
  RGB-D synchronization, map merging and 3-D/2-D frontier variants. We reuse
  only the experimental boundary: synchronized sensor timestamps, map-fusion
  receipts and explicit dimensional limits. No code or result is copied into
  this repository.

The search also returned high-citation foundation-model and generic review
papers whose abstracts were not specific to 3-D multi-UAV SAR; they were
discarded. The practical decision is to keep the visual-limited framing based
on measured FOV, range, occlusion and confirmation frames. Fog or smoke is not
added until the native renderer can emit a profile ID, seed, attenuation/depth
receipt and raw-frame evidence. Adding arbitrary image noise now would make
QD/RL and geometry effects unidentifiable.

## 2026-07-26 targeted follow-up search

To avoid relying on an old literature snapshot, the project interpreter queried
OpenAlex (`works?search=multi-UAV 3D exploration camera field of view` and
`multi-robot aerial search rescue 3D visual`, filtered to 2024--2026), the
GitHub repository API (`3D multi robot exploration drone`, `FlightBench
quadrotor`, `CARIC aerial robot inspection`, and `multi robot exploration
frontier ROS 3D`), and the arXiv API with `id_list=2406.05687,2501.06566`.
OpenAlex returned mostly broad/noisy 2026 records rather than a directly
comparable benchmark; the GitHub keyword queries returned no additional
verified repositories. The arXiv response did verify the exact records:

- FlightBench, arXiv `2406.05687v3`, published 2024-06-09: 3-D quadrotor
  navigation with obstruction/view-occlusion difficulty and repeated metrics.
- Cooperative Aerial Robot Inspection Challenge, arXiv `2501.06566v2`,
  published 2025-01-11: heterogeneous multi-UAV inspection with 3-D voxel/
  ViewPose allocation, LoS-gated communication and fixed budgets.

These checks reinforce the already recorded design choices: calibrate difficulty
before method ranking, pair fleet/communication conditions, and keep FOV/LoS,
physical execution and perception confirmation as separate evidence. No new
code was copied because the additional keyword search did not produce a
license-verifiable implementation that matches this benchmark's N0--N5 ABI.

## 2026-07-26 finite-FOV and adverse-visibility evidence boundary

Two additional sources were read beyond title and abstract before changing the
paper framing:

- **FALCON: Fast Autonomous Aerial Exploration Using Coverage Path Guidance**
  was checked against its complete 20-page paper and the official
  `HKUST-Aerial-Robotics/FALCON` repository at commit
  `312eb4d32c6c7af1a482f94a0a204aa2bb150cca`. Its experiment configuration uses
  a pinhole camera, about 90-degree horizontal FOV, 5 m sensing range, voxel
  mapping, a global coverage guide and local frontier replanning. This supports
  a finite-FOV online public-belief baseline. Its approximately 2 m office
  height range does not establish strict 3-D SAR, and its source was not copied
  because the API inspection did not establish a reusable license.
- **FIReStereo** was checked against its complete eight-page RA-L 2025 paper
  and official repository at commit
  `54cb48b606e4f5b84219931ca6322a70264367ce`. Its 16 trajectories across four
  sites include day, night, rain, cloud and real smoke-pot conditions with
  synchronized thermal, LiDAR, IMU and depth ground truth. The transferable
  lesson is that smoke is a measured, modality-specific sensor condition. It
  does not justify replacing native RGB/depth/semantic evidence with an
  evaluator-side random visibility probability.

Therefore the main benchmark keeps a finite pinhole FOV. A full-angle sensor
would remove heading and FOV-aware allocation, and would make the existing
effective-2-D failure worse. The defensible current framing is
**visual-limited strict-3-D multi-UAV SAR**, where range, FOV, pitch, geometric
occlusion and multi-frame confirmation are measured factors. `clear/haze/smoke`
is now implemented as a deterministic, depth-dependent Episode sensor factor,
not evaluator-side random deletion. The near-distance A-B-A probe established
native monotonic attenuation; the frozen experiment uses haze as the main
condition, clear as the positive control and smoke as the severe stress arm.
Formal non-clear execution still requires a multi-target pilot across 3--6,
6--10 and 10--14 m with identical geometry and routes. Clear strict-3-D
admission remains independent and cannot be replaced by adverse visibility.
