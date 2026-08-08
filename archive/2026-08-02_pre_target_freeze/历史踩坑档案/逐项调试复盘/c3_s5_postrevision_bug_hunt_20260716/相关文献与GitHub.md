# Direct literature and official implementation evidence

## Databases and endpoints

- OpenAlex exact DOI:
  `https://api.openalex.org/works/doi:10.1109/ICRA55743.2025.11128196`
- OpenAlex exact DOI:
  `https://api.openalex.org/works/doi:10.1109/TASE.2025.3637392`
- Crossref exact DOI:
  `https://api.crossref.org/works/10.1109%2FICRA55743.2025.11128196`
- Crossref exact DOI:
  `https://api.crossref.org/works/10.1109%2FTASE.2025.3637392`
- Semantic Scholar exact DOI:
  `https://api.semanticscholar.org/graph/v1/paper/DOI:10.1109/ICRA55743.2025.11128196`
- arXiv batch lookup:
  `https://export.arxiv.org/api/query?id_list=2410.16687,2604.03042,2604.10433,2604.16263`

## Papers

1. Yuhong Cao et al., "DARE: Diffusion Policy for Autonomous Robot
   Exploration," ICRA 2025, DOI `10.1109/ICRA55743.2025.11128196`, arXiv
   `2410.16687`.  The method trains a diffusion model on ground-truth expert
   demonstrations and generates long-horizon paths by learned inference.

2. Yonghao Zhao et al., "An Adaptive Coordination Exploration Approach for
   Multi-UAV Based on Entropy-Guided Local Planning," IEEE T-ASE, online 2025,
   DOI `10.1109/TASE.2025.3637392`.  It combines workload-aware region
   allocation, regional complexity, high-information areas, and directional
   continuity instead of maximizing a single raw coverage count.

3. John Lewis Devassy et al., "Enhancing Multi-Robot Exploration Using
   Probabilistic Frontier Prioritization with Dirichlet Process Gaussian
   Mixtures," accepted IEEE RA-L 2026, arXiv `2604.03042`.  It uses
   probabilistic information gain for frontier prioritization and reports
   consistent gains across clutter, communication, and team-size conditions.

4. Seungchan Kim et al., "PRoID: Predicted Rate of Information Delivery in
   Multi-Robot Exploration and Relaying," arXiv `2604.10433`, 2026.  Its
   decision variable is predicted future information that is uniquely useful
   relative to teammates, divided by time; it compares immediate and future
   delivery rather than rewarding total route coverage.

## Official GitHub evidence

- DARE: `https://github.com/marmotlab/DARE`.  README states expert
  demonstrations and policy training; the policy imports `DDPMScheduler`, sets
  inference timesteps, and iterates `scheduler.step` through denoising.  This
  is materially different from the project's deterministic `random.Random`
  four-step sampler.
- TARE: `https://github.com/caochao39/tare_planner`.  It updates covered and
  uncovered areas, solves global TSP, solves local coverage against the global
  path, and explicitly concatenates global/local paths.
- FUEL: `https://github.com/HKUST-Aerial-Robotics/FUEL`.  Its frontier planner
  builds a path-cost matrix using `ViewNode::computeCost` rather than Euclidean
  endpoint distance alone.
- RACER: `https://github.com/Robotics-STAR-Lab/RACER`.  Its multi-UAV frontier
  matrix uses drone-to-frontier and frontier-to-frontier path costs; viewpoint
  gain counts cells that are currently `UNKNOWN` inside the public FOV.

## Direct mapping to this repair

- Replace self-route coverage with incremental same-state team coverage.
- Divide incremental gain by actual travel plus nontravel opportunity cost.
- Keep route continuity, workload, overlap, and rejoin debt explicit.
- Do not introduce a learned-diffusion claim without demonstrations, training,
  checkpoint, and denoising inference.
