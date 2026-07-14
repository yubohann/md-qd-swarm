"""Build a desktop research package for QD+safety/free-layout swarm ideas.

The package contains:
  - downloaded open PDFs when available
  - downloaded GitHub repository zipballs when available
  - manifests and a failure list for unavailable/blocked resources
"""

from __future__ import annotations

import csv
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any


DESKTOP = Path(r"C:\Users\Administrator\Desktop")
PACKAGE_DIR = DESKTOP / "MD_QD_Swarm_QD_Safety_TopVenue_Package_2026-06-23"
PAPERS_DIR = PACKAGE_DIR / "papers"
REPOS_DIR = PACKAGE_DIR / "github_zips"
METADATA_DIR = PACKAGE_DIR / "metadata"

USER_AGENT = "Mozilla/5.0 (compatible; MD-QD-Swarm literature audit; +local research package)"


PAPERS: list[dict[str, Any]] = [
    {
        "id": "P001",
        "cluster": "core_qd_safety",
        "title": "Model-Based Quality-Diversity Search for Efficient Robot Learning",
        "venue": "arXiv / Safe QD line",
        "year": 2022,
        "doi": "10.48550/arXiv.2206.09743",
        "url": "https://arxiv.org/abs/2206.09743",
        "pdf_url": "https://arxiv.org/pdf/2206.09743",
        "idea_for_us": "GuSS: directly relevant to model-based safe QD and the safety-performance trade-off.",
    },
    {
        "id": "P002",
        "cluster": "core_qd_safety",
        "title": "SafeAPT: Safe Simulation-to-Real Robot Learning Using Diverse Policies Learned in Simulation",
        "venue": "IEEE RA-L / ICRA 2022",
        "year": 2022,
        "doi": "10.1109/LRA.2022.3177294",
        "url": "https://ieeexplore.ieee.org/document/9772854",
        "pdf_url": "https://arxiv.org/pdf/2201.13248",
        "idea_for_us": "Safety-aware transfer: use diverse simulated policies but filter/select with safety in real/high-fidelity validation.",
    },
    {
        "id": "P003",
        "cluster": "core_qd_safety",
        "title": "Safety-Aware Robot Damage Recovery Using Constrained Bayesian Optimization and Simulated Priors",
        "venue": "IROS 2016",
        "year": 2016,
        "doi": "10.48550/arXiv.1611.09419",
        "url": "https://ieeexplore.ieee.org/document/7759081",
        "pdf_url": "https://arxiv.org/pdf/1611.09419",
        "idea_for_us": "Safety constraints should guide candidate selection before expensive real/high-fidelity trials.",
    },
    {
        "id": "P004",
        "cluster": "core_qd_safety",
        "title": "Learning to Walk Autonomously via Reset-Free Quality-Diversity",
        "venue": "GECCO 2022",
        "year": 2022,
        "doi": "10.1145/3512290.3528715",
        "url": "https://openreview.net/forum?id=SUcNNmwbUb9",
        "pdf_url": "https://openreview.net/pdf?id=SUcNNmwbUb9",
        "idea_for_us": "Reset-free / real-world QD framing for safe continual physical evaluation.",
    },
    {
        "id": "P005",
        "cluster": "core_qd_safety",
        "title": "Quality-Diversity Optimisation on Physical Robots Through Dynamics-Aware and Reset-Free Learning",
        "venue": "GECCO Companion 2023",
        "year": 2023,
        "doi": "10.1145/3583133.3590625",
        "url": "https://dl.acm.org/doi/10.1145/3583133.3590625",
        "pdf_url": "https://arxiv.org/pdf/2304.12080",
        "idea_for_us": "Physical QD needs dynamics-aware/reset-free evaluation; supports safety-aware free-layout QD.",
    },
    {
        "id": "P006",
        "cluster": "core_qd_safety",
        "title": "From Tabula Rasa to Emergent Abilities: Discovering Robot Skills via Real-World Unsupervised Quality-Diversity",
        "venue": "CoRL / arXiv",
        "year": 2025,
        "doi": "10.48550/arXiv.2508.19172",
        "url": "https://arxiv.org/abs/2508.19172",
        "pdf_url": "https://arxiv.org/pdf/2508.19172",
        "idea_for_us": "Real-world unsupervised QD: useful for archive construction without hand-designed behavior labels.",
    },
    {
        "id": "P007",
        "cluster": "core_qd_safety",
        "title": "Quality-Diversity for Robot Learning: Limitations and Future Directions",
        "venue": "GECCO 2024",
        "year": 2024,
        "doi": "10.1145/3638530.3654431",
        "url": "https://dl.acm.org/doi/10.1145/3638530.3654431",
        "pdf_url": "https://arxiv.org/pdf/2407.17515",
        "idea_for_us": "Use to position our contribution as QD under constraints/safety rather than plain repertoire generation.",
    },
    {
        "id": "P008",
        "cluster": "qd_foundations",
        "title": "Quality Diversity: A New Frontier for Evolutionary Computation",
        "venue": "Frontiers in Robotics and AI",
        "year": 2016,
        "doi": "10.3389/frobt.2016.00040",
        "url": "https://www.frontiersin.org/articles/10.3389/frobt.2016.00040/full",
        "pdf_url": "https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2016.00040/pdf",
        "idea_for_us": "Foundational QD framing and citation anchor.",
    },
    {
        "id": "P009",
        "cluster": "qd_foundations",
        "title": "Quality and Diversity Optimization: A Unifying Modular Framework",
        "venue": "IEEE Transactions on Evolutionary Computation",
        "year": 2018,
        "doi": "10.1109/TEVC.2017.2704781",
        "url": "https://ieeexplore.ieee.org/document/7900346",
        "pdf_url": "https://arxiv.org/pdf/1708.09251",
        "idea_for_us": "Framework language for separating search, descriptor, archive, and selection.",
    },
    {
        "id": "P010",
        "cluster": "qd_foundations",
        "title": "Illuminating Search Spaces by Mapping Elites",
        "venue": "arXiv / GECCO MAP-Elites line",
        "year": 2015,
        "doi": "10.48550/arXiv.1504.04909",
        "url": "https://arxiv.org/abs/1504.04909",
        "pdf_url": "https://arxiv.org/pdf/1504.04909",
        "idea_for_us": "MAP-Elites origin; archive mechanics.",
    },
    {
        "id": "P011",
        "cluster": "qd_foundations",
        "title": "Robots that can adapt like animals",
        "venue": "Nature",
        "year": 2015,
        "doi": "10.1038/nature14422",
        "url": "https://www.nature.com/articles/nature14422",
        "pdf_url": "https://arxiv.org/pdf/1407.3501",
        "idea_for_us": "Classical robot repertoire + safety-aware adaptation reference.",
    },
    {
        "id": "P012",
        "cluster": "qd_tradeoff",
        "title": "Multi-Objective Quality Diversity Optimization",
        "venue": "GECCO 2022",
        "year": 2022,
        "doi": "10.1145/3512290.3528841",
        "url": "https://dl.acm.org/doi/10.1145/3512290.3528841",
        "pdf_url": "https://arxiv.org/pdf/2202.03057",
        "idea_for_us": "Directly useful for treating safety/quality/diversity as competing objectives.",
    },
    {
        "id": "P013",
        "cluster": "qd_rl",
        "title": "Quality-Diversity Actor-Critic: Learning High-Performing and Diverse Behaviors via Value and Successor Features Critics",
        "venue": "ICML 2024 / PMLR",
        "year": 2024,
        "doi": "",
        "url": "https://proceedings.mlr.press/v235/grillotti24a.html",
        "pdf_url": "https://raw.githubusercontent.com/mlresearch/v235/main/assets/grillotti24a/grillotti24a.pdf",
        "idea_for_us": "Actor-critic QD baseline and value/descriptor critics.",
    },
    {
        "id": "P014",
        "cluster": "qd_rl",
        "title": "Descriptor-Conditioned Reinforcement Learning for Quality-Diversity Algorithms",
        "venue": "ACM TELO",
        "year": 2025,
        "doi": "10.1145/3696426",
        "url": "https://dl.acm.org/doi/10.1145/3696426",
        "pdf_url": "https://arxiv.org/pdf/2401.08632",
        "idea_for_us": "Important baseline, but also a warning: descriptor-conditioned actor is close to B1 and must be ablated.",
    },
    {
        "id": "P015",
        "cluster": "qd_rl",
        "title": "MAP-Elites with Descriptor-Conditioned Gradients and Archive Distillation into a Single Policy",
        "venue": "GECCO 2023",
        "year": 2023,
        "doi": "10.1145/3583131.3590503",
        "url": "https://dl.acm.org/doi/10.1145/3583131.3590503",
        "pdf_url": "https://arxiv.org/pdf/2303.03832",
        "idea_for_us": "Useful as DCRL/DCG baseline; must not be copied into our descriptor-target B1 failure mode.",
    },
    {
        "id": "P016",
        "cluster": "qd_rl",
        "title": "Policy Gradient Assisted MAP-Elites",
        "venue": "GECCO 2020",
        "year": 2020,
        "doi": "10.1145/3449639.3459304",
        "url": "https://dl.acm.org/doi/10.1145/3377930.3389845",
        "pdf_url": "https://www.cmap.polytechnique.fr/~nikolaus.hansen/proceedings/2021/GECCO/proceedings/proceedings_files/p866-nilsson.pdf",
        "idea_for_us": "QD+policy-gradient integration baseline.",
    },
    {
        "id": "P017",
        "cluster": "qd_rl",
        "title": "Differentiable Quality Diversity",
        "venue": "NeurIPS 2021",
        "year": 2021,
        "doi": "",
        "url": "https://openreview.net/forum?id=HI5f4XvW8Z9",
        "pdf_url": "https://openreview.net/pdf?id=HI5f4XvW8Z9",
        "idea_for_us": "Gradient-based QD machinery; useful for future emitter improvements.",
    },
    {
        "id": "P018",
        "cluster": "qd_tools",
        "title": "QDax: A Library for Quality-Diversity and Population-based Algorithms with Hardware Acceleration",
        "venue": "JMLR",
        "year": 2024,
        "doi": "",
        "url": "https://jmlr.org/papers/v25/23-1027.html",
        "pdf_url": "https://jmlr.org/papers/volume25/23-1027/23-1027.pdf",
        "idea_for_us": "Implementation backbone for fast QD emitters and baselines.",
    },
    {
        "id": "P019",
        "cluster": "qd_tools",
        "title": "pyribs: A Bare-Bones Python Library for Quality Diversity Optimization",
        "venue": "arXiv / library paper",
        "year": 2023,
        "doi": "10.48550/arXiv.2303.00191",
        "url": "https://arxiv.org/abs/2303.00191",
        "pdf_url": "https://arxiv.org/pdf/2303.00191",
        "idea_for_us": "Baseline implementation for MAP-Elites/CMA-ME style archives.",
    },
    {
        "id": "P020",
        "cluster": "qd_descriptors",
        "title": "AURORA: Automatic Universal Unsupervised Behavior Descriptor for Robots",
        "venue": "GECCO 2019",
        "year": 2019,
        "doi": "10.1145/3321707.3321864",
        "url": "https://dl.acm.org/doi/10.1145/3321707.3321864",
        "pdf_url": "https://arxiv.org/pdf/1905.11874",
        "idea_for_us": "Unsupervised descriptor idea for AutoQD-style descriptor promotion.",
    },
    {
        "id": "P021",
        "cluster": "qd_swarm",
        "title": "Evolution of a Functionally Diverse Swarm via a Novel Decentralised Quality-Diversity Algorithm",
        "venue": "GECCO 2018",
        "year": 2018,
        "doi": "10.1145/3205455.3205481",
        "url": "https://arxiv.org/abs/1804.07655",
        "pdf_url": "https://arxiv.org/pdf/1804.07655",
        "idea_for_us": "Direct support for per-agent functional diversity and decentralized MAP-Elites-style archives in swarms.",
    },
    {
        "id": "P022",
        "cluster": "qd_swarm",
        "title": "Body and Brain Quality Diversity in Robot Swarms",
        "venue": "ACM TELO",
        "year": 2024,
        "doi": "10.1145/3664656",
        "url": "https://dl.acm.org/doi/10.1145/3664656",
        "pdf_url": "https://pubs.cs.uct.ac.za/id/eprint/1664/1/2024-Body%20and%20Brain%20Quality-Diversity%20in%20Robot%20Swarms-gn.pdf",
        "idea_for_us": "Closest literature to per-agent/swarm design genotype, but not free-layout safety-constrained QD.",
    },
    {
        "id": "P023",
        "cluster": "qd_swarm",
        "title": "Using Quality Diversity to Evolve Resilient Robot Swarms",
        "venue": "arXiv / swarm QD",
        "year": 2020,
        "doi": "10.48550/arXiv.2003.02341",
        "url": "https://arxiv.org/abs/2003.02341",
        "pdf_url": "https://arxiv.org/pdf/2003.02341",
        "idea_for_us": "Swarm repertoire resilience; useful for archive survival narrative.",
    },
    {
        "id": "P024",
        "cluster": "qd_swarm",
        "title": "A Quality-Diversity Approach to Evolving a Repertoire of Diverse Behaviour-Trees in Robot Swarms",
        "venue": "Swarm robotics / behaviour-tree QD",
        "year": 2023,
        "doi": "",
        "url": "https://pubs.cs.uct.ac.za/id/eprint/1590/",
        "pdf_url": "https://pubs.cs.uct.ac.za/id/eprint/1590/1/2023-A_20Quality-Diversity_20Approach_20to_20Evolving_20a_20Repertoire_20of_20Diverse_20Behaviour-Trees_20in_20Robot_20Swarms.pdf",
        "idea_for_us": "Direct swarm behavior repertoire work; helps position our free-layout 3D UAV extension.",
    },
    {
        "id": "P025",
        "cluster": "qd_swarm",
        "title": "Automatic Offline Design of Spatially-Organizing Behaviors for Robot Swarms",
        "venue": "Swarm and Evolutionary Computation",
        "year": 2020,
        "doi": "10.1016/j.swevo.2019.100597",
        "url": "https://www.sciencedirect.com/science/article/pii/S2210650218306408",
        "pdf_url": "https://demiurge.be/publications/pdf_author_versions/MenGarMor-etal2022SWEVO.pdf",
        "idea_for_us": "Very relevant to spatial organization, but it is offline swarm behavior design, not safety-constrained free-layout UAV QD.",
    },
    {
        "id": "P026",
        "cluster": "safe_marl_swarm",
        "title": "Learning Decentralized Controllers for Robot Swarms with Graph Neural Networks",
        "venue": "CoRL 2019 / PMLR",
        "year": 2020,
        "doi": "",
        "url": "https://proceedings.mlr.press/v100/tolstaya20a.html",
        "pdf_url": "https://proceedings.mlr.press/v100/tolstaya20a/tolstaya20a.pdf",
        "idea_for_us": "Direct architecture support for GNN role executor.",
    },
    {
        "id": "P027",
        "cluster": "safe_marl_swarm",
        "title": "Learning Decentralized Flocking Controllers with Spatio-Temporal Graph Neural Network",
        "venue": "arXiv / swarm GNN",
        "year": 2023,
        "doi": "10.48550/arXiv.2309.17437",
        "url": "https://arxiv.org/abs/2309.17437",
        "pdf_url": "https://arxiv.org/pdf/2309.17437",
        "idea_for_us": "Temporal graph policy for dynamic neighbor interactions.",
    },
    {
        "id": "P028",
        "cluster": "safe_marl_swarm",
        "title": "Decentralized Control of Quadrotor Swarms with End-to-end Deep Reinforcement Learning",
        "venue": "CoRL 2021 / PMLR",
        "year": 2022,
        "doi": "10.48550/arXiv.2109.07735",
        "url": "https://proceedings.mlr.press/v164/batra22a.html",
        "pdf_url": "https://proceedings.mlr.press/v164/batra22a/batra22a.pdf",
        "idea_for_us": "Quadrotor swarm decentralized RL and zero-shot transfer reference.",
    },
    {
        "id": "P029",
        "cluster": "safety_shields",
        "title": "Safety Barrier Certificates for Collision-Free Multirobot Systems",
        "venue": "IEEE Transactions on Robotics",
        "year": 2017,
        "doi": "10.1109/TRO.2017.2659727",
        "url": "https://ieeexplore.ieee.org/document/7807210",
        "pdf_url": "https://arxiv.org/pdf/1609.00651",
        "idea_for_us": "CBF-style safety shield for multi-agent collision avoidance.",
    },
    {
        "id": "P030",
        "cluster": "safety_shields",
        "title": "Multi-Robot Collision Avoidance under Uncertainty with Probabilistic Safety Barrier Certificates",
        "venue": "NeurIPS 2020",
        "year": 2020,
        "doi": "",
        "url": "https://arxiv.org/abs/1912.09957",
        "pdf_url": "https://proceedings.neurips.cc/paper/2020/file/03793ef7d06ffd63d34ade9d091f1ced-Paper.pdf",
        "idea_for_us": "Probabilistic safety filter for stochastic dynamics/noisy observations.",
    },
    {
        "id": "P031",
        "cluster": "safety_shields",
        "title": "Reciprocal n-Body Collision Avoidance",
        "venue": "Robotics Research / ORCA line",
        "year": 2011,
        "doi": "10.1007/978-3-642-19457-3_1",
        "url": "https://gamma.cs.unc.edu/ORCA/",
        "pdf_url": "https://link.springer.com/content/pdf/10.1007/978-3-642-19457-3_1.pdf",
        "idea_for_us": "Classical reciprocal collision avoidance baseline/shield.",
    },
    {
        "id": "P032",
        "cluster": "safety_shields",
        "title": "GA3C-CADRL: Collision Avoidance with Deep Reinforcement Learning",
        "venue": "ICRA 2018",
        "year": 2018,
        "doi": "10.1109/ICRA.2018.8463189",
        "url": "https://ieeexplore.ieee.org/document/8463189",
        "pdf_url": "https://arxiv.org/pdf/1709.10082",
        "idea_for_us": "Learned multi-agent collision avoidance baseline.",
    },
    {
        "id": "P033",
        "cluster": "platform_baseline",
        "title": "OmniDrones: An Efficient and Flexible Platform for Reinforcement Learning in Drone Control",
        "venue": "IEEE RA-L",
        "year": 2024,
        "doi": "10.1109/LRA.2024.3352148",
        "url": "https://arxiv.org/abs/2309.12825",
        "pdf_url": "https://arxiv.org/pdf/2309.12825",
        "idea_for_us": "Isaac Sim drone RL platform and benchmark baseline.",
    },
    {
        "id": "P034",
        "cluster": "platform_baseline",
        "title": "Aerial Gym Simulator: A Framework for Highly Parallelized Simulation of Aerial Robots",
        "venue": "arXiv / aerial robotics platform",
        "year": 2025,
        "doi": "10.48550/arXiv.2503.01471",
        "url": "https://arxiv.org/abs/2503.01471",
        "pdf_url": "https://arxiv.org/pdf/2503.01471",
        "idea_for_us": "Parallel aerial simulation and low/high-level controller integration.",
    },
    {
        "id": "P035",
        "cluster": "platform_baseline",
        "title": "Isaac Lab: A Framework for Robot Learning",
        "venue": "arXiv / NVIDIA platform paper",
        "year": 2025,
        "doi": "10.48550/arXiv.2501.14480",
        "url": "https://arxiv.org/abs/2501.14480",
        "pdf_url": "https://arxiv.org/pdf/2501.14480",
        "idea_for_us": "High-fidelity validation platform reference.",
    },
    {
        "id": "P036",
        "cluster": "safe_rl_baseline",
        "title": "Constrained Policy Optimization",
        "venue": "ICML 2017 / PMLR",
        "year": 2017,
        "doi": "",
        "url": "https://proceedings.mlr.press/v70/achiam17a.html",
        "pdf_url": "https://proceedings.mlr.press/v70/achiam17a/achiam17a.pdf",
        "idea_for_us": "Safe/constrained RL baseline for safety-quality objective trade-off.",
    },
]


REPOS: list[dict[str, Any]] = [
    {
        "id": "G001",
        "cluster": "qd_tools",
        "repo": "adaptive-intelligent-robotics/qdax",
        "url": "https://github.com/adaptive-intelligent-robotics/qdax",
        "idea_for_us": "JAX QD algorithms and baselines.",
    },
    {
        "id": "G002",
        "cluster": "qd_tools",
        "repo": "icaros-usc/pyribs",
        "url": "https://github.com/icaros-usc/pyribs",
        "idea_for_us": "Python MAP-Elites/CMA-ME archive baseline.",
    },
    {
        "id": "G003",
        "cluster": "qd_rl",
        "repo": "adaptive-intelligent-robotics/DCRL-MAP-Elites",
        "url": "https://github.com/adaptive-intelligent-robotics/DCRL-MAP-Elites",
        "idea_for_us": "Descriptor-conditioned RL baseline to compare against, not to copy blindly.",
    },
    {
        "id": "G004",
        "cluster": "qd_rl",
        "repo": "adaptive-intelligent-robotics/QDAC",
        "url": "https://github.com/adaptive-intelligent-robotics/QDAC",
        "idea_for_us": "QDAC implementation.",
    },
    {
        "id": "G005",
        "cluster": "qd_rl",
        "repo": "adaptive-intelligent-robotics/DCG-MAP-Elites",
        "url": "https://github.com/adaptive-intelligent-robotics/DCG-MAP-Elites",
        "idea_for_us": "DCG/DCRL-MAP-Elites implementation if available.",
    },
    {
        "id": "G006",
        "cluster": "qd_rl",
        "repo": "adaptive-intelligent-robotics/pga-map-elites",
        "url": "https://github.com/adaptive-intelligent-robotics/pga-map-elites",
        "idea_for_us": "PGA-MAP-Elites implementation if available.",
    },
    {
        "id": "G007",
        "cluster": "qd_rl",
        "repo": "icaros-usc/dqd",
        "url": "https://github.com/icaros-usc/dqd",
        "idea_for_us": "Differentiable QD implementation.",
    },
    {
        "id": "G008",
        "cluster": "qd_tools",
        "repo": "resibots/pymap_elites",
        "url": "https://github.com/resibots/pymap_elites",
        "idea_for_us": "Minimal MAP-Elites implementation.",
    },
    {
        "id": "G009",
        "cluster": "qd_safety",
        "repo": "maxencefaldor/omni-epic",
        "url": "https://github.com/maxencefaldor/omni-epic",
        "idea_for_us": "Real-world unsupervised QD code if available.",
    },
    {
        "id": "G010",
        "cluster": "qd_swarm",
        "repo": "Body-Brain-QD-in-Robotic-Swarms/TELO-2023",
        "url": "https://github.com/Body-Brain-QD-in-Robotic-Swarms/TELO-2023",
        "idea_for_us": "Body/brain swarm QD reference implementation.",
    },
    {
        "id": "G011",
        "cluster": "safe_rl",
        "repo": "PKU-Alignment/safety-gymnasium",
        "url": "https://github.com/PKU-Alignment/safety-gymnasium",
        "idea_for_us": "Safe RL benchmark suite.",
    },
    {
        "id": "G012",
        "cluster": "safe_control",
        "repo": "utiasDSL/safe-control-gym",
        "url": "https://github.com/utiasDSL/safe-control-gym",
        "idea_for_us": "Safe/control benchmark including quadrotor-style tasks.",
    },
    {
        "id": "G013",
        "cluster": "swarm_uav",
        "repo": "Zhehui-Huang/quad-swarm-rl",
        "url": "https://github.com/Zhehui-Huang/quad-swarm-rl",
        "idea_for_us": "Quadrotor swarm decentralized RL code.",
    },
    {
        "id": "G014",
        "cluster": "platform",
        "repo": "btx0424/OmniDrones",
        "url": "https://github.com/btx0424/OmniDrones",
        "idea_for_us": "Isaac Sim drone RL tasks.",
    },
    {
        "id": "G015",
        "cluster": "platform",
        "repo": "ntnu-arl/aerial_gym_simulator",
        "url": "https://github.com/ntnu-arl/aerial_gym_simulator",
        "idea_for_us": "Parallel aerial robot simulation.",
    },
    {
        "id": "G016",
        "cluster": "platform",
        "repo": "isaac-sim/IsaacLab",
        "url": "https://github.com/isaac-sim/IsaacLab",
        "idea_for_us": "High-fidelity IsaacLab baseline/framework.",
    },
    {
        "id": "G017",
        "cluster": "platform",
        "repo": "utiasDSL/gym-pybullet-drones",
        "url": "https://github.com/utiasDSL/gym-pybullet-drones",
        "idea_for_us": "Lightweight drone simulator baseline.",
    },
    {
        "id": "G018",
        "cluster": "platform",
        "repo": "uzh-rpg/flightmare",
        "url": "https://github.com/uzh-rpg/flightmare",
        "idea_for_us": "Fast quadrotor simulator reference.",
    },
]


def _sanitize(name: str) -> str:
    name = re.sub(r"[^\w.\-()+\u4e00-\u9fff]+", "_", name, flags=re.UNICODE)
    name = re.sub(r"_+", "_", name).strip("_.")
    return name[:150] or "resource"


def _request(url: str, *, timeout: int = 90) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _download_file(url: str, out_path: Path, *, expect_pdf: bool = False, attempts: int = 2) -> tuple[bool, str]:
    if not url:
        return False, "no download URL"
    if out_path.exists() and out_path.stat().st_size > 0:
        if expect_pdf:
            prefix = out_path.read_bytes()[:8]
            if not prefix.lstrip().startswith(b"%PDF"):
                out_path.unlink()
            else:
                return True, f"already exists ({out_path.stat().st_size} bytes)"
        else:
            return True, f"already exists ({out_path.stat().st_size} bytes)"
    last_error = ""
    for attempt in range(1, attempts + 1):
        try:
            data = _request(url)
            break
        except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
            last_error = f"download error: {type(exc).__name__}: {exc}"
            if attempt < attempts:
                time.sleep(1.0)
                continue
            return False, last_error
    if expect_pdf and not data[:8].lstrip().startswith(b"%PDF"):
        content = data[:200].decode("utf-8", errors="replace").replace("\n", " ")
        return False, f"downloaded content is not a PDF: {content[:160]}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return True, f"downloaded {len(data)} bytes"


def _download_repo(repo_row: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    repo = repo_row["repo"]
    messages: list[str] = []
    for branch in ("main", "master", "dev"):
        zip_url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
        out_name = f"{repo_row['id']}_{_sanitize(repo.replace('/', '__'))}_{branch}.zip"
        out_path = REPOS_DIR / out_name
        ok, message = _download_file(zip_url, out_path, expect_pdf=False)
        if ok:
            return True, message, {
                "default_branch": branch,
                "zip_url": zip_url,
                "saved_as": str(out_path.relative_to(PACKAGE_DIR)),
            }
        messages.append(f"{branch}: {message}")
    return False, " ; ".join(messages), {
        "default_branch": "",
        "zip_url": "",
        "saved_as": "",
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_readme(downloaded_papers: list[dict[str, Any]], downloaded_repos: list[dict[str, Any]], failures: list[dict[str, Any]]) -> None:
    lines = [
        "# MD-QD-Swarm QD and Safety Top-Venue Package",
        "",
        f"Created: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Purpose",
        "",
        "This package collects papers and GitHub projects around:",
        "",
        "- QD and safety trade-off",
        "- free-layout gene evolution with safety constraints",
        "- per-agent spatial distribution as an evolutionary gene",
        "- GNN/attention decentralized executor and safety shields",
        "",
        "## Directory",
        "",
        "- `papers/`: downloaded open PDFs",
        "- `github_zips/`: downloaded GitHub repository zipballs",
        "- `metadata/papers_manifest.csv`: all paper candidates with DOI/URLs",
        "- `metadata/github_manifest.csv`: all GitHub candidates",
        "- `metadata/unable_to_download.md`: resources that were blocked, missing, or not directly downloadable",
        "- `solution_synthesis_zh.md`: Chinese synthesis and concrete Patch279-281 plan",
        "",
        "## Core conclusion",
        "",
        "The literature has QD, safe RL, safe robot adaptation, swarm control, and graph MARL, but it does not appear to directly explore our exact combination:",
        "",
        "```text",
        "free-layout per-agent spatial gene",
        "+ QD archive search",
        "+ safety-aware proposal/filter",
        "+ high-fidelity 3D multi-UAV IsaacLab validation",
        "```",
        "",
        "That gap is the paper-worthy contribution.",
        "",
        "## Counts",
        "",
        f"- Paper candidates: {len(PAPERS)}",
        f"- Downloaded paper PDFs: {len(downloaded_papers)}",
        f"- GitHub candidates: {len(REPOS)}",
        f"- Downloaded GitHub zips: {len(downloaded_repos)}",
        f"- Failures / no direct download: {len(failures)}",
        "",
        "## Recommended implementation direction",
        "",
        "```text",
        "Patch279: safety-aware free-layout QD emitter",
        "Patch280: GNN/attention role-conditioned decentralized executor",
        "Patch281: IsaacLab 8-agent 3D promoted archive validation",
        "```",
        "",
    ]
    (PACKAGE_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    for directory in (PAPERS_DIR, REPOS_DIR, METADATA_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    paper_rows: list[dict[str, Any]] = []
    repo_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    downloaded_papers: list[dict[str, Any]] = []
    downloaded_repos: list[dict[str, Any]] = []

    for paper in PAPERS:
        out_name = f"{paper['id']}_{_sanitize(paper['title'])}.pdf"
        out_path = PAPERS_DIR / out_name
        ok, message = _download_file(str(paper.get("pdf_url") or ""), out_path, expect_pdf=True)
        row = {
            **paper,
            "download_ok": ok,
            "download_message": message,
            "saved_as": str(out_path.relative_to(PACKAGE_DIR)) if ok else "",
        }
        paper_rows.append(row)
        if ok:
            downloaded_papers.append(row)
        else:
            failures.append({"type": "paper", **row})
        time.sleep(0.25)

    for repo in REPOS:
        ok, message, meta = _download_repo(repo)
        row = {
            **repo,
            **meta,
            "download_ok": ok,
            "download_message": message,
        }
        repo_rows.append(row)
        if ok:
            downloaded_repos.append(row)
            if meta.get("saved_as"):
                path = PACKAGE_DIR / str(meta["saved_as"])
                try:
                    with zipfile.ZipFile(path) as zf:
                        row["zip_file_count"] = len(zf.infolist())
                except Exception:
                    pass
        else:
            failures.append({"type": "github", **row})
        time.sleep(0.25)

    _write_csv(METADATA_DIR / "papers_manifest.csv", paper_rows)
    _write_csv(METADATA_DIR / "github_manifest.csv", repo_rows)
    (METADATA_DIR / "papers_manifest.json").write_text(json.dumps(paper_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (METADATA_DIR / "github_manifest.json").write_text(json.dumps(repo_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (METADATA_DIR / "download_failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False), encoding="utf-8")

    failure_lines = [
        "# Unable To Download / No Direct Open PDF",
        "",
        "These resources were still recorded with URL/DOI/repo information.",
        "",
    ]
    for item in failures:
        failure_lines.extend(
            [
                f"## {item.get('id', '')} {item.get('title') or item.get('repo')}",
                "",
                f"- Type: {item.get('type')}",
                f"- URL: {item.get('url')}",
                f"- DOI: {item.get('doi', '')}",
                f"- PDF URL: {item.get('pdf_url', '')}",
                f"- Reason: {item.get('download_message', '')}",
                "",
            ]
        )
    (METADATA_DIR / "unable_to_download.md").write_text("\n".join(failure_lines), encoding="utf-8")
    _write_readme(downloaded_papers, downloaded_repos, failures)
    print(
        json.dumps(
            {
                "package_dir": str(PACKAGE_DIR),
                "paper_candidates": len(PAPERS),
                "downloaded_papers": len(downloaded_papers),
                "github_candidates": len(REPOS),
                "downloaded_repos": len(downloaded_repos),
                "failures": len(failures),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
