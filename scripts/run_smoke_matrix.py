"""Run a same-budget smoke matrix across outer search algorithms.

The smoke matrix is intentionally cheap. It validates plumbing, archive updates,
and result schemas before real VMAS/POGEMA/IsaacLab evaluations are connected.
Proxy results are not paper evidence.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ALGORITHMS = ("md_qd_swarm", "map_elites", "cma_me", "nsga2", "sa_rvea", "age_moea2", "random")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--prefix", default="matrix")
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm.yaml")
    parser.add_argument(
        "--evaluator",
        default=None,
        choices=["proxy", "cf2x_formation", "vmas", "dsse", "pogema", "sarenv", "marvel"],
    )
    parser.add_argument("--mission", default=None)
    parser.add_argument("--fidelity", default=None)
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def run_command(args: list[str], root: Path) -> None:
    print(" ".join(args), flush=True)
    subprocess.run(args, cwd=root, check=True)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    run_dirs: list[str] = []

    for algorithm in args.algorithms:
        run_name = f"{args.prefix}_{algorithm}_b{args.budget}_s{args.seed}"
        command = [
            sys.executable,
            "-m",
            "scripts.run_mdqd_search",
            "--config",
            args.config,
            "--algorithm",
            algorithm,
            "--budget",
            str(args.budget),
            "--seed",
            str(args.seed),
            "--run-name",
            run_name,
        ]
        if args.evaluator:
            command.extend(["--evaluator", args.evaluator])
        if args.mission:
            command.extend(["--mission", args.mission])
        if args.fidelity:
            command.extend(["--fidelity", args.fidelity])
        run_command(command, root)
        run_dir = f"results/{run_name}"
        run_dirs.append(run_dir)
        run_command(
            [
                sys.executable,
                "-m",
                "scripts.summarize_results",
                "--run-dir",
                run_dir,
            ],
            root,
        )

    run_command(
        [
            sys.executable,
            "-m",
            "scripts.plot_figures",
            "--run-dirs",
            *run_dirs,
            "--output-dir",
            f"figures/{args.prefix}_b{args.budget}_s{args.seed}",
        ],
        root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
