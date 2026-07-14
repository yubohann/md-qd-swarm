"""Run and summarize an equal-budget MARVEL QD matrix.

This runner intentionally uses the local `marvel` evaluator path.  Official
MARVEL TestWorker candidate checks remain a separate confirmation stage because
that route is a parameter bridge through the official pretrained checkpoint.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-name", default="patch354_marvel_gate1_b48")
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm.yaml")
    parser.add_argument("--algorithms", nargs="+", default=["md_qd_swarm", "random", "sobol"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 11, 19])
    parser.add_argument("--budget", type=int, default=48)
    parser.add_argument("--fidelity", default="F1_short_rollout")
    parser.add_argument("--population-size", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=3)
    parser.add_argument("--output-dir", default="paper_notes/patch354_marvel_gate1_b48")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _label(algorithm: str) -> str:
    return "mdqd" if algorithm == "md_qd_swarm" else algorithm.replace("_", "")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _run_job(
    *,
    root: Path,
    suite_name: str,
    config: str,
    algorithm: str,
    seed: int,
    budget: int,
    fidelity: str,
    population_size: int | None,
) -> dict[str, Any]:
    run_name = f"{suite_name}_{_label(algorithm)}_b{budget}_s{seed}"
    run_dir = root / "results" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary_compact.json"
    eval_path = run_dir / "evaluations.jsonl"

    if not summary_path.exists():
        command = [
            sys.executable,
            "-m",
            "scripts.run_mdqd_search",
            "--config",
            config,
            "--algorithm",
            algorithm,
            "--evaluator",
            "marvel",
            "--fidelity",
            fidelity,
            "--budget",
            str(budget),
            "--seed",
            str(seed),
            "--run-name",
            run_name,
        ]
        completed = subprocess.run(command, cwd=root, capture_output=True, text=True)
        (run_dir / "matrix_stdout.log").write_text(completed.stdout, encoding="utf-8", errors="replace")
        (run_dir / "matrix_stderr.log").write_text(completed.stderr, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            return {
                "algorithm": algorithm,
                "seed": seed,
                "run_name": run_name,
                "run_dir": str(run_dir),
                "status": "failed_search",
                "returncode": completed.returncode,
            }

    if eval_path.exists() and not summary_path.exists():
        summarize = subprocess.run(
            [sys.executable, "-m", "scripts.summarize_results", "--run-dir", str(run_dir)],
            cwd=root,
            capture_output=True,
            text=True,
        )
        (run_dir / "summarize_stdout.log").write_text(summarize.stdout, encoding="utf-8", errors="replace")
        (run_dir / "summarize_stderr.log").write_text(summarize.stderr, encoding="utf-8", errors="replace")
        if summarize.returncode != 0:
            return {
                "algorithm": algorithm,
                "seed": seed,
                "run_name": run_name,
                "run_dir": str(run_dir),
                "status": "failed_summary",
                "returncode": summarize.returncode,
            }

    return {
        "algorithm": algorithm,
        "seed": seed,
        "run_name": run_name,
        "run_dir": str(run_dir),
        "status": "completed" if summary_path.exists() else "missing_summary",
        "returncode": 0 if summary_path.exists() else 1,
    }


def _std(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _run_row(run_dir: Path) -> dict[str, Any] | None:
    config_path = run_dir / "run_config.json"
    summary_path = run_dir / "summary_compact.json"
    if not (config_path.exists() and summary_path.exists()):
        return None
    config = read_json(config_path)
    summary = read_json(summary_path)
    records = _read_jsonl(run_dir / "evaluations.jsonl")
    if not records:
        return None
    metrics = [record.get("metrics", {}) for record in records]
    qualities = [float(record.get("quality", 0.0)) for record in records]

    def values(metric_name: str) -> list[float]:
        return [float(item.get(metric_name, 0.0)) for item in metrics]

    return {
        "algorithm": str(config.get("algorithm", {}).get("name", "unknown")),
        "seed": int(config.get("seed", -1)),
        "run_dir": str(run_dir),
        "evaluations": len(records),
        "archive_cell_count": int(summary.get("archive_cell_count", 0)),
        "archive_coverage": float(summary.get("archive_coverage", 0.0)),
        "qd_score": float(summary.get("qd_score", 0.0)),
        "best_quality": max(qualities),
        "mean_quality": mean(qualities),
        "best_success_rate": max(values("success_rate")),
        "mean_success_rate": mean(values("success_rate")),
        "best_coverage_rate": max(values("coverage_rate")),
        "mean_coverage_rate": mean(values("coverage_rate")),
        "best_constrained_fov_score": max(values("constrained_fov_score")),
        "mean_constrained_fov_score": mean(values("constrained_fov_score")),
        "mean_fov_utilization": mean(values("fov_utilization")),
        "mean_constraint_violation": mean(values("constraint_violation")),
        "mean_duplicate_coverage": mean(values("duplicate_coverage")),
        "mean_official_map_backed": mean(values("official_map_backed")),
        "mean_communication_load": mean(values("communication_load")),
        "mean_communication_gene_profile_load": mean(values("communication_gene_profile_load")),
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row["algorithm"])].append(row)
    fields = [
        "evaluations",
        "archive_cell_count",
        "archive_coverage",
        "qd_score",
        "best_quality",
        "mean_quality",
        "best_success_rate",
        "mean_success_rate",
        "best_coverage_rate",
        "mean_coverage_rate",
        "best_constrained_fov_score",
        "mean_constrained_fov_score",
        "mean_fov_utilization",
        "mean_constraint_violation",
        "mean_duplicate_coverage",
        "mean_official_map_backed",
        "mean_communication_load",
        "mean_communication_gene_profile_load",
    ]
    summaries: list[dict[str, Any]] = []
    for algorithm, items in sorted(groups.items()):
        summary: dict[str, Any] = {
            "algorithm": algorithm,
            "run_count": len(items),
            "seeds": sorted(int(item["seed"]) for item in items),
        }
        for field in fields:
            vals = [float(item.get(field, 0.0)) for item in items]
            summary[f"{field}_mean"] = mean(vals)
            summary[f"{field}_std"] = _std(vals)
        summaries.append(summary)
    return summaries


def _fmt(row: dict[str, Any], field: str, precision: int = 4) -> str:
    return f"{float(row[field + '_mean']):.{precision}f} +/- {float(row[field + '_std']):.{precision}f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MARVEL QD Matrix",
        "",
        "This matrix uses the local `marvel` evaluator with equal budgets and seeds.",
        "Official MARVEL TestWorker checks are intentionally separate.",
        "",
        f"Suite: `{report['suite_name']}`",
        f"Budget: `{report['budget']}`",
        f"Seeds: `{report['seeds']}`",
        f"Fidelity: `{report['fidelity']}`",
        "",
        "| Algorithm | Runs | Cells | QD-score | Best quality | Mean quality | Mean coverage | Mean success | Mean FoV score | Mean violation | Map-backed |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(report["summary"], key=lambda item: float(item.get("qd_score_mean", 0.0)), reverse=True):
        lines.append(
            f"| {row['algorithm']} | {row['run_count']} | "
            f"{_fmt(row, 'archive_cell_count')} | {_fmt(row, 'qd_score')} | "
            f"{_fmt(row, 'best_quality')} | {_fmt(row, 'mean_quality')} | "
            f"{_fmt(row, 'mean_coverage_rate')} | {_fmt(row, 'mean_success_rate')} | "
            f"{_fmt(row, 'mean_constrained_fov_score')} | {_fmt(row, 'mean_constraint_violation')} | "
            f"{_fmt(row, 'mean_official_map_backed')} |"
        )
    lines.extend(
        [
            "",
            "## Guard",
            "",
            "- Treat this as local MARVEL QD evidence only.",
            "- Run `scripts.analyze_marvel_matrix_gate` before any budget escalation.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    jobs = [(algorithm, seed) for algorithm in args.algorithms for seed in args.seeds]
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as executor:
        futures = {
            executor.submit(
                _run_job,
                root=root,
                suite_name=args.suite_name,
                config=args.config,
                algorithm=algorithm,
                seed=seed,
                budget=args.budget,
                fidelity=args.fidelity,
                population_size=args.population_size,
            ): (algorithm, seed)
            for algorithm, seed in jobs
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            print(result)

    rows = []
    failed = []
    for result in results:
        if int(result.get("returncode", 1)) != 0:
            failed.append(result)
            continue
        row = _run_row(Path(str(result["run_dir"])))
        if row is None:
            failed.append({**result, "status": "missing_row"})
        else:
            rows.append(row)

    report = {
        "schema": "md_qd_swarm_marvel_qd_matrix_v1",
        "suite_name": args.suite_name,
        "config": args.config,
        "algorithms": args.algorithms,
        "seeds": args.seeds,
        "budget": args.budget,
        "fidelity": args.fidelity,
        "jobs": sorted(results, key=lambda item: (str(item["algorithm"]), int(item["seed"]))),
        "failed_jobs": sorted(failed, key=lambda item: (str(item["algorithm"]), int(item["seed"]))),
        "runs": sorted(rows, key=lambda item: (str(item["algorithm"]), int(item["seed"]))),
        "summary": _aggregate(rows),
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_matrix_summary.json", report)
    _write_markdown(report, output_dir / "marvel_matrix_summary.md")
    print({"output_dir": str(output_dir), "runs": len(rows), "failed": len(failed)})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

