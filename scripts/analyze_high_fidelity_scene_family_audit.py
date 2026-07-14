"""Analyze high-fidelity scene-family search runs.

This script is intentionally narrow: it audits whether the IsaacLab/IsaacSim
scene-family evaluator is useful as a QD benchmark before spending large GPU or
IsaacSim rollout budgets.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_GLOB = "patch145_hifi_task_audit_*_b24_s*"
DESCRIPTOR_AXES = (
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
)
METRIC_KEYS = (
    "success_rate",
    "coverage_rate",
    "route_coverage",
    "targets_detected_rate",
    "runtime_message_density",
    "communication_runtime_neighbor_count_mean",
    "constraint_violation",
    "generalization_score",
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def _std(values: list[float]) -> float:
    return pstdev(values) if len(values) > 1 else 0.0


def _seed_from_path(path: Path, summary: dict[str, Any]) -> int:
    match = re.search(r"_s(\d+)$", path.name)
    if match:
        return int(match.group(1))
    config_path = path / "run_config.json"
    if config_path.is_file():
        config = _read_json(config_path)
        return int(config.get("seed", summary.get("seed", 0)))
    return int(summary.get("seed", 0))


def _metric_mean(rows: list[dict[str, Any]], key: str) -> float:
    return _mean([_float(row.get("metrics", {}).get(key)) for row in rows])


def _descriptor_axis_values(rows: list[dict[str, Any]], axis: str) -> list[float]:
    values: list[float] = []
    for row in rows:
        descriptor = row.get("descriptor") or {}
        names = list(descriptor.get("names") or [])
        raw_values = list(descriptor.get("values") or [])
        if axis in names:
            index = names.index(axis)
            if index < len(raw_values):
                values.append(_float(raw_values[index]))
                continue
        metrics = row.get("metrics") or {}
        if axis in metrics:
            values.append(_float(metrics.get(axis)))
    return values


def summarize_run(run_dir: Path) -> dict[str, Any]:
    summary = _read_json(run_dir / "run_summary.json")
    rows = _read_jsonl(run_dir / "evaluations.jsonl")
    archive = summary.get("archive") or {}
    algorithm = str(summary.get("algorithm", "unknown"))
    best_rows = list(summary.get("best") or [])
    best_quality = _float(best_rows[0].get("quality")) if best_rows else 0.0
    best_metrics = best_rows[0].get("metrics", {}) if best_rows else {}
    descriptor_stds = {
        axis: _std(_descriptor_axis_values(rows, axis))
        for axis in DESCRIPTOR_AXES
    }
    telemetry_present = [
        ("runtime_message_density" in (row.get("metrics") or {}))
        and ("communication_runtime_neighbor_count_mean" in (row.get("metrics") or {}))
        for row in rows
    ]
    trajectory_refs = [
        row.get("trajectory_summary", {}).get("artifact_count", 0)
        for row in rows
    ]
    return {
        "run_dir": str(run_dir),
        "algorithm": algorithm,
        "seed": _seed_from_path(run_dir, summary),
        "budget": int(summary.get("budget", len(rows))),
        "evaluations": int(summary.get("evaluations", len(rows))),
        "cell_count": int(archive.get("cell_count", 0)),
        "coverage": _float(archive.get("coverage")),
        "qd_score": _float(archive.get("qd_score")),
        "best_quality": best_quality,
        "best_success_rate": _float(best_metrics.get("success_rate")),
        "best_targets_detected_rate": _float(best_metrics.get("targets_detected_rate")),
        "best_constraint_violation": _float(best_metrics.get("constraint_violation")),
        "metric_means": {key: _metric_mean(rows, key) for key in METRIC_KEYS},
        "descriptor_axis_std": descriptor_stds,
        "descriptor_axis_std_mean": _mean(list(descriptor_stds.values())),
        "target_detection_nonzero_fraction": _mean(
            [1.0 if _float((row.get("metrics") or {}).get("targets_detected_rate")) > 0.0 else 0.0 for row in rows]
        ),
        "scene_count_mean": _metric_mean(rows, "scene_count"),
        "communication_telemetry_fraction": _mean([1.0 if item else 0.0 for item in telemetry_present]),
        "trajectory_artifact_count_mean": _mean([_float(item) for item in trajectory_refs]),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_algorithm[str(row["algorithm"])].append(row)

    metrics = (
        "cell_count",
        "coverage",
        "qd_score",
        "best_quality",
        "best_success_rate",
        "best_targets_detected_rate",
        "best_constraint_violation",
        "descriptor_axis_std_mean",
        "target_detection_nonzero_fraction",
        "scene_count_mean",
        "communication_telemetry_fraction",
        "trajectory_artifact_count_mean",
    )
    result: dict[str, Any] = {}
    for algorithm, items in sorted(by_algorithm.items()):
        result[algorithm] = {
            "runs": len(items),
            "seeds": sorted(int(item["seed"]) for item in items),
            "metrics": {
                key: {
                    "mean": _mean([_float(item.get(key)) for item in items]),
                    "std": _std([_float(item.get(key)) for item in items]),
                }
                for key in metrics
            },
            "metric_means": {
                key: {
                    "mean": _mean([_float(item.get("metric_means", {}).get(key)) for item in items]),
                    "std": _std([_float(item.get("metric_means", {}).get(key)) for item in items]),
                }
                for key in METRIC_KEYS
            },
        }
    return result


def paired_deltas(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    by_pair: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        by_pair[int(row["seed"])][str(row["algorithm"])] = row
    metrics = (
        "cell_count",
        "qd_score",
        "best_quality",
        "best_success_rate",
        "best_targets_detected_rate",
        "descriptor_axis_std_mean",
    )
    deltas: dict[str, list[float]] = {key: [] for key in metrics}
    seeds: list[int] = []
    for seed, algorithms in sorted(by_pair.items()):
        if left not in algorithms or right not in algorithms:
            continue
        seeds.append(seed)
        for key in metrics:
            deltas[key].append(_float(algorithms[left].get(key)) - _float(algorithms[right].get(key)))
    return {
        "left": left,
        "right": right,
        "paired_seeds": seeds,
        "deltas": {
            key: {
                "mean": _mean(values),
                "std": _std(values),
                "wins": sum(1 for item in values if item > 0.0),
                "losses": sum(1 for item in values if item < 0.0),
                "ties": sum(1 for item in values if item == 0.0),
                "values": values,
            }
            for key, values in deltas.items()
        },
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    aggregate_payload = payload["aggregate"]
    paired = payload["paired_delta"]
    lines = [
        "# Patch145 High-Fidelity Scene-Family Task Audit",
        "",
        "This audit checks whether the `city/forest/building` scene family is suitable for QD-style evidence before large IsaacLab/GPU runs.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Runs | Seeds | Cells | QD-score | Best quality | Mean target detection | Descriptor std | Comm telemetry |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for algorithm, item in aggregate_payload.items():
        metrics = item["metrics"]
        metric_means = item["metric_means"]
        lines.append(
            "| "
            + " | ".join(
                [
                    algorithm,
                    str(item["runs"]),
                    ",".join(str(seed) for seed in item["seeds"]),
                    f"{metrics['cell_count']['mean']:.4f} +/- {metrics['cell_count']['std']:.4f}",
                    f"{metrics['qd_score']['mean']:.4f} +/- {metrics['qd_score']['std']:.4f}",
                    f"{metrics['best_quality']['mean']:.4f} +/- {metrics['best_quality']['std']:.4f}",
                    f"{metric_means['targets_detected_rate']['mean']:.4f} +/- {metric_means['targets_detected_rate']['std']:.4f}",
                    f"{metrics['descriptor_axis_std_mean']['mean']:.4f} +/- {metrics['descriptor_axis_std_mean']['std']:.4f}",
                    f"{metrics['communication_telemetry_fraction']['mean']:.4f}",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Paired MD-QD Minus Random",
            "",
            f"- Paired seeds: `{paired['paired_seeds']}`",
        ]
    )
    for key, item in paired["deltas"].items():
        lines.append(
            f"- `{key}`: mean delta `{item['mean']:.4f}` +/- `{item['std']:.4f}`; wins/losses/ties `{item['wins']}/{item['losses']}/{item['ties']}`; values `{[round(v, 6) for v in item['values']]}`"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "- Keep Patch145 as a task-diversity pre-audit if MD-QD improves cells/QD-score without losing descriptor variability or telemetry completeness.",
            "- Do not treat this as official high-fidelity proof yet: it is still a manifest-conditioned high-level evaluator.",
            "- Next gate should add vetted MAP-Elites/CMA-ME/AGE2-style baselines or increase this audit to budget 72 before long GPU/IsaacSim runs.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(ROOT / "results"))
    parser.add_argument("--run-glob", default=DEFAULT_RUN_GLOB)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "paper_notes" / "patch145_high_fidelity_scene_family_task_audit"),
    )
    args = parser.parse_args()

    results_root = Path(args.results_root)
    runs = sorted(path for path in results_root.glob(args.run_glob) if (path / "run_summary.json").is_file())
    if not runs:
        raise FileNotFoundError(f"No run summaries matched {results_root / args.run_glob}")

    rows = [summarize_run(path) for path in runs]
    payload = {
        "schema": "md_qd_swarm_high_fidelity_scene_family_audit_v1",
        "results_root": str(results_root),
        "run_glob": args.run_glob,
        "runs": rows,
        "aggregate": aggregate(rows),
        "paired_delta": paired_deltas(rows, "md_qd_swarm", "random"),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "patch145_high_fidelity_scene_family_task_audit.json"
    markdown_path = output_dir / "patch145_high_fidelity_scene_family_task_audit.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_markdown(payload, markdown_path)
    print(json.dumps({"json": str(json_path), "markdown": str(markdown_path)}, indent=2))


if __name__ == "__main__":
    main()
