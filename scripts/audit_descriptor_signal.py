"""Audit gene-to-descriptor controllability across evaluator families.

This script answers a question that ordinary QD-score runs cannot answer:
whether a benchmark has a measurable gene -> behavior -> descriptor signal.  A
low signal benchmark should not be used to reject descriptor-targeted methods.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from random import Random
from typing import Any, Callable

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.cf2x_formation_adapter import evaluate_with_artifacts as evaluate_cf2x_formation
from envs.public_adapters.dsse_adapter import evaluate as evaluate_dsse
from envs.public_adapters.high_fidelity_scene_family_adapter import evaluate as evaluate_high_fidelity_scene
from envs.public_adapters.sarenv_adapter import evaluate as evaluate_sarenv
from envs.public_adapters.vmas_adapter import evaluate as evaluate_vmas
from mdqd.descriptors import extract_descriptor
from mdqd.io import load_experiment_config, load_structured_config, write_json
from mdqd.search_space import SearchSpace


DESCRIPTOR_NAMES = (
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/algorithms/md_qd_swarm.yaml")
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260622)
    parser.add_argument("--output-dir", default="paper_notes/patch150_descriptor_signal_audit")
    parser.add_argument("--skip-downtown", action="store_true")
    parser.add_argument("--export-cf2x-trajectory-json", action="store_true", default=True)
    return parser


def _load_mission(path: str) -> MissionSpec:
    return MissionSpec.from_dict(load_structured_config(project_root() / path))


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    try:
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return None
        return result
    except (TypeError, ValueError):
        return None


def _rankdata(values: list[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or len(y) < 3:
        return 0.0
    x = x.astype(float)
    y = y.astype(float)
    x = x - float(np.mean(x))
    y = y - float(np.mean(y))
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(x, y) / denom)


def _spearman(x_values: list[float], y_values: list[float]) -> float:
    return _pearson(_rankdata(x_values), _rankdata(y_values))


def _sample_base_values(space: SearchSpace, rng: Random) -> dict[str, Any]:
    values = space.sample(rng)
    return values


def _sample_cf2x_values(space: SearchSpace, rng: Random) -> dict[str, Any]:
    values = _sample_base_values(space, rng)
    values.update(
        {
            "formation_spacing_m": rng.uniform(0.55, 4.60),
            "target_speed_mps": rng.uniform(0.12, 2.20),
            "aggressiveness_factor": rng.uniform(0.10, 1.35),
            "formation_shape": rng.choice(["line", "v", "wedge", "column"]),
            "formation_horizon": rng.randint(70, 150),
        }
    )
    return values


def _planned_cf2x_metrics(values: dict[str, Any], candidate_id: str) -> dict[str, float]:
    spacing = float(values["formation_spacing_m"])
    speed = float(values["target_speed_mps"])
    aggression = float(values["aggressiveness_factor"])
    top_k = float(values.get("neighbor_top_k", 4))
    radius = float(values.get("communication_radius", 12.0))
    dropout = float(values.get("dropout_rate", 0.10))
    spacing_norm = max(0.0, min(1.0, (spacing - 0.55) / 4.05))
    speed_norm = max(0.0, min(1.0, speed / 2.2))
    aggression_norm = max(0.0, min(1.0, aggression / 1.35))
    comm = max(0.0, min(1.0, 0.42 * (top_k / 8.0) + 0.35 * (radius / 25.0) + 0.23 * (1.0 - dropout)))
    return {
        "success_rate": max(0.0, min(1.0, 0.55 + 0.25 * (1.0 - spacing_norm) + 0.10 * comm)),
        "coverage_rate": max(0.0, min(1.0, 0.20 + 0.58 * spacing_norm + 0.10 * speed_norm)),
        "formation_error": spacing_norm,
        "formation_compactness": max(0.0, min(1.0, 0.98 - 0.88 * spacing_norm)),
        "search_dispersion": max(0.0, min(1.0, 0.08 + 0.86 * spacing_norm)),
        "communication_load": comm,
        "path_aggressiveness": max(0.0, min(1.0, 0.08 + 0.52 * speed_norm + 0.32 * aggression_norm)),
        "constraint_violation": 0.0,
        "generalization_score": 0.75,
        "evaluation_cost": 0.2,
        "episode_return": 0.0,
        "completion_time": max(0.0, min(1.0, 1.0 - speed_norm)),
        "path_cost": max(0.0, min(1.0, 0.35 * spacing_norm + 0.35 * speed_norm)),
        "formation_spacing_m": spacing,
        "target_speed_mps": speed,
        "aggressiveness_factor": aggression,
        "cf2x_planned_descriptor_only": 1.0,
    }


def _evaluate_family(
    family: str,
    values: dict[str, Any],
    candidate_id: str,
    missions: dict[str, MissionSpec],
) -> tuple[dict[str, float], dict[str, Any]]:
    if family == "cf2x_planned":
        return _planned_cf2x_metrics(values, candidate_id), {}
    if family == "cf2x_trajectory":
        metrics, artifact = evaluate_cf2x_formation(
            missions["formation"],
            candidate_id,
            values,
            fidelity="F1_short_rollout",
        )
        return metrics, artifact
    if family == "sarenv_local":
        return evaluate_sarenv(missions["rescue"], candidate_id, values, fidelity="F1_short_rollout"), {}
    if family == "vmas_discovery":
        return evaluate_vmas(missions["rescue"], candidate_id, values, fidelity="F1_short_rollout"), {}
    if family == "dsse_search":
        return evaluate_dsse(missions["rescue"], candidate_id, values, fidelity="F1_short_rollout"), {}
    if family == "downtown_high_fidelity_proxy":
        return evaluate_high_fidelity_scene(missions["downtown"], candidate_id, values, fidelity="F1_short_rollout"), {}
    raise ValueError(f"Unknown family: {family}")


def _cell_id(values: list[float], bins: int = 6) -> str:
    parts = []
    for value in values:
        idx = int(max(0, min(bins - 1, math.floor(float(value) * bins))))
        parts.append(str(idx))
    return ":".join(parts)


def _rows_for_family(
    family: str,
    samples: int,
    rng: Random,
    space: SearchSpace,
    missions: dict[str, MissionSpec],
    output_dir: Path,
    *,
    export_cf2x_trajectory_json: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in range(samples):
        values = _sample_cf2x_values(space, rng) if family.startswith("cf2x") else _sample_base_values(space, rng)
        candidate_id = f"descriptor_signal_{family}_{index:04d}_{rng.randrange(1 << 30):08x}"
        metrics, artifact = _evaluate_family(family, values, candidate_id, missions)
        descriptor = extract_descriptor(metrics)
        row: dict[str, Any] = {
            "family": family,
            "sample_index": index,
            "candidate_id": candidate_id,
            "descriptor_cell_b6": _cell_id(list(descriptor.values), bins=6),
        }
        for key, value in values.items():
            num = _numeric(value)
            if num is not None:
                row[f"gene.{key}"] = num
        for name, value in zip(descriptor.names, descriptor.values):
            row[f"descriptor.{name}"] = float(value)
        for key, value in metrics.items():
            num = _numeric(value)
            if num is not None:
                row[f"metric.{key}"] = num
        if export_cf2x_trajectory_json and family == "cf2x_trajectory" and index in {0, samples // 2, samples - 1}:
            trajectory_path = output_dir / f"{family}_{index:04d}_trajectory.json"
            write_json(
                trajectory_path,
                {
                    "schema": "md_qd_swarm_descriptor_signal_cf2x_trajectory_v1",
                    "family": family,
                    "candidate_id": candidate_id,
                    "values": values,
                    "metrics": metrics,
                    "trajectory": artifact.get("trajectory", []),
                    "limitation": artifact.get("limitation", ""),
                },
            )
            row["artifact.trajectory_json"] = str(trajectory_path)
        rows.append(row)
    return rows


def _correlation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    families = sorted({str(row["family"]) for row in rows})
    corr_rows: list[dict[str, Any]] = []
    for family in families:
        items = [row for row in rows if row["family"] == family]
        gene_keys = sorted(key for key in {k for row in items for k in row} if key.startswith("gene."))
        desc_keys = [f"descriptor.{name}" for name in DESCRIPTOR_NAMES]
        for gene_key in gene_keys:
            for desc_key in desc_keys:
                pairs = [
                    (float(row[gene_key]), float(row[desc_key]))
                    for row in items
                    if gene_key in row and desc_key in row
                ]
                if len(pairs) < 3:
                    continue
                x, y = zip(*pairs)
                corr = _spearman(list(x), list(y))
                corr_rows.append(
                    {
                        "family": family,
                        "gene": gene_key.replace("gene.", ""),
                        "descriptor": desc_key.replace("descriptor.", ""),
                        "spearman": corr,
                        "abs_spearman": abs(corr),
                        "n": len(pairs),
                    }
                )
    return sorted(corr_rows, key=lambda row: (row["family"], -float(row["abs_spearman"]), row["gene"], row["descriptor"]))


def _family_summary(rows: list[dict[str, Any]], corr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for family in sorted({str(row["family"]) for row in rows}):
        items = [row for row in rows if row["family"] == family]
        family_corr = [row for row in corr_rows if row["family"] == family]
        descriptor_stats = {}
        descriptor_signal = {}
        for name in DESCRIPTOR_NAMES:
            key = f"descriptor.{name}"
            values = [float(row[key]) for row in items if key in row]
            desc_corr = [row for row in family_corr if row["descriptor"] == name]
            max_abs = max([float(row["abs_spearman"]) for row in desc_corr] or [0.0])
            std = float(np.std(values)) if values else 0.0
            descriptor_stats[name] = {
                "mean": float(np.mean(values)) if values else 0.0,
                "std": std,
                "min": float(np.min(values)) if values else 0.0,
                "max": float(np.max(values)) if values else 0.0,
            }
            descriptor_signal[name] = {
                "max_abs_gene_spearman": max_abs,
                "variance_active": bool(std >= 0.03),
                "controllable": bool(std >= 0.03 and max_abs >= 0.30),
            }
        best_abs = max([float(row["abs_spearman"]) for row in family_corr] or [0.0])
        median_top = float(np.median(sorted([float(row["abs_spearman"]) for row in family_corr], reverse=True)[:8])) if family_corr else 0.0
        cells = sorted({str(row["descriptor_cell_b6"]) for row in items})
        controllable_count = sum(1 for item in descriptor_signal.values() if item["controllable"])
        active_count = sum(1 for item in descriptor_signal.values() if item["variance_active"])
        payload[family] = {
            "samples": len(items),
            "unique_cells_b6": len(cells),
            "descriptor_stats": descriptor_stats,
            "descriptor_signal": descriptor_signal,
            "active_descriptor_count": active_count,
            "controllable_descriptor_count": controllable_count,
            "best_abs_gene_descriptor_spearman": best_abs,
            "median_top8_abs_gene_descriptor_spearman": median_top,
            "signal_label": _signal_label(best_abs, controllable_count, active_count),
            "top_correlations": family_corr[:12],
        }
    return payload


def _signal_label(best_abs: float, controllable_count: int, active_count: int) -> str:
    if active_count < 4:
        if controllable_count >= 3 and best_abs >= 0.60:
            return "partial_high_signal_dead_descriptor"
        return "partial_or_degenerate_descriptor_space"
    if controllable_count >= 4 and best_abs >= 0.80:
        return "high"
    if controllable_count >= 3 and best_abs >= 0.60:
        return "medium_high"
    if controllable_count >= 2 and best_abs >= 0.30:
        return "weak_to_medium"
    return "low_or_noise_dominated"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Descriptor Signal Audit",
        "",
        f"- Samples per family: `{payload['samples_per_family']}`",
        f"- Seed: `{payload['seed']}`",
        "",
        "## Summary",
        "",
        "| Family | Samples | Unique b6 cells | Active dims | Controllable dims | Best | Top8 median | Signal |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for family, item in payload["families"].items():
        lines.append(
            f"| {family} | {item['samples']} | {item['unique_cells_b6']} | "
            f"{item['active_descriptor_count']} | {item['controllable_descriptor_count']} | "
            f"{item['best_abs_gene_descriptor_spearman']:.4f} | "
            f"{item['median_top8_abs_gene_descriptor_spearman']:.4f} | {item['signal_label']} |"
        )
    lines.extend(["", "## Descriptor Dimensionality", ""])
    for family, item in payload["families"].items():
        lines.extend([f"### {family}", "", "| Descriptor | Std | Max abs Spearman | Active | Controllable |", "|---|---:|---:|---:|---:|"])
        for name in DESCRIPTOR_NAMES:
            stats = item["descriptor_stats"][name]
            signal = item["descriptor_signal"][name]
            lines.append(
                f"| {name} | {stats['std']:.4f} | {signal['max_abs_gene_spearman']:.4f} | "
                f"{int(signal['variance_active'])} | {int(signal['controllable'])} |"
            )
        lines.append("")
    lines.extend(["", "## Top Correlations", ""])
    for family, item in payload["families"].items():
        lines.extend([f"### {family}", "", "| Gene | Descriptor | Spearman | Abs |", "|---|---|---:|---:|"])
        for row in item["top_correlations"][:10]:
            lines.append(
                f"| {row['gene']} | {row['descriptor']} | {row['spearman']:.4f} | {row['abs_spearman']:.4f} |"
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "- `high` means descriptor-targeted proposals are worth re-testing on this benchmark.",
            "- `low_or_noise_dominated` means the benchmark should not be used to reject descriptor-targeting methods.",
            "- `cf2x_planned` is a construct validity check only; `cf2x_trajectory` is the first behavioral smoke.",
            "- Final cf2x claims still require IsaacLab rotor-level replay/training; this audit only checks descriptor signal.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_experiment_config(root / args.config)
    space = SearchSpace.from_config(config)
    missions = {
        "rescue": _load_mission("configs/missions/rescue_search_3d.yaml"),
        "formation": _load_mission("configs/missions/formation_passage_3d.yaml"),
        "downtown": _load_mission("configs/missions/high_fidelity_downtown_highrise_rule_hardened.yaml"),
    }
    families = ["cf2x_planned", "cf2x_trajectory", "sarenv_local", "vmas_discovery", "dsse_search"]
    if not args.skip_downtown:
        families.append("downtown_high_fidelity_proxy")
    rng = Random(args.seed)
    rows: list[dict[str, Any]] = []
    for family in families:
        rows.extend(
            _rows_for_family(
                family,
                max(3, int(args.samples)),
                rng,
                space,
                missions,
                output_dir,
                export_cf2x_trajectory_json=bool(args.export_cf2x_trajectory_json),
            )
        )
    corr_rows = _correlation_rows(rows)
    payload = {
        "schema": "md_qd_swarm_descriptor_signal_audit_v1",
        "seed": int(args.seed),
        "samples_per_family": int(args.samples),
        "families": _family_summary(rows, corr_rows),
        "rows_csv": str(output_dir / "descriptor_signal_rows.csv"),
        "correlations_csv": str(output_dir / "descriptor_signal_correlations.csv"),
        "claim_boundary": "Descriptor controllability smoke; not final performance evidence.",
    }
    write_json(output_dir / "descriptor_signal_audit.json", payload)
    _write_csv(output_dir / "descriptor_signal_rows.csv", rows)
    _write_csv(output_dir / "descriptor_signal_correlations.csv", corr_rows)
    _write_markdown(output_dir / "descriptor_signal_audit.md", payload)
    print(json.dumps({"output_dir": str(output_dir), "families": payload["families"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
