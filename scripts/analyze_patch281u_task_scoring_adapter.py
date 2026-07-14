"""Patch281U task-scoring adapter for S4/S5 Route B validation.

This script scores existing cf2x live-loop telemetry with task-level rescue
signals: boundary membership, target proximity/coverage, and anti-hover
progress. These signals are quality / task diagnostics only; they are not
archive diversity axes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", default=[], help="Run directory containing patch242 report.")
    parser.add_argument("--report", action="append", default=[], help="Explicit patch242 report path.")
    parser.add_argument("--scoring-config", required=True)
    parser.add_argument("--scene-manifest", default=None)
    parser.add_argument("--output-dir", default="results/patch281u_task_scoring_adapter")
    parser.add_argument("--dataset-id", default=None)
    parser.add_argument("--prefer-manifest-targets", action="store_true")
    parser.add_argument("--prefer-manifest-volume", action="store_true")
    parser.add_argument("--label", default="patch281u_task_scoring")
    return parser


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _sha256(path: str | Path) -> str | None:
    resolved = _resolve(path)
    if not resolved.is_file():
        return None
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: str | Path) -> dict[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _report_paths(args: argparse.Namespace) -> list[Path]:
    paths: list[Path] = []
    for item in args.report:
        paths.append(_resolve(item))
    for item in args.run_dir:
        run_dir = _resolve(item)
        paths.append(run_dir / "patch242_live_cf2x_policy_loop_report.json")
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve())
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def _as_points(values: Any) -> list[list[float]]:
    if not isinstance(values, list):
        return []
    points: list[list[float]] = []
    for item in values:
        if not isinstance(item, list) or len(item) < 2:
            continue
        z = float(item[2]) if len(item) > 2 else 0.0
        points.append([float(item[0]), float(item[1]), z])
    return points


def _scene_semantics(path: str | None) -> dict[str, Any]:
    if not path:
        return {}
    manifest = _read_json(path)
    mission = manifest.get("mission_semantics")
    return mission if isinstance(mission, dict) else {}


def _inside(point: list[float], bounds: list[float]) -> bool:
    if len(bounds) < 6:
        return True
    x, y, z = point[:3]
    xmin, xmax, ymin, ymax, zmin, zmax = [float(v) for v in bounds[:6]]
    return xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax


def _dist(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _target_summary(
    points: list[list[float]],
    targets: list[list[float]],
    *,
    target_radius: float,
) -> dict[str, Any]:
    target_min_distances = []
    covered = []
    for target in targets:
        min_d = min((_dist(point, target) for point in points), default=float("inf"))
        target_min_distances.append(min_d)
        covered.append(min_d <= target_radius)
    target_coverage_rate = sum(1 for v in covered if v) / max(1, len(covered))
    if target_min_distances:
        proximity_scores = [max(0.0, 1.0 - d / max(target_radius * 3.0, 1e-6)) for d in target_min_distances]
        target_proximity_score = sum(proximity_scores) / len(proximity_scores)
    else:
        target_proximity_score = 0.0
    return {
        "target_min_distances_m": target_min_distances,
        "target_coverage_rate": target_coverage_rate,
        "target_proximity_score": target_proximity_score,
    }


def _load_telemetry(report: dict[str, Any], report_path: Path) -> dict[str, Any]:
    raw = report.get("telemetry_path") or report.get("policy_records_path")
    candidates = []
    if isinstance(raw, str) and raw:
        candidates.append(_resolve(raw))
        candidates.append(ROOT / raw)
        candidates.append(report_path.parent / Path(raw).name)
    candidates.append(report_path.parent / "patch242_live_cf2x_telemetry.json")
    for path in candidates:
        if path.exists():
            return _read_json(path)
    raise FileNotFoundError(f"No telemetry found for {report_path}")


def _positions_from_telemetry(telemetry: dict[str, Any]) -> tuple[list[list[list[float]]], str]:
    policy_records = telemetry.get("policy_records")
    if isinstance(policy_records, list):
        frames = []
        for row in policy_records:
            pts = _as_points(row.get("positions_scene_xyz") if isinstance(row, dict) else None)
            if pts:
                frames.append(pts)
        if frames:
            return frames, "policy_records.positions_scene_xyz"
    records = telemetry.get("records")
    if isinstance(records, list):
        frames = []
        for row in records:
            pts = _as_points(row.get("root_pos_w") if isinstance(row, dict) else None)
            if pts:
                frames.append(pts)
        if frames:
            return frames, "records.root_pos_w"
    return [], "none"


def _crash_semantics(report: dict[str, Any], telemetry: dict[str, Any]) -> dict[str, Any]:
    """Return contact/crash semantics that must dominate task scoring."""

    candidates: list[dict[str, Any]] = []
    for source_name, payload in (("report", report), ("telemetry", telemetry)):
        if not isinstance(payload, dict):
            continue
        for key in (
            "physx_crash",
            "contact_crash",
            "crash_semantics",
            "obstacle_contact",
            "collision_semantics",
        ):
            value = payload.get(key)
            if isinstance(value, dict):
                row = dict(value)
                row["source"] = f"{source_name}.{key}"
                candidates.append(row)
        for key in ("cases", "contact_events", "collision_events", "crash_events"):
            rows = payload.get(key)
            if not isinstance(rows, list):
                continue
            for index, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                if any(
                    field in row
                    for field in (
                        "contact_detected",
                        "obstacle_contact",
                        "obstacle_collision",
                        "crash",
                        "terminated",
                    )
                ):
                    item = dict(row)
                    item["source"] = f"{source_name}.{key}[{index}]"
                    candidates.append(item)

    records = telemetry.get("records")
    if isinstance(records, list):
        for index, row in enumerate(records):
            if not isinstance(row, dict):
                continue
            value = row.get("physx_crash") or row.get("contact_crash") or row.get("obstacle_contact")
            if isinstance(value, dict):
                payload = dict(value)
                payload["source"] = f"telemetry.records[{index}]"
                candidates.append(payload)
            elif value is True:
                candidates.append({"source": f"telemetry.records[{index}]", "contact_detected": True})

    contact_detected = any(
        bool(
            item.get("contact_detected")
            or item.get("obstacle_contact")
            or item.get("obstacle_collision")
            or item.get("crash")
            or item.get("terminated")
        )
        for item in candidates
    )
    crash_source = next((item.get("source") for item in candidates if item), None)
    return {
        "contact_or_crash_detected": bool(contact_detected),
        "source": crash_source,
        "records": candidates,
        "post_contact_success_credit_allowed": False,
        "post_contact_qd_quality_credit_allowed": False,
    }


def _path_lengths(frames: list[list[list[float]]]) -> list[float]:
    if len(frames) < 2:
        return []
    agent_count = min(len(frame) for frame in frames)
    lengths = [0.0 for _ in range(agent_count)]
    for prev, cur in zip(frames[:-1], frames[1:]):
        for idx in range(agent_count):
            lengths[idx] += _dist(prev[idx], cur[idx])
    return lengths


def _centroid(frame: list[list[float]]) -> list[float]:
    if not frame:
        return [0.0, 0.0, 0.0]
    return [mean([p[axis] for p in frame]) for axis in range(3)]


def _score_report(
    *,
    report_path: Path,
    scoring: dict[str, Any],
    scoring_config_path: Path | None = None,
    scene: dict[str, Any],
    prefer_manifest_targets: bool,
    prefer_manifest_volume: bool,
) -> dict[str, Any]:
    report = _read_json(report_path)
    telemetry = _load_telemetry(report, report_path)
    frames, position_source = _positions_from_telemetry(telemetry)
    flat_positions = [point for frame in frames for point in frame]
    config_targets = _as_points(scoring.get("target_points_xyz_m"))
    manifest_targets = _as_points(scene.get("targets"))
    targets = manifest_targets if (prefer_manifest_targets and manifest_targets) else config_targets
    bounds = list(scoring.get("bounds_xyz_m") or [])
    manifest_volume = list(scene.get("formal_scoring_volume_m") or [])
    if prefer_manifest_volume and len(manifest_volume) >= 6:
        bounds = [float(v) for v in manifest_volume[:6]]
    target_radius = float(scoring.get("target_radius_m", 5.0))
    inside_values = [_inside(point, bounds) for point in flat_positions] if flat_positions else []
    boundary_inside_ratio = sum(1 for v in inside_values if v) / max(1, len(inside_values))
    target_summary = _target_summary(flat_positions, targets, target_radius=target_radius)
    initial_target_summary = _target_summary(frames[0] if frames else [], targets, target_radius=target_radius)
    target_min_distances = list(target_summary["target_min_distances_m"])
    target_coverage_rate = float(target_summary["target_coverage_rate"])
    target_proximity_score = float(target_summary["target_proximity_score"])
    initial_target_min_distances = list(initial_target_summary["target_min_distances_m"])
    initial_target_coverage_rate = float(initial_target_summary["target_coverage_rate"])
    initial_target_proximity_score = float(initial_target_summary["target_proximity_score"])
    target_coverage_gain = target_coverage_rate - initial_target_coverage_rate
    target_proximity_gain = target_proximity_score - initial_target_proximity_score
    lengths = _path_lengths(frames)
    mean_agent_path_length = sum(lengths) / max(1, len(lengths))
    centroids = [_centroid(frame) for frame in frames]
    initial_centroid = centroids[0] if centroids else [0.0, 0.0, 0.0]
    centroid_displacement = max((_dist(c, initial_centroid) for c in centroids), default=0.0)
    min_centroid_displacement = float(scoring.get("min_centroid_displacement_m", 0.0))
    min_mean_agent_path_length = float(scoring.get("min_mean_agent_path_length_m", 0.0))
    anti_hover_global_pass = (
        centroid_displacement >= min_centroid_displacement
        and mean_agent_path_length >= min_mean_agent_path_length
    )
    anti_hover_legacy_score = 0.5 * min(1.0, centroid_displacement / max(min_centroid_displacement, 1e-6))
    anti_hover_legacy_score += 0.5 * min(1.0, mean_agent_path_length / max(min_mean_agent_path_length, 1e-6))
    scene_xy_diagonal_m = float("nan")
    scene_scaled_min_centroid_displacement = min_centroid_displacement
    scene_scaled_min_mean_agent_path_length = min_mean_agent_path_length
    scene_progress_enabled = bool(prefer_manifest_volume and len(bounds) >= 6 and targets)
    if scene_progress_enabled:
        xmin, xmax, ymin, ymax = [float(v) for v in bounds[:4]]
        scene_xy_diagonal_m = math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2)
        if min_centroid_displacement > 0.0 and math.isfinite(scene_xy_diagonal_m):
            scene_scaled_min_centroid_displacement = min(
                min_centroid_displacement,
                max(1.0, 0.20 * scene_xy_diagonal_m),
            )
        if min_mean_agent_path_length > 0.0 and math.isfinite(scene_xy_diagonal_m):
            scene_scaled_min_mean_agent_path_length = min(
                min_mean_agent_path_length,
                max(2.0, 0.30 * scene_xy_diagonal_m),
            )
    min_target_proximity_gain = float(scoring.get("min_target_proximity_gain_for_scene_progress_smoke", 0.05))
    min_target_coverage_gain = float(scoring.get("min_target_coverage_gain_for_scene_progress_smoke", 0.20))
    progress_signal_ratio = max(
        target_proximity_gain / max(min_target_proximity_gain, 1e-6),
        target_coverage_gain / max(min_target_coverage_gain, 1e-6),
    )
    anti_hover_scene_progress_pass = bool(
        scene_progress_enabled
        and centroid_displacement >= scene_scaled_min_centroid_displacement
        and mean_agent_path_length >= scene_scaled_min_mean_agent_path_length
        and progress_signal_ratio >= 1.0
    )
    anti_hover_scene_progress_score = 0.0
    if scene_progress_enabled:
        anti_hover_scene_progress_score = (
            min(1.0, centroid_displacement / max(scene_scaled_min_centroid_displacement, 1e-6))
            + min(1.0, mean_agent_path_length / max(scene_scaled_min_mean_agent_path_length, 1e-6))
            + min(1.0, progress_signal_ratio)
        ) / 3.0
    anti_hover_pass = anti_hover_global_pass or anti_hover_scene_progress_pass
    anti_hover_score = max(anti_hover_legacy_score, anti_hover_scene_progress_score)
    weights = scoring.get("quality_weights") if isinstance(scoring.get("quality_weights"), dict) else {}
    quality = (
        float(weights.get("target_coverage", 0.4)) * target_coverage_rate
        + float(weights.get("target_proximity", 0.25)) * target_proximity_score
        + float(weights.get("boundary_inside", 0.2)) * boundary_inside_ratio
        + float(weights.get("anti_hover", 0.15)) * anti_hover_score
    )
    min_boundary = float(scoring.get("min_boundary_inside_ratio", 0.0))
    min_coverage = float(scoring.get("min_target_coverage_rate_for_smoke", 0.0))
    task_smoke_pass = boundary_inside_ratio >= min_boundary and target_coverage_rate >= min_coverage and anti_hover_pass
    crash = _crash_semantics(report, telemetry)
    if crash["contact_or_crash_detected"]:
        quality = 0.0
        task_smoke_pass = False
    scoring_agent_count = min((len(frame) for frame in frames), default=0)
    scene_rule_logging = report.get("scene_rule_logging") if isinstance(report.get("scene_rule_logging"), dict) else {}
    configured_agent_count = scene_rule_logging.get("configured_agent_count", report.get("agent_count"))
    spawned_cf2x_count = scene_rule_logging.get("spawned_cf2x_count", report.get("num_instances"))
    telemetry_agent_count = scene_rule_logging.get("telemetry_agent_count")
    agent_count_consistency_pass = bool(
        configured_agent_count is not None
        and int(configured_agent_count) == int(spawned_cf2x_count or -1)
        and int(configured_agent_count) == int(telemetry_agent_count or -1)
        and int(configured_agent_count) == int(scoring_agent_count)
    )
    scoring_mode = (
        "manifest_targets_manifest_volume"
        if prefer_manifest_targets and prefer_manifest_volume
        else "manifest_targets_config_volume"
        if prefer_manifest_targets
        else "config_targets_manifest_volume"
        if prefer_manifest_volume
        else "deterministic_config_targets"
    )
    return {
        "report_path": str(report_path),
        "run_dir": str(report_path.parent),
        "ok": bool(report.get("ok")),
        "status": report.get("status"),
        "scene_key": report.get("scene_key"),
        "override_gene_label": report.get("override_gene_label"),
        "agent_count": int(report.get("agent_count") or 0),
        "configured_agent_count": configured_agent_count,
        "spawned_cf2x_count": spawned_cf2x_count,
        "telemetry_agent_count": telemetry_agent_count,
        "scoring_agent_count": int(scoring_agent_count),
        "agent_count_consistency_pass": agent_count_consistency_pass,
        "position_source": position_source,
        "scoring_mode": scoring_mode,
        "scoring_config_hash": _sha256(scoring_config_path) if scoring_config_path is not None else None,
        "used_manifest_targets": bool(targets and targets == manifest_targets),
        "used_manifest_volume": bool(len(manifest_volume) >= 6 and bounds == [float(v) for v in manifest_volume[:6]]),
        "frame_count": len(frames),
        "sample_count": len(flat_positions),
        "bounds_xyz_m": bounds,
        "target_count": len(targets),
        "target_radius_m": target_radius,
        "initial_target_coverage_rate": initial_target_coverage_rate,
        "initial_target_proximity_score": initial_target_proximity_score,
        "initial_target_min_distances_m": initial_target_min_distances,
        "boundary_inside_ratio": boundary_inside_ratio,
        "target_coverage_rate": target_coverage_rate,
        "target_proximity_score": target_proximity_score,
        "target_coverage_gain": target_coverage_gain,
        "target_proximity_gain": target_proximity_gain,
        "target_min_distances_m": target_min_distances,
        "centroid_displacement_m": centroid_displacement,
        "mean_agent_path_length_m": mean_agent_path_length,
        "anti_hover_global_pass": bool(anti_hover_global_pass),
        "anti_hover_legacy_score": anti_hover_legacy_score,
        "anti_hover_scene_progress_enabled": bool(scene_progress_enabled),
        "anti_hover_scene_progress_pass": bool(anti_hover_scene_progress_pass),
        "anti_hover_scene_progress_score": anti_hover_scene_progress_score,
        "anti_hover_gate_mode": "legacy_global_or_scene_progress",
        "scene_xy_diagonal_m": scene_xy_diagonal_m,
        "min_centroid_displacement_m": min_centroid_displacement,
        "min_mean_agent_path_length_m": min_mean_agent_path_length,
        "scene_scaled_min_centroid_displacement_m": scene_scaled_min_centroid_displacement,
        "scene_scaled_min_mean_agent_path_length_m": scene_scaled_min_mean_agent_path_length,
        "min_target_proximity_gain_for_scene_progress_smoke": min_target_proximity_gain,
        "min_target_coverage_gain_for_scene_progress_smoke": min_target_coverage_gain,
        "anti_hover_pass": bool(anti_hover_pass),
        "anti_hover_score": anti_hover_score,
        "task_quality_score": quality,
        "task_smoke_pass": bool(task_smoke_pass),
        "crash_semantics": crash,
        "crash_zeroed_task_credit": bool(crash["contact_or_crash_detected"]),
        "not_archive_diversity_axis": True,
        "limitations": [
            "Task coverage/proximity is a quality diagnostic, not an archive diversity axis.",
            "This adapter scores telemetry offline; it does not add USD obstacle collision to the live loop.",
            "Boundary/entry checks are only as strong as the supplied bounds or scene manifest semantics.",
        ],
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "report_path",
        "run_dir",
        "ok",
        "status",
        "scene_key",
        "agent_count",
        "configured_agent_count",
        "spawned_cf2x_count",
        "telemetry_agent_count",
        "scoring_agent_count",
        "agent_count_consistency_pass",
        "scoring_mode",
        "scoring_config_hash",
        "used_manifest_targets",
        "used_manifest_volume",
        "position_source",
        "task_smoke_pass",
        "task_quality_score",
        "boundary_inside_ratio",
        "target_coverage_rate",
        "target_proximity_score",
        "centroid_displacement_m",
        "mean_agent_path_length_m",
        "anti_hover_pass",
        "target_count",
        "frame_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch281U Task Scoring Adapter",
        "",
        f"Dataset: `{report.get('dataset_id')}`",
        f"Rows: `{len(report.get('rows', []))}`",
        "",
        "| Run | OK | Task pass | Quality | Boundary | Coverage | Proximity | Centroid m | Path m |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("rows", []):
        run_name = Path(str(row.get("run_dir", ""))).name
        lines.append(
            "| "
            f"`{run_name}` | "
            f"{row.get('ok')} | "
            f"{row.get('task_smoke_pass')} | "
            f"{float(row.get('task_quality_score', 0.0)):.6f} | "
            f"{float(row.get('boundary_inside_ratio', 0.0)):.3f} | "
            f"{float(row.get('target_coverage_rate', 0.0)):.3f} | "
            f"{float(row.get('target_proximity_score', 0.0)):.3f} | "
            f"{float(row.get('centroid_displacement_m', 0.0)):.3f} | "
            f"{float(row.get('mean_agent_path_length_m', 0.0)):.3f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "- Task quality is kept separate from archive diversity.",
            "- A failed task pass does not invalidate 3D safety-diversity evidence; it marks the candidate as not yet sufficient for S4/S5 rescue claims.",
            "- This adapter does not enforce USD obstacle collision in IsaacLab; it scores existing telemetry.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    report_paths = _report_paths(args)
    if not report_paths:
        raise SystemExit("Provide --run-dir or --report.")
    scoring = _read_json(args.scoring_config)
    scene = _scene_semantics(args.scene_manifest)
    rows = [
        _score_report(
            report_path=path,
            scoring=scoring,
            scoring_config_path=_resolve(args.scoring_config),
            scene=scene,
            prefer_manifest_targets=bool(args.prefer_manifest_targets),
            prefer_manifest_volume=bool(args.prefer_manifest_volume),
        )
        for path in report_paths
    ]
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema": "md_qd_swarm_patch281u_task_scoring_adapter_v1",
        "dataset_id": args.dataset_id or scoring.get("dataset_id"),
        "label": args.label,
        "scoring_config": str(_resolve(args.scoring_config)),
        "scene_manifest": str(_resolve(args.scene_manifest)) if args.scene_manifest else None,
        "row_count": len(rows),
        "task_pass_count": sum(1 for row in rows if row.get("task_smoke_pass")),
        "mean_task_quality_score": sum(float(row["task_quality_score"]) for row in rows) / max(1, len(rows)),
        "mean_boundary_inside_ratio": sum(float(row["boundary_inside_ratio"]) for row in rows) / max(1, len(rows)),
        "mean_target_coverage_rate": sum(float(row["target_coverage_rate"]) for row in rows) / max(1, len(rows)),
        "rows": rows,
    }
    _write_json(output_dir / "patch281u_task_scoring_adapter.json", summary)
    _write_csv(output_dir / "patch281u_task_scoring_adapter.csv", rows)
    _write_markdown(output_dir / "patch281u_task_scoring_adapter.md", summary)
    print(json.dumps({k: summary[k] for k in ["row_count", "task_pass_count", "mean_task_quality_score"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
