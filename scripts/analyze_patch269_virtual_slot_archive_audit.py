"""Patch269: audit realized 3D descriptors from Patch268 virtual-slot telemetry.

This is a diagnostic archive audit, not a formal paper result.  It consumes
Patch242/Patch268 live cf2x reports and telemetry, recomputes descriptors from
realized root positions, and builds a small observable archive.  It deliberately
does not use target coverage or success rate as archive axes.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "results"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch269_virtual_slot_archive_audit_2026-06-23"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        default=None,
        help="Patch268/Patch242 run directory. May be supplied multiple times.",
    )
    parser.add_argument(
        "--glob",
        default="patch268_virtual_slot_live_n8*2026-06-23",
        help="Fallback results glob when --run-dir is omitted.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--band-width-m", type=float, default=0.20)
    parser.add_argument("--neighbor-radius-m", type=float, default=0.80)
    parser.add_argument(
        "--stable-tail-fraction",
        type=float,
        default=0.50,
        help="Fraction of final telemetry records used for archive axes; full-trajectory means remain diagnostics.",
    )
    parser.add_argument(
        "--z-span-bin-edges",
        default="0.15,0.45",
        help="Comma-separated realized z-span bin edges. Defaults preserve Patch269 behavior.",
    )
    parser.add_argument(
        "--pairwise-3d-bin-edges",
        default="1.45,2.10",
        help="Comma-separated realized mean 3D pairwise-distance bin edges. Defaults preserve Patch269 behavior.",
    )
    parser.add_argument("--min-separation-feasible-m", type=float, default=0.28)
    parser.add_argument("--max-xy-error-feasible-m", type=float, default=0.75)
    parser.add_argument("--max-z-error-feasible-m", type=float, default=0.20)
    return parser


def _resolve(path_raw: str | Path) -> Path:
    path = Path(path_raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _parse_bin_edges(raw: Any, default: list[float]) -> list[float]:
    if raw is None:
        return list(default)
    text = str(raw).strip()
    if not text:
        return list(default)
    edges: list[float] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            value = float(part)
        except ValueError:
            continue
        if math.isfinite(value):
            edges.append(value)
    return sorted(edges) if edges else list(default)


def _range_mean(value: Any, default: float = 0.0) -> float:
    if isinstance(value, dict):
        return _as_float(value.get("mean"), default)
    return _as_float(value, default)


def _range_max(value: Any, default: float = 0.0) -> float:
    if isinstance(value, dict):
        return _as_float(value.get("max"), default)
    return _as_float(value, default)


def _points3(values: Any) -> list[tuple[float, float, float]]:
    if not isinstance(values, list):
        return []
    points: list[tuple[float, float, float]] = []
    for item in values:
        if not isinstance(item, list) or len(item) < 2:
            continue
        z = item[2] if len(item) > 2 else 0.0
        points.append((_as_float(item[0]), _as_float(item[1]), _as_float(z)))
    return points


def _pairwise_distances_xy(points: list[tuple[float, float, float]]) -> list[float]:
    distances: list[float] = []
    for idx in range(len(points)):
        xi, yi, _ = points[idx]
        for jdx in range(idx + 1, len(points)):
            xj, yj, _ = points[jdx]
            distances.append(math.hypot(xi - xj, yi - yj))
    return distances


def _pairwise_distances_3d(points: list[tuple[float, float, float]]) -> list[float]:
    distances: list[float] = []
    for idx in range(len(points)):
        xi, yi, zi = points[idx]
        for jdx in range(idx + 1, len(points)):
            xj, yj, zj = points[jdx]
            distances.append(math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2))
    return distances


def _count_bands(values: list[float], band_width_m: float) -> int:
    if not values:
        return 0
    sorted_values = sorted(float(value) for value in values)
    width = max(float(band_width_m), 1.0e-6)
    count = 1
    band_sum = sorted_values[0]
    band_size = 1
    band_center = band_sum / band_size
    for value in sorted_values[1:]:
        if abs(value - band_center) > width:
            count += 1
            band_sum = value
            band_size = 1
        else:
            band_sum += value
            band_size += 1
        band_center = band_sum / max(band_size, 1)
    return int(count)


def _mean_neighbor_load(points: list[tuple[float, float, float]], radius_m: float) -> float:
    n = len(points)
    if n <= 1:
        return 0.0
    counts = [0 for _ in range(n)]
    for idx in range(n):
        xi, yi, _ = points[idx]
        for jdx in range(idx + 1, n):
            xj, yj, _ = points[jdx]
            if math.hypot(xi - xj, yi - yj) <= float(radius_m):
                counts[idx] += 1
                counts[jdx] += 1
    return float(mean(counts) / max(n - 1, 1))


def _mean_neighbor_load_3d(points: list[tuple[float, float, float]], radius_m: float) -> float:
    n = len(points)
    if n <= 1:
        return 0.0
    counts = [0 for _ in range(n)]
    for idx in range(n):
        xi, yi, zi = points[idx]
        for jdx in range(idx + 1, n):
            xj, yj, zj = points[jdx]
            if math.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2) <= float(radius_m):
                counts[idx] += 1
                counts[jdx] += 1
    return float(mean(counts) / max(n - 1, 1))


def _mean_or_none(values: list[float]) -> float | None:
    return mean(values) if values else None


def _descriptor_from_records(
    records: list[dict[str, Any]],
    *,
    band_width_m: float,
    neighbor_radius_m: float,
    stable_tail_fraction: float,
) -> dict[str, float | int | None]:
    snapshots: list[dict[str, float]] = []
    for row in records:
        points = _points3(row.get("root_pos_w"))
        if not points:
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        zs = [point[2] for point in points]
        long_span = max(xs) - min(xs)
        lat_span = max(ys) - min(ys)
        span_sum = long_span + lat_span
        distances = _pairwise_distances_xy(points)
        distances_3d = _pairwise_distances_3d(points)
        z_span = float(max(zs) - min(zs))
        span_sum_3d = long_span + lat_span + z_span
        snapshots.append(
            {
                "formation_lateral_fraction": lat_span / span_sum if span_sum > 1.0e-9 else 0.0,
                "formation_vertical_fraction": z_span / span_sum_3d if span_sum_3d > 1.0e-9 else 0.0,
                "formation_aspect_ratio_capped": min(
                    max(lat_span, long_span) / max(min(lat_span, long_span), 1.0e-6),
                    10.0,
                ),
                "formation_band_count": float(_count_bands(ys, band_width_m)),
                "communication_neighbor_load": _mean_neighbor_load(points, neighbor_radius_m),
                "communication_neighbor_load_3d": _mean_neighbor_load_3d(points, neighbor_radius_m),
                "mean_pairwise_distance_xy_m": float(mean(distances)) if distances else 0.0,
                "min_pairwise_distance_xy_m": float(min(distances)) if distances else 0.0,
                "mean_pairwise_distance_3d_m": float(mean(distances_3d)) if distances_3d else 0.0,
                "min_pairwise_distance_3d_m": float(min(distances_3d)) if distances_3d else 0.0,
                "z_span_m": z_span,
            }
        )
    record_count = len(snapshots)
    tail_count = max(1, int(math.ceil(record_count * max(0.0, min(1.0, float(stable_tail_fraction))))))
    tail = snapshots[-tail_count:] if snapshots else []

    def _series(name: str, source: list[dict[str, float]]) -> list[float]:
        return [float(item[name]) for item in source if name in item]

    lateral_fractions = _series("formation_lateral_fraction", snapshots)
    aspect_ratios = _series("formation_aspect_ratio_capped", snapshots)
    band_counts = _series("formation_band_count", snapshots)
    neighbor_loads = _series("communication_neighbor_load", snapshots)
    neighbor_loads_3d = _series("communication_neighbor_load_3d", snapshots)
    mean_pairwise = _series("mean_pairwise_distance_xy_m", snapshots)
    min_pairwise = _series("min_pairwise_distance_xy_m", snapshots)
    mean_pairwise_3d = _series("mean_pairwise_distance_3d_m", snapshots)
    min_pairwise_3d = _series("min_pairwise_distance_3d_m", snapshots)
    z_spans = _series("z_span_m", snapshots)
    vertical_fractions = _series("formation_vertical_fraction", snapshots)
    tail_lateral_fractions = _series("formation_lateral_fraction", tail)
    tail_vertical_fractions = _series("formation_vertical_fraction", tail)
    tail_aspect_ratios = _series("formation_aspect_ratio_capped", tail)
    tail_band_counts = _series("formation_band_count", tail)
    tail_neighbor_loads = _series("communication_neighbor_load", tail)
    tail_neighbor_loads_3d = _series("communication_neighbor_load_3d", tail)
    tail_mean_pairwise = _series("mean_pairwise_distance_xy_m", tail)
    tail_min_pairwise = _series("min_pairwise_distance_xy_m", tail)
    tail_mean_pairwise_3d = _series("mean_pairwise_distance_3d_m", tail)
    tail_min_pairwise_3d = _series("min_pairwise_distance_3d_m", tail)
    tail_z_spans = _series("z_span_m", tail)
    return {
        "telemetry_record_count": int(record_count),
        "stable_tail_record_count": int(len(tail)),
        "formation_lateral_fraction_mean": _mean_or_none(lateral_fractions),
        "formation_lateral_fraction_tail_mean": _mean_or_none(tail_lateral_fractions),
        "formation_lateral_fraction_final": lateral_fractions[-1] if lateral_fractions else None,
        "formation_vertical_fraction_mean": _mean_or_none(vertical_fractions),
        "formation_vertical_fraction_tail_mean": _mean_or_none(tail_vertical_fractions),
        "formation_aspect_ratio_capped_mean": _mean_or_none(aspect_ratios),
        "formation_aspect_ratio_capped_tail_mean": _mean_or_none(tail_aspect_ratios),
        "formation_band_count_mean": _mean_or_none(band_counts),
        "formation_band_count_tail_mean": _mean_or_none(tail_band_counts),
        "formation_band_count_final": band_counts[-1] if band_counts else None,
        "communication_neighbor_load_mean": _mean_or_none(neighbor_loads),
        "communication_neighbor_load_tail_mean": _mean_or_none(tail_neighbor_loads),
        "communication_neighbor_load_final": neighbor_loads[-1] if neighbor_loads else None,
        "communication_neighbor_load_3d_mean": _mean_or_none(neighbor_loads_3d),
        "communication_neighbor_load_3d_tail_mean": _mean_or_none(tail_neighbor_loads_3d),
        "communication_neighbor_load_3d_final": neighbor_loads_3d[-1] if neighbor_loads_3d else None,
        "mean_pairwise_distance_xy_m": _mean_or_none(mean_pairwise),
        "mean_pairwise_distance_tail_xy_m": _mean_or_none(tail_mean_pairwise),
        "min_pairwise_distance_xy_m": min(min_pairwise) if min_pairwise else None,
        "min_pairwise_distance_tail_xy_m": min(tail_min_pairwise) if tail_min_pairwise else None,
        "mean_pairwise_distance_3d_m": _mean_or_none(mean_pairwise_3d),
        "mean_pairwise_distance_tail_3d_m": _mean_or_none(tail_mean_pairwise_3d),
        "min_pairwise_distance_3d_m": min(min_pairwise_3d) if min_pairwise_3d else None,
        "min_pairwise_distance_tail_3d_m": min(tail_min_pairwise_3d) if tail_min_pairwise_3d else None,
        "z_span_mean_m": _mean_or_none(z_spans),
        "z_span_tail_mean_m": _mean_or_none(tail_z_spans),
        "z_span_final_m": z_spans[-1] if z_spans else None,
    }


def _axis_lateral_bin(value: float | None) -> int:
    v = 0.0 if value is None else max(0.0, min(1.0, float(value)))
    if v < 1.0 / 3.0:
        return 0
    if v < 2.0 / 3.0:
        return 1
    return 2


def _axis_band_bin(value: float | None) -> int:
    v = 0.0 if value is None else float(value)
    if v < 3.0:
        return 0
    if v < 6.0:
        return 1
    return 2


def _axis_from_edges(value: float | None, edges: list[float]) -> int:
    v = 0.0 if value is None else max(0.0, float(value))
    for index, edge in enumerate(edges):
        if v < float(edge):
            return index
    return len(edges)


def _axis_z_span_bin(value: float | None, edges: list[float] | None = None) -> int:
    return _axis_from_edges(value, edges or [0.15, 0.45])


def _axis_pairwise_3d_bin(value: float | None, edges: list[float] | None = None) -> int:
    return _axis_from_edges(value, edges or [1.45, 2.10])


def _quality(report: dict[str, Any], descriptor: dict[str, Any], feasible: bool) -> float:
    if not feasible:
        return 0.0
    min_sep = _as_float(
        descriptor.get("min_pairwise_distance_3d_m"),
        _as_float(descriptor.get("min_pairwise_distance_xy_m"), _as_float(report.get("root_pairwise_min_xy_m"))),
    )
    xy_mean = _range_mean(report.get("xy_target_error_m"), 1.0)
    z_mean = _range_mean(report.get("z_error_m"), 1.0)
    slot_error = _range_mean(report.get("virtual_slot_error_mean_m"), 2.0)
    safety = max(0.0, min_sep - 0.25) / 0.35
    tracking = max(0.0, 0.50 - xy_mean) / 0.50
    altitude = max(0.0, 0.15 - z_mean) / 0.15
    slot_stability = max(0.0, 2.50 - slot_error) / 2.50
    return float(safety + tracking + altitude + 0.25 * slot_stability)


def _collect_run_dirs(args: argparse.Namespace) -> list[Path]:
    if args.run_dir:
        return [_resolve(item) for item in args.run_dir]
    return sorted(path for path in DEFAULT_RESULTS_DIR.glob(str(args.glob)) if path.is_dir())


def _load_run(run_dir: Path, args: argparse.Namespace) -> dict[str, Any] | None:
    report_path = run_dir / "patch242_live_cf2x_policy_loop_report.json"
    telemetry_path = run_dir / "patch242_live_cf2x_telemetry.json"
    if not report_path.exists() or not telemetry_path.exists():
        return None
    report = _load_json(report_path)
    telemetry = _load_json(telemetry_path)
    records = [row for row in telemetry.get("records", []) if isinstance(row, dict)]
    descriptor = _descriptor_from_records(
        records,
        band_width_m=float(args.band_width_m),
        neighbor_radius_m=float(args.neighbor_radius_m),
        stable_tail_fraction=float(args.stable_tail_fraction),
    )
    max_xy_error = _range_max(report.get("xy_target_error_m"), 99.0)
    max_z_error = _range_max(report.get("z_error_m"), 99.0)
    gate = report.get("gate") if isinstance(report.get("gate"), dict) else {}
    max_xy_allowed = max(float(args.max_xy_error_feasible_m), _as_float(gate.get("max_xy_error_gate_m"), 0.0))
    max_z_allowed = max(float(args.max_z_error_feasible_m), _as_float(gate.get("max_z_error_gate_m"), 0.0))
    min_sep_allowed = max(float(args.min_separation_feasible_m), _as_float(gate.get("min_separation_gate_m"), 0.0))
    min_sep_xy = _as_float(descriptor.get("min_pairwise_distance_xy_m"), _as_float(report.get("root_pairwise_min_xy_m")))
    min_sep_3d = _as_float(descriptor.get("min_pairwise_distance_3d_m"), min_sep_xy)
    feasible = (
        bool(report.get("ok", False))
        and bool(report.get("uses_new_cf2x_asset", False))
        and not bool(report.get("uses_deprecated_5_in_drone_asset", False))
        and not bool(report.get("policy_input_contains_descriptor_target", True))
        and not bool(report.get("rotor_level_training", True))
        and min_sep_3d >= min_sep_allowed
        and max_xy_error <= max_xy_allowed
        and max_z_error <= max_z_allowed
    )
    z_edges = _parse_bin_edges(getattr(args, "z_span_bin_edges", None), [0.15, 0.45])
    pair3d_edges = _parse_bin_edges(getattr(args, "pairwise_3d_bin_edges", None), [1.45, 2.10])
    z_bin = _axis_z_span_bin(descriptor.get("z_span_tail_mean_m"), z_edges)
    pair3d_bin = _axis_pairwise_3d_bin(descriptor.get("mean_pairwise_distance_tail_3d_m"), pair3d_edges)
    cell_id = f"z{z_bin}_pair3d{pair3d_bin}"
    gene = report.get("gene") if isinstance(report.get("gene"), dict) else {}
    formation_adapter = report.get("formation_adapter") if isinstance(report.get("formation_adapter"), dict) else {}
    low_level_info = []
    for row in records:
        info = row.get("low_level_virtual_slot_info")
        if isinstance(info, dict) and info:
            low_level_info.append(info)
    resolved_shapes = sorted({str(info.get("virtual_slot_shape")) for info in low_level_info if info.get("virtual_slot_shape")})
    return {
        "run_dir": _rel(run_dir),
        "report_path": _rel(report_path),
        "telemetry_path": _rel(telemetry_path),
        "scene_key": str(report.get("scene_key", "unknown_scene")),
        "override_gene_label": str(report.get("override_gene_label") or run_dir.name),
        "gene_values": list(gene.get("values") or []),
        "requested_virtual_slot_shape": str(report.get("virtual_slot_shape") or formation_adapter.get("virtual_slot_shape") or "unknown"),
        "realized_virtual_slot_shapes": resolved_shapes,
        "agent_count": int(report.get("agent_count") or 0),
        "ok": bool(report.get("ok", False)),
        "feasible": bool(feasible),
        "cell_id": cell_id,
        "quality": _quality(report, descriptor, feasible),
        "descriptor": descriptor,
        "constraint_report": {
            "uses_new_cf2x_asset": bool(report.get("uses_new_cf2x_asset", False)),
            "uses_deprecated_5_in_drone_asset": bool(report.get("uses_deprecated_5_in_drone_asset", False)),
            "policy_input_contains_descriptor_target": bool(report.get("policy_input_contains_descriptor_target", True)),
            "rotor_level_training": bool(report.get("rotor_level_training", True)),
            "low_level_controller": str(report.get("low_level_controller", "")),
            "low_level_virtual_slot_control": bool(report.get("low_level_virtual_slot_control", False)),
            "coverage_or_targets_used_as_archive_axis": False,
            "min_pairwise_distance_xy_m": min_sep_xy,
            "min_pairwise_distance_3d_m": min_sep_3d,
            "max_xy_error_m": max_xy_error,
            "max_z_error_m": max_z_error,
            "min_separation_feasible_m": min_sep_allowed,
            "max_xy_error_feasible_m": max_xy_allowed,
            "max_z_error_feasible_m": max_z_allowed,
        },
    }


def _archive(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    archive: dict[str, dict[str, Any]] = {}
    for record in records:
        if not bool(record.get("feasible")):
            continue
        cell = str(record.get("cell_id", "unknown"))
        if cell not in archive or float(record.get("quality", 0.0)) > float(archive[cell].get("quality", 0.0)):
            archive[cell] = record
    return archive


def _record_group(record: dict[str, Any]) -> str:
    label = str(record.get("override_gene_label") or "")
    text = label.lower()
    if text.startswith("patch281f_room_safety_aware_qd"):
        return "safety_aware_qd_patch281f_room"
    if text.startswith("patch281f_room_random_safe"):
        return "random_safe_patch281f_room"
    if text.startswith("patch281f_room_sobol_safe"):
        return "sobol_safe_patch281f_room"
    if text.startswith("patch281f_room_no_safety_qd"):
        return "no_safety_qd_patch281f_room"
    if text.startswith("patch281f_medium_safety_aware_qd"):
        return "safety_aware_qd_patch281f_medium"
    if text.startswith("patch281f_medium_random_safe"):
        return "random_safe_patch281f_medium"
    if text.startswith("patch281f_medium_sobol_safe"):
        return "sobol_safe_patch281f_medium"
    if text.startswith("patch281f_medium_no_safety_qd"):
        return "no_safety_qd_patch281f_medium"
    if text.startswith("patch281h_medium_region_safety_aware_qd"):
        return "safety_aware_qd_patch281h_medium_region"
    if text.startswith("patch281h_medium_region_random_safe"):
        return "random_safe_patch281h_medium_region"
    if text.startswith("patch281h_medium_region_sobol_safe"):
        return "sobol_safe_patch281h_medium_region"
    if text.startswith("patch281h_medium_region_no_safety_qd"):
        return "no_safety_qd_patch281h_medium_region"
    if text.startswith("patch281e_no_safety_qd"):
        return "no_safety_qd_patch281e"
    if text.startswith("patch281c_patch279_safe_elite"):
        return "safety_aware_qd_patch281c"
    if text.startswith("patch281b_patch279_safe_elite"):
        return "safety_aware_qd_patch281b"
    if text.startswith("patch276_") and "guided" in text:
        return "free_layout_guided_patch276"
    if text.startswith("patch276_") and "random" in text:
        return "free_layout_random_patch276"
    if text.startswith("patch276_") and "sobol" in text:
        return "free_layout_sobol_patch276"
    if text.startswith("patch276_"):
        return "free_layout_patch276_other"
    if text.startswith("patch277_") and "guided" in text:
        return "free_layout_guided_patch277"
    if text.startswith("patch277_") and "random" in text:
        return "free_layout_random_patch277"
    if text.startswith("patch277_") and "sobol" in text:
        return "free_layout_sobol_patch277"
    if text.startswith("patch277_"):
        return "free_layout_patch277_other"
    if "patch272" in text and "random" in text:
        return "random"
    if "patch272" in text and "sobol" in text:
        return "sobol"
    if label.startswith("patch274_"):
        return "targeted_patch274"
    if label.startswith("patch275_"):
        return "free_layout_patch275"
    if label.startswith("patch272_"):
        return "designed_patch272"
    return "prior_smoke"


def _group_summaries(records: list[dict[str, Any]], ideal_archive: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in (
        "safety_aware_qd_patch281f_room",
        "random_safe_patch281f_room",
        "sobol_safe_patch281f_room",
        "no_safety_qd_patch281f_room",
        "safety_aware_qd_patch281f_medium",
        "random_safe_patch281f_medium",
        "sobol_safe_patch281f_medium",
        "no_safety_qd_patch281f_medium",
        "safety_aware_qd_patch281h_medium_region",
        "random_safe_patch281h_medium_region",
        "sobol_safe_patch281h_medium_region",
        "no_safety_qd_patch281h_medium_region",
        "safety_aware_qd_patch281b",
        "safety_aware_qd_patch281c",
        "no_safety_qd_patch281e",
        "designed_patch272",
        "random",
        "sobol",
        "targeted_patch274",
        "free_layout_patch275",
        "free_layout_guided_patch276",
        "free_layout_random_patch276",
        "free_layout_sobol_patch276",
        "free_layout_patch276_other",
        "free_layout_guided_patch277",
        "free_layout_random_patch277",
        "free_layout_sobol_patch277",
        "free_layout_patch277_other",
        "prior_smoke",
    ):
        group_records = [record for record in records if _record_group(record) == name]
        archive = _archive(group_records)
        qd = sum(float(record.get("quality", 0.0)) for record in archive.values())
        ideal_qd = sum(float(record.get("quality", 0.0)) for record in ideal_archive.values())
        coverage_regret = 0.0
        cell_quality_regret = 0.0
        missing_cells: list[str] = []
        for cell, ideal_record in ideal_archive.items():
            ideal_quality = float(ideal_record.get("quality", 0.0))
            if cell not in archive:
                missing_cells.append(cell)
                coverage_regret += ideal_quality
            else:
                cell_quality_regret += max(0.0, ideal_quality - float(archive[cell].get("quality", 0.0)))
        rows.append(
            {
                "name": name,
                "record_count": len(group_records),
                "feasible_count": sum(1 for record in group_records if bool(record.get("feasible"))),
                "archive_cell_count": len(archive),
                "archive_cells": sorted(archive),
                "archive_qd_score": qd,
                "observable_ideal_qd_score": ideal_qd,
                "regret_qd_observable": max(0.0, ideal_qd - qd),
                "coverage_regret": coverage_regret,
                "cell_quality_regret": cell_quality_regret,
                "missing_ideal_cells": missing_cells,
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Patch269 / Patch281 realized 3D virtual-slot archive audit",
        "",
        "Date: 2026-06-23",
        "",
        "## Scope",
        "",
        "This is a realized-telemetry diagnostic over live cf2x runs. It is not a formal QD+RL result yet.",
        "",
        "```text",
        f"records = {summary['record_count']}",
        f"feasible_count = {summary['feasible_count']}",
        f"archive_cells = {summary['archive_cell_count']}",
        f"archive_qd_score = {summary['archive_qd_score']:.6f}",
        f"observable_regret_qd = {summary['regret_qd_observable']:.6f}",
        "policy_input_contains_descriptor_target = false for feasible archive entries",
        "uses_new_cf2x_asset = true for feasible archive entries",
        "coverage_or_targets_used_as_archive_axis = false",
        "```",
        "",
        "## Archive Axes",
        "",
        "```text",
        "axis_0 = realized z_span_tail_mean_m from root_pos_w",
        "axis_1 = realized mean_pairwise_distance_tail_3d_m from root_pos_w",
        f"stable_tail_fraction = {summary['config']['stable_tail_fraction']}",
        "quality = feasibility-gated safety/tracking/stability score",
        "```",
        "",
        "## Records",
        "",
        "| Run | Shape | Feasible | Cell | Quality | ZSpanTail | Pair3DTail | Load3DTail | TailLat | TailBands | MinSep3D | MaxXY |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["records"]:
        descriptor = row["descriptor"]
        constraint = row["constraint_report"]
        lines.append(
            "| {run} | {shape} | {feasible} | {cell} | {quality:.4f} | {zspan:.3f} | {pair3d:.3f} | {load3d:.3f} | {tail_lat:.3f} | {tail_bands:.2f} | {minsep:.3f} | {xy:.3f} |".format(
                run=row["override_gene_label"],
                shape=",".join(row["realized_virtual_slot_shapes"]) or row["requested_virtual_slot_shape"],
                feasible="T" if row["feasible"] else "F",
                cell=row["cell_id"],
                quality=float(row["quality"]),
                zspan=_as_float(descriptor.get("z_span_tail_mean_m")),
                pair3d=_as_float(descriptor.get("mean_pairwise_distance_tail_3d_m")),
                load3d=_as_float(descriptor.get("communication_neighbor_load_3d_tail_mean")),
                tail_lat=_as_float(descriptor.get("formation_lateral_fraction_tail_mean")),
                tail_bands=_as_float(descriptor.get("formation_band_count_tail_mean")),
                minsep=_as_float(constraint.get("min_pairwise_distance_3d_m")),
                xy=_as_float(constraint.get("max_xy_error_m")),
            )
        )
    lines.extend(
        [
            "",
            "## Groups",
            "",
            "| Group | Records | Feasible | Cells | QD | Regret_QD obs | Coverage regret | Cell-quality regret | Cells |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in summary.get("groups", []):
        lines.append(
            "| {name} | {records} | {feasible} | {cells} | {qd:.6f} | {regret:.6f} | {coverage:.6f} | {quality:.6f} | {cell_list} |".format(
                name=row["name"],
                records=int(row["record_count"]),
                feasible=int(row["feasible_count"]),
                cells=int(row["archive_cell_count"]),
                qd=float(row["archive_qd_score"]),
                regret=float(row["regret_qd_observable"]),
                coverage=float(row["coverage_regret"]),
                quality=float(row["cell_quality_regret"]),
                cell_list=", ".join(row["archive_cells"]),
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "```text",
            "Patch268-272 use realized 3D descriptors from true cf2x telemetry rather than slot targets.",
            "Patch275-276 add the free_layout gene interface: QD can now evolve per-agent soft search anchors instead of selecting a command-line shape catalog.",
            "Shape-catalog random/Sobol and free-layout random/Sobol are reported separately; they should not be pooled.",
            "Patch277 safety-aware free-layout proposal groups are reported separately from Patch276 because the proposal distribution changed.",
            "Cell count remains low, so the next fix should improve descriptor resolution and/or the policy/control surface rather than deleting controls.",
            "Current archive axes include vertical span and 3D pairwise spread to avoid flattening cube/layered behavior into XY cells.",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    missing = []
    for run_dir in _collect_run_dirs(args):
        row = _load_run(run_dir, args)
        if row is None:
            missing.append(_rel(run_dir))
        else:
            records.append(row)
    archive = _archive(records)
    ideal_archive = _archive(records)
    groups = _group_summaries(records, ideal_archive)
    ideal_qd = sum(float(row.get("quality", 0.0)) for row in ideal_archive.values())
    qd = sum(float(row.get("quality", 0.0)) for row in archive.values())
    summary = {
        "schema": "md_qd_swarm_patch269_virtual_slot_archive_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "archive_axes": ["z_span_tail_mean_m", "mean_pairwise_distance_tail_3d_m"],
            "z_span_bin_edges": _parse_bin_edges(args.z_span_bin_edges, [0.15, 0.45]),
            "pairwise_3d_bin_edges": _parse_bin_edges(args.pairwise_3d_bin_edges, [1.45, 2.10]),
            "band_width_m": float(args.band_width_m),
            "neighbor_radius_m": float(args.neighbor_radius_m),
            "stable_tail_fraction": float(args.stable_tail_fraction),
            "archive_axes_use_stable_tail_window": True,
            "archive_axes_use_3d_positions": True,
            "coverage_or_targets_used_as_archive_axis": False,
        },
        "record_count": len(records),
        "missing_run_dirs": missing,
        "feasible_count": sum(1 for row in records if bool(row.get("feasible"))),
        "archive_cell_count": len(archive),
        "archive_cells": sorted(archive),
        "archive_qd_score": qd,
        "observable_ideal_cell_count": len(ideal_archive),
        "observable_ideal_qd_score": ideal_qd,
        "regret_qd_observable": max(0.0, ideal_qd - qd),
        "records": records,
        "archive": {cell: archive[cell] for cell in sorted(archive)},
        "groups": groups,
        "warnings": [
            "Diagnostic only: this is a small same-scene pool, not a statistical significance result.",
            "Hover PD remains the low-level controller; this is not rotor-level RL training.",
            "Archive axes are realized formation descriptors, not target coverage or success rate.",
            "Line slots are diagnostic only and should not be treated as the formal search behavior family.",
        ],
    }
    summary_path = output_dir / "patch269_virtual_slot_archive_audit_summary.json"
    records_path = output_dir / "patch269_virtual_slot_archive_records.jsonl"
    archive_path = output_dir / "patch269_virtual_slot_archive.json"
    md_path = output_dir / "patch269_virtual_slot_archive_audit.md"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_jsonl(records_path, records)
    archive_path.write_text(json.dumps(summary["archive"], indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(md_path, summary)
    print(
        json.dumps(
            {
                "record_count": summary["record_count"],
                "feasible_count": summary["feasible_count"],
                "archive_cell_count": summary["archive_cell_count"],
                "archive_qd_score": summary["archive_qd_score"],
                "archive_cells": summary["archive_cells"],
                "output_dir": _rel(output_dir),
            },
            indent=2,
        )
    )
    return summary


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
