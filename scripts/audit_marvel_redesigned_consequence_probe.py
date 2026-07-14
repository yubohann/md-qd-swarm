"""Offline consequence probe for redesigned MARVEL descriptors.

This diagnostic asks whether a tiny leave-map-out linear consequence model can
predict realized redesigned descriptor deltas better than raw candidate-feature
deltas.  It consumes existing official-smoke JSON only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


CANDIDATE_FEATURE_ORDER = (
    "predicted_compactness_delta",
    "predicted_dispersion_delta",
    "predicted_communication_margin_delta",
    "predicted_aggressiveness_delta",
    "frontier_cluster_id",
    "relative_agent_centroid_offset",
    "relative_neighbor_connectivity",
    "candidate_step_length",
    "candidate_heading_change",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        default="paper_notes/marvel_opq_20260626_lite_no_degrade_smoke_m3_redesign/marvel_opq_lite_no_degrade_smoke.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_redesigned_consequence_probe_m3")
    parser.add_argument("--ridge", type=float, default=1.0e-2)
    parser.add_argument("--min-improved-axes", type=int, default=2)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= 1.0e-12 or y_var <= 1.0e-12:
        return 0.0
    return float(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / math.sqrt(x_var * y_var))


def _sign_hit(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, int]:
    observed = 0
    hits = 0
    for x_value, y_value in zip(xs, ys):
        if abs(float(x_value)) <= 1.0e-9 or abs(float(y_value)) <= 1.0e-9:
            continue
        observed += 1
        hits += int(float(x_value) * float(y_value) > 0.0)
    return float(hits / max(1, observed)), int(observed)


def _feature_row(row: Mapping[str, Any], stats: Mapping[str, Any]) -> list[float]:
    features: list[float] = []
    for route in ("O", "P", "Q"):
        features.append(1.0 if str(row.get("route")) == route else 0.0)
    for desc_name in ("neutral", "nonneutral", "shuffled", "zero"):
        features.append(1.0 if str(row.get("desc_name")) == desc_name else 0.0)
    features.append(_safe_float(stats.get("action_change_rate_vs_official", 0.0)))
    for prefix in ("selected_minus_official_", "selected_feature_", "official_feature_"):
        for name in CANDIDATE_FEATURE_ORDER:
            features.append(_safe_float(stats.get(prefix + name, 0.0)))
    return features


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Redesigned Consequence Probe",
        "",
        f"Probe pass: `{report.get('consequence_probe_pass')}`",
        f"rows: `{report.get('row_count')}`",
        "",
        "| Axis | Baseline corr | Probe corr | Baseline hit | Probe hit | Improved |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("dimensions", []):
        lines.append(
            "| "
            f"`{row.get('name')}` | "
            f"{float(row.get('baseline_corr', 0.0)):.4f} | "
            f"{float(row.get('probe_corr', 0.0)):.4f} | "
            f"{float(row.get('baseline_hit_rate', 0.0)):.4f} | "
            f"{float(row.get('probe_hit_rate', 0.0)):.4f} | "
            f"`{row.get('improved')}` |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: offline leave-map-out diagnostic only. No rollout, no training gate, no weak gate, no paper evidence.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    import numpy as np
    from method.marvel_descriptor_redesign import candidate_redesign_delta_from_wrapper_stats, redesigned_descriptor_from_episode

    args = build_argparser().parse_args()
    smoke_path = _resolve(args.smoke_json)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    axes = [str(axis) for axis in smoke.get("descriptor_axes", [])]
    accepted = [str(axis) for axis in smoke.get("accepted_descriptor_dimensions", [])]
    accepted_indices = [axes.index(axis) for axis in accepted if axis in axes]
    official = {
        (int(row.get("map_index", 0)), int(row.get("repeat", 0))): row
        for row in smoke.get("episodes", [])
        if str(row.get("route")) == "official" and str(row.get("desc_name")) == "neutral"
    }
    rows = []
    for row in smoke.get("episodes", []):
        if str(row.get("route")) == "official":
            continue
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            continue
        if not any(str(key).startswith("selected_") for key in stats):
            continue
        base = official.get((int(row.get("map_index", 0)), int(row.get("repeat", 0))))
        if base is None:
            continue
        baseline_delta = np.asarray(candidate_redesign_delta_from_wrapper_stats(stats), dtype=float)[accepted_indices]
        realized_delta = (
            np.asarray(redesigned_descriptor_from_episode(row), dtype=float)
            - np.asarray(redesigned_descriptor_from_episode(base), dtype=float)
        )[accepted_indices]
        rows.append(
            {
                "map_index": int(row.get("map_index", 0)),
                "features": _feature_row(row, stats),
                "baseline_delta": baseline_delta,
                "realized_delta": realized_delta,
                "route": str(row.get("route")),
                "desc_name": str(row.get("desc_name")),
            }
        )
    if len(rows) < 6:
        raise RuntimeError("Too few rows for consequence probe")

    probe_predictions = []
    baseline_predictions = []
    realized_values = []
    for map_index in sorted({int(row["map_index"]) for row in rows}):
        train = [row for row in rows if int(row["map_index"]) != map_index]
        test = [row for row in rows if int(row["map_index"]) == map_index]
        x_train = np.asarray([row["features"] for row in train], dtype=float)
        y_train = np.asarray([row["realized_delta"] for row in train], dtype=float)
        mean = x_train.mean(axis=0)
        std = x_train.std(axis=0)
        std[std < 1.0e-6] = 1.0
        x_norm = (x_train - mean) / std
        weight = np.linalg.solve(
            x_norm.T @ x_norm + float(args.ridge) * np.eye(x_norm.shape[1]),
            x_norm.T @ y_train,
        )
        x_test = (np.asarray([row["features"] for row in test], dtype=float) - mean) / std
        probe = x_test @ weight
        probe_predictions.extend(list(probe))
        baseline_predictions.extend([row["baseline_delta"] for row in test])
        realized_values.extend([row["realized_delta"] for row in test])

    probe_arr = np.asarray(probe_predictions, dtype=float)
    baseline_arr = np.asarray(baseline_predictions, dtype=float)
    realized_arr = np.asarray(realized_values, dtype=float)
    dimensions = []
    improved_count = 0
    for index, axis in enumerate(accepted):
        baseline_corr = _corr(list(baseline_arr[:, index]), list(realized_arr[:, index]))
        probe_corr = _corr(list(probe_arr[:, index]), list(realized_arr[:, index]))
        baseline_hit, baseline_observed = _sign_hit(list(baseline_arr[:, index]), list(realized_arr[:, index]))
        probe_hit, probe_observed = _sign_hit(list(probe_arr[:, index]), list(realized_arr[:, index]))
        improved = bool(probe_hit >= baseline_hit + 0.05 and probe_hit >= 0.50 and probe_corr > baseline_corr)
        improved_count += int(improved)
        dimensions.append(
            {
                "name": axis,
                "baseline_corr": baseline_corr,
                "probe_corr": probe_corr,
                "baseline_hit_rate": baseline_hit,
                "probe_hit_rate": probe_hit,
                "baseline_observed": baseline_observed,
                "probe_observed": probe_observed,
                "improved": improved,
            }
        )
    consequence_probe_pass = bool(improved_count >= int(args.min_improved_axes))
    report = {
        "schema": "md_qd_swarm_marvel_redesigned_consequence_probe_v1",
        "purpose": "offline_leave_map_out_consequence_probe_after_redesigned_lite_failure",
        "smoke_json": str(smoke_path),
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "row_count": len(rows),
        "descriptor_axes": axes,
        "accepted_descriptor_dimensions": accepted,
        "dimensions": dimensions,
        "improved_axis_count": improved_count,
        "min_improved_axes": int(args.min_improved_axes),
        "consequence_probe_pass": consequence_probe_pass,
        "decision": (
            "Consequence probe has enough leave-map signal to justify a tiny consequence-ranker falsification."
            if consequence_probe_pass
            else "Do not add a consequence ranker yet: leave-map probe does not improve at least two accepted axes over raw candidate-feature scoring."
        ),
    }
    json_report = _jsonable(report)
    (output_dir / "marvel_redesigned_consequence_probe.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_redesigned_consequence_probe.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "consequence_probe_pass": consequence_probe_pass, "improved_axis_count": improved_count}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
