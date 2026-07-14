"""Aggregate challenge-family pressure metrics for a T32 manifest index."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics
from typing import Any


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = (Path(__file__).resolve().parents[1] / path).resolve()
    return path


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(statistics.mean(values))


def build_report(index_path: Path) -> dict[str, Any]:
    payload = json.loads(index_path.read_text(encoding="utf-8-sig"))
    manifests = list(payload.get("manifests") or [])

    component_presence = Counter()
    component_count_values: dict[str, list[int]] = defaultdict(list)
    target_visible_counts: list[int] = []
    only_one_visible_target_counts: list[int] = []
    mean_best_path_costs: list[float] = []
    selected_component_sets = Counter()
    diagnostic_component_sets = Counter()
    target_stats_family_tags = Counter()

    for manifest in manifests:
        metrics = dict(manifest.get("metrics") or {})
        selected_components = tuple(sorted(str(v) for v in list(metrics.get("selected_family_components") or []) if str(v)))
        diagnostic_components = tuple(sorted(str(v) for v in list(metrics.get("diagnostic_family_components") or []) if str(v)))
        if selected_components:
            selected_component_sets["+".join(selected_components)] += 1
        if diagnostic_components:
            diagnostic_component_sets["+".join(diagnostic_components)] += 1

        for component in list(metrics.get("selected_family_components") or []):
            component_presence[str(component)] += 1
        for component, count in dict(metrics.get("challenge_family_component_counts") or {}).items():
            component_count_values[str(component)].append(_safe_int(count))

        only_one_visible_target_counts.append(_safe_int(metrics.get("nearest_challenge_only_one_visible_target_count")))
        mean_best_path_costs.append(_safe_float(metrics.get("nearest_challenge_mean_best_path_cost_m")))

        for target_stat in list(metrics.get("nearest_challenge_target_stats_no_xyz") or []):
            target_visible_counts.append(_safe_int(target_stat.get("reachable_visible_count")))
            for tag in list(target_stat.get("challenge_family_tags") or []):
                target_stats_family_tags[str(tag)] += 1

    component_count_summary = {
        component: {
            "mean_count": _mean([float(v) for v in values]),
            "min_count": min(values) if values else 0,
            "max_count": max(values) if values else 0,
        }
        for component, values in sorted(component_count_values.items())
    }

    return {
        "schema": "md_qd_swarm_t32_target_manifest_distribution_audit_v1",
        "manifest_index_path": str(index_path),
        "manifest_count": int(len(manifests)),
        "seed_count": int(len(list(payload.get("seeds") or []))),
        "layout_count": int(payload.get("layout_count", 0) or 0),
        "challenge_family": str((payload.get("constraints") or {}).get("challenge_family", "") or ""),
        "challenge_family_implementation_status": str(
            (payload.get("constraints") or {}).get("challenge_family_implementation_status", "") or ""
        ),
        "selected_component_presence_count": dict(sorted(component_presence.items())),
        "challenge_family_component_count_summary": component_count_summary,
        "selected_component_sets": dict(selected_component_sets.most_common()),
        "diagnostic_component_sets": dict(diagnostic_component_sets.most_common()),
        "target_stat_family_tag_counts": dict(sorted(target_stats_family_tags.items())),
        "nearest_challenge_only_one_visible_target_count_mean": _mean([float(v) for v in only_one_visible_target_counts]),
        "nearest_challenge_only_one_visible_target_count_min": (
            min(only_one_visible_target_counts) if only_one_visible_target_counts else 0
        ),
        "nearest_challenge_only_one_visible_target_count_max": (
            max(only_one_visible_target_counts) if only_one_visible_target_counts else 0
        ),
        "nearest_challenge_mean_best_path_cost_m_mean": _mean(mean_best_path_costs),
        "nearest_challenge_mean_best_path_cost_m_min": min(mean_best_path_costs) if mean_best_path_costs else 0.0,
        "nearest_challenge_mean_best_path_cost_m_max": max(mean_best_path_costs) if mean_best_path_costs else 0.0,
        "reachable_visible_count_mean": _mean([float(v) for v in target_visible_counts]),
        "reachable_visible_count_min": min(target_visible_counts) if target_visible_counts else 0,
        "reachable_visible_count_max": max(target_visible_counts) if target_visible_counts else 0,
        "claim_boundary": [
            "This audit summarizes target-manifest distribution pressure only.",
            "It does not prove RL superiority, heuristic weakness, or final benchmark validity by itself.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    index_path = _resolve(args.manifest_index)
    report = build_report(index_path)
    text = json.dumps(report, indent=2, sort_keys=True)
    if str(args.output or "").strip():
        output_path = _resolve(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
