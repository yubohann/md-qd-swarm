"""Build state-aware T32 override teacher samples from density teachers.

This is the next Phase03 step after the layout-level cell ranker failed to
learn no-regret route-start authority.  It converts evaluator-only density
labels into target-redacted samples of the form:

    desc_prime + agent/base-cell context -> candidate override delta

The output remains offline teacher data.  Live policy/planner code must not
load it.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e10_target_visibility_reachability import (  # noqa: E402
    _load_opening_aware_audit_geometry,
    _point3_list,
)
from train_t32_descriptor_cell_ranker import (  # noqa: E402
    _public_cells_for_manifest,
    _read_jsonl,
    _resolve,
    _write_json,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_descriptor_override_teacher_dataset_20260708"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _route_direction_for_agent(agent_id: int, agent_count: int, segment_direction: str) -> str:
    if str(segment_direction) == "split_high_backward":
        return "backward" if int(agent_id) >= max(1, int(agent_count) // 2) else "forward"
    return "backward" if str(segment_direction) == "backward" else "forward"


def _initial_public_cell_indices(
    *,
    cell_count: int,
    agent_count: int,
    scan_window_cells: int,
    segment_anchor: str,
    segment_direction: str,
) -> list[int]:
    if int(cell_count) <= 0 or int(agent_count) <= 0:
        return []
    window = min(int(cell_count), max(int(agent_count), int(scan_window_cells)))
    segment_len = max(1, math.ceil(float(window) / float(agent_count)))
    indices: list[int] = []
    for agent_id in range(int(agent_count)):
        segment_start = min(window - 1, int(agent_id) * segment_len)
        segment_end = min(window, segment_start + segment_len)
        effective_direction = _route_direction_for_agent(agent_id, agent_count, segment_direction)
        effective_anchor = str(segment_anchor)
        if effective_anchor == "directional":
            effective_anchor = "end" if effective_direction == "backward" else "start"
        if effective_anchor == "center":
            offset = max(0, (segment_end - segment_start - 1) // 2)
        elif effective_anchor == "end":
            offset = max(0, segment_end - segment_start - 1)
        else:
            offset = 0
        indices.append(min(window - 1, segment_start + offset) % int(cell_count))
    return indices


def _validate_density_row(row: dict[str, Any]) -> None:
    if not bool(row.get("hidden_target_coordinates_redacted")):
        raise ValueError("Density teacher row leaks hidden target coordinates")
    if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
        raise ValueError("Density teacher row is incorrectly policy/planner-loadable")
    desc = row.get("teacher_desc_prime_style")
    if not isinstance(desc, list) or len(desc) != 8:
        raise ValueError("Density teacher row lacks 8D descriptor")
    positions = row.get("teacher_public_cell_soft_label_positions")
    scores = row.get("teacher_public_cell_soft_label_scores")
    if not isinstance(positions, list) or not isinstance(scores, list) or not positions:
        raise ValueError("Density teacher row lacks soft label positions/scores")


def _score_map(row: dict[str, Any]) -> dict[int, float]:
    result: dict[int, float] = {}
    for position, score in zip(
        row.get("teacher_public_cell_soft_label_positions") or [],
        row.get("teacher_public_cell_soft_label_scores") or [],
    ):
        pos = int(position)
        result[pos] = max(float(result.get(pos, 0.0)), float(score))
    return result


def build_dataset(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = _resolve(args.density_teacher_samples_jsonl)
    rows = _read_jsonl(source_path)
    if len(rows) < int(args.min_density_samples):
        raise ValueError(f"Need at least {args.min_density_samples} density rows, got {len(rows)}")
    for row in rows:
        _validate_density_row(row)

    by_manifest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_manifest[str(row["public_manifest"])].append(row)

    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    samples_path = output_dir / "teacher_override_samples.jsonl"
    sample_count = 0
    positive_count = 0
    no_op_count = 0
    layout_reports: list[dict[str, Any]] = []
    with samples_path.open("w", encoding="utf-8") as stream:
        for manifest, manifest_rows in sorted(by_manifest.items()):
            public, _cell_features, cell_count = _public_cells_for_manifest(_resolve(manifest), geometry, args)
            starts = _point3_list(public.get("drone_starts") or [], name="drone_starts")
            base_assignments = _initial_public_cell_indices(
                cell_count=int(cell_count),
                agent_count=len(starts),
                scan_window_cells=int(args.coverage_scan_window_cells),
                segment_anchor=str(args.coverage_segment_anchor),
                segment_direction=str(args.coverage_segment_direction),
            )
            layout_positive = 0
            layout_samples = 0
            for row in manifest_rows:
                scores = _score_map(row)
                ranked = sorted(scores.items(), key=lambda item: (float(item[1]), -int(item[0])), reverse=True)
                for agent_id, base_pos in enumerate(base_assignments):
                    base_score = float(scores.get(int(base_pos), 0.0))
                    valid_ranked = [
                        (int(candidate_pos), float(candidate_score))
                        for candidate_pos, candidate_score in ranked[: int(args.candidate_top_k)]
                        if 0 <= int(candidate_pos) < int(cell_count)
                    ]
                    best_pos = int(base_pos)
                    best_score = base_score
                    for candidate_pos, candidate_score in valid_ranked:
                        if float(candidate_score) > best_score:
                            best_pos = int(candidate_pos)
                            best_score = float(candidate_score)
                    candidate_positions: list[int] = [int(base_pos)]
                    for candidate_pos, _candidate_score in valid_ranked:
                        if int(candidate_pos) not in candidate_positions:
                            candidate_positions.append(int(candidate_pos))
                    for candidate_pos in candidate_positions:
                        candidate_score = float(scores.get(int(candidate_pos), 0.0))
                        delta = float(candidate_score) - float(base_score)
                        is_base_noop = int(candidate_pos) == int(base_pos)
                        is_positive = bool((not is_base_noop) and delta >= float(args.min_positive_delta))
                        positive_count += int(is_positive)
                        layout_positive += int(is_positive)
                        no_op_count += int(is_base_noop)
                        sample = {
                            "schema": "md_qd_swarm_t32_descriptor_override_teacher_sample_v2",
                        "teacher_source": "density_soft_labels_to_agent_base_override_delta",
                        "policy_may_load_this_sample": False,
                        "planner_may_load_this_sample": False,
                        "hidden_target_coordinates_redacted": True,
                        "public_manifest": manifest,
                        "public_manifest_sha256": str(row.get("public_manifest_sha256") or ""),
                        "hidden_manifest_sha256": str(row.get("hidden_manifest_sha256") or ""),
                        "layout_id": str(row.get("layout_id")),
                        "layout_seed": int(row.get("layout_seed", -1)),
                        "target_count": int(row.get("target_count", 32)),
                        "teacher_desc_prime_style": [float(value) for value in row["teacher_desc_prime_style"]],
                        "density_descriptor_pool_index": int(row.get("density_descriptor_pool_index", -1)),
                        "agent_id": int(agent_id),
                        "agent_count": int(len(starts)),
                        "agent_start_xyz": [float(value) for value in starts[int(agent_id)][:3]],
                        "teacher_base_public_cell_list_position": int(base_pos),
                        "teacher_best_override_public_cell_list_position": int(best_pos),
                        "teacher_candidate_public_cell_list_position": int(candidate_pos),
                        "teacher_base_density_score": float(base_score),
                        "teacher_best_override_density_score": float(best_score),
                        "teacher_candidate_density_score": float(candidate_score),
                        "teacher_candidate_delta_score": float(delta),
                        "teacher_candidate_is_base_noop": bool(is_base_noop),
                        "teacher_candidate_is_positive_override": bool(is_positive),
                        "teacher_best_override_delta_score": float(best_score - base_score),
                        "teacher_candidate_top_k": int(args.candidate_top_k),
                        "coverage_scan_window_cells": int(args.coverage_scan_window_cells),
                        "coverage_segment_anchor": str(args.coverage_segment_anchor),
                        "coverage_segment_direction": str(args.coverage_segment_direction),
                        }
                        stream.write(json.dumps(sample, sort_keys=True) + "\n")
                        sample_count += 1
                        layout_samples += 1
            layout_reports.append(
                {
                    "public_manifest": manifest,
                    "sample_count": int(layout_samples),
                    "positive_override_count": int(layout_positive),
                    "positive_override_rate": float(layout_positive / max(1, layout_samples)),
                }
            )

    gate_checks = {
        "sample_count_ge_min": sample_count >= int(args.min_override_samples),
        "layout_count_ge_min": len(by_manifest) >= int(args.min_layouts),
        "positive_override_count_ge_min": positive_count >= int(args.min_positive_overrides),
        "policy_planner_may_not_load": True,
        "hidden_coordinates_redacted": True,
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_override_teacher_dataset_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "density_teacher_samples_jsonl": _rel(source_path),
        "density_teacher_samples_sha256": _sha256_file(source_path),
        "output_samples_jsonl": _rel(samples_path),
        "layout_count": int(len(by_manifest)),
        "sample_count": int(sample_count),
        "positive_override_count": int(positive_count),
        "positive_override_rate": float(positive_count / max(1, sample_count)),
        "no_op_count": int(no_op_count),
        "candidate_top_k": int(args.candidate_top_k),
        "min_positive_delta": float(args.min_positive_delta),
        "layouts": layout_reports,
        "claim_boundary": [
            "This dataset is evaluator-only offline supervision.",
            "It contains no hidden target coordinates.",
            "It trains state-aware override/regret behavior, not final paper evidence.",
        ],
    }
    _write_json(output_dir / "teacher_override_dataset_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--density-teacher-samples-jsonl", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--candidate-top-k", type=int, default=12)
    parser.add_argument("--min-positive-delta", type=float, default=1.0e-8)
    parser.add_argument("--coverage-scan-window-cells", type=int, default=219)
    parser.add_argument("--coverage-segment-anchor", choices=["start", "center", "end", "directional"], default="directional")
    parser.add_argument("--coverage-segment-direction", choices=["forward", "backward", "split_high_backward"], default="split_high_backward")
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.50)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--min-density-samples", type=int, default=1)
    parser.add_argument("--min-override-samples", type=int, default=1)
    parser.add_argument("--min-positive-overrides", type=int, default=1)
    parser.add_argument("--min-layouts", type=int, default=1)
    return parser


def main() -> None:
    report = build_dataset(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "layout_count": report["layout_count"],
                "sample_count": report["sample_count"],
                "positive_override_count": report["positive_override_count"],
                "positive_override_rate": report["positive_override_rate"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
