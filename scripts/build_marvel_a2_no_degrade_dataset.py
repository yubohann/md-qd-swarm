"""Build an episode-level no-degrade dataset from official MARVEL alignment runs.

This is an A2/C1 repair step after P0 official alignment failure. It does not
train SAC and does not create paper evidence. It turns existing official
alignment JSON files into rows that a conservative no-degrade ranker can learn
from before any larger residual-policy training starts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from method.marvel_descriptor_replay import descriptor_landing_error, write_jsonl
from method.marvel_official_contract import official_cell_id, official_descriptor, official_metric_quality


SCHEMA = "md_qd_swarm_marvel_a2_no_degrade_episode_v1"


def build_argparser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alignment-json",
        action="append",
        required=True,
        help="Path to a marvel_official_alignment_gate.json file. Can be repeated.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "paper_notes" / "abc_exec_20260626_A2_no_degrade_dataset"),
    )
    parser.add_argument(
        "--explored-absolute-margin",
        type=float,
        default=0.05,
        help="Candidate passes explored no-degrade if explored >= official - margin.",
    )
    parser.add_argument(
        "--travel-ratio-margin",
        type=float,
        default=1.25,
        help="Candidate passes travel guard if travel <= official * this margin.",
    )
    parser.add_argument(
        "--overlap-absolute-margin",
        type=float,
        default=0.08,
        help="Candidate passes overlap guard if overlap <= official + margin.",
    )
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _safe_bool_number(value: Any) -> float:
    return 1.0 if bool(value) else 0.0


def _metric_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "travel_dist": _safe_float(row.get("travel_dist")),
        "explored_rate": _safe_float(row.get("explored_rate")),
        "success_rate": bool(row.get("success_rate", False)),
        "overlap_ratio_mean": _safe_float(row.get("overlap_ratio_mean")),
        "dist_to_0_90": row.get("dist_to_0_90"),
    }


def _descriptor_from_row(row: dict[str, Any]) -> list[float]:
    raw = row.get("official_descriptor")
    if isinstance(raw, list) and len(raw) >= 4:
        return [float(item) for item in raw[:4]]
    return list(official_descriptor(_metric_payload(row)))


def _quality_from_row(row: dict[str, Any]) -> float:
    if isinstance(row.get("official_quality"), (int, float)):
        return float(row["official_quality"])
    return official_metric_quality(_metric_payload(row))


def _target_descriptor(candidate_row: dict[str, Any]) -> list[float] | None:
    raw = candidate_row.get("source_target_descriptor")
    if isinstance(raw, list) and len(raw) >= 4:
        return [float(item) for item in raw[:4]]
    raw = candidate_row.get("source_descriptor")
    if isinstance(raw, list) and len(raw) >= 4:
        return [float(item) for item in raw[:4]]
    return None


def _component_label(
    *,
    candidate_episode: dict[str, Any],
    official_episode: dict[str, Any],
    explored_margin: float,
    travel_ratio_margin: float,
    overlap_margin: float,
) -> dict[str, Any]:
    cand_explored = _safe_float(candidate_episode.get("explored_rate"))
    off_explored = _safe_float(official_episode.get("explored_rate"))
    cand_success = _safe_bool_number(candidate_episode.get("success_rate"))
    off_success = _safe_bool_number(official_episode.get("success_rate"))
    cand_travel = _safe_float(candidate_episode.get("travel_dist"))
    off_travel = max(1.0, _safe_float(official_episode.get("travel_dist"), 1.0))
    cand_overlap = _safe_float(candidate_episode.get("overlap_ratio_mean"))
    off_overlap = _safe_float(official_episode.get("overlap_ratio_mean"))
    explored_guard = cand_explored >= off_explored - explored_margin
    success_guard = cand_success >= off_success
    travel_guard = cand_travel <= off_travel * travel_ratio_margin
    overlap_guard = cand_overlap <= off_overlap + overlap_margin
    return {
        "no_degrade_label": bool(explored_guard and success_guard and travel_guard and overlap_guard),
        "explored_guard": bool(explored_guard),
        "success_guard": bool(success_guard),
        "travel_guard": bool(travel_guard),
        "overlap_guard": bool(overlap_guard),
        "explored_delta": float(cand_explored - off_explored),
        "success_delta": float(cand_success - off_success),
        "travel_ratio": float(cand_travel / off_travel),
        "overlap_delta": float(cand_overlap - off_overlap),
    }


def _proxy_payload(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "proxy_scope",
        "waypoint_conflict_pairs_mean",
        "waypoint_conflict_resolution_count",
        "collision_proxy_count",
        "min_pairwise_distance_mean",
        "mean_pairwise_distance_mean",
        "communication_connected_fraction",
        "communication_components_mean",
        "communication_avg_degree_mean",
        "communication_edge_fraction_mean",
    ]
    return {key: row.get(key) for key in keys if key in row}


def build_rows(
    *,
    alignment_paths: list[Path],
    explored_margin: float,
    travel_ratio_margin: float,
    overlap_margin: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for alignment_path in alignment_paths:
        payload = _read_json(alignment_path)
        official_by_episode = {
            int(row["episode"]): row
            for row in payload.get("official_checkpoint_episode_rows", [])
            if "episode" in row
        }
        for algorithm, summary in (payload.get("algorithm_summaries") or {}).items():
            for candidate_row in summary.get("candidate_rows", []):
                target = _target_descriptor(candidate_row)
                for episode_row in candidate_row.get("episode_rows", []):
                    episode = int(episode_row.get("episode", -1))
                    official_row = official_by_episode.get(episode)
                    if official_row is None:
                        continue
                    official_descriptor_values = _descriptor_from_row(official_row)
                    candidate_descriptor_values = _descriptor_from_row(episode_row)
                    target_descriptor = target or candidate_descriptor_values
                    landing_record = {
                        "descriptor_prime": target_descriptor,
                        "official_descriptor": candidate_descriptor_values,
                        "official_cell_id": official_cell_id(tuple(candidate_descriptor_values)),
                    }
                    label = _component_label(
                        candidate_episode=episode_row,
                        official_episode=official_row,
                        explored_margin=explored_margin,
                        travel_ratio_margin=travel_ratio_margin,
                        overlap_margin=overlap_margin,
                    )
                    rows.append(
                        {
                            "schema": SCHEMA,
                            "source_alignment_json": str(alignment_path),
                            "algorithm": str(algorithm),
                            "policy_id": str(candidate_row.get("policy_id", "")),
                            "candidate_id": str(candidate_row.get("policy_id", "")).split("_", 2)[-1],
                            "archive_cell_id": candidate_row.get("archive_cell_id"),
                            "episode": episode,
                            "official_checkpoint": {
                                "descriptor": official_descriptor_values,
                                "cell_id": official_cell_id(tuple(official_descriptor_values)),
                                "quality": _quality_from_row(official_row),
                                "metrics": _metric_payload(official_row),
                                "proxy": _proxy_payload(official_row),
                            },
                            "candidate": {
                                "descriptor_prime": target_descriptor,
                                "realized_descriptor": candidate_descriptor_values,
                                "target_cell_id": official_cell_id(tuple(target_descriptor)),
                                "realized_cell_id": official_cell_id(tuple(candidate_descriptor_values)),
                                "quality": _quality_from_row(episode_row),
                                "metrics": _metric_payload(episode_row),
                                "proxy": _proxy_payload(episode_row),
                                "source_quality": candidate_row.get("source_quality"),
                                "source_descriptor": candidate_row.get("source_descriptor"),
                            },
                            "landing": descriptor_landing_error(landing_record),
                            "labels": label,
                        }
                    )
    return rows


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_algorithm: dict[str, dict[str, Any]] = {}
    for row in rows:
        algorithm = str(row["algorithm"])
        slot = by_algorithm.setdefault(
            algorithm,
            {
                "rows": 0,
                "no_degrade_positive": 0,
                "explored_guard_positive": 0,
                "success_guard_positive": 0,
                "mean_landing_l2": 0.0,
                "mean_conflict_proxy": 0.0,
                "mean_comm_connected": 0.0,
            },
        )
        slot["rows"] += 1
        labels = row["labels"]
        slot["no_degrade_positive"] += int(bool(labels["no_degrade_label"]))
        slot["explored_guard_positive"] += int(bool(labels["explored_guard"]))
        slot["success_guard_positive"] += int(bool(labels["success_guard"]))
        slot["mean_landing_l2"] += _safe_float(row["landing"].get("l2"))
        proxy = row["candidate"]["proxy"]
        slot["mean_conflict_proxy"] += _safe_float(
            proxy.get("collision_proxy_count"),
            _safe_float(proxy.get("waypoint_conflict_pairs_mean")),
        )
        slot["mean_comm_connected"] += _safe_float(proxy.get("communication_connected_fraction"))
    for slot in by_algorithm.values():
        count = max(1, int(slot["rows"]))
        for key in ("mean_landing_l2", "mean_conflict_proxy", "mean_comm_connected"):
            slot[key] = float(slot[key] / count)
        slot["no_degrade_positive_rate"] = float(slot["no_degrade_positive"] / count)
        slot["explored_guard_positive_rate"] = float(slot["explored_guard_positive"] / count)
        slot["success_guard_positive_rate"] = float(slot["success_guard_positive"] / count)
    return {
        "schema": "md_qd_swarm_marvel_a2_no_degrade_dataset_summary_v1",
        "rows": len(rows),
        "algorithms": by_algorithm,
    }


def _write_markdown(path: Path, summary: dict[str, Any], output_jsonl: Path) -> None:
    lines = [
        "# MARVEL A2/C1 No-Degrade Dataset",
        "",
        f"Rows: `{summary['rows']}`",
        f"JSONL: `{output_jsonl}`",
        "",
        "| Algorithm | Rows | No-degrade+ | Explored guard+ | Success guard+ | Landing L2 | Conflict proxy | Comm connected |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for algorithm, row in sorted(summary["algorithms"].items()):
        lines.append(
            "| {algorithm} | {rows} | {no_deg:.4f} | {explored:.4f} | {success:.4f} | {landing:.4f} | {conflict:.4f} | {comm:.4f} |".format(
                algorithm=algorithm,
                rows=int(row["rows"]),
                no_deg=float(row["no_degrade_positive_rate"]),
                explored=float(row["explored_guard_positive_rate"]),
                success=float(row["success_guard_positive_rate"]),
                landing=float(row["mean_landing_l2"]),
                conflict=float(row["mean_conflict_proxy"]),
                comm=float(row["mean_comm_connected"]),
            )
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- This is an episode-level ranker/classifier dataset.",
            "- It is not full SAC replay and does not prove MARVEL official success.",
            "- A full residual SAC run remains blocked until no-degrade and landing heads beat baselines.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(item).resolve() for item in args.alignment_json]
    rows = build_rows(
        alignment_paths=paths,
        explored_margin=float(args.explored_absolute_margin),
        travel_ratio_margin=float(args.travel_ratio_margin),
        overlap_margin=float(args.overlap_absolute_margin),
    )
    jsonl_path = output_dir / "marvel_a2_no_degrade_episodes.jsonl"
    write_jsonl(jsonl_path, rows)
    summary = _summarize(rows)
    summary.update(
        {
            "alignment_json": [str(path) for path in paths],
            "explored_absolute_margin": float(args.explored_absolute_margin),
            "travel_ratio_margin": float(args.travel_ratio_margin),
            "overlap_absolute_margin": float(args.overlap_absolute_margin),
            "output_jsonl": str(jsonl_path),
        }
    )
    summary_path = output_dir / "marvel_a2_no_degrade_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown(output_dir / "marvel_a2_no_degrade_summary.md", summary, jsonl_path)
    print({"output_dir": str(output_dir), "rows": len(rows), "summary": str(summary_path)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
