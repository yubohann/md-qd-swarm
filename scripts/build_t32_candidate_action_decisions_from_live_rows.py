"""Extract Phase03 candidate-action decision rows from live gate artifacts.

This bridges a practical gap in the current workflow:
forced/live row artifacts already contain candidate_set_contract plus candidate
features, but the trainer expects candidate_action_decisions.jsonl-style rows.

This script converts gate_decision.json decision reports into target-redacted
training rows so closed-loop labels from the same live runs can be reused
without falling back to older generic datasets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_RL_HEADROOM_GAP = 0.15
RL_OPPORTUNITY_SOURCES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
CONSERVATIVE_DEFAULT_SOURCES = {
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "spread_balance",
    "route_continuity",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _iter_row_paths(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(root.rglob("gate_decision.json"))


def _safe_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _feature_named_value(
    *,
    features: list[Any],
    feature_names: list[str],
    name: str,
    default: float,
) -> float:
    try:
        index = feature_names.index(str(name))
    except ValueError:
        return float(default)
    if not (0 <= int(index) < len(features)):
        return float(default)
    return _safe_float(features[int(index)], default)


def _candidate_headroom_metrics(
    candidates: list[dict[str, Any]],
    *,
    heuristic_index: int,
    gap_threshold: float = DEFAULT_RL_HEADROOM_GAP,
) -> dict[str, Any]:
    threshold = max(0.0, float(gap_threshold))
    rl_opportunity_count = 0
    hard_negative_count = 0
    rl_headroom_count = 0
    semantic_hard_negative_count = 0
    conservative_candidate_count = 0
    mixed_opportunity_conservative_count = 0
    semantic_mixed_opportunity_count = 0
    max_hard_negative_pressure = 0.0
    for candidate in candidates:
        gap = _safe_float(candidate.get("heuristic_default_score_gap", 0.0), 0.0)
        is_opportunity = bool(candidate.get("rl_opportunity_candidate", False))
        is_hard_negative = bool(candidate.get("hard_negative_candidate", False))
        has_conservative = bool(candidate.get("candidate_has_conservative_source", False))
        is_mixed = bool(candidate.get("candidate_mixed_opportunity_conservative", False))
        rl_opportunity_count += int(is_opportunity)
        hard_negative_count += int(is_hard_negative)
        conservative_candidate_count += int(has_conservative)
        mixed_opportunity_conservative_count += int(is_mixed)
        semantic_mixed_opportunity_count += int(is_mixed and gap >= threshold)
        rl_headroom_count += int(is_opportunity and gap >= threshold)
        semantic_hard_negative_count += int(is_hard_negative and gap >= threshold)
        if is_hard_negative:
            max_hard_negative_pressure = max(
                float(max_hard_negative_pressure),
                _safe_float(candidate.get("hard_negative_pressure", 0.0), 0.0),
            )
    heuristic = candidates[int(heuristic_index)]
    return {
        "rl_headroom_gap_threshold": float(threshold),
        "rl_opportunity_candidate_count": int(rl_opportunity_count),
        "hard_negative_candidate_count": int(hard_negative_count),
        "rl_headroom_candidate_count": int(rl_headroom_count),
        "semantic_hard_negative_candidate_count": int(semantic_hard_negative_count),
        "conservative_candidate_count": int(conservative_candidate_count),
        "mixed_opportunity_conservative_candidate_count": int(mixed_opportunity_conservative_count),
        "semantic_mixed_opportunity_candidate_count": int(semantic_mixed_opportunity_count),
        "max_hard_negative_pressure": float(max_hard_negative_pressure),
        "heuristic_default_has_conservative_source": bool(
            heuristic.get("candidate_has_conservative_source", False)
        ),
        "heuristic_default_is_rl_opportunity_candidate": bool(
            heuristic.get("rl_opportunity_candidate", False)
        ),
        "heuristic_default_hard_negative_candidate": bool(
            heuristic.get("hard_negative_candidate", False)
        ),
    }


def _candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(value) for value in list(candidate.get("candidate_sources") or [])}


def _extract_decision_rows(row: dict[str, Any], artifact_path: Path) -> list[dict[str, Any]]:
    reports = list(row.get("candidate_action_decision_reports") or [])
    if not reports and row.get("candidate_set_contract"):
        reports = [dict(row)]
    feature_names = list(row.get("candidate_actor_candidate_feature_names") or [])
    extracted: list[dict[str, Any]] = []
    for report in reports:
        contract = dict(report.get("candidate_set_contract") or {})
        candidates = list(contract.get("candidate_actions") or [])
        if not candidates:
            continue
        heuristic_action_id = str(report.get("heuristic_default_action_id", contract.get("heuristic_default_action_id", "")))
        heuristic_index = next(
            (idx for idx, candidate in enumerate(candidates) if str(candidate.get("action_id", "")) == heuristic_action_id),
            -1,
        )
        if heuristic_index < 0:
            continue
        row_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            payload = dict(candidate)
            features = list(payload.get("candidate_feature", payload.get("features", [])))
            payload["candidate_feature"] = [float(value) for value in features]
            payload["heuristic_score"] = float(payload.get("heuristic_score", 0.0))
            payload["heuristic_default_score"] = float(
                payload.get(
                    "heuristic_default_score",
                    _feature_named_value(
                        features=features,
                        feature_names=feature_names,
                        name="heuristic_default_score",
                        default=float(payload.get("heuristic_score", 0.0)),
                    ),
                )
            )
            payload["heuristic_default_score_gap"] = float(
                payload.get(
                    "heuristic_default_score_gap",
                    _feature_named_value(
                        features=features,
                        feature_names=feature_names,
                        name="heuristic_default_score_gap",
                        default=float(payload.get("heuristic_score", 0.0))
                        - float(payload.get("heuristic_default_score", payload.get("heuristic_score", 0.0))),
                    ),
                )
            )
            payload["heuristic_default_policy"] = str(payload.get("heuristic_default_policy", ""))
            payload["rl_opportunity_candidate"] = bool(
                payload.get(
                    "rl_opportunity_candidate",
                    _feature_named_value(
                        features=features,
                        feature_names=feature_names,
                        name="rl_opportunity_candidate_flag",
                        default=0.0,
                    )
                    >= 0.5,
                )
            )
            sources = _candidate_sources(payload)
            has_conservative = bool(sources.intersection(CONSERVATIVE_DEFAULT_SOURCES))
            has_opportunity = bool(payload["rl_opportunity_candidate"]) or bool(
                sources.intersection(RL_OPPORTUNITY_SOURCES)
            )
            payload["candidate_has_conservative_source"] = bool(
                payload.get("candidate_has_conservative_source", has_conservative)
            )
            payload["candidate_mixed_opportunity_conservative"] = bool(
                payload.get(
                    "candidate_mixed_opportunity_conservative",
                    has_conservative and has_opportunity,
                )
            )
            payload["hard_negative_candidate"] = bool(
                payload.get(
                    "hard_negative_candidate",
                    "myopic_confusable_candidate" in [str(value) for value in payload.get("candidate_sources", [])],
                )
            )
            payload["proxy_teacher_score"] = float(payload.get("teacher_score", payload.get("proxy_teacher_score", 0.0)) or 0.0)
            payload["teacher_score"] = float(payload.get("teacher_score", payload.get("proxy_teacher_score", 0.0)) or 0.0)
            row_candidates.append(payload)
        desc_prime = list(contract.get("desc_prime", report.get("desc_prime", row.get("desc_prime", [0.0] * 8))))
        pool_metrics = _candidate_headroom_metrics(
            row_candidates,
            heuristic_index=int(heuristic_index),
            gap_threshold=_safe_float(
                contract.get("rl_headroom_gap_threshold", report.get("rl_headroom_gap_threshold", DEFAULT_RL_HEADROOM_GAP)),
                DEFAULT_RL_HEADROOM_GAP,
            ),
        )
        extracted.append(
            {
                "schema": "md_qd_swarm_t32_candidate_action_decision_v1",
                "label_level": "live_contract_extracted_for_closed_loop_training",
                "training_stage_allowed": "C3_or_C4_closed_loop_only",
                "closed_loop_return_labels_required": True,
                "true_rl_label": False,
                "teacher_source": "live_candidate_set_contract_placeholder_only",
                "proxy_teacher_score_source": "live_candidate_set_contract_placeholder_only",
                "policy_may_load_this_sample": False,
                "planner_may_load_this_sample": False,
                "hidden_target_coordinates_redacted": True,
                "public_manifest": str(row.get("public_manifest", artifact_path)),
                "public_manifest_sha256": str(row.get("public_manifest_hash_sha256", "")),
                "hidden_manifest_sha256": str(row.get("hidden_manifest_hash_sha256", "")),
                "layout_id": str(row.get("live_method", row.get("public_state_hash", "live_layout"))),
                "layout_seed": int(_safe_int(row.get("smoke_seed", row.get("seed", -1)), -1)),
                "target_count": int(_safe_int(row.get("hidden_target_count", 32), 32)),
                "density_descriptor_pool_index": int(_safe_int(row.get("live_descriptor_selected_pool_index", -1), -1)),
                "decision_context": str(report.get("t32_candidate_action_decision_context", contract.get("decision_context", ""))),
                "desc_prime": [float(value) for value in desc_prime[:8]],
                "desc_prime_hash": str(report.get("desc_prime_hash", row.get("desc_prime_hash", ""))),
                "candidate_action_count": int(len(row_candidates)),
                "candidate_action_sources": sorted(
                    {str(source) for candidate in row_candidates for source in candidate.get("candidate_sources", [])}
                ),
                "rl_opportunity_candidate_count": int(pool_metrics["rl_opportunity_candidate_count"]),
                "hard_negative_candidate_count": int(pool_metrics["hard_negative_candidate_count"]),
                "rl_headroom_gap_threshold": float(pool_metrics["rl_headroom_gap_threshold"]),
                "rl_headroom_candidate_count": int(pool_metrics["rl_headroom_candidate_count"]),
                "semantic_hard_negative_candidate_count": int(
                    pool_metrics["semantic_hard_negative_candidate_count"]
                ),
                "conservative_candidate_count": int(pool_metrics["conservative_candidate_count"]),
                "mixed_opportunity_conservative_candidate_count": int(
                    pool_metrics["mixed_opportunity_conservative_candidate_count"]
                ),
                "semantic_mixed_opportunity_candidate_count": int(
                    pool_metrics["semantic_mixed_opportunity_candidate_count"]
                ),
                "max_hard_negative_pressure": float(pool_metrics["max_hard_negative_pressure"]),
                "candidate_set_hash": str(contract.get("candidate_set_hash", report.get("candidate_set_hash", ""))),
                "label_action_index": int(heuristic_index),
                "label_action_id": str(heuristic_action_id),
                "label_proxy_teacher_score": float(row_candidates[heuristic_index].get("proxy_teacher_score", 0.0)),
                "label_teacher_score": float(row_candidates[heuristic_index].get("teacher_score", 0.0)),
                "heuristic_default_action_index": int(heuristic_index),
                "heuristic_default_action_id": str(heuristic_action_id),
                "heuristic_default_proxy_teacher_score": float(row_candidates[heuristic_index].get("proxy_teacher_score", 0.0)),
                "heuristic_default_teacher_score": float(row_candidates[heuristic_index].get("teacher_score", 0.0)),
                "heuristic_default_matches_label": True,
                "heuristic_default_has_conservative_source": bool(
                    pool_metrics["heuristic_default_has_conservative_source"]
                ),
                "heuristic_default_is_rl_opportunity_candidate": bool(
                    pool_metrics["heuristic_default_is_rl_opportunity_candidate"]
                ),
                "heuristic_default_hard_negative_candidate": bool(
                    pool_metrics["heuristic_default_hard_negative_candidate"]
                ),
                "candidate_actions": row_candidates,
                "candidate_feature_names": feature_names,
                "candidate_feature_dim": int(
                    _safe_int(
                        row.get(
                            "candidate_actor_candidate_feature_dim",
                            len(row_candidates[0].get("candidate_feature", [])),
                        ),
                        len(row_candidates[0].get("candidate_feature", [])),
                    )
                ),
                "artifact_path": str(artifact_path),
                "claim_boundary": [
                    "This row is extracted from live candidate_set_contract artifacts.",
                    "label_action_index is only a placeholder until closed-loop labels overwrite it.",
                    "Use this dataset with --closed-loop-return-labels-jsonl, not as standalone proxy warm-start evidence.",
                ],
            }
        )
    return extracted


def build_rows(row_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in row_paths:
        row = _read_json(path)
        rows.extend(_extract_decision_rows(row, path))
    rl_headroom_counts = [int(row.get("rl_headroom_candidate_count", 0) or 0) for row in rows]
    semantic_hard_negative_counts = [
        int(row.get("semantic_hard_negative_candidate_count", 0) or 0) for row in rows
    ]
    semantic_mixed_counts = [
        int(row.get("semantic_mixed_opportunity_candidate_count", 0) or 0) for row in rows
    ]
    max_hard_negative_pressures = [float(row.get("max_hard_negative_pressure", 0.0) or 0.0) for row in rows]
    conservative_candidate_counts = [int(row.get("conservative_candidate_count", 0) or 0) for row in rows]
    heuristic_default_conservative_count = sum(
        int(bool(row.get("heuristic_default_has_conservative_source", False))) for row in rows
    )
    heuristic_default_hard_negative_count = sum(
        int(bool(row.get("heuristic_default_hard_negative_candidate", False))) for row in rows
    )
    summary = {
        "schema": "md_qd_swarm_t32_live_rows_to_candidate_decisions_summary_v1",
        "input_gate_count": int(len(row_paths)),
        "output_decision_count": int(len(rows)),
        "candidate_set_count": int(len({str(row.get("candidate_set_hash", "")) for row in rows if row.get("candidate_set_hash")})),
        "rl_headroom_candidate_count_min": int(min(rl_headroom_counts) if rl_headroom_counts else 0),
        "rl_headroom_candidate_count_max": int(max(rl_headroom_counts) if rl_headroom_counts else 0),
        "semantic_hard_negative_candidate_count_min": int(
            min(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_hard_negative_candidate_count_max": int(
            max(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_min": int(
            min(semantic_mixed_counts) if semantic_mixed_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_max": int(
            max(semantic_mixed_counts) if semantic_mixed_counts else 0
        ),
        "max_hard_negative_pressure_min": float(
            min(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "max_hard_negative_pressure_max": float(
            max(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "conservative_candidate_count_min": int(
            min(conservative_candidate_counts) if conservative_candidate_counts else 0
        ),
        "conservative_candidate_count_max": int(
            max(conservative_candidate_counts) if conservative_candidate_counts else 0
        ),
        "heuristic_default_conservative_count": int(heuristic_default_conservative_count),
        "heuristic_default_conservative_rate": float(
            heuristic_default_conservative_count / max(1, len(rows))
        ),
        "heuristic_default_hard_negative_count": int(heuristic_default_hard_negative_count),
        "heuristic_default_hard_negative_rate": float(
            heuristic_default_hard_negative_count / max(1, len(rows))
        ),
        "claim_boundary": [
            "These are target-redacted decision rows extracted from live artifacts.",
            "They are intended to be paired with closed-loop return labels from the same runs.",
            "They are not standalone proof of RL or QD success.",
        ],
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-root", action="append", required=True, help="Row directory root or gate_decision.json path.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output", default="")
    parser.add_argument(
        "--allow-empty",
        action="store_true",
        help="Permit zero discovered gate_decision.json files or zero extracted rows. Default is fail-fast.",
    )
    args = parser.parse_args()

    row_paths: list[Path] = []
    for raw_root in args.row_root:
        root = Path(raw_root)
        if not root.is_absolute():
            root = ROOT / root
        row_paths.extend(_iter_row_paths(root))
    row_paths = sorted(set(row_paths))
    if not row_paths and not bool(args.allow_empty):
        raise SystemExit("No gate_decision.json files found under the supplied --row-root paths")

    rows, summary = build_rows(row_paths)
    if not rows and not bool(args.allow_empty):
        raise SystemExit("No decision rows could be extracted from the supplied gate artifacts")
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    if str(args.summary_output).strip():
        summary_path = Path(args.summary_output)
        if not summary_path.is_absolute():
            summary_path = ROOT / summary_path
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
