"""Build Phase03 candidate_action_decisions.jsonl from live row artifacts.

This bridges live row decision reports into the training row format expected by
train_t32_descriptor_candidate_actor.py. It does not invent evaluator labels;
it exports public-state candidate pools so closed-loop return labels can later
attach by candidate_set_hash + action_id.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _iter_row_paths(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    row_paths = sorted(
        path
        for path in root.rglob("gate_decision.json")
        if path.parent.name.startswith("row_")
    )
    if row_paths:
        return row_paths
    return sorted(root.rglob("gate_decision.json"))


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _normalized_candidate_set_hash(*, top_row: dict[str, Any], report: dict[str, Any], heuristic_action_id: str) -> str:
    payload = {
        "smoke_seed": _safe_int(top_row.get("smoke_seed", -1), -1),
        "decision_context": str(report.get("t32_candidate_action_decision_context", report.get("decision_context", "")) or ""),
        "decision_update_index": _safe_int(report.get("t32_candidate_action_decision_policy_update_index", -1), -1),
        "heuristic_default_action_id": str(heuristic_action_id or ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _candidate_feature_names(report: dict[str, Any]) -> list[str]:
    names = report.get("candidate_actor_candidate_feature_names")
    if isinstance(names, list) and names:
        return [str(value) for value in names]
    return []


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
    return float(features[int(index)])


def _candidate_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    feature_names = _candidate_feature_names(report)
    for candidate in list(report.get("candidate_actions") or []):
        features = list(candidate.get("features") or candidate.get("candidate_feature") or [])
        heuristic_score = float(candidate.get("heuristic_score", 0.0) or 0.0)
        heuristic_default_score = float(
            candidate.get(
                "heuristic_default_score",
                _feature_named_value(
                    features=features,
                    feature_names=feature_names,
                    name="heuristic_default_score",
                    default=heuristic_score,
                ),
            )
            or 0.0
        )
        rows.append(
            {
                "action_id": str(candidate.get("action_id", "")),
                "action_type": str(candidate.get("action_type", "")),
                "agent_id": _safe_int(candidate.get("agent_id", -1), -1),
                "candidate_sources": [str(value) for value in list(candidate.get("candidate_sources") or [])],
                "public_cell_list_position": _safe_int(
                    candidate.get("metadata", {}).get("public_cell_list_position", candidate.get("public_cell_list_position", -1)),
                    -1,
                ),
                "public_cell_index": _safe_int(candidate.get("public_cell_index", -1), -1),
                "public_cell_xyz": [float(value) for value in list(candidate.get("public_cell_xyz") or [0.0, 0.0, 0.0])[:3]],
                "altitude_m": float(candidate.get("altitude_m", 0.0) or 0.0),
                "candidate_feature": [float(value) for value in features],
                "heuristic_score": heuristic_score,
                "heuristic_default_score": heuristic_default_score,
                "heuristic_default_score_gap": float(
                    candidate.get(
                        "heuristic_default_score_gap",
                        _feature_named_value(
                            features=features,
                            feature_names=feature_names,
                            name="heuristic_default_score_gap",
                            default=heuristic_score - heuristic_default_score,
                        ),
                    )
                    or 0.0
                ),
                "heuristic_default_policy": str(candidate.get("heuristic_default_policy", "")),
                "rl_opportunity_candidate": bool(
                    candidate.get(
                        "rl_opportunity_candidate",
                        _feature_named_value(
                            features=features,
                            feature_names=feature_names,
                            name="rl_opportunity_candidate_flag",
                            default=0.0,
                        )
                        >= 0.5,
                    )
                ),
                "hard_negative_candidate": bool(
                    candidate.get("hard_negative_candidate", "myopic_confusable_candidate" in [str(value) for value in candidate.get("candidate_sources", [])])
                ),
                "proxy_teacher_score": float(
                    candidate.get("proxy_teacher_score", candidate.get("teacher_score", candidate.get("heuristic_score", 0.0)))
                    or 0.0
                ),
                "teacher_score": float(
                    candidate.get("teacher_score", candidate.get("proxy_teacher_score", candidate.get("heuristic_score", 0.0)))
                    or 0.0
                ),
                "metadata": dict(candidate.get("metadata") or {}),
            }
        )
    return rows


def _export_decision_row(
    *,
    top_row: dict[str, Any],
    report: dict[str, Any],
    artifact_path: str,
) -> dict[str, Any] | None:
    raw_candidate_set_hash = str(report.get("candidate_set_hash", ""))
    candidate_rows = _candidate_rows(report)
    if not raw_candidate_set_hash or not candidate_rows:
        return None
    feature_names = _candidate_feature_names(report)
    heuristic_action_id = str(report.get("heuristic_default_action_id", ""))
    heuristic_index = next(
        (index for index, candidate in enumerate(candidate_rows) if str(candidate.get("action_id", "")) == heuristic_action_id),
        -1,
    )
    if heuristic_index < 0:
        return None
    normalized_candidate_set_hash = _normalized_candidate_set_hash(
        top_row=top_row,
        report=report,
        heuristic_action_id=heuristic_action_id,
    )
    label_index = heuristic_index
    feature_dim = len(candidate_rows[0].get("candidate_feature", []))
    return {
        "schema": "md_qd_swarm_t32_candidate_action_decision_v1",
        "label_level": "L0_live_candidate_export_for_closed_loop_join",
        "training_stage_allowed": "C2_oracle_and_return_supervised_join_only",
        "closed_loop_return_label": False,
        "true_rl_label": False,
        "teacher_source": "live_candidate_action_decision_report_export",
        "proxy_teacher_score_source": "live_candidate_action_decision_report_export",
        "policy_may_load_this_sample": False,
        "planner_may_load_this_sample": False,
        "hidden_target_coordinates_redacted": True,
        "public_manifest": str(top_row.get("public_manifest", "")),
        "public_manifest_sha256": str(top_row.get("public_manifest_sha256", "")),
        "hidden_manifest_sha256": str(top_row.get("hidden_manifest_sha256", "")),
        "layout_id": str(top_row.get("layout_id", "")),
        "layout_seed": _safe_int(top_row.get("layout_seed", -1), -1),
        "target_count": _safe_int(top_row.get("target_count", 32), 32),
        "density_descriptor_pool_index": _safe_int(top_row.get("descriptor_pool_index", top_row.get("density_descriptor_pool_index", -1)), -1),
        "decision_context": str(
            report.get("t32_candidate_action_decision_context", report.get("decision_context", ""))
        ),
        "runtime_observed_cell_count": _safe_int(top_row.get("observed_public_cell_count", 0), 0),
        "runtime_recent_retask_agent_ids": sorted(
            _safe_int(value, -1)
            for value in list(report.get("runtime_cooldown_blocked_agent_ids") or [])
            if _safe_int(value, -1) >= 0
        ),
        "runtime_hard_exclude_recent_retask_agents": bool(
            list(report.get("allowed_agent_ids") or []) != list(report.get("raw_allowed_agent_ids") or [])
        ),
        "runtime_allowed_agent_ids": [
            _safe_int(value, -1) for value in list(report.get("allowed_agent_ids") or []) if _safe_int(value, -1) >= 0
        ],
        "desc_prime": [float(value) for value in list(report.get("desc_prime") or top_row.get("actor_input_descriptor") or [])],
        "desc_prime_hash": str(report.get("desc_prime_hash", "")),
        "candidate_action_count": len(candidate_rows),
        "candidate_action_sources": [str(value) for value in list(report.get("candidate_action_sources") or [])],
        "candidate_set_hash": normalized_candidate_set_hash,
        "raw_candidate_set_hash": raw_candidate_set_hash,
        "candidate_set_join_key_source": "smoke_seed_decision_context_update_heuristic_default",
        "label_action_index": int(label_index),
        "label_action_id": str(candidate_rows[label_index]["action_id"]),
        "label_proxy_teacher_score": float(candidate_rows[label_index].get("proxy_teacher_score", 0.0)),
        "label_teacher_score": float(candidate_rows[label_index].get("teacher_score", 0.0)),
        "heuristic_default_action_index": int(heuristic_index),
        "heuristic_default_action_id": heuristic_action_id,
        "heuristic_default_proxy_teacher_score": float(candidate_rows[heuristic_index].get("proxy_teacher_score", 0.0)),
        "heuristic_default_teacher_score": float(candidate_rows[heuristic_index].get("teacher_score", 0.0)),
        "heuristic_default_matches_label": True,
        "candidate_actions": candidate_rows,
        "candidate_feature_names": feature_names,
        "candidate_feature_dim": int(feature_dim),
        "artifact_path": artifact_path,
        "decision_update_index": _safe_int(report.get("t32_candidate_action_decision_policy_update_index", -1), -1),
        "selector": str(report.get("selector", report.get("t32_candidate_action_selector", ""))),
        "claim_boundary": [
            "This row is exported from live candidate_action_decision_reports.",
            "It carries public-state candidate pools only and does not contain hidden target coordinates.",
            "It is intended for closed-loop label join and return-supervised retraining, not as a true RL label by itself.",
        ],
    }


def build_rows(row_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    exported_by_hash: dict[str, dict[str, Any]] = {}
    duplicate_hash_count = 0
    for path in row_paths:
        top_row = _read_json(path)
        reports = list(top_row.get("candidate_action_decision_reports") or [])
        for report in reports:
            exported = _export_decision_row(top_row=top_row, report=dict(report), artifact_path=str(path))
            if exported is None:
                continue
            candidate_set_hash = str(exported["candidate_set_hash"])
            existing = exported_by_hash.get(candidate_set_hash)
            if existing is not None:
                duplicate_hash_count += 1
                existing_selector = str(existing.get("selector", ""))
                new_selector = str(exported.get("selector", ""))
                if existing_selector != "forced" and new_selector == "forced":
                    exported_by_hash[candidate_set_hash] = exported
                    continue
                if existing_selector not in {"forced", "actor_off"} and new_selector == "actor_off":
                    exported_by_hash[candidate_set_hash] = exported
                continue
            exported_by_hash[candidate_set_hash] = exported
    rows = [exported_by_hash[key] for key in sorted(exported_by_hash)]
    summary = {
        "input_row_file_count": int(len(row_paths)),
        "exported_candidate_set_count": int(len(rows)),
        "duplicate_candidate_set_hash_count": int(duplicate_hash_count),
        "claim_boundary": [
            "These rows are live candidate-action decision exports for closed-loop label join.",
            "They are not by themselves evidence of RL success or QD closure.",
        ],
    }
    return rows, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-root", action="append", required=True, help="Row directory root or gate_decision.json path.")
    parser.add_argument("--output", required=True, help="Output JSONL path for candidate action decisions.")
    parser.add_argument("--summary-output", default="", help="Optional JSON summary path.")
    args = parser.parse_args()

    row_paths: list[Path] = []
    for raw_root in args.row_root:
        root = Path(raw_root)
        if not root.is_absolute():
            root = ROOT / root
        row_paths.extend(_iter_row_paths(root))
    rows, summary = build_rows(sorted(set(row_paths)))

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
