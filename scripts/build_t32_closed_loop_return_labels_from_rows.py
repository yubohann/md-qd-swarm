"""Build Phase03 L2 closed-loop return labels from live row artifacts.

Input rows must come from the live Phase03 runner and already contain:
  - candidate_set_contract
  - actor_selected_action_id
  - heuristic_default_action_id
  - confirmed_by_budget
  - aurc_confirmed
  - qd_score or quality (row outcome), with an explicitly diagnostic archive
    fallback for current or legacy T32 archive artifacts
  - route_execution_ok / route_executed_from_actor_selected_candidate

This script does not run Isaac. It converts live row evidence into
CandidateReturnLabel records that can be consumed by the oracle gate and the
return-supervised retraining wrapper.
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

from method.t32_qd_rl.closed_loop_labels import (  # noqa: E402
    C3_RETURN_WEIGHT_CONTRACT,
    C3_RETURN_WEIGHTS,
    build_candidate_return_label,
)
from method.t32_qd_rl.contracts import CandidateSet  # noqa: E402
from method.t32_qd_rl.qd_archive import read_qd_archive_score  # noqa: E402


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


def _decision_selector(row: dict[str, Any]) -> str:
    return str(row.get("selector", row.get("t32_candidate_action_selector", "")))


def _forced_config_for_artifact(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    for parent in [path.parent, *path.parents]:
        config_path = parent / "forced_rollout_config.json"
        if config_path.exists():
            try:
                payload = _read_json(config_path)
            except (OSError, json.JSONDecodeError):
                return {}
            return payload if isinstance(payload, dict) else {}
    return {}


def _join_contract_status(config: dict[str, Any]) -> tuple[str, bool]:
    if not config:
        return "strict_or_non_forced_live_row", True
    hash_gate_disabled = bool(config.get("disable_forced_candidate_set_hash_gate", False))
    baseline_hash = str(config.get("baseline_candidate_set_hash", "") or "")
    contract_hash = str(config.get("contract_source_candidate_set_hash", "") or "")
    effective_hash = str(config.get("effective_forced_candidate_set_hash", "") or "")
    if hash_gate_disabled:
        return "diagnostic_hash_gate_disabled", False
    if baseline_hash and contract_hash and baseline_hash != contract_hash:
        return "diagnostic_baseline_contract_hash_mismatch", False
    if effective_hash and contract_hash and effective_hash != contract_hash:
        return "diagnostic_effective_contract_hash_mismatch", False
    return "strict_forced_candidate_set_hash_gate", True


def _extract_label_rows(row: dict[str, Any], *, artifact_path: Path | None = None) -> list[dict[str, Any]]:
    forced_config = _forced_config_for_artifact(artifact_path)
    join_status, training_eligible = _join_contract_status(forced_config)
    decision_reports = list(row.get("candidate_action_decision_reports") or [])
    if not decision_reports:
        if "candidate_set_contract" not in row:
            return []
        single = dict(row)
        single["_closed_loop_label_join_contract_status"] = join_status
        single["_closed_loop_label_training_eligible"] = bool(training_eligible)
        single["_forced_hash_gate_disabled"] = bool(
            forced_config.get("disable_forced_candidate_set_hash_gate", False)
        )
        single["_forced_rollout_config"] = forced_config
        return [single]

    def _report_forced_requested(report: dict[str, Any]) -> bool:
        return bool(report.get("forced_candidate_selector_requested")) or (
            _decision_selector(report) == "forced"
            or str(report.get("t32_candidate_action_selector_requested", "")) == "forced"
        )

    def _report_forced_applied(report: dict[str, Any]) -> bool:
        return bool(report.get("forced_candidate_control_active")) or bool(
            report.get("forced_candidate_selector_applied")
        ) or (_decision_selector(report) == "forced")

    row_forced_requested = any(_report_forced_requested(dict(report)) for report in decision_reports)
    row_forced_applied = any(_report_forced_applied(dict(report)) for report in decision_reports)
    row_forced_not_applied = bool(row_forced_requested and not row_forced_applied)

    forced_reports = [
        dict(report)
        for report in decision_reports
        if _report_forced_applied(dict(report))
    ]
    reports_to_emit = forced_reports if forced_reports else [dict(report) for report in decision_reports]
    extracted: list[dict[str, Any]] = []
    for report in reports_to_emit:
        contract = dict(report.get("candidate_set_contract") or {})
        if not contract:
            continue
        report_join_status = join_status
        report_training_eligible = bool(training_eligible)
        forced_requested = _report_forced_requested(report)
        forced_applied = _report_forced_applied(report)
        forced_action_id = str(report.get("t32_forced_candidate_action_id", "") or "")
        selected_action_id = str(report.get("actor_selected_action_id", "") or "")
        if row_forced_not_applied:
            report_join_status = "diagnostic_forced_selector_not_applied"
            report_training_eligible = False
        elif forced_requested and not forced_applied:
            report_join_status = "diagnostic_forced_selector_not_applied"
            report_training_eligible = False
        elif forced_requested and forced_action_id and selected_action_id and forced_action_id != selected_action_id:
            report_join_status = "diagnostic_forced_action_not_selected"
            report_training_eligible = False
        decision_row = dict(row)
        decision_row["candidate_set_contract"] = contract
        decision_row["raw_candidate_set_hash"] = str(report.get("candidate_set_hash", row.get("candidate_set_hash", "")))
        decision_row["actor_selected_action_id"] = str(
            report.get("actor_selected_action_id", row.get("actor_selected_action_id", ""))
        )
        decision_row["heuristic_default_action_id"] = str(
            report.get("heuristic_default_action_id", row.get("heuristic_default_action_id", ""))
        )
        decision_row["selector"] = _decision_selector(report) or _decision_selector(row)
        decision_row["t32_candidate_action_selector"] = decision_row["selector"]
        decision_row["_decision_context"] = str(report.get("t32_candidate_action_decision_context", report.get("decision_context", "")))
        decision_row["_decision_update_index"] = int(_safe_float(report.get("t32_candidate_action_decision_policy_update_index", -1), -1.0))
        decision_row["_forced_candidate_control_active"] = bool(report.get("forced_candidate_control_active"))
        decision_row["candidate_set_hash"] = _normalized_candidate_set_hash(decision_row)
        decision_row["_candidate_group_key"] = _candidate_group_key(decision_row)
        decision_row["_closed_loop_label_join_contract_status"] = report_join_status
        decision_row["_closed_loop_label_training_eligible"] = bool(report_training_eligible)
        decision_row["_forced_hash_gate_disabled"] = bool(
            forced_config.get("disable_forced_candidate_set_hash_gate", False)
        )
        decision_row["_forced_rollout_config"] = forced_config
        extracted.append(decision_row)
    return extracted


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _normalized_candidate_set_hash(row: dict[str, Any]) -> str:
    payload = {
        "smoke_seed": int(_safe_float(row.get("smoke_seed", -1), -1.0)),
        "decision_context": str(row.get("_decision_context", row.get("decision_context", "")) or ""),
        "decision_update_index": int(_safe_float(row.get("_decision_update_index", -1), -1.0)),
        "heuristic_default_action_id": str(row.get("heuristic_default_action_id", "") or ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _candidate_group_key(row: dict[str, Any]) -> str:
    normalized_hash = str(row.get("candidate_set_hash", "") or "")
    if normalized_hash:
        return f"normalized_hash:{normalized_hash}"
    return f"raw_hash:{str(row.get('raw_candidate_set_hash', '') or '')}"


def _row_metrics(row: dict[str, Any]) -> dict[str, Any]:
    raw_confirmed_by_budget = row.get("confirmed_by_budget") or {}
    confirmed_by_budget = dict(raw_confirmed_by_budget)
    final_confirmed = _safe_float(
        row.get("targets_confirmed", row.get("confirmed_target_count", len(row.get("confirmed_target_indices") or []))),
        0.0,
    )
    policy_update_count = int(_safe_float(row.get("policy_update_count", row.get("planned_policy_update_count", 0)), 0.0))
    observed_budget_keys = {str(key) for key in confirmed_by_budget.keys()}
    if not confirmed_by_budget:
        budget_key = f"U{policy_update_count}"
        if budget_key in {"U120", "U220", "U440", "U660"}:
            confirmed_by_budget[budget_key] = final_confirmed
            observed_budget_keys = {budget_key}
    qd_score = _safe_float(row.get("qd_score", row.get("quality", 0.0)))
    if qd_score == 0.0:
        archive_score = read_qd_archive_score(
            row.get("qd_archive_smoke") or {},
            evidence_scope="diagnostic",
            allow_legacy_diagnostic=True,
        )
        qd_score = 0.0 if archive_score is None else float(archive_score)
    has_aurc_confirmed = bool("aurc_confirmed" in row and row.get("aurc_confirmed") is not None)
    return {
        "confirmed@U120": _safe_float(confirmed_by_budget.get("U120", 0.0)),
        "confirmed@U220": _safe_float(confirmed_by_budget.get("U220", 0.0)),
        "confirmed@U440": _safe_float(confirmed_by_budget.get("U440", 0.0)),
        "confirmed@U660": _safe_float(confirmed_by_budget.get("U660", 0.0)),
        "AURC-confirmed": _safe_float(row.get("aurc_confirmed", 0.0)),
        "QD-score": float(qd_score),
        "route_executed": bool(
            row.get("route_execution_ok", row.get("route_executed_from_actor_selected_candidate", False))
        ),
        "safety_fail": bool(
            int(row.get("trajectory_segment_collision_count", 0) or 0) > 0
            or int(row.get("out_of_bounds_count", 0) or 0) > 0
        ),
        "hidden_leakage": bool(
            row.get("policy_receives_hidden_target_coordinates", False)
            or row.get("policy_receives_pre_detection_hidden_target_coordinates", False)
        ),
        "duplicate_coverage_delta": (
            None
            if row.get("duplicate_coverage_delta") is None
            else _safe_float(row.get("duplicate_coverage_delta"))
        ),
        "missed_target_delta": 0.0,
        "time_to_k_updates": dict(row.get("time_to_k_updates") or {}),
        "_observed_confirmed_budget_keys": sorted(observed_budget_keys),
        "_has_aurc_confirmed": bool(has_aurc_confirmed),
    }


def _choose_baseline(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    baseline_rows = [
        row
        for row in rows
        if str(row.get("actor_selected_action_id", "")) == str(row.get("heuristic_default_action_id", ""))
    ]
    baseline_rows.sort(
        key=lambda row: (
            0 if str(row.get("t32_candidate_action_selector", row.get("selector", ""))) == "actor_off" else 1,
            -_safe_float(row.get("quality", row.get("qd_score", 0.0))),
        )
    )
    return baseline_rows[0] if baseline_rows else None


def build_labels(row_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_rows: list[dict[str, Any]] = []
    for path in row_paths:
        row = _read_json(path)
        row["_artifact_path"] = str(path)
        raw_rows.extend(_extract_label_rows(row, artifact_path=path))

    targeted_group_keys = {
        str(row.get("_candidate_group_key", ""))
        for row in raw_rows
        if str(row.get("_candidate_group_key", ""))
        and str(row.get("actor_selected_action_id", "")) != str(row.get("heuristic_default_action_id", ""))
    }

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        key = str(row.get("_candidate_group_key", ""))
        if not key:
            continue
        if targeted_group_keys and key not in targeted_group_keys:
            continue
        groups.setdefault(key, []).append(row)

    labels: list[dict[str, Any]] = []
    skipped_missing_baseline = 0
    skipped_heuristic_default_mismatch = 0
    deduped_candidates = 0
    diagnostic_label_count = 0
    training_eligible_label_count = 0
    join_contract_status_counts: dict[str, int] = {}
    missing_baseline_examples: list[dict[str, Any]] = []
    for _, rows in sorted(groups.items()):
        baseline_row = _choose_baseline(rows)
        if baseline_row is None:
            skipped_missing_baseline += 1
            if len(missing_baseline_examples) < 8:
                missing_baseline_examples.append(
                    {
                        "candidate_group_key": str(rows[0].get("_candidate_group_key", "")) if rows else "",
                        "row_count": int(len(rows)),
                        "heuristic_default_action_ids": sorted(
                            {
                                str(row.get("heuristic_default_action_id", "") or "")
                                for row in rows
                            }
                        )[:6],
                        "join_contract_statuses": sorted(
                            {
                                str(row.get("_closed_loop_label_join_contract_status", "") or "")
                                for row in rows
                            }
                        ),
                    }
                )
            continue
        baseline_metrics = _row_metrics(baseline_row)
        baseline_observed_budgets = set(baseline_metrics.get("_observed_confirmed_budget_keys", []))
        best_by_action: dict[str, dict[str, Any]] = {}
        for row in rows:
            action_id = str(row.get("actor_selected_action_id", ""))
            if not action_id:
                continue
            current_best = best_by_action.get(action_id)
            if current_best is None or _safe_float(row.get("quality", row.get("qd_score", 0.0))) > _safe_float(
                current_best.get("quality", current_best.get("qd_score", 0.0))
            ):
                best_by_action[action_id] = row
        deduped_candidates += len(rows) - len(best_by_action)
        for action_id, row in sorted(best_by_action.items()):
            if str(row.get("heuristic_default_action_id", "")) != str(baseline_row.get("heuristic_default_action_id", "")):
                skipped_heuristic_default_mismatch += 1
                continue
            candidate_set = CandidateSet.from_decision_row(dict(row["candidate_set_contract"]))
            rollout_metrics = _row_metrics(row)
            rollout_observed_budgets = set(rollout_metrics.get("_observed_confirmed_budget_keys", []))
            shared_budget_keys = baseline_observed_budgets & rollout_observed_budgets
            for budget_key in ("U120", "U220", "U440", "U660"):
                metric_key = f"confirmed@{budget_key}"
                if budget_key not in shared_budget_keys:
                    rollout_metrics[metric_key] = baseline_metrics.get(metric_key, 0.0)
            if not (bool(baseline_metrics.get("_has_aurc_confirmed")) and bool(rollout_metrics.get("_has_aurc_confirmed"))):
                rollout_metrics["AURC-confirmed"] = baseline_metrics.get("AURC-confirmed", 0.0)
            label = build_candidate_return_label(
                candidate_set=candidate_set,
                candidate_action_id=action_id,
                rollout_metrics=rollout_metrics,
                baseline_metrics=baseline_metrics,
                weights=C3_RETURN_WEIGHTS,
            ).to_dict()
            label["return_weight_contract"] = C3_RETURN_WEIGHT_CONTRACT
            label["return_weights"] = {
                "confirmed_u120": float(C3_RETURN_WEIGHTS.confirmed_u120),
                "confirmed_u220": float(C3_RETURN_WEIGHTS.confirmed_u220),
                "confirmed_u440": float(C3_RETURN_WEIGHTS.confirmed_u440),
                "aurc_confirmed": float(C3_RETURN_WEIGHTS.aurc_confirmed),
                "qd_score": float(C3_RETURN_WEIGHTS.qd_score),
                "duplicate_coverage": float(C3_RETURN_WEIGHTS.duplicate_coverage),
                "missed_target": float(C3_RETURN_WEIGHTS.missed_target),
                "route_not_executed": float(C3_RETURN_WEIGHTS.route_not_executed),
                "safety_failure": float(C3_RETURN_WEIGHTS.safety_failure),
                "hidden_leakage": float(C3_RETURN_WEIGHTS.hidden_leakage),
            }
            row_join_status = str(row.get("_closed_loop_label_join_contract_status", "") or "")
            base_join_status = str(baseline_row.get("_closed_loop_label_join_contract_status", "") or "")
            label_training_eligible = bool(row.get("_closed_loop_label_training_eligible", True)) and bool(
                baseline_row.get("_closed_loop_label_training_eligible", True)
            )
            if not label_training_eligible:
                diagnostic_label_count += 1
            else:
                training_eligible_label_count += 1
            for status in (row_join_status, base_join_status):
                if status:
                    join_contract_status_counts[status] = int(join_contract_status_counts.get(status, 0)) + 1
            label["candidate_set_hash"] = str(row.get("candidate_set_hash", ""))
            label["raw_candidate_set_hash"] = str(row.get("raw_candidate_set_hash", ""))
            label["candidate_set_join_key_source"] = "smoke_seed_decision_context_update_heuristic_default"
            label["closed_loop_label_join_contract_status"] = (
                row_join_status if row_join_status == base_join_status else f"{base_join_status}|{row_join_status}"
            )
            label["closed_loop_label_training_eligible"] = bool(label_training_eligible)
            label["diagnostic_only_reason"] = "" if label_training_eligible else label[
                "closed_loop_label_join_contract_status"
            ]
            label["forced_hash_gate_disabled"] = bool(row.get("_forced_hash_gate_disabled", False)) or bool(
                baseline_row.get("_forced_hash_gate_disabled", False)
            )
            label["baseline_candidate_set_hash"] = str(
                (row.get("_forced_rollout_config") or {}).get("baseline_candidate_set_hash", "")
            )
            label["contract_source_candidate_set_hash"] = str(
                (row.get("_forced_rollout_config") or {}).get("contract_source_candidate_set_hash", "")
            )
            label["artifact_path"] = str(row["_artifact_path"])
            label["baseline_artifact_path"] = str(baseline_row["_artifact_path"])
            label["selector"] = str(row.get("t32_candidate_action_selector", row.get("selector", "")))
            labels.append(label)

    summary = {
        "input_row_count": int(len(raw_rows)),
        "candidate_set_count": int(len(groups)),
        "label_count": int(len(labels)),
        "skipped_missing_baseline": int(skipped_missing_baseline),
        "skipped_heuristic_default_mismatch": int(skipped_heuristic_default_mismatch),
        "deduped_candidate_rows": int(deduped_candidates),
        "training_eligible_label_count": int(training_eligible_label_count),
        "diagnostic_only_label_count": int(diagnostic_label_count),
        "join_contract_status_counts": dict(sorted(join_contract_status_counts.items())),
        "missing_baseline_examples": missing_baseline_examples,
        "claim_boundary": [
            "These are L2 top-K closed-loop return labels built from live row artifacts.",
            "Only rows with closed_loop_label_training_eligible=true are suitable for return-supervised selector retraining.",
            "Rows produced with disabled forced-candidate hash gates are diagnostic only unless explicitly allowed for debugging.",
            "They are not by themselves proof of true online RL actor-critic or online QD closure.",
        ],
    }
    return labels, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-root", action="append", required=True, help="Row directory root or gate_decision.json path.")
    parser.add_argument("--output", required=True, help="Output JSONL path for CandidateReturnLabel rows.")
    parser.add_argument("--summary-output", default="", help="Optional JSON summary path.")
    args = parser.parse_args()

    row_paths: list[Path] = []
    for raw_root in args.row_root:
        root = Path(raw_root)
        if not root.is_absolute():
            root = ROOT / root
        row_paths.extend(_iter_row_paths(root))
    labels, summary = build_labels(sorted(set(row_paths)))

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in labels) + ("\n" if labels else ""),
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
