"""Merge Phase03 live decision rows and closed-loop labels into one clean train set.

This script is stricter than a raw JSONL concat:
  - it deduplicates repeated candidate_set_hash decision rows,
  - it deduplicates repeated (candidate_set_hash, action_id) label rows,
  - it keeps only decision rows that still have enough joined labels,
  - it can optionally drop candidate sets whose oracle headroom is not yet live.

The main purpose is to prevent tiny good label roots from being diluted by
weaker runtime roots that add no learnable headroom.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl import CandidateOracleConfig, evaluate_candidate_oracle_upper_bound  # noqa: E402


DECISION_FILE_NAME = "candidate_action_decisions.jsonl"
LABEL_FILE_NAME = "closed_loop_return_labels.jsonl"


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8-sig")
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at {path}:{line_no}")
        rows.append(dict(row))
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _resolve_input_files(items: list[str], expected_name: str) -> list[Path]:
    resolved: list[Path] = []
    for item in items:
        path = _resolve(item)
        if path.is_dir():
            candidate = path / expected_name
            if candidate.is_file():
                resolved.append(candidate)
                continue
            matches = sorted(path.rglob(expected_name))
            if not matches:
                raise FileNotFoundError(f"Could not find {expected_name} under {path}")
            resolved.extend(matches)
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Input path not found: {path}")
        resolved.append(path)
    deduped = []
    seen: set[str] = set()
    for path in resolved:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(path)
    return deduped


def _path_priority(path_text: str) -> int:
    text = str(path_text).lower()
    score = 0
    if "runtime_split_paired" in text:
        score += 40
    if "runtime_live" in text:
        score += 30
    if "live_wiring" in text:
        score += 20
    if "forced_runtime" in text:
        score += 10
    if "actor_off" in text:
        score += 6
    if "actor_on" in text:
        score += 5
    if "forced" in text:
        score += 4
    return score


def _decision_selector_priority(row: dict[str, Any]) -> int:
    selector = str(row.get("selector", row.get("t32_candidate_action_selector", ""))).lower()
    if selector == "actor_off":
        return 4
    if selector == "forced":
        return 3
    if selector == "actor_on":
        return 2
    if selector:
        return 1
    return 0


def _decision_rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    candidates = list(row.get("candidate_actions") or [])
    return (
        int(row.get("candidate_action_count", len(candidates))),
        len(candidates),
        int(row.get("candidate_feature_dim", 0)),
        _decision_selector_priority(row),
        _path_priority(str(row.get("artifact_path", ""))),
        int(str(row.get("label_action_index", -1)) == str(row.get("heuristic_default_action_index", -2))),
        -len(str(row.get("artifact_path", ""))),
        str(row.get("artifact_path", "")),
    )


def _label_budget_count(row: dict[str, Any], field: str) -> int:
    payload = row.get(field) or {}
    if not isinstance(payload, dict):
        return 0
    return sum(1 for value in payload.values() if value is not None and _safe_float(value, 0.0) != 0.0)


def _label_rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
    time_updates = row.get("time_to_k_updates") or {}
    if not isinstance(time_updates, dict):
        time_updates = {}
    return (
        int(bool(row.get("route_executed", False))),
        int(not bool(row.get("safety_fail", False))),
        int(not bool(row.get("hidden_leakage", False))),
        len(time_updates),
        _label_budget_count(row, "confirmed_by_budget"),
        _label_budget_count(row, "baseline_confirmed_by_budget"),
        int(abs(_safe_float(row.get("aurc_confirmed", 0.0))) > 0.0),
        int(abs(_safe_float(row.get("baseline_aurc_confirmed", 0.0))) > 0.0),
        _path_priority(str(row.get("artifact_path", ""))),
        abs(_safe_float(row.get("score", 0.0))),
        abs(_safe_float(row.get("delta_aurc_confirmed", 0.0))),
        abs(_safe_float(row.get("delta_qd_score", 0.0))),
        -len(str(row.get("artifact_path", ""))),
        str(row.get("artifact_path", "")),
    )


def _normalize_decision_row(row: dict[str, Any], source_path: Path) -> dict[str, Any]:
    normalized = dict(row)
    normalized["_source_decision_jsonl"] = str(source_path)
    normalized["candidate_set_hash"] = str(normalized.get("candidate_set_hash", ""))
    return normalized


def _label_action_id(row: dict[str, Any]) -> str:
    return str(row.get("candidate_action_id", row.get("action_id", "")))


def _legacy_forced_hash_gate_disabled(row: dict[str, Any]) -> bool:
    for key in ("artifact_path", "baseline_artifact_path"):
        value = str(row.get(key, "") or "")
        if not value:
            continue
        artifact_path = Path(value)
        for parent in [artifact_path.parent, *artifact_path.parents]:
            config_path = parent / "forced_rollout_config.json"
            if not config_path.exists():
                continue
            try:
                payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                continue
            if bool(payload.get("disable_forced_candidate_set_hash_gate", False)):
                return True
    return False


def _label_training_eligible(row: dict[str, Any]) -> bool:
    join_status = str(row.get("closed_loop_label_join_contract_status", "") or "")
    explicit_eligible = bool(row.get("closed_loop_label_training_eligible", True))
    diagnostic = (
        not explicit_eligible
        or join_status.startswith("diagnostic")
        or "|diagnostic" in join_status
        or _legacy_forced_hash_gate_disabled(row)
    )
    return not diagnostic


def _normalize_label_row(row: dict[str, Any], source_path: Path) -> dict[str, Any]:
    normalized = dict(row)
    normalized["_source_label_jsonl"] = str(source_path)
    normalized["candidate_set_hash"] = str(normalized.get("candidate_set_hash", ""))
    normalized["candidate_action_id"] = _label_action_id(normalized)
    normalized["_effective_closed_loop_label_training_eligible"] = bool(_label_training_eligible(normalized))
    return normalized


def _dedupe_decisions(paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    best_by_hash: dict[str, dict[str, Any]] = {}
    duplicate_counter = 0
    per_source_counts: Counter[str] = Counter()
    for path in paths:
        for row in _read_jsonl(path):
            normalized = _normalize_decision_row(row, path)
            candidate_set_hash = str(normalized.get("candidate_set_hash", ""))
            if not candidate_set_hash:
                continue
            per_source_counts[str(path)] += 1
            current = best_by_hash.get(candidate_set_hash)
            if current is None:
                best_by_hash[candidate_set_hash] = normalized
                continue
            duplicate_counter += 1
            if _decision_rank_key(normalized) > _decision_rank_key(current):
                best_by_hash[candidate_set_hash] = normalized
    rows = [best_by_hash[key] for key in sorted(best_by_hash)]
    summary = {
        "input_file_count": int(len(paths)),
        "input_row_count": int(sum(per_source_counts.values())),
        "output_decision_count": int(len(rows)),
        "deduped_decision_rows": int(duplicate_counter),
        "source_row_counts": dict(sorted(per_source_counts.items())),
    }
    return rows, summary


def _dedupe_labels(
    paths: list[Path],
    *,
    allow_diagnostic_closed_loop_labels: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    best_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    duplicate_counter = 0
    dropped_diagnostic = 0
    raw_source_counts: Counter[str] = Counter()
    per_source_counts: Counter[str] = Counter()
    for path in paths:
        for row in _read_jsonl(path):
            raw_source_counts[str(path)] += 1
            normalized = _normalize_label_row(row, path)
            if not bool(normalized.get("_effective_closed_loop_label_training_eligible", True)):
                if not bool(allow_diagnostic_closed_loop_labels):
                    dropped_diagnostic += 1
                    continue
            candidate_set_hash = str(normalized.get("candidate_set_hash", ""))
            candidate_action_id = str(normalized.get("candidate_action_id", ""))
            if not candidate_set_hash or not candidate_action_id:
                continue
            key = (candidate_set_hash, candidate_action_id)
            per_source_counts[str(path)] += 1
            current = best_by_key.get(key)
            if current is None:
                best_by_key[key] = normalized
                continue
            duplicate_counter += 1
            if _label_rank_key(normalized) > _label_rank_key(current):
                best_by_key[key] = normalized
    rows = [best_by_key[key] for key in sorted(best_by_key)]
    summary = {
        "input_file_count": int(len(paths)),
        "input_row_count": int(sum(raw_source_counts.values())),
        "kept_input_row_count_after_diagnostic_filter": int(sum(per_source_counts.values())),
        "output_label_count": int(len(rows)),
        "deduped_label_rows": int(duplicate_counter),
        "dropped_diagnostic_closed_loop_label_rows": int(dropped_diagnostic),
        "allow_diagnostic_closed_loop_labels": bool(allow_diagnostic_closed_loop_labels),
        "raw_source_row_counts": dict(sorted(raw_source_counts.items())),
        "source_row_counts": dict(sorted(per_source_counts.items())),
    }
    return rows, summary


def _filter_joinable_sets(
    decisions: list[dict[str, Any]],
    labels: list[dict[str, Any]],
    *,
    min_labels_per_decision: int,
    require_heuristic_default_label: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    label_map: dict[str, set[str]] = defaultdict(set)
    for row in labels:
        label_map[str(row.get("candidate_set_hash", ""))].add(str(row.get("candidate_action_id", "")))
    kept_hashes: set[str] = set()
    dropped_too_few = 0
    dropped_missing_default = 0
    label_counts: list[int] = []
    for row in decisions:
        candidate_set_hash = str(row.get("candidate_set_hash", ""))
        candidates = list(row.get("candidate_actions") or [])
        action_ids = {str(candidate.get("action_id", "")) for candidate in candidates}
        joined_actions = {action_id for action_id in label_map.get(candidate_set_hash, set()) if action_id in action_ids}
        if require_heuristic_default_label:
            heuristic_index = int(row.get("heuristic_default_action_index", -1))
            heuristic_action_id = ""
            if 0 <= heuristic_index < len(candidates):
                heuristic_action_id = str(candidates[heuristic_index].get("action_id", ""))
            if heuristic_action_id and heuristic_action_id not in joined_actions:
                dropped_missing_default += 1
                continue
        if len(joined_actions) < int(min_labels_per_decision):
            dropped_too_few += 1
            continue
        kept_hashes.add(candidate_set_hash)
        label_counts.append(len(joined_actions))
    filtered_decisions = [row for row in decisions if str(row.get("candidate_set_hash", "")) in kept_hashes]
    filtered_labels = [row for row in labels if str(row.get("candidate_set_hash", "")) in kept_hashes]
    summary = {
        "kept_candidate_set_count": int(len(kept_hashes)),
        "dropped_too_few_joined_labels": int(dropped_too_few),
        "dropped_missing_heuristic_default_label": int(dropped_missing_default),
        "min_labels_per_decision": int(min_labels_per_decision),
        "joined_label_count_min": int(min(label_counts) if label_counts else 0),
        "joined_label_count_max": int(max(label_counts) if label_counts else 0),
    }
    return filtered_decisions, filtered_labels, summary


def _filter_oracle_passing_sets(
    labels: list[dict[str, Any]],
    *,
    min_candidates: int,
    min_candidate_sets: int,
    min_passed_candidate_sets: int,
    min_pass_rate: float,
    min_delta_score: float,
    min_delta_confirmed_u220: float,
    min_delta_confirmed_u440: float,
) -> tuple[set[str], dict[str, Any]]:
    report = evaluate_candidate_oracle_upper_bound(
        labels,
        config=CandidateOracleConfig(
            min_candidates=int(min_candidates),
            min_candidate_sets=int(min_candidate_sets),
            min_passed_candidate_sets=int(min_passed_candidate_sets),
            min_pass_rate=float(min_pass_rate),
            min_delta_score=float(min_delta_score),
            min_delta_confirmed_u220=float(min_delta_confirmed_u220),
            min_delta_confirmed_u440=float(min_delta_confirmed_u440),
            require_heuristic_default_label=True,
            require_route_executed=True,
            require_no_safety_fail=True,
            require_no_hidden_leakage=True,
        ),
    )
    passing_hashes = {
        str(item.get("candidate_set_hash", ""))
        for item in list(report.get("results") or [])
        if bool(item.get("passed"))
    }
    return passing_hashes, report


def merge(args: argparse.Namespace) -> dict[str, Any]:
    decision_paths = _resolve_input_files(args.decision_input, DECISION_FILE_NAME)
    label_paths = _resolve_input_files(args.label_input, LABEL_FILE_NAME)

    decisions, decision_summary = _dedupe_decisions(decision_paths)
    labels, label_summary = _dedupe_labels(
        label_paths,
        allow_diagnostic_closed_loop_labels=bool(args.allow_diagnostic_closed_loop_labels),
    )

    decisions, labels, join_summary = _filter_joinable_sets(
        decisions,
        labels,
        min_labels_per_decision=int(args.min_labels_per_decision),
        require_heuristic_default_label=not bool(args.allow_missing_heuristic_default_label),
    )

    oracle_report: dict[str, Any] | None = None
    oracle_filtered_hashes: set[str] | None = None
    if bool(args.filter_oracle_passing_candidate_sets):
        oracle_filtered_hashes, oracle_report = _filter_oracle_passing_sets(
            labels,
            min_candidates=int(args.oracle_min_candidates),
            min_candidate_sets=int(args.oracle_min_candidate_sets),
            min_passed_candidate_sets=int(args.oracle_min_passed_candidate_sets),
            min_pass_rate=float(args.oracle_min_pass_rate),
            min_delta_score=float(args.oracle_min_delta_score),
            min_delta_confirmed_u220=float(args.oracle_min_delta_confirmed_u220),
            min_delta_confirmed_u440=float(args.oracle_min_delta_confirmed_u440),
        )
        decisions = [row for row in decisions if str(row.get("candidate_set_hash", "")) in oracle_filtered_hashes]
        labels = [row for row in labels if str(row.get("candidate_set_hash", "")) in oracle_filtered_hashes]

    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = output_dir / DECISION_FILE_NAME
    labels_path = output_dir / LABEL_FILE_NAME
    _write_jsonl(decisions_path, decisions)
    _write_jsonl(labels_path, labels)

    final_oracle_report: dict[str, Any] | None = None
    if bool(args.oracle_output):
        _, final_oracle_report = _filter_oracle_passing_sets(
            labels,
            min_candidates=int(args.oracle_min_candidates),
            min_candidate_sets=int(args.oracle_min_candidate_sets),
            min_passed_candidate_sets=int(args.oracle_min_passed_candidate_sets),
            min_pass_rate=float(args.oracle_min_pass_rate),
            min_delta_score=float(args.oracle_min_delta_score),
            min_delta_confirmed_u220=float(args.oracle_min_delta_confirmed_u220),
            min_delta_confirmed_u440=float(args.oracle_min_delta_confirmed_u440),
        )
        oracle_output_path = _resolve(args.oracle_output)
        _write_json(oracle_output_path, final_oracle_report)

    label_counts_by_set = Counter(str(row.get("candidate_set_hash", "")) for row in labels)
    decision_hashes = {str(row.get("candidate_set_hash", "")) for row in decisions}
    report = {
        "schema": "md_qd_swarm_t32_live_closed_loop_training_merge_v1",
        "decision_input_files": [str(path) for path in decision_paths],
        "label_input_files": [str(path) for path in label_paths],
        "decision_dedupe": decision_summary,
        "label_dedupe": label_summary,
        "join_filter": join_summary,
        "oracle_filter_enabled": bool(args.filter_oracle_passing_candidate_sets),
        "oracle_filter_kept_candidate_set_count": int(len(oracle_filtered_hashes) if oracle_filtered_hashes is not None else len(decision_hashes)),
        "output_decision_count": int(len(decisions)),
        "output_label_count": int(len(labels)),
        "output_candidate_set_count": int(len(decision_hashes)),
        "output_label_count_by_candidate_set": dict(sorted(label_counts_by_set.items())),
        "output_decisions_jsonl": str(decisions_path),
        "output_labels_jsonl": str(labels_path),
        "claim_boundary": [
            "This merge prepares offline Phase03 training inputs only.",
            "It does not prove actor_on live success or online QD closure.",
            "Oracle-filtered output keeps only candidate sets whose current label evidence still shows learnable headroom.",
        ],
    }
    if oracle_report is not None:
        report["oracle_filter_report"] = oracle_report
    if final_oracle_report is not None:
        report["final_oracle_report"] = final_oracle_report
    _write_json(output_dir / "merge_summary.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-input", action="append", required=True, help="Decision JSONL path or directory root.")
    parser.add_argument("--label-input", action="append", required=True, help="Label JSONL path or directory root.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-labels-per-decision", type=int, default=2)
    parser.add_argument("--allow-missing-heuristic-default-label", action="store_true")
    parser.add_argument(
        "--allow-diagnostic-closed-loop-labels",
        action="store_true",
        help=(
            "Debug only. Keep labels from disabled forced-candidate hash gates or hash-mismatch joins; "
            "formal training merges must leave this unset."
        ),
    )
    parser.add_argument("--filter-oracle-passing-candidate-sets", action="store_true")
    parser.add_argument("--oracle-output", default="")
    parser.add_argument("--oracle-min-candidates", type=int, default=2)
    parser.add_argument("--oracle-min-candidate-sets", type=int, default=1)
    parser.add_argument("--oracle-min-passed-candidate-sets", type=int, default=1)
    parser.add_argument("--oracle-min-pass-rate", type=float, default=0.10)
    parser.add_argument("--oracle-min-delta-score", type=float, default=1.0)
    parser.add_argument("--oracle-min-delta-confirmed-u220", type=float, default=1.0)
    parser.add_argument("--oracle-min-delta-confirmed-u440", type=float, default=1.0)
    return parser


def main() -> int:
    report = merge(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "output_candidate_set_count": report["output_candidate_set_count"],
                "output_decision_count": report["output_decision_count"],
                "output_label_count": report["output_label_count"],
                "oracle_filter_enabled": report["oracle_filter_enabled"],
                "output_decisions_jsonl": report["output_decisions_jsonl"],
                "output_labels_jsonl": report["output_labels_jsonl"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
