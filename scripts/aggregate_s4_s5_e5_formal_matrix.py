"""Aggregate executed S4/S5 E5 command-matrix batches.

This script does not run IsaacLab and does not unlock paper claims by itself.
It merges `executed_rows.json` files from E5 batch directories against the
frozen E5A command manifest, records missing rows, checks duplicate/conflicting
executions, and optionally re-scores executed live reports with the existing
scene-task telemetry scorer.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for item in (ROOT, SCRIPT_DIR):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))

import analyze_patch281u_task_scoring_adapter as task_scoring  # noqa: E402
import audit_s4_s5_e4s_scene_specific_s5_scoring_permission as e4s_scoring  # noqa: E402


DEFAULT_MANIFEST_DIR = ROOT / "paper_notes" / "s4_s5_e5a_formal_seed_baseline_freeze_20260627"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e5_formal_matrix_aggregate_20260628"
DEFAULT_SCORING_CONFIG = ROOT / "datasets" / "s4_rescue_50x50x8_2026-06-23" / "scoring" / "s4_task_scoring_config.json"

FAILURE_EVIDENCE_ROLES = {"mechanism_ablation", "weak_baseline", "diagnostic_oracle_upper_bound"}
STRICT_LIVE_REQUIRED_ROLES = {"proposed", "strong_reference"}
EPS = 1e-9


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _rel(path: str | Path) -> str:
    try:
        return str(_resolve(path).resolve().relative_to(ROOT))
    except (OSError, ValueError):
        return str(path)


def _read_json(path: str | Path, default: Any) -> Any:
    resolved = _resolve(path)
    if not resolved.is_file():
        return default
    return json.loads(resolved.read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    resolved = _resolve(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _write_text(path: str | Path, text: str) -> None:
    resolved = _resolve(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(text, encoding="utf-8", newline="\n")


def _flatten_csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    resolved = _resolve(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _flatten_csv_value(row.get(field, "")) for field in fields})


def _f(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(sum(finite) / len(finite)) if finite else float("nan")


def _load_manifest_rows(manifest_dir: Path) -> list[dict[str, Any]]:
    rows = _read_json(manifest_dir / "command_manifest.json", [])
    if not isinstance(rows, list):
        raise ValueError(f"command_manifest.json is not a list: {manifest_dir}")
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"manifest row {index} is not an object")
        item = dict(row)
        item["row_index"] = int(item.get("row_index", index))
        out.append(item)
    return out


def _row_signature(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "row_index": int(row.get("row_index", -1)),
        "seed": int(row.get("seed", -1)),
        "scene_key": str(row.get("scene_key", "")),
        "method_id": str(row.get("method_id", "")),
        "role": str(row.get("role", "")),
        "executor_mode": str(row.get("executor_mode", "")),
    }


def _result_fingerprint(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "returncode": row.get("returncode"),
        "live_report_ok": bool(row.get("live_report_ok")),
        "live_report_gate_status": row.get("live_report_gate_status"),
        "live_report_status": row.get("live_report_status"),
        "live_gate_max_xy_error_m": round(_f(row.get("live_gate_max_xy_error_m")), 9),
        "live_gate_max_z_error_m": round(_f(row.get("live_gate_max_z_error_m")), 9),
        "live_gate_min_separation_m": round(_f(row.get("live_gate_min_separation_m")), 9),
    }


def _paths_from_args(args: argparse.Namespace) -> tuple[list[Path], list[dict[str, str]]]:
    paths: list[Path] = []
    for raw in args.batch_dir or []:
        paths.append(_resolve(raw))
    for pattern in args.batch_glob or []:
        glob_pattern = str(_resolve(pattern)) if not Path(pattern).is_absolute() else str(pattern)
        paths.extend(Path(path) for path in sorted(glob.glob(glob_pattern)))
    deduped: list[Path] = []
    skipped: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        if not path.is_dir():
            skipped.append({"path": _rel(path), "reason": "not_a_directory"})
            continue
        if not (path / "executed_rows.json").is_file():
            skipped.append({"path": _rel(path), "reason": "missing_executed_rows_json"})
            continue
        deduped.append(path)
    return deduped, skipped


def _load_executed_rows(batch_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = _read_json(batch_dir / "executed_rows.json", [])
    gate = _read_json(batch_dir / "gate_decision.json", {})
    if not isinstance(rows, list):
        raise ValueError(f"executed_rows.json is not a list: {batch_dir}")
    executed: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or not bool(row.get("executed")):
            continue
        item = dict(row)
        item["source_batch_dir"] = _rel(batch_dir)
        item["source_gate_status"] = gate.get("gate_status")
        item["source_change_id"] = gate.get("change_id")
        executed.append(item)
    return executed, gate if isinstance(gate, dict) else {}


def _execution_row_ok(row: dict[str, Any]) -> bool:
    if int(row.get("returncode", 1)) != 0:
        return False
    if not bool(row.get("live_report_present")):
        return False
    if bool(row.get("live_report_ok")) and row.get("live_report_gate_status") == "pass":
        return True
    if str(row.get("role")) in FAILURE_EVIDENCE_ROLES:
        return row.get("live_report_status") == "live_loop_complete"
    return False


def _strict_live_pass(row: dict[str, Any]) -> bool:
    return (
        int(row.get("returncode", 1)) == 0
        and bool(row.get("live_report_present"))
        and bool(row.get("live_report_ok"))
        and row.get("live_report_gate_status") == "pass"
    )


def _strict_live_required(row: dict[str, Any]) -> bool:
    return str(row.get("role")) in STRICT_LIVE_REQUIRED_ROLES


def _failure_evidence_role(row: dict[str, Any]) -> bool:
    return str(row.get("role")) in FAILURE_EVIDENCE_ROLES


def _task_score_row(
    row: dict[str, Any],
    *,
    scoring: dict[str, Any],
    scoring_config_path: Path,
    manifests: dict[str, Path],
) -> dict[str, Any]:
    report_path = _resolve(str(row.get("report_path") or ""))
    if not report_path.is_file():
        return {"task_scoring_available": False, "task_score_error": f"missing report_path: {_rel(report_path)}"}
    scene_key = str(row.get("scene_key") or "")
    scene = e4s_scoring._scene_semantics(scene_key, manifests)
    try:
        scored = task_scoring._score_report(
            report_path=report_path,
            scoring=scoring,
            scoring_config_path=scoring_config_path,
            scene=scene,
            prefer_manifest_targets=True,
            prefer_manifest_volume=True,
        )
    except Exception as exc:  # noqa: BLE001 - aggregate evidence should record scoring failures.
        return {"task_scoring_available": False, "task_score_error": f"{type(exc).__name__}: {exc}"}
    return {
        "task_scoring_available": True,
        "task_score_error": "",
        "task_quality_score": scored.get("task_quality_score"),
        "task_smoke_pass": scored.get("task_smoke_pass"),
        "target_coverage_rate": scored.get("target_coverage_rate"),
        "target_proximity_score": scored.get("target_proximity_score"),
        "boundary_inside_ratio": scored.get("boundary_inside_ratio"),
        "mean_agent_path_length_m": scored.get("mean_agent_path_length_m"),
        "centroid_displacement_m": scored.get("centroid_displacement_m"),
        "used_manifest_targets": scored.get("used_manifest_targets"),
        "used_manifest_volume": scored.get("used_manifest_volume"),
        "agent_count_consistency_pass": scored.get("agent_count_consistency_pass"),
        "crash_zeroed_task_credit": scored.get("crash_zeroed_task_credit"),
    }


def _summarize_groups(rows: list[dict[str, Any]], key_fields: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in key_fields)
        grouped.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key, group in sorted(grouped.items(), key=lambda item: tuple(str(part) for part in item[0])):
        summary = {field: value for field, value in zip(key_fields, key)}
        live_rows = [row for row in group if str(row.get("role")) != "mechanism_ablation"]
        task_values = [_f(row.get("task_quality_score")) for row in group]
        summary.update(
            {
                "row_count": len(group),
                "execution_ok_count": sum(1 for row in group if _execution_row_ok(row)),
                "strict_live_pass_count": sum(1 for row in group if _strict_live_pass(row)),
                "strict_live_required_failure_count": sum(
                    1 for row in group if _strict_live_required(row) and not _strict_live_pass(row)
                ),
                "failure_evidence_count": sum(
                    1 for row in group if _failure_evidence_role(row) and not _strict_live_pass(row)
                ),
                "weak_baseline_failure_evidence_count": sum(
                    1 for row in group if str(row.get("role")) == "weak_baseline" and not _strict_live_pass(row)
                ),
                "non_ablation_row_count": len(live_rows),
                "non_ablation_strict_live_pass_count": sum(1 for row in live_rows if _strict_live_pass(row)),
                "ablation_failure_evidence_count": sum(
                    1 for row in group if str(row.get("role")) == "mechanism_ablation" and not _strict_live_pass(row)
                ),
                "min_separation_min_m": min((_f(row.get("live_gate_min_separation_m")) for row in group), default=float("nan")),
                "max_xy_error_max_m": max((_f(row.get("live_gate_max_xy_error_m")) for row in group), default=float("nan")),
                "max_z_error_max_m": max((_f(row.get("live_gate_max_z_error_m")) for row in group), default=float("nan")),
                "task_scored_count": sum(1 for row in group if bool(row.get("task_scoring_available"))),
                "task_quality_mean": _mean(task_values),
                "task_quality_min": min((value for value in task_values if math.isfinite(value)), default=float("nan")),
                "task_smoke_pass_count": sum(1 for row in group if bool(row.get("task_smoke_pass"))),
                "target_coverage_mean": _mean([_f(row.get("target_coverage_rate")) for row in group]),
                "boundary_inside_min": min((_f(row.get("boundary_inside_ratio")) for row in group), default=float("nan")),
            }
        )
        out.append(summary)
    return out


def _comparison_summary(method_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    by_method = {str(row.get("method_id")): row for row in method_summaries}
    proposed = by_method.get("proposed_e4x_scene_task_warmstart", {})
    weak = [
        row
        for row in method_summaries
        if str(row.get("method_id")) in {"weak_neutral_hover_no_desc", "weak_random_direction_no_desc"}
    ]
    strong = by_method.get("strong_scene_task_template_reference", {})
    proposed_quality = _f(proposed.get("task_quality_mean"))
    best_weak_quality = max((_f(row.get("task_quality_mean")) for row in weak), default=float("nan"))
    weak_live_valid = [
        row
        for row in weak
        if int(row.get("strict_live_pass_count", 0)) == int(row.get("row_count", -1))
    ]
    best_live_valid_weak_quality = max(
        (_f(row.get("task_quality_mean")) for row in weak_live_valid), default=float("nan")
    )
    strong_quality = _f(strong.get("task_quality_mean"))
    return {
        "proposed_task_quality_mean": proposed.get("task_quality_mean"),
        "best_weak_task_quality_mean": best_weak_quality,
        "best_live_valid_weak_task_quality_mean": best_live_valid_weak_quality,
        "strong_reference_task_quality_mean": strong.get("task_quality_mean"),
        "weak_baseline_methods_with_live_failures": [
            str(row.get("method_id"))
            for row in weak
            if int(row.get("strict_live_pass_count", 0)) < int(row.get("row_count", 0))
        ],
        "proposed_vs_best_weak_task_quality_margin": proposed_quality - best_weak_quality
        if math.isfinite(proposed_quality) and math.isfinite(best_weak_quality)
        else float("nan"),
        "proposed_vs_best_live_valid_weak_task_quality_margin": proposed_quality - best_live_valid_weak_quality
        if math.isfinite(proposed_quality) and math.isfinite(best_live_valid_weak_quality)
        else float("nan"),
        "proposed_vs_strong_reference_task_quality_margin": proposed_quality - strong_quality
        if math.isfinite(proposed_quality) and math.isfinite(strong_quality)
        else float("nan"),
        "proposed_beats_all_weak_on_mean_task_quality": bool(
            weak and math.isfinite(proposed_quality) and all(proposed_quality > _f(row.get("task_quality_mean")) for row in weak)
        ),
        "proposed_beats_all_live_valid_weak_on_mean_task_quality": bool(
            weak_live_valid
            and math.isfinite(proposed_quality)
            and all(proposed_quality > _f(row.get("task_quality_mean")) for row in weak_live_valid)
        ),
        "proposed_beats_strong_reference_on_mean_task_quality": bool(
            strong and math.isfinite(proposed_quality) and proposed_quality > strong_quality
        ),
        "oracle_upper_bound_excluded_from_win_claim": "oracle_scene_task_template" in by_method,
    }


def aggregate(args: argparse.Namespace) -> dict[str, Any]:
    manifest_dir = _resolve(args.manifest_dir)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = _load_manifest_rows(manifest_dir)
    manifest_by_index = {int(row["row_index"]): row for row in manifest_rows}
    expected_indices = set(manifest_by_index)

    batch_dirs, skipped_batch_paths = _paths_from_args(args)
    loaded_batches: list[dict[str, Any]] = []
    merged: dict[int, dict[str, Any]] = {}
    duplicate_rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    manifest_mismatches: list[dict[str, Any]] = []

    for batch_dir in batch_dirs:
        executed_rows, gate = _load_executed_rows(batch_dir)
        loaded_batches.append(
            {
                "batch_dir": _rel(batch_dir),
                "gate_status": gate.get("gate_status"),
                "change_id": gate.get("change_id"),
                "execute_window": gate.get("execute_window"),
                "executed_row_count": len(executed_rows),
            }
        )
        for row in executed_rows:
            row_index = int(row.get("row_index", -1))
            manifest_row = manifest_by_index.get(row_index)
            if manifest_row is None:
                manifest_mismatches.append(
                    {
                        "row_index": row_index,
                        "source_batch_dir": row.get("source_batch_dir"),
                        "reason": "row_index_not_in_manifest",
                    }
                )
                continue
            if _row_signature(row) != _row_signature(manifest_row):
                manifest_mismatches.append(
                    {
                        "row_index": row_index,
                        "source_batch_dir": row.get("source_batch_dir"),
                        "expected": _row_signature(manifest_row),
                        "observed": _row_signature(row),
                    }
                )
                continue
            if row_index in merged:
                duplicate = {
                    "row_index": row_index,
                    "first_batch_dir": merged[row_index].get("source_batch_dir"),
                    "duplicate_batch_dir": row.get("source_batch_dir"),
                    "first_fingerprint": _result_fingerprint(merged[row_index]),
                    "duplicate_fingerprint": _result_fingerprint(row),
                }
                duplicate_rows.append(duplicate)
                if duplicate["first_fingerprint"] != duplicate["duplicate_fingerprint"]:
                    conflicts.append(duplicate)
                continue
            merged[row_index] = row

    scoring = _read_json(args.scoring_config, {})
    manifests = e4s_scoring._scene_manifests()
    merged_rows: list[dict[str, Any]] = []
    for row_index in sorted(merged):
        row = dict(merged[row_index])
        row["execution_ok_for_aggregate"] = _execution_row_ok(row)
        row["strict_live_pass"] = _strict_live_pass(row)
        row["strict_live_required_for_aggregate"] = _strict_live_required(row)
        row["failure_evidence_role"] = _failure_evidence_role(row)
        if bool(args.skip_task_scoring):
            row["task_scoring_available"] = False
            row["task_score_error"] = "skipped_by_cli"
        else:
            row.update(
                _task_score_row(
                    row,
                    scoring=scoring,
                    scoring_config_path=_resolve(args.scoring_config),
                    manifests=manifests,
                )
            )
        merged_rows.append(row)

    missing_indices = sorted(expected_indices - set(merged))
    live_gate_failure_rows = [row for row in merged_rows if not _strict_live_pass(row)]
    strict_live_blockers = [
        row for row in live_gate_failure_rows if _strict_live_required(row) or not _failure_evidence_role(row)
    ]
    proposed_failures = [
        row for row in live_gate_failure_rows if str(row.get("role")) == "proposed"
    ]
    strong_reference_failures = [
        row for row in live_gate_failure_rows if str(row.get("role")) == "strong_reference"
    ]
    weak_baseline_failure_evidence = [
        row for row in live_gate_failure_rows if str(row.get("role")) == "weak_baseline"
    ]
    ablation_failure_evidence = [
        row for row in live_gate_failure_rows if str(row.get("role")) == "mechanism_ablation"
    ]
    oracle_failure_evidence = [
        row for row in live_gate_failure_rows if str(row.get("role")) == "diagnostic_oracle_upper_bound"
    ]
    non_ablation_failures = [
        row for row in merged_rows if str(row.get("role")) != "mechanism_ablation" and not _strict_live_pass(row)
    ]
    execution_blockers = [row for row in merged_rows if not _execution_row_ok(row)]
    task_scoring_errors = [row for row in merged_rows if not bool(row.get("task_scoring_available"))]

    by_method = _summarize_groups(merged_rows, ["method_id", "role"])
    by_scene_method = _summarize_groups(merged_rows, ["scene_key", "method_id", "role"])
    by_seed_method = _summarize_groups(merged_rows, ["seed", "method_id", "role"])
    comparison = _comparison_summary(by_method)

    checks = {
        "manifest_present_and_complete": len(manifest_rows) == int(args.expected_row_count),
        "batch_dirs_present": bool(batch_dirs),
        "at_least_one_executed_row": bool(merged_rows),
        "no_manifest_mismatches": not manifest_mismatches,
        "no_conflicting_duplicate_executions": not conflicts,
        "executed_rows_returncode_zero_or_allowed_failure_evidence": not execution_blockers,
        "strict_required_rows_pass_live_gate": not strict_live_blockers,
        "weak_baseline_failures_recorded_as_evidence": True,
        "task_scoring_attempted_or_explicitly_skipped": bool(args.skip_task_scoring) or not task_scoring_errors,
    }
    formal_matrix_execution_complete = len(merged_rows) == len(manifest_rows) == int(args.expected_row_count)
    full_comparison_candidate = bool(
        formal_matrix_execution_complete
        and checks["strict_required_rows_pass_live_gate"]
        and comparison.get("proposed_beats_all_live_valid_weak_on_mean_task_quality")
    )
    gate_status = "pass" if all(checks.values()) else "blocked"

    gate = {
        "schema": "md_qd_swarm_s4_s5_e5_formal_matrix_aggregate_v1",
        "change_id": "s4_s5_e5_formal_matrix_aggregate_20260628",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gate_status": gate_status,
        "diagnostic_or_prep_only": True,
        "manifest_dir": _rel(manifest_dir),
        "output_dir": _rel(output_dir),
        "batch_dirs": loaded_batches,
        "skipped_batch_paths": skipped_batch_paths,
        "checks": checks,
        "blocking_reasons": [name for name, ok in checks.items() if not ok],
        "expected_row_count": int(args.expected_row_count),
        "manifest_row_count": len(manifest_rows),
        "executed_unique_row_count": len(merged_rows),
        "formal_matrix_execution_complete": formal_matrix_execution_complete,
        "missing_row_count": len(missing_indices),
        "missing_row_indices": missing_indices,
        "duplicate_execution_count": len(duplicate_rows),
        "conflicting_duplicate_execution_count": len(conflicts),
        "manifest_mismatch_count": len(manifest_mismatches),
        "non_ablation_failure_count": len(non_ablation_failures),
        "strict_live_blocker_count": len(strict_live_blockers),
        "proposed_failure_count": len(proposed_failures),
        "strong_reference_failure_count": len(strong_reference_failures),
        "weak_baseline_failure_evidence_count": len(weak_baseline_failure_evidence),
        "ablation_failure_evidence_count": len(ablation_failure_evidence),
        "oracle_failure_evidence_count": len(oracle_failure_evidence),
        "task_scoring_enabled": not bool(args.skip_task_scoring),
        "task_scoring_error_count": len(task_scoring_errors),
        "comparison_summary": comparison,
        "full_comparison_candidate": full_comparison_candidate,
        "paper_scale_e4_e5_permission_pass": False,
        "formal_e4_e5_allowed": False,
        "paper_scale_main_table_allowed": False,
        "claim_boundary": [
            "This aggregate merges executed E5 command rows only.",
            "Partial aggregate pass does not mean formal S4/S5 completion.",
            "Weak-baseline, ablation, and oracle live-gate failures are recorded as evidence rows when the live loop completes.",
            "Proposed and strong-reference rows remain strict-live required for comparison eligibility.",
            "Oracle rows are upper-bound diagnostics and excluded from win claims.",
            "Paper-scale permission remains false until the full 180-row matrix and a separate permission audit pass.",
        ],
        "allowed_next_step": (
            "Continue executing missing E5 rows and rerun this aggregate."
            if missing_indices
            else "Run the formal comparison and paper-scale permission audit; do not infer paper readiness from this aggregate alone."
        ),
    }

    row_fields = [
        "row_index",
        "seed",
        "scene_key",
        "method_id",
        "role",
        "executor_mode",
        "execution_ok_for_aggregate",
        "strict_live_pass",
        "strict_live_required_for_aggregate",
        "failure_evidence_role",
        "live_report_gate_status",
        "live_gate_min_separation_m",
        "live_gate_max_xy_error_m",
        "live_gate_max_z_error_m",
        "task_scoring_available",
        "task_quality_score",
        "task_smoke_pass",
        "target_coverage_rate",
        "boundary_inside_ratio",
        "mean_agent_path_length_m",
        "source_batch_dir",
        "report_path",
        "task_score_error",
    ]
    summary_fields = [
        "method_id",
        "role",
        "scene_key",
        "seed",
        "row_count",
        "execution_ok_count",
        "strict_live_pass_count",
        "strict_live_required_failure_count",
        "failure_evidence_count",
        "weak_baseline_failure_evidence_count",
        "non_ablation_row_count",
        "non_ablation_strict_live_pass_count",
        "ablation_failure_evidence_count",
        "min_separation_min_m",
        "max_xy_error_max_m",
        "max_z_error_max_m",
        "task_scored_count",
        "task_quality_mean",
        "task_quality_min",
        "task_smoke_pass_count",
        "target_coverage_mean",
        "boundary_inside_min",
    ]

    _write_json(output_dir / "gate_decision.json", gate)
    _write_json(output_dir / "merged_executed_rows.json", merged_rows)
    _write_json(output_dir / "duplicate_executions.json", duplicate_rows)
    _write_json(output_dir / "conflicting_duplicate_executions.json", conflicts)
    _write_json(output_dir / "manifest_mismatches.json", manifest_mismatches)
    _write_json(output_dir / "live_gate_failure_rows.json", live_gate_failure_rows)
    _write_json(output_dir / "strict_live_blocker_rows.json", strict_live_blockers)
    _write_json(output_dir / "weak_baseline_failure_evidence_rows.json", weak_baseline_failure_evidence)
    _write_json(output_dir / "method_role_summary.json", by_method)
    _write_json(output_dir / "scene_method_summary.json", by_scene_method)
    _write_json(output_dir / "seed_method_summary.json", by_seed_method)
    _write_csv(output_dir / "aggregate_summary.csv", merged_rows, row_fields)
    _write_csv(output_dir / "method_role_summary.csv", by_method, summary_fields)
    _write_csv(output_dir / "scene_method_summary.csv", by_scene_method, summary_fields)
    _write_csv(output_dir / "seed_method_summary.csv", by_seed_method, summary_fields)
    _write_text(
        output_dir / "README.md",
        "\n".join(
            [
                "# S4/S5 E5 Formal Matrix Aggregate",
                "",
                f"created_at: {gate['created_at']}",
                f"gate_status: {gate_status}",
                f"executed_unique_row_count: {len(merged_rows)} / {len(manifest_rows)}",
                f"formal_matrix_execution_complete: {formal_matrix_execution_complete}",
                f"missing_row_count: {len(missing_indices)}",
                f"strict_live_blocker_count: {len(strict_live_blockers)}",
                f"weak_baseline_failure_evidence_count: {len(weak_baseline_failure_evidence)}",
                f"ablation_failure_evidence_count: {len(ablation_failure_evidence)}",
                f"paper_scale_main_table_allowed: {gate['paper_scale_main_table_allowed']}",
                "",
                "This is an aggregate/prep artifact. Partial pass does not unlock a paper table.",
                "",
            ]
        ),
    )
    return gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--batch-dir", action="append", default=[])
    parser.add_argument("--batch-glob", action="append", default=[])
    parser.add_argument("--expected-row-count", type=int, default=180)
    parser.add_argument("--scoring-config", default=str(DEFAULT_SCORING_CONFIG))
    parser.add_argument("--skip-task-scoring", action="store_true")
    return parser.parse_args()


def main() -> None:
    gate = aggregate(parse_args())
    print(
        json.dumps(
            {
                "gate_status": gate.get("gate_status"),
                "executed_unique_row_count": gate.get("executed_unique_row_count"),
                "missing_row_count": gate.get("missing_row_count"),
                "formal_matrix_execution_complete": gate.get("formal_matrix_execution_complete"),
                "output_dir": str(_resolve(str(gate.get("output_dir", "")))),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
