"""Patch133 runtime communication telemetry smoke.

This verifies that SAREnv/MARVEL local rollout adapters record communication as
measured trajectory telemetry rather than only as static topology genes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from envs.mission_spec import MissionSpec
from envs.public_adapters.marvel_adapter import evaluate_with_artifacts as evaluate_marvel_with_artifacts
from envs.public_adapters.sarenv_adapter import evaluate_with_artifacts as evaluate_sarenv_with_artifacts
from mdqd.descriptors import extract_descriptor
from mdqd.io import load_structured_config, write_json
from mdqd.metrics import compute_quality


REQUIRED_FIELDS = [
    "communication_measured_runtime_telemetry",
    "communication_runtime_neighbor_count_mean",
    "communication_runtime_neighbor_count_p90",
    "communication_requested_message_count_mean",
    "communication_delivered_message_count_mean",
    "communication_dropped_message_count_mean",
    "communication_delivery_ratio",
    "communication_delay_realized_mean",
    "communication_temporal_entropy",
    "communication_radius_used",
    "communication_top_k_used",
    "communication_gene_profile_load",
]

MEASURED_PATTERNS = (
    "packet",
    "message_count",
    "messages_sent",
    "messages_received",
    "dropped_message",
    "delivered_message",
    "neighbor_count_runtime",
    "runtime_neighbor",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/patch133_runtime_communication_telemetry")
    parser.add_argument("--results-dir", default="results/patch133_runtime_communication_telemetry_smoke")
    parser.add_argument(
        "--mission",
        action="append",
        default=["configs/missions/rescue_search_3d.yaml", "configs/missions/formation_passage_3d.yaml"],
    )
    parser.add_argument("--fidelity", default="F1_short_rollout")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_missions(root: Path, paths: list[str]) -> list[MissionSpec]:
    missions = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        missions.append(MissionSpec.from_dict(load_structured_config(path)))
    return missions


def candidate_values() -> dict[str, dict[str, float]]:
    base = {
        "task_mix_rescue": 0.55,
        "task_mix_formation": 0.45,
        "obstacle_density": 0.25,
        "target_density": 0.30,
        "scout_ratio": 0.28,
        "relay_ratio": 0.18,
        "leader_ratio": 0.18,
        "coverage_weight": 1.05,
        "formation_weight": 0.95,
        "time_penalty": 0.10,
        "success_weight": 1.0,
    }
    low = dict(base)
    low.update({"neighbor_top_k": 1.0, "communication_radius": 4.0, "dropout_rate": 0.45, "message_delay": 0.30})
    default = dict(base)
    default.update({"neighbor_top_k": 4.0, "communication_radius": 12.0, "dropout_rate": 0.10, "message_delay": 0.02})
    high = dict(base)
    high.update({"neighbor_top_k": 5.0, "communication_radius": 25.0, "dropout_rate": 0.0, "message_delay": 0.04})
    return {"low_comm": low, "default_comm": default, "high_comm": high}


def evaluator_map() -> dict[str, Callable[..., tuple[dict[str, float], dict[str, Any]]]]:
    return {
        "sarenv": evaluate_sarenv_with_artifacts,
        "marvel": evaluate_marvel_with_artifacts,
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def field_detection(metrics: dict[str, float]) -> list[str]:
    detected = []
    for field in metrics:
        lowered = field.lower()
        if any(pattern in lowered for pattern in MEASURED_PATTERNS):
            detected.append(field)
    return sorted(detected)


def aggregate_by_label(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["evaluator"]), str(row["candidate_label"])), []).append(row)
    summary = []
    for (evaluator, label), items in sorted(groups.items()):
        metrics = [item["metrics"] for item in items]
        summary.append(
            {
                "evaluator": evaluator,
                "candidate_label": label,
                "record_count": len(items),
                "mean_communication_load": float(np.mean([m.get("communication_load", 0.0) for m in metrics])),
                "mean_gene_profile_load": float(np.mean([m.get("communication_gene_profile_load", 0.0) for m in metrics])),
                "mean_runtime_neighbor_count": float(
                    np.mean([m.get("communication_runtime_neighbor_count_mean", 0.0) for m in metrics])
                ),
                "mean_delivered_message_count": float(
                    np.mean([m.get("communication_delivered_message_count_mean", 0.0) for m in metrics])
                ),
                "mean_requested_message_count": float(
                    np.mean([m.get("communication_requested_message_count_mean", 0.0) for m in metrics])
                ),
                "mean_delivery_ratio": float(np.mean([m.get("communication_delivery_ratio", 0.0) for m in metrics])),
                "mean_delay_realized": float(
                    np.mean([m.get("communication_delay_realized_mean", 0.0) for m in metrics])
                ),
            }
        )
    return summary


def sensitivity_checks(summary: list[dict[str, Any]]) -> dict[str, Any]:
    by_eval: dict[str, dict[str, dict[str, Any]]] = {}
    for row in summary:
        by_eval.setdefault(str(row["evaluator"]), {})[str(row["candidate_label"])] = row
    checks: dict[str, Any] = {}
    for evaluator, rows in sorted(by_eval.items()):
        low = rows.get("low_comm", {})
        high = rows.get("high_comm", {})
        checks[evaluator] = {
            "high_minus_low_delivered_message_count": float(
                high.get("mean_delivered_message_count", 0.0) - low.get("mean_delivered_message_count", 0.0)
            ),
            "high_minus_low_runtime_neighbor_count": float(
                high.get("mean_runtime_neighbor_count", 0.0) - low.get("mean_runtime_neighbor_count", 0.0)
            ),
            "high_minus_low_communication_load": float(
                high.get("mean_communication_load", 0.0) - low.get("mean_communication_load", 0.0)
            ),
            "passes": bool(
                high.get("mean_delivered_message_count", 0.0) > low.get("mean_delivered_message_count", 0.0)
                and high.get("mean_runtime_neighbor_count", 0.0) >= low.get("mean_runtime_neighbor_count", 0.0)
                and high.get("mean_communication_load", 0.0) > low.get("mean_communication_load", 0.0)
            ),
        }
    return checks


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Patch133 Runtime Communication Telemetry",
        "",
        f"- OK: `{report['ok']}`",
        f"- Records: `{report['record_count']}`",
        f"- Required fields present: `{report['required_fields_present']}`",
        f"- Patch132-style measured-field detection: `{report['patch132_style_detection_ok']}`",
        "",
        "## Candidate Sensitivity",
        "",
        "| Evaluator | Delivered delta | Neighbor delta | Load delta | Pass |",
        "|---|---:|---:|---:|---|",
    ]
    for evaluator, row in (report.get("sensitivity_checks") or {}).items():
        lines.append(
            f"| {evaluator} | {float(row.get('high_minus_low_delivered_message_count', 0.0)):.6f} | "
            f"{float(row.get('high_minus_low_runtime_neighbor_count', 0.0)):.6f} | "
            f"{float(row.get('high_minus_low_communication_load', 0.0)):.6f} | `{row.get('passes')}` |"
        )
    lines.extend(["", "## Aggregate Rows", ""])
    lines.append("| Evaluator | Candidate | Runtime load | Gene prior | Neighbor mean | Delivered mean | Delivery ratio |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in report.get("aggregate_by_label", []):
        lines.append(
            f"| {row.get('evaluator')} | {row.get('candidate_label')} | "
            f"{float(row.get('mean_communication_load', 0.0)):.6f} | "
            f"{float(row.get('mean_gene_profile_load', 0.0)):.6f} | "
            f"{float(row.get('mean_runtime_neighbor_count', 0.0)):.6f} | "
            f"{float(row.get('mean_delivered_message_count', 0.0)):.6f} | "
            f"{float(row.get('mean_delivery_ratio', 0.0)):.6f} |"
        )
    lines.extend(
        [
            "",
            "Boundary: Patch133 instruments local SAREnv/MARVEL rollout fallbacks. It does not make the external official evaluators packet-level simulators, and it does not prove that the communication descriptor is now optimal. It closes the prior measurement gap needed before topology-conditioned MARL can be claimed.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    results_dir = root / args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for evaluator_name, evaluator in evaluator_map().items():
        for mission in load_missions(root, args.mission):
            for label, values in candidate_values().items():
                candidate_id = f"patch133_{evaluator_name}_{mission.mission_id}_{label}"
                metrics, artifacts = evaluator(mission, candidate_id, values, fidelity=args.fidelity)
                descriptor = extract_descriptor(metrics)
                quality = compute_quality(metrics)
                rows.append(
                    {
                        "schema": "md_qd_swarm_evaluation_record_v1",
                        "patch": "patch133_runtime_communication_telemetry",
                        "evaluator": evaluator_name,
                        "candidate_label": label,
                        "candidate_id": candidate_id,
                        "generation": 0,
                        "source": "patch133_smoke",
                        "operator_id": None,
                        "values": values,
                        "fidelity": args.fidelity,
                        "metrics": metrics,
                        "per_mission": [
                            {
                                "mission_id": mission.mission_id,
                                "task_type": mission.task_type,
                                "metrics": metrics,
                            }
                        ],
                        "quality": quality,
                        "descriptor": descriptor.to_dict(),
                        "trajectory": artifacts.get("trajectory"),
                        "trajectory_available": bool(artifacts.get("trajectory")),
                    }
                )

    eval_path = results_dir / "evaluations.jsonl"
    write_jsonl(eval_path, rows)

    all_metrics = [row["metrics"] for row in rows]
    missing_by_record = [
        {
            "candidate_id": row["candidate_id"],
            "missing": [field for field in REQUIRED_FIELDS if field not in row["metrics"]],
        }
        for row in rows
    ]
    detected_fields = sorted({field for metrics in all_metrics for field in field_detection(metrics)})
    aggregate = aggregate_by_label(rows)
    sensitivity = sensitivity_checks(aggregate)
    required_fields_present = all(not item["missing"] for item in missing_by_record)
    measured_marker_present = all(float(metrics.get("communication_measured_runtime_telemetry", 0.0)) == 1.0 for metrics in all_metrics)
    patch132_style_detection_ok = bool(detected_fields)
    sensitivity_ok = all(bool(item.get("passes")) for item in sensitivity.values()) if sensitivity else False
    report = {
        "schema": "md_qd_swarm_patch133_runtime_communication_telemetry_v1",
        "ok": bool(required_fields_present and measured_marker_present and patch132_style_detection_ok and sensitivity_ok),
        "fidelity": args.fidelity,
        "record_count": len(rows),
        "evaluation_record_path": str(eval_path),
        "required_fields": REQUIRED_FIELDS,
        "required_fields_present": bool(required_fields_present),
        "missing_by_record": missing_by_record,
        "measured_marker_present": bool(measured_marker_present),
        "patch132_style_detection_ok": bool(patch132_style_detection_ok),
        "detected_measured_fields": detected_fields,
        "aggregate_by_label": aggregate,
        "sensitivity_checks": sensitivity,
        "boundary": (
            "Runtime communication telemetry is measured inside the local continuous rollout adapters. "
            "External official evaluators still need their own instrumentation before packet-level claims."
        ),
    }
    write_json(output_dir / "runtime_communication_telemetry.json", report)
    write_markdown(report, output_dir / "runtime_communication_telemetry.md")
    print(json.dumps({"ok": report["ok"], "output": str(output_dir / "runtime_communication_telemetry.json")}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
