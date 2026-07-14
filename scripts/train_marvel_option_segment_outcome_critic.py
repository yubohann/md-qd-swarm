"""Train and audit an offline MARVEL option-segment outcome critic."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_outcome_critic import (
    FROZEN_DESCRIPTOR_AXES,
    evaluate_outcome_selection,
    feature_names_from_rows,
    fit_ridge_outcome_model,
    matrix_from_rows,
    predict_descriptor_delta,
    split_rows_by_map,
)


DEFAULT_DATASET = (
    "paper_notes/marvel_opq_20260627_option_segment_outcome_dataset_v0/"
    "marvel_option_segment_outcome_dataset.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", default=DEFAULT_DATASET)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_outcome_critic_v0",
    )
    parser.add_argument("--train-map-max", type=int, default=5)
    parser.add_argument("--ridge-lambda", type=float, default=10.0)
    parser.add_argument("--min-oracle-score", type=float, default=0.005)
    parser.add_argument("--min-actionable-hit-rate", type=float, default=0.5)
    parser.add_argument("--min-nonactionable-nonharm-rate", type=float, default=1.0)
    parser.add_argument("--prediction-margin-threshold", type=float, default=0.0)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("rows")
    if not isinstance(rows, Sequence):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _mse_by_axis(rows: Sequence[Mapping[str, Any]], predictions) -> dict[str, float]:
    _x, y_true = matrix_from_rows(rows, [str(name) for name in rows[0]["features"].keys()])
    # Rebuild y only with the helper's label convention; predictions already use
    # the trained model feature order, so this function only compares labels.
    del _x
    return {
        axis: float(((predictions[:, index] - y_true[:, index]) ** 2).mean())
        for index, axis in enumerate(FROZEN_DESCRIPTOR_AXES)
    }


def _label_matrix(rows: Sequence[Mapping[str, Any]]):
    import numpy as np

    values = []
    for row in rows:
        label = row.get("descriptor_delta")
        if not isinstance(label, Mapping):
            label = {}
        values.append([float(label.get(axis, 0.0)) for axis in FROZEN_DESCRIPTOR_AXES])
    return np.asarray(values, dtype=float)


def _prediction_metrics(rows: Sequence[Mapping[str, Any]], predictions) -> dict[str, Any]:
    y_true = _label_matrix(rows)
    return {
        "rows": len(rows),
        "mse_by_axis": {
            axis: float(((predictions[:, index] - y_true[:, index]) ** 2).mean())
            for index, axis in enumerate(FROZEN_DESCRIPTOR_AXES)
        },
        "mae_by_axis": {
            axis: float(abs(predictions[:, index] - y_true[:, index]).mean())
            for index, axis in enumerate(FROZEN_DESCRIPTOR_AXES)
        },
    }


def _target_pass(summary: Mapping[str, Any], args: argparse.Namespace) -> bool:
    if int(summary.get("actionable_groups", 0)) > 0:
        if float(summary.get("actionable_hit_rate", 0.0)) < float(args.min_actionable_hit_rate):
            return False
    if int(summary.get("nonactionable_groups", 0)) > 0:
        if float(summary.get("nonactionable_nonharm_rate", 0.0)) < float(args.min_nonactionable_nonharm_rate):
            return False
    return True


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Outcome Critic",
        "",
        "```text",
        "training_started = true",
        "trained_component = offline_schedule_outcome_critic",
        "official_policy_trained = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Outcome critic pass: `{report.get('outcome_critic_pass')}`",
        "",
        "## Prediction Metrics",
        "",
        "| Split | Rows | Comm MSE | Final-overlap MSE | Revisit MSE |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val"):
        metrics = report.get(f"{split}_prediction_metrics") or {}
        mse = metrics.get("mse_by_axis") or {}
        lines.append(
            "| `{}` | {} | {:.6f} | {:.6f} | {:.6f} |".format(
                split,
                metrics.get("rows", 0),
                float(mse.get("communication_density", 0.0)),
                float(mse.get("final_overlap_ratio", 0.0)),
                float(mse.get("revisit_overlap_ratio", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Heldout Selection",
            "",
            "| Target | Groups | Actionable | Hit rate | Non-actionable | Nonharm rate | Mean oracle ratio | Pass |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in (report.get("val_selection") or {}).get("target_summaries", []):
        lines.append(
            "| `{}` | {} | {} | {:.4f} | {} | {:.4f} | {:.4f} | `{}` |".format(
                row.get("probe_name"),
                row.get("groups"),
                row.get("actionable_groups"),
                float(row.get("actionable_hit_rate", 0.0)),
                row.get("nonactionable_groups"),
                float(row.get("nonactionable_nonharm_rate", 0.0)),
                float(row.get("mean_oracle_ratio", 0.0)),
                row.get("pass"),
            )
        )
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    dataset = _read(args.dataset_json)
    dataset_pass = bool(dataset.get("outcome_dataset_pass")) or bool(dataset.get("presegment_outcome_dataset_pass"))
    if not dataset_pass:
        raise SystemExit("Outcome dataset has not passed.")
    rows = _rows(dataset)
    train_rows, val_rows = split_rows_by_map(rows, int(args.train_map_max))
    if not train_rows or not val_rows:
        raise SystemExit("Outcome train/val split is empty.")
    feature_names = feature_names_from_rows(train_rows)
    model = fit_ridge_outcome_model(
        train_rows,
        feature_names=feature_names,
        ridge_lambda=float(args.ridge_lambda),
    )
    train_pred = predict_descriptor_delta(model, train_rows)
    val_pred = predict_descriptor_delta(model, val_rows)
    train_selection = evaluate_outcome_selection(
        train_rows,
        train_pred,
        min_oracle_score=float(args.min_oracle_score),
        prediction_margin_threshold=float(args.prediction_margin_threshold),
    )
    val_selection = evaluate_outcome_selection(
        val_rows,
        val_pred,
        min_oracle_score=float(args.min_oracle_score),
        prediction_margin_threshold=float(args.prediction_margin_threshold),
    )
    for selection in (train_selection, val_selection):
        for summary in selection["target_summaries"]:
            summary["pass"] = _target_pass(summary, args)
    val_target_pass = all(bool(row["pass"]) for row in val_selection["target_summaries"])
    outcome_critic_pass = bool(val_target_pass)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "schedule_outcome_critic_ridge.json"
    model_path.write_text(json.dumps(model, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_outcome_critic_v0",
        "purpose": "offline_leave_map_out_schedule_outcome_critic",
        "training_started": True,
        "official_policy_trained": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "dataset_json": str(_resolve(args.dataset_json)),
        "model_path": str(model_path),
        "feature_count": len(feature_names),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_prediction_metrics": _prediction_metrics(train_rows, train_pred),
        "val_prediction_metrics": _prediction_metrics(val_rows, val_pred),
        "train_selection": train_selection,
        "val_selection": val_selection,
        "outcome_critic_pass": outcome_critic_pass,
        "tiny_official_outcome_critic_smoke_allowed": outcome_critic_pass,
        "weak_gate_allowed": False,
        "decision": (
            "Offline outcome critic passes leave-map-out selection; next legal step is a tiny official outcome-critic interface smoke."
            if outcome_critic_pass
            else "Offline outcome critic failed leave-map-out selection; do not run official outcome-critic smoke."
        ),
    }
    (output_dir / "marvel_option_segment_outcome_critic.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_outcome_critic.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "outcome_critic_pass": outcome_critic_pass,
                "val_targets": val_selection["target_summaries"],
            },
            indent=2,
        )
    )
    if bool(args.strict) and not outcome_critic_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
