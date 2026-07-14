"""Train a tiny MARVEL A7 cost/feasibility predictor diagnostic.

This is source-level and deliberately conservative.  It consumes the A7 budget
calibration audit, trains only on the original train-map z sweep, and evaluates
on holdout-source z sweep rows.  Passing this diagnostic still does not pass
MARVEL P0 or authorize b80/b120/b160.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a7_cost_feasibility_predictor_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return out if math.isfinite(out) else float(default)


def _load_a7_rows(audit_path: Path) -> list[dict[str, Any]]:
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for source in report.get("sources", []):
        cost_fields = source.get("a7_cost_feasibility_fields")
        if not isinstance(cost_fields, dict) or not cost_fields.get("row_count"):
            continue
        maps = source.get("maps") if isinstance(source.get("maps"), list) else []
        map_mean = sum(_num(value) for value in maps) / max(1, len(maps))
        split = str(source.get("split", ""))
        features = [
            1.0,
            _num(source.get("z_budget")),
            _num(source.get("residual_alpha")),
            _num(source.get("blend_alpha")),
            _num(source.get("snd_desired")),
            _num(source.get("kl_residual_official")),
            _num(source.get("mean_abs_valid_residual")),
            _num(source.get("final_official_kl")),
            _num(source.get("final_residual_l2")),
            _num(source.get("invalid_action_probability_mass")),
            map_mean / 100.0,
            1.0 if split == "holdout_source" else 0.0,
        ]
        rows.append(
            {
                "source_id": str(source.get("source_id")),
                "split": split,
                "z_budget": _num(source.get("z_budget")),
                "features": features,
                "cost_label": _num(source.get("predicted_cumulative_cost_proxy")),
                "feasible_label": 1.0 if source.get("feasible_under_z_budget") else 0.0,
                "budget_feasibility_margin": _num(source.get("budget_feasibility_margin")),
            }
        )
    return rows


def _standardize(train_x: list[list[float]], val_x: list[list[float]]) -> tuple[list[list[float]], list[list[float]], dict[str, list[float]]]:
    if not train_x:
        return train_x, val_x, {"mean": [], "std": []}
    width = len(train_x[0])
    mean = [sum(row[j] for row in train_x) / len(train_x) for j in range(width)]
    std: list[float] = []
    for j in range(width):
        var = sum((row[j] - mean[j]) ** 2 for row in train_x) / max(1, len(train_x))
        std.append(math.sqrt(var) if var > 1.0e-12 else 1.0)
    # Keep the explicit bias term unchanged.
    mean[0] = 0.0
    std[0] = 1.0

    def transform(rows: list[list[float]]) -> list[list[float]]:
        return [[(row[j] - mean[j]) / std[j] for j in range(width)] for row in rows]

    return transform(train_x), transform(val_x), {"mean": mean, "std": std}


def _fit_ridge(train_x: list[list[float]], train_y: list[float], ridge: float) -> list[float]:
    import numpy as np

    x = np.asarray(train_x, dtype=float)
    y = np.asarray(train_y, dtype=float)
    reg = float(ridge) * np.eye(x.shape[1])
    reg[0, 0] = 0.0
    weights = np.linalg.solve(x.T @ x + reg, x.T @ y)
    return [float(value) for value in weights.tolist()]


def _predict(rows: list[list[float]], weights: list[float]) -> list[float]:
    return [float(sum(a * b for a, b in zip(row, weights))) for row in rows]


def _regression_metrics(pred: list[float], target: list[float]) -> dict[str, float]:
    if not pred:
        return {"mae": 0.0, "rmse": 0.0, "max_abs_error": 0.0}
    errors = [float(p - y) for p, y in zip(pred, target)]
    abs_errors = [abs(value) for value in errors]
    return {
        "mae": float(sum(abs_errors) / len(abs_errors)),
        "rmse": float(math.sqrt(sum(value * value for value in errors) / len(errors))),
        "max_abs_error": float(max(abs_errors)),
    }


def _classification_metrics(pred: list[float], target: list[float]) -> dict[str, float]:
    if not pred:
        return {"accuracy": 0.0, "balanced_accuracy": 0.0, "precision": 0.0, "recall": 0.0}
    tp = sum(1 for p, y in zip(pred, target) if p >= 0.5 and y >= 0.5)
    tn = sum(1 for p, y in zip(pred, target) if p < 0.5 and y < 0.5)
    fp = sum(1 for p, y in zip(pred, target) if p >= 0.5 and y < 0.5)
    fn = sum(1 for p, y in zip(pred, target) if p < 0.5 and y >= 0.5)
    positives = tp + fn
    negatives = tn + fp
    tpr = tp / max(1, positives)
    tnr = tn / max(1, negatives)
    precision = tp / max(1, tp + fp)
    return {
        "accuracy": float((tp + tn) / max(1, len(pred))),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "precision": float(precision),
        "recall": float(tpr),
        "predicted_positive_rate": float(sum(1 for p in pred if p >= 0.5) / max(1, len(pred))),
        "positive_rate": float(sum(1 for y in target if y >= 0.5) / max(1, len(target))),
    }


def build_report(audit_path: Path, ridge: float) -> dict[str, Any]:
    rows = _load_a7_rows(audit_path)
    train_rows = [row for row in rows if row["split"] == "train"]
    val_rows = [row for row in rows if row["split"] != "train"]
    if len(train_rows) < 3 or len(val_rows) < 3:
        return {
            "schema": SCHEMA,
            "audit_path": str(audit_path),
            "decision": "a7_cost_predictor_not_ready",
            "ready_for_cost_predictor_claim": False,
            "ready_for_a7_critic_training": False,
            "ready_for_official_scaleup": False,
            "reason": "insufficient_train_or_holdout_rows",
            "row_count": len(rows),
        }

    train_x_raw = [row["features"] for row in train_rows]
    val_x_raw = [row["features"] for row in val_rows]
    train_x, val_x, scaler = _standardize(train_x_raw, val_x_raw)
    train_y = [row["cost_label"] for row in train_rows]
    val_y = [row["cost_label"] for row in val_rows]
    weights = _fit_ridge(train_x, train_y, ridge)
    train_pred = [max(0.0, min(1.0, value)) for value in _predict(train_x, weights)]
    val_pred = [max(0.0, min(1.0, value)) for value in _predict(val_x, weights)]

    train_feas_pred = [1.0 if pred <= row["z_budget"] else 0.0 for pred, row in zip(train_pred, train_rows)]
    val_feas_pred = [1.0 if pred <= row["z_budget"] else 0.0 for pred, row in zip(val_pred, val_rows)]
    train_feas_y = [row["feasible_label"] for row in train_rows]
    val_feas_y = [row["feasible_label"] for row in val_rows]

    val_cost = _regression_metrics(val_pred, val_y)
    val_feas = _classification_metrics(val_feas_pred, val_feas_y)
    ready_for_cost_predictor_claim = bool(
        val_cost["mae"] <= 0.15
        and val_feas["balanced_accuracy"] >= 0.65
        and len(set(val_feas_y)) >= 2
    )
    return {
        "schema": SCHEMA,
        "audit_path": str(audit_path),
        "decision": (
            "a7_cost_predictor_holdout_passed"
            if ready_for_cost_predictor_claim
            else "a7_cost_predictor_source_shift_failed"
        ),
        "ridge": float(ridge),
        "train_row_count": len(train_rows),
        "val_row_count": len(val_rows),
        "feature_names": [
            "bias",
            "z_budget",
            "residual_alpha",
            "blend_alpha",
            "snd_desired",
            "kl_residual_official",
            "mean_abs_valid_residual",
            "final_official_kl",
            "final_residual_l2",
            "invalid_action_probability_mass",
            "map_mean_norm",
            "is_holdout_source",
        ],
        "weights": weights,
        "scaler": scaler,
        "train_cost": _regression_metrics(train_pred, train_y),
        "val_cost": val_cost,
        "train_feasibility": _classification_metrics(train_feas_pred, train_feas_y),
        "val_feasibility": val_feas,
        "ready_for_cost_predictor_claim": ready_for_cost_predictor_claim,
        "ready_for_a7_critic_training": False,
        "ready_for_budget_claim": False,
        "ready_for_official_scaleup": False,
        "rows": [
            {
                "source_id": row["source_id"],
                "split": row["split"],
                "z_budget": row["z_budget"],
                "cost_label": row["cost_label"],
                "cost_pred": pred,
                "feasible_label": row["feasible_label"],
                "feasible_pred": feas_pred,
            }
            for row, pred, feas_pred in zip(train_rows + val_rows, train_pred + val_pred, train_feas_pred + val_feas_pred)
        ],
        "boundary": (
            "A7 source-level predictor diagnostic only. It cannot pass MARVEL P0, "
            "cannot justify b80/b120/b160, and cannot replace official TestWorker gates."
        ),
    }


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_a7_cost_feasibility_predictor.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# MARVEL A7 Cost Feasibility Predictor",
        "",
        f"Decision: `{report['decision']}`",
        f"Ready for cost predictor claim: `{report['ready_for_cost_predictor_claim']}`",
        f"Ready for A7 critic training: `{report['ready_for_a7_critic_training']}`",
        f"Ready for budget claim: `{report['ready_for_budget_claim']}`",
        f"Ready for official scale-up: `{report['ready_for_official_scaleup']}`",
        "",
        "## Metrics",
        "",
        "```text",
        f"train_row_count = {report.get('train_row_count')}",
        f"val_row_count = {report.get('val_row_count')}",
        f"train_cost = {report.get('train_cost')}",
        f"val_cost = {report.get('val_cost')}",
        f"train_feasibility = {report.get('train_feasibility')}",
        f"val_feasibility = {report.get('val_feasibility')}",
        "```",
        "",
        "## Rows",
        "",
        "| Source | Split | z | Cost label | Cost pred | Feasible label | Feasible pred |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("rows", []):
        lines.append(
            f"| {row['source_id']} | {row['split']} | {row['z_budget']} | "
            f"{row['cost_label']} | {row['cost_pred']} | {row['feasible_label']} | {row['feasible_pred']} |"
        )
    lines.extend(["", "## Boundary", "", "```text", str(report.get("boundary", "")), "```", ""])
    (output_dir / "marvel_a7_cost_feasibility_predictor.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--audit",
        default="paper_notes/abc_exec_20260626_A7_budget_calibration_after_A5/marvel_a7_budget_calibration_audit.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_A7_cost_predictor_after_A5")
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    args = parser.parse_args()

    report = build_report(_resolve(args.audit), ridge=float(args.ridge))
    output_dir = _resolve(args.output_dir)
    write_outputs(report, output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "ready_for_cost_predictor_claim": report["ready_for_cost_predictor_claim"],
                "ready_for_a7_critic_training": report["ready_for_a7_critic_training"],
                "ready_for_official_scaleup": report["ready_for_official_scaleup"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
