"""Calibrate A10c matched-intervention consequence labels.

This script reads A10c matched-intervention outputs and evaluates whether simple
intervention-level features can predict official metric degradation under
leave-one-map-out validation.

Boundary: this is an offline diagnostic for A10.  It does not emit an online
guard and does not authorize A11/A12 scale-up.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import read_jsonl, write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10c_intervention_risk_calibration_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _policy_from_transition(row: dict[str, Any]) -> str:
    route = str(row.get("route", ""))
    if route.startswith("A10c_safe_set_rank_"):
        suffix = route.rsplit("_", 1)[-1]
        return f"safe_set_rank_{suffix}"
    if route == "A11_direct_projection_policy":
        return "a11c_support_aware"
    policy_id = str(row.get("policy_id", ""))
    if "safe_set_rank_" in policy_id:
        suffix = policy_id.split("safe_set_rank_", 1)[1].split("_", 1)[0]
        return f"safe_set_rank_{suffix}"
    if "a11c" in policy_id:
        return "a11c_support_aware"
    return route or policy_id or "unknown"


def _policy_rank(policy: str) -> float:
    if policy == "a11c_support_aware":
        return 1.5
    if policy.startswith("safe_set_rank_"):
        try:
            return float(policy.rsplit("_", 1)[-1])
        except ValueError:
            return 5.0
    return 5.0


def _transition_features(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    changed: list[float] = []
    safe_sizes: list[float] = []
    official_gaps: list[float] = []
    rel_logps: list[float] = []
    projection_distances: list[float] = []
    proposal_projected: list[float] = []
    proposal_in_safe: list[float] = []
    support_distance_delta: list[float] = []
    for row in rows:
        a11 = row.get("a11_projection_contract") if isinstance(row.get("a11_projection_contract"), dict) else {}
        action = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
        changed.append(1.0 if (row.get("changed_vs_official") or a11.get("changed_vs_official")) else 0.0)
        safe_sizes.append(_float(row.get("safe_set_size"), len(a11.get("official_safe_set_indices", [])) if isinstance(a11.get("official_safe_set_indices"), list) else 0.0))
        official_gaps.append(_float(row.get("official_gap"), _float(a11.get("official_topk_gap"))))
        rel_logps.append(_float(row.get("executed_rel_logp_vs_official"), _float(row.get("executed_rel_logp"), 0.0)))
        projection_distances.append(_float(a11.get("executed_semantic_distance_from_proposal"), _float(a11.get("projection_semantic_distance"))))
        proposal_projected.append(1.0 if a11.get("executed_differs_from_proposal") or a11.get("projected_from_proposal") else 0.0)
        proposal_in_safe.append(1.0 if a11.get("proposal_in_safe_set") else 0.0)
        support = a11.get("support_aware_proposer") if isinstance(a11.get("support_aware_proposer"), dict) else {}
        support_distance_delta.append(_float(support.get("semantic_distance_delta_vs_legacy")))
        if not changed[-1] and action.get("executed_action_index") is not None and action.get("official_action_index") is not None:
            changed[-1] = 1.0 if int(action["executed_action_index"]) != int(action["official_action_index"]) else 0.0
    return {
        "transition_count": float(len(rows)),
        "changed_rate": _mean(changed),
        "mean_safe_set_size": _mean(safe_sizes),
        "mean_official_gap": _mean(official_gaps),
        "mean_executed_rel_logp": _mean(rel_logps),
        "mean_projection_distance": _mean(projection_distances),
        "proposal_projected_rate": _mean(proposal_projected),
        "proposal_in_safe_rate": _mean(proposal_in_safe),
        "mean_support_distance_delta": _mean(support_distance_delta),
    }


def _load_rows(run_dirs: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        payload = _read_json(run_dir / "marvel_a10c_matched_intervention_labels.json")
        transitions = read_jsonl(run_dir / "marvel_a10c_matched_intervention_transitions.jsonl")
        grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
        for row in transitions:
            key = (_policy_from_transition(row), int(row.get("map_index", -1)), int(row.get("seed", -1)))
            grouped.setdefault(key, []).append(row)
        for report in payload.get("candidate_reports", []):
            if not isinstance(report, dict):
                continue
            candidate_id = str(report.get("candidate_id", ""))
            descriptor = report.get("descriptor_prime", [])
            for item in report.get("paired_deltas", []):
                if not isinstance(item, dict):
                    continue
                policy = str(item.get("policy", ""))
                map_index = int(item.get("map_index", -1))
                seed = int(item.get("seed", -1))
                features = _transition_features(grouped.get((policy, map_index, seed), []))
                rank = _policy_rank(policy)
                row = {
                    "run_dir": str(run_dir),
                    "candidate_id": candidate_id,
                    "policy": policy,
                    "map_index": map_index,
                    "seed": seed,
                    "map_file": item.get("map_file"),
                    "rank": rank,
                    "is_a11c": 1.0 if policy == "a11c_support_aware" else 0.0,
                    "is_safe_rank": 1.0 if policy.startswith("safe_set_rank_") else 0.0,
                    "quality_delta": _float(item.get("quality_delta")),
                    "explored_rate_delta": _float(item.get("explored_rate_delta")),
                    "overlap_ratio_delta": _float(item.get("overlap_ratio_delta")),
                    "travel_dist_delta": _float(item.get("travel_dist_delta")),
                    "failure_label": int(item.get("failure_label", 0)),
                    "descriptor_compactness": _float(descriptor[0] if isinstance(descriptor, list) and len(descriptor) > 0 else 0.0),
                    "descriptor_dispersion": _float(descriptor[1] if isinstance(descriptor, list) and len(descriptor) > 1 else 0.0),
                    "descriptor_communication": _float(descriptor[2] if isinstance(descriptor, list) and len(descriptor) > 2 else 0.0),
                    "descriptor_aggressiveness": _float(descriptor[3] if isinstance(descriptor, list) and len(descriptor) > 3 else 0.0),
                    **features,
                }
                row["risk_rank"] = row["rank"]
                row["risk_logp"] = max(0.0, -_float(row.get("mean_executed_rel_logp"))) + 0.15 * row["rank"]
                row["risk_support"] = (
                    0.35 * row["rank"]
                    + 0.35 * _float(row.get("changed_rate"))
                    + 0.20 * max(0.0, -_float(row.get("mean_executed_rel_logp")))
                    + 0.10 * _float(row.get("mean_projection_distance"))
                )
                row["risk_projection"] = (
                    _float(row.get("proposal_projected_rate"))
                    + 0.5 * _float(row.get("mean_projection_distance"))
                    + 0.2 * _float(row.get("changed_rate"))
                    + 0.1 * row["rank"]
                )
                rows.append(row)
    return rows


def _metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float]:
    preds = [int(score >= threshold) for score in scores]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2.0 * precision * recall / max(1.0e-9, precision + recall)
    fallback = (tp + fp) / max(1, len(labels))
    return {
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fallback_rate": float(fallback),
        "accuracy": float((tp + tn) / max(1, len(labels))),
    }


def _thresholds(scores: list[float]) -> list[float]:
    vals = sorted({float(score) for score in scores if math.isfinite(float(score))})
    if not vals:
        return [0.0]
    mids = [vals[0] - 1.0e-6]
    mids.extend((a + b) * 0.5 for a, b in zip(vals, vals[1:]))
    mids.append(vals[-1] + 1.0e-6)
    return mids


def _choose_threshold(rows: list[dict[str, Any]], score_key: str, max_fallback: float) -> tuple[float, dict[str, float]]:
    labels = [int(row["failure_label"]) for row in rows]
    scores = [_float(row.get(score_key)) for row in rows]
    best_t = 0.0
    best_m = _metrics(labels, scores, best_t)
    best_score = -1.0e9
    for threshold in _thresholds(scores):
        metric = _metrics(labels, scores, threshold)
        if metric["fallback_rate"] > float(max_fallback):
            continue
        score = 3.0 * metric["recall"] + metric["precision"] + 0.25 * metric["f1"] - 0.15 * metric["fallback_rate"]
        if score > best_score:
            best_score = score
            best_t = threshold
            best_m = metric
    return best_t, best_m


def _calibrate(rows: list[dict[str, Any]], score_keys: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    folds: list[dict[str, Any]] = []
    maps = sorted({int(row["map_index"]) for row in rows})
    for score_key in score_keys:
        for heldout in maps:
            train = [row for row in rows if int(row["map_index"]) != heldout]
            test = [row for row in rows if int(row["map_index"]) == heldout]
            if not train or not test or len({int(row["failure_label"]) for row in train}) < 2:
                folds.append({"score_key": score_key, "heldout_map": heldout, "skipped": True, "reason": "insufficient train labels"})
                continue
            threshold, train_metric = _choose_threshold(train, score_key, float(args.max_train_fallback_rate))
            labels = [int(row["failure_label"]) for row in test]
            scores = [_float(row.get(score_key)) for row in test]
            test_metric = _metrics(labels, scores, threshold)
            folds.append(
                {
                    "score_key": score_key,
                    "heldout_map": heldout,
                    "skipped": False,
                    "threshold": float(threshold),
                    "train_count": len(train),
                    "test_count": len(test),
                    "train_failures": sum(int(row["failure_label"]) for row in train),
                    "test_failures": sum(int(row["failure_label"]) for row in test),
                    "train_metrics": train_metric,
                    "test_metrics": test_metric,
                    "test_predictions": [
                        {
                            **row,
                            "risk_score": _float(row.get(score_key)),
                            "prediction": int(_float(row.get(score_key)) >= threshold),
                        }
                        for row in test
                    ],
                }
            )
    return folds


def _score_summary(folds: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for score_key in sorted({str(fold.get("score_key")) for fold in folds}):
        active = [fold for fold in folds if str(fold.get("score_key")) == score_key and not fold.get("skipped")]
        metrics = [fold.get("test_metrics") or {} for fold in active]
        positive_metrics = [
            fold.get("test_metrics") or {}
            for fold in active
            if int(fold.get("test_failures", 0)) > 0
        ]
        zero_failure_metrics = [
            fold.get("test_metrics") or {}
            for fold in active
            if int(fold.get("test_failures", 0)) == 0
        ]
        out.append(
            {
                "score_key": score_key,
                "fold_count": len(active),
                "positive_fold_count": len(positive_metrics),
                "zero_failure_fold_count": len(zero_failure_metrics),
                "min_precision": min((_float(m.get("precision")) for m in metrics), default=0.0),
                "min_recall": min((_float(m.get("recall")) for m in metrics), default=0.0),
                "positive_min_recall": min((_float(m.get("recall")) for m in positive_metrics), default=0.0),
                "positive_mean_recall": _mean([_float(m.get("recall")) for m in positive_metrics]),
                "zero_failure_max_fallback_rate": max((_float(m.get("fallback_rate")) for m in zero_failure_metrics), default=0.0),
                "mean_f1": _mean([_float(m.get("f1")) for m in metrics]),
                "max_fallback_rate": max((_float(m.get("fallback_rate")) for m in metrics), default=0.0),
            }
        )
    return out


def _summary(rows: list[dict[str, Any]], folds: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    score_summaries = _score_summary(folds)
    best = max(score_summaries, key=lambda row: (row["positive_min_recall"], row["min_precision"], row["mean_f1"]), default={})
    enough_data = (
        len(rows) >= int(args.min_labels_for_gate)
        and len({int(row["map_index"]) for row in rows}) >= int(args.min_maps_for_gate)
        and sum(int(row["failure_label"]) for row in rows) >= int(args.min_failures_for_gate)
    )
    deployable = bool(
        enough_data
        and best
        and _float(best.get("min_precision")) >= float(args.min_lomo_precision)
        and _float(best.get("positive_min_recall")) >= float(args.min_lomo_recall)
        and _float(best.get("max_fallback_rate")) <= float(args.max_lomo_fallback_rate)
        and _float(best.get("zero_failure_max_fallback_rate")) <= float(args.max_zero_failure_fallback_rate)
    )
    return {
        "label_count": len(rows),
        "map_count": len({int(row["map_index"]) for row in rows}),
        "failure_count": sum(int(row["failure_label"]) for row in rows),
        "policy_count": len({str(row["policy"]) for row in rows}),
        "enough_data_for_gate": bool(enough_data),
        "best_score_summary": best,
        "score_summaries": score_summaries,
        "qualified_for_guarded_rerun": False,
        "online_gate_authorized": False,
        "decision": "a10c_intervention_risk_calibrated_diagnostic_only" if deployable else "a10c_intervention_risk_not_deployable",
        "required": {
            "min_labels_for_gate": int(args.min_labels_for_gate),
            "min_maps_for_gate": int(args.min_maps_for_gate),
            "min_failures_for_gate": int(args.min_failures_for_gate),
            "min_lomo_precision": float(args.min_lomo_precision),
            "min_lomo_recall": float(args.min_lomo_recall),
            "max_lomo_fallback_rate": float(args.max_lomo_fallback_rate),
            "max_zero_failure_fallback_rate": float(args.max_zero_failure_fallback_rate),
        },
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = sorted({key for row in rows for key in row.keys() if not isinstance(row.get(key), (dict, list))})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in keys})


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    s = payload["summary"]
    lines = [
        "# MARVEL A10c Intervention-Risk Calibration",
        "",
        f"Schema: `{payload['schema']}`",
        f"Labels: `{s['label_count']}`",
        f"Maps: `{s['map_count']}`",
        f"Failures: `{s['failure_count']}`",
        f"Decision: `{s['decision']}`",
        f"Qualified for guarded rerun: `{s['qualified_for_guarded_rerun']}`",
        f"Online gate authorized: `{s['online_gate_authorized']}`",
        "",
        "## Boundary",
        "",
        "This is an offline A10c diagnostic. It does not deploy a guard, authorize A12, or authorize b80/b120/b160.",
        "",
        "## Score Summary",
        "",
        "| Score | Folds | Pos folds | Min precision | Pos min recall | Zero-fail max fallback | Mean F1 | Max fallback |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in s.get("score_summaries", []):
        lines.append(
            "| {score} | {folds} | {pos_folds} | {precision:.3f} | {pos_recall:.3f} | {zero_fallback:.3f} | {f1:.3f} | {fallback:.3f} |".format(
                score=row.get("score_key"),
                folds=row.get("fold_count", 0),
                pos_folds=row.get("positive_fold_count", 0),
                precision=_float(row.get("min_precision")),
                pos_recall=_float(row.get("positive_min_recall")),
                zero_fallback=_float(row.get("zero_failure_max_fallback_rate")),
                f1=_float(row.get("mean_f1")),
                fallback=_float(row.get("max_fallback_rate")),
            )
        )
    lines.extend(["", "## Best Diagnostic", "", "```text"])
    for key, value in (s.get("best_score_summary") or {}).items():
        lines.append(f"{key} = {value}")
    lines.extend(["```", "", "## Interpretation", ""])
    if s["decision"] == "a10c_intervention_risk_not_deployable":
        lines.append("A10c labels are useful evidence, but the current risk scores are not deployable under leave-one-map-out calibration.")
    else:
        lines.append("A10c has a diagnostic score that passes the numerical calibration gate, but it still remains offline until a guarded rerun passes.")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--score-keys", nargs="+", default=["risk_rank", "risk_logp", "risk_support", "risk_projection"])
    parser.add_argument("--max-train-fallback-rate", type=float, default=0.55)
    parser.add_argument("--min-labels-for-gate", type=int, default=40)
    parser.add_argument("--min-maps-for-gate", type=int, default=10)
    parser.add_argument("--min-failures-for-gate", type=int, default=10)
    parser.add_argument("--min-lomo-precision", type=float, default=0.50)
    parser.add_argument("--min-lomo-recall", type=float, default=0.80)
    parser.add_argument("--max-lomo-fallback-rate", type=float, default=0.55)
    parser.add_argument("--max-zero-failure-fallback-rate", type=float, default=0.25)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [_resolve(item) for item in args.run_dir]
    rows = _load_rows(run_dirs)
    folds = _calibrate(rows, [str(x) for x in args.score_keys], args)
    payload = {
        "schema": SCHEMA,
        "run_dirs": [str(path) for path in run_dirs],
        "score_keys": [str(x) for x in args.score_keys],
        "summary": _summary(rows, folds, args),
        "rows": rows,
        "folds": folds,
    }
    write_json(output_dir / "marvel_a10c_intervention_risk_calibration.json", payload)
    _write_csv(output_dir / "marvel_a10c_intervention_risk_rows.csv", rows)
    _write_markdown(output_dir / "marvel_a10c_intervention_risk_calibration.md", payload)
    print(json.dumps({"decision": payload["summary"]["decision"], **payload["summary"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
