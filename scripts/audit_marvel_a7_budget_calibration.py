"""Audit MARVEL A7 z-budget calibration from A5 diagnostic sources.

A7 asks whether z_budget behaves like a calibrated continuous budget rather
than a decorative input. This audit uses executed A5 replay/index/smoke reports
and checks two signals:

1. Higher z should permit stronger residual movement/aggressiveness.
2. Lower z should be safer or less degrading in no-degrade/quality metrics.

The audit is deliberately conservative and cannot authorize official scale-up.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a7_budget_calibration_audit_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _mean(values: list[float | None]) -> float | None:
    rows = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(mean(rows)) if rows else None


def _rank(values: list[float]) -> list[float]:
    ordered = sorted((value, idx) for idx, value in enumerate(values))
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        rank = 0.5 * (i + j - 1)
        for _, idx in ordered[i:j]:
            ranks[idx] = rank
        i = j
    return ranks


def _pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(y) < 2 or len(x) != len(y):
        return None
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    vx = sum((value - mx) ** 2 for value in x)
    vy = sum((value - my) ** 2 for value in y)
    if vx <= 1.0e-12 or vy <= 1.0e-12:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(vx * vy)


def _spearman(pairs: list[tuple[float, float]]) -> float | None:
    clean = [(float(x), float(y)) for x, y in pairs if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(clean) < 3:
        return None
    return _pearson(_rank([x for x, _ in clean]), _rank([y for _, y in clean]))


def _mean_from_rows(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [_num(row.get(key)) for row in rows]
    return _mean(values)


def _positive_mean(values: list[float | None]) -> float | None:
    clean = [max(0.0, float(value)) for value in values if value is not None and math.isfinite(float(value))]
    return float(mean(clean)) if clean else None


def _cost_proxy_from_index(index_report: dict[str, Any], index_report_path: Path) -> dict[str, Any]:
    """Derive explicit A7 cost/feasibility labels from A2 no-degrade rows.

    This is still a post-hoc diagnostic label, not a learned predictor. Its
    purpose is to create the cost fields needed before any epigraph-z critic or
    ranker can be trained and audited.
    """

    index_path_value = index_report.get("index_path")
    index_path = Path(index_path_value) if isinstance(index_path_value, str) else index_report_path.parent / "marvel_a2_transition_no_degrade_index.jsonl"
    if not index_path.is_absolute():
        index_path = ROOT / index_path
    rows = _read_jsonl(index_path)
    config = index_report.get("config") if isinstance(index_report.get("config"), dict) else {}
    explored_margin = max(1.0e-6, float(config.get("explored_absolute_margin", 0.05)))
    travel_margin = max(1.0e-6, float(config.get("travel_ratio_margin", 1.25)) - 1.0)
    overlap_margin = max(1.0e-6, float(config.get("overlap_absolute_margin", 0.08)))
    quality_margin = 0.05

    explored_deficit = _positive_mean([(-_num(row.get("explored_delta"))) if _num(row.get("explored_delta")) is not None else None for row in rows])
    travel_overrun = _positive_mean([(_num(row.get("travel_ratio")) - 1.0) if _num(row.get("travel_ratio")) is not None else None for row in rows])
    overlap_overrun = _positive_mean([_num(row.get("overlap_delta")) for row in rows])
    quality_loss = _positive_mean([(-_num(row.get("quality_delta"))) if _num(row.get("quality_delta")) is not None else None for row in rows])
    labels = [1.0 if row.get("no_degrade_label") else 0.0 for row in rows]

    explored_deficit_units = 0.0 if explored_deficit is None else explored_deficit / explored_margin
    travel_overrun_units = 0.0 if travel_overrun is None else travel_overrun / travel_margin
    overlap_overrun_units = 0.0 if overlap_overrun is None else overlap_overrun / overlap_margin
    quality_loss_units = 0.0 if quality_loss is None else quality_loss / quality_margin
    failure_rate = 1.0 - (sum(labels) / len(labels)) if labels else None

    cost_terms = [
        0.35 * min(1.0, explored_deficit_units),
        0.20 * min(1.0, travel_overrun_units),
        0.15 * min(1.0, overlap_overrun_units),
        0.20 * min(1.0, quality_loss_units),
        0.10 * min(1.0, float(failure_rate)) if failure_rate is not None else 0.0,
    ]
    cumulative_cost = float(sum(cost_terms))
    return {
        "schema": "md_qd_swarm_marvel_a7_cost_feasibility_fields_v1",
        "source": "derived_from_a2_no_degrade_index",
        "claim_boundary": "posthoc cost labels for A7 predictor/critic diagnostics; not a learned cost predictor and not a P0 pass",
        "row_count": len(rows),
        "explored_deficit_mean": explored_deficit,
        "travel_overrun_mean": travel_overrun,
        "overlap_overrun_mean": overlap_overrun,
        "quality_loss_mean": quality_loss,
        "no_degrade_failure_rate": failure_rate,
        "explored_deficit_units": float(explored_deficit_units),
        "travel_overrun_units": float(travel_overrun_units),
        "overlap_overrun_units": float(overlap_overrun_units),
        "quality_loss_units": float(quality_loss_units),
        "predicted_cumulative_cost_proxy": cumulative_cost,
    }


def _collect_source(config: dict[str, Any], collection_dir: Path, index_dir: Path) -> dict[str, Any]:
    smoke_path = collection_dir / "marvel_descriptor_residual_policy_smoke.json"
    index_path = index_dir / "marvel_a2_transition_no_degrade_index_report.json"
    smoke = _read_json(smoke_path) if smoke_path.exists() else {}
    index_report = _read_json(index_path) if index_path.exists() else {}
    guard = smoke.get("guard") if isinstance(smoke.get("guard"), dict) else {}
    dist = smoke.get("distribution_audit") if isinstance(smoke.get("distribution_audit"), dict) else {}
    training = smoke.get("training") if isinstance(smoke.get("training"), dict) else {}
    summary = index_report.get("summary") if isinstance(index_report.get("summary"), dict) else {}
    z_budget = _num(config.get("z_budget"))
    cost_fields = _cost_proxy_from_index(index_report, index_path) if index_report else {}
    cumulative_cost = _num(cost_fields.get("predicted_cumulative_cost_proxy"))
    feasibility_margin = None if z_budget is None or cumulative_cost is None else float(z_budget - cumulative_cost)
    cost_fields_present = bool(cost_fields and cost_fields.get("row_count", 0))
    if cost_fields_present:
        cost_fields["z_budget"] = z_budget
        cost_fields["budget_feasibility_margin"] = feasibility_margin
        cost_fields["budget_calibration_error"] = None if feasibility_margin is None else abs(float(feasibility_margin))
        cost_fields["feasible_under_z_budget"] = bool(feasibility_margin is not None and feasibility_margin >= 0.0)

    return {
        "source_id": str(config.get("tag") or collection_dir.name),
        "split": str(config.get("split") or ""),
        "maps": list(config.get("maps") or []),
        "z_budget": z_budget,
        "snd_desired": _num(config.get("snd_desired")),
        "residual_alpha": _num(config.get("residual_alpha")),
        "blend_alpha": _num(config.get("blend_alpha")),
        "smoke_report": str(smoke_path),
        "index_report": str(index_path),
        "pass_no_degrade_smoke": guard.get("pass_no_degrade"),
        "mean_residual_delta_vs_official": _num(guard.get("mean_residual_delta_vs_official")),
        "best_residual_delta_vs_official": _num(guard.get("best_residual_delta_vs_official")),
        "kl_residual_official": _num(dist.get("kl_residual_official")),
        "mean_abs_valid_residual": _num(dist.get("mean_abs_valid_residual")),
        "invalid_action_probability_mass": _num(dist.get("invalid_action_probability_mass")),
        "final_official_kl": _num(training.get("final_official_kl")),
        "final_residual_l2": _num(training.get("final_residual_l2")),
        "indexed_transition_count": summary.get("indexed_transition_count"),
        "episode_count": summary.get("episode_count"),
        "no_degrade_positive_rate": _num(summary.get("no_degrade_positive_rate")),
        "quality_delta_mean": _num(summary.get("quality_delta_mean")),
        "landing_l2_mean": _num(summary.get("landing_l2_mean")),
        "a7_cost_feasibility_fields": cost_fields,
        "predicted_cumulative_cost_proxy": cumulative_cost,
        "budget_feasibility_margin": feasibility_margin,
        "budget_calibration_error": None if feasibility_margin is None else abs(float(feasibility_margin)),
        "feasible_under_z_budget": bool(feasibility_margin is not None and feasibility_margin >= 0.0),
        "predicted_cost_fields_present": cost_fields_present,
    }


def build_report(plan_path: Path) -> dict[str, Any]:
    plan = _read_json(plan_path)
    collection_dirs = [_resolve(item) for item in plan.get("collection_dirs", [])]
    index_dirs = [_resolve(item) for item in plan.get("index_dirs", [])]
    configs = list(plan.get("configs") or [])
    sources = [
        _collect_source(config, collection_dirs[i], index_dirs[i])
        for i, config in enumerate(configs)
        if i < len(collection_dirs) and i < len(index_dirs)
    ]

    z_quality = [(s["z_budget"], s["quality_delta_mean"]) for s in sources if s["z_budget"] is not None and s["quality_delta_mean"] is not None]
    z_positive = [
        (s["z_budget"], s["no_degrade_positive_rate"])
        for s in sources
        if s["z_budget"] is not None and s["no_degrade_positive_rate"] is not None
    ]
    z_kl = [(s["z_budget"], s["kl_residual_official"]) for s in sources if s["z_budget"] is not None and s["kl_residual_official"] is not None]
    z_abs_residual = [
        (s["z_budget"], s["mean_abs_valid_residual"])
        for s in sources
        if s["z_budget"] is not None and s["mean_abs_valid_residual"] is not None
    ]
    z_landing = [
        (s["z_budget"], -s["landing_l2_mean"])
        for s in sources
        if s["z_budget"] is not None and s["landing_l2_mean"] is not None
    ]
    z_cost = [
        (s["z_budget"], s["predicted_cumulative_cost_proxy"])
        for s in sources
        if s["z_budget"] is not None and s["predicted_cumulative_cost_proxy"] is not None
    ]
    z_margin = [
        (s["z_budget"], s["budget_feasibility_margin"])
        for s in sources
        if s["z_budget"] is not None and s["budget_feasibility_margin"] is not None
    ]
    z_feasible = [
        (s["z_budget"], 1.0 if s["feasible_under_z_budget"] else 0.0)
        for s in sources
        if s["z_budget"] is not None and s["predicted_cumulative_cost_proxy"] is not None
    ]

    quality_spearman = _spearman(z_quality)
    positive_spearman = _spearman(z_positive)
    kl_spearman = _spearman(z_kl)
    abs_residual_spearman = _spearman(z_abs_residual)
    negative_landing_spearman = _spearman(z_landing)
    cost_spearman = _spearman(z_cost)
    margin_spearman = _spearman(z_margin)
    feasible_spearman = _spearman(z_feasible)
    max_invalid_mass = max(
        [float(s["invalid_action_probability_mass"]) for s in sources if s["invalid_action_probability_mass"] is not None],
        default=None,
    )
    predicted_cost_source_count = sum(1 for s in sources if s["predicted_cost_fields_present"])
    cost_proxy_ordered_signal = bool(cost_spearman is not None and cost_spearman >= 0.5)
    feasibility_margin_ordered_signal = bool(margin_spearman is not None and margin_spearman >= 0.5)

    aggression_signal = bool(
        (kl_spearman is not None and kl_spearman >= 0.5)
        or (abs_residual_spearman is not None and abs_residual_spearman >= 0.5)
    )
    safety_budget_signal = bool(
        positive_spearman is not None
        and positive_spearman <= -0.5
        and quality_spearman is not None
        and quality_spearman <= 0.1
    )
    predicted_cost_calibrated = bool(predicted_cost_source_count == len(sources) and sources)
    invalid_action_ok = bool(max_invalid_mass is not None and max_invalid_mass <= 1.0e-9)

    ready_for_a7_cost_predictor_training = bool(predicted_cost_calibrated and invalid_action_ok and len(sources) >= 6)
    ready_for_a7_critic_training = bool(aggression_signal and invalid_action_ok and len(sources) >= 6)
    ready_for_official_scaleup = False
    ready_for_budget_claim = bool(
        aggression_signal
        and safety_budget_signal
        and predicted_cost_calibrated
        and cost_proxy_ordered_signal
        and feasibility_margin_ordered_signal
    )

    blockers: list[str] = []
    if not aggression_signal:
        blockers.append("z_budget does not show a strong residual-aggressiveness signal")
    if not safety_budget_signal:
        blockers.append("z_budget does not show sufficient safety/no-degrade calibration")
    if not predicted_cost_calibrated:
        blockers.append("predicted cost / feasibility calibration fields are missing")
    if predicted_cost_calibrated and not cost_proxy_ordered_signal:
        blockers.append("derived cumulative cost proxy is not ordered by z_budget")
    if predicted_cost_calibrated and not feasibility_margin_ordered_signal:
        blockers.append("derived feasibility margin is not ordered by z_budget")
    if not invalid_action_ok:
        blockers.append("invalid action probability mass is nonzero or missing")

    return {
        "schema": SCHEMA,
        "plan": str(plan_path),
        "source_count": len(sources),
        "quality_spearman_vs_z": quality_spearman,
        "positive_rate_spearman_vs_z": positive_spearman,
        "kl_spearman_vs_z": kl_spearman,
        "abs_residual_spearman_vs_z": abs_residual_spearman,
        "negative_landing_l2_spearman_vs_z": negative_landing_spearman,
        "cost_proxy_spearman_vs_z": cost_spearman,
        "feasibility_margin_spearman_vs_z": margin_spearman,
        "feasible_under_z_spearman_vs_z": feasible_spearman,
        "mean_positive_rate": _mean([s["no_degrade_positive_rate"] for s in sources]),
        "mean_quality_delta": _mean([s["quality_delta_mean"] for s in sources]),
        "mean_landing_l2": _mean([s["landing_l2_mean"] for s in sources]),
        "mean_predicted_cumulative_cost_proxy": _mean([s["predicted_cumulative_cost_proxy"] for s in sources]),
        "mean_budget_feasibility_margin": _mean([s["budget_feasibility_margin"] for s in sources]),
        "max_invalid_action_probability_mass": max_invalid_mass,
        "predicted_cost_source_count": predicted_cost_source_count,
        "aggression_signal": aggression_signal,
        "safety_budget_signal": safety_budget_signal,
        "cost_proxy_ordered_signal": cost_proxy_ordered_signal,
        "feasibility_margin_ordered_signal": feasibility_margin_ordered_signal,
        "predicted_cost_calibrated": predicted_cost_calibrated,
        "invalid_action_ok": invalid_action_ok,
        "ready_for_a7_cost_predictor_training": ready_for_a7_cost_predictor_training,
        "ready_for_a7_critic_training": ready_for_a7_critic_training,
        "ready_for_budget_claim": ready_for_budget_claim,
        "ready_for_official_scaleup": ready_for_official_scaleup,
        "decision": (
            "a7_budget_calibration_ready"
            if ready_for_budget_claim
            else "a7_ready_for_cost_predictor_training_only"
            if ready_for_a7_cost_predictor_training and not ready_for_a7_critic_training
            else "a7_ready_for_budget_critic_training_only"
            if ready_for_a7_critic_training
            else "a7_budget_calibration_not_ready"
        ),
        "blockers": blockers,
        "sources": sources,
        "boundary": (
            "A7 is a diagnostic budget-calibration audit. It cannot pass MARVEL P0 "
            "or authorize b80/b120/b160 while official alignment remains failed."
        ),
    }


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_a7_budget_calibration_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# MARVEL A7 Budget Calibration Audit",
        "",
        f"Decision: `{report['decision']}`",
        f"Ready for A7 cost predictor training: `{report['ready_for_a7_cost_predictor_training']}`",
        f"Ready for A7 critic training: `{report['ready_for_a7_critic_training']}`",
        f"Ready for budget claim: `{report['ready_for_budget_claim']}`",
        f"Ready for official scale-up: `{report['ready_for_official_scaleup']}`",
        "",
        "## Aggregate",
        "",
        "```text",
        f"source_count = {report['source_count']}",
        f"quality_spearman_vs_z = {report['quality_spearman_vs_z']}",
        f"positive_rate_spearman_vs_z = {report['positive_rate_spearman_vs_z']}",
        f"kl_spearman_vs_z = {report['kl_spearman_vs_z']}",
        f"abs_residual_spearman_vs_z = {report['abs_residual_spearman_vs_z']}",
        f"negative_landing_l2_spearman_vs_z = {report['negative_landing_l2_spearman_vs_z']}",
        f"cost_proxy_spearman_vs_z = {report['cost_proxy_spearman_vs_z']}",
        f"feasibility_margin_spearman_vs_z = {report['feasibility_margin_spearman_vs_z']}",
        f"feasible_under_z_spearman_vs_z = {report['feasible_under_z_spearman_vs_z']}",
        f"mean_positive_rate = {report['mean_positive_rate']}",
        f"mean_quality_delta = {report['mean_quality_delta']}",
        f"mean_landing_l2 = {report['mean_landing_l2']}",
        f"mean_predicted_cumulative_cost_proxy = {report['mean_predicted_cumulative_cost_proxy']}",
        f"mean_budget_feasibility_margin = {report['mean_budget_feasibility_margin']}",
        f"max_invalid_action_probability_mass = {report['max_invalid_action_probability_mass']}",
        f"predicted_cost_source_count = {report['predicted_cost_source_count']}",
        "```",
        "",
        "## Signals",
        "",
        "```text",
        f"aggression_signal = {report['aggression_signal']}",
        f"safety_budget_signal = {report['safety_budget_signal']}",
        f"cost_proxy_ordered_signal = {report['cost_proxy_ordered_signal']}",
        f"feasibility_margin_ordered_signal = {report['feasibility_margin_ordered_signal']}",
        f"predicted_cost_calibrated = {report['predicted_cost_calibrated']}",
        f"invalid_action_ok = {report['invalid_action_ok']}",
        f"ready_for_a7_cost_predictor_training = {report['ready_for_a7_cost_predictor_training']}",
        "```",
        "",
        "## Blockers",
        "",
        "```text",
        *(report["blockers"] or ["none"]),
        "```",
        "",
        "## Sources",
        "",
        "| Source | Split | z | Pos rate | Cost proxy | Margin | Quality delta | Landing L2 | KL | Abs residual | Invalid mass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in report["sources"]:
        lines.append(
            "| {source} | {split} | {z} | {pos} | {cost} | {margin} | {quality} | {landing} | {kl} | {absres} | {invalid} |".format(
                source=s["source_id"],
                split=s["split"],
                z=s["z_budget"],
                pos=s["no_degrade_positive_rate"],
                cost=s["predicted_cumulative_cost_proxy"],
                margin=s["budget_feasibility_margin"],
                quality=s["quality_delta_mean"],
                landing=s["landing_l2_mean"],
                kl=s["kl_residual_official"],
                absres=s["mean_abs_valid_residual"],
                invalid=s["invalid_action_probability_mass"],
            )
        )
    lines.extend(["", "## Boundary", "", "```text", report["boundary"], "```", ""])
    (output_dir / "marvel_a7_budget_calibration_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan",
        default="paper_notes/abc_exec_20260626_A5_rotating_map_collection_plan/marvel_a5_rotating_map_collection_plan.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_A7_budget_calibration_after_A5")
    args = parser.parse_args()

    report = build_report(_resolve(args.plan))
    output_dir = _resolve(args.output_dir)
    write_outputs(report, output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "ready_for_a7_cost_predictor_training": report["ready_for_a7_cost_predictor_training"],
                "ready_for_a7_critic_training": report["ready_for_a7_critic_training"],
                "ready_for_budget_claim": report["ready_for_budget_claim"],
                "ready_for_official_scaleup": report["ready_for_official_scaleup"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
