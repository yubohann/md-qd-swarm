"""Audit whether current MARVEL A-route data can train the next learned executor.

This joins three evidence streams:

1. A2 residual no-degrade transition indexes.
2. A3 contextual guard diagnostics and source-holdout behavior.
3. P0 official no-degrade candidate filter.

It does not train a new actor.  It decides whether the data contract is strong
enough to justify training the next official-compatible no-degrade guard /
residual executor, or whether more targeted data collection is required first.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class IndexReportAudit:
    tag: str
    path: str
    transition_replay: str
    index_path: str
    indexed_transition_count: int
    candidate_count: int
    episode_count: int
    realized_cell_count: int
    no_degrade_positive_rate: float | None
    explored_guard_positive_rate: float | None
    quality_delta_mean: float | None
    landing_l2_mean: float | None


@dataclass(frozen=True)
class GuardAudit:
    tag: str
    path: str
    split_mode: str
    episode_count: int
    pair_count: int
    train_rows: int
    val_rows: int
    val_balanced_accuracy: float | None
    val_recall: float | None
    val_pairwise_auc: float | None
    calibrated_balanced_accuracy: float | None
    calibrated_recall: float | None
    diagnostic_signal: bool


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _int(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return int(value)
    return 0


def _glob_existing(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    seen: set[Path] = set()
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            if path.exists() and path not in seen:
                out.append(path)
                seen.add(path)
    return sorted(out, key=lambda item: str(item))


def _audit_index_report(path: Path) -> IndexReportAudit:
    data = _read_json(path)
    summary = data.get("summary", {})
    return IndexReportAudit(
        tag=path.parent.name,
        path=str(path),
        transition_replay=str(data.get("transition_replay", "")),
        index_path=str(data.get("index_path", "")),
        indexed_transition_count=_int(summary.get("indexed_transition_count")),
        candidate_count=_int(summary.get("candidate_count")),
        episode_count=_int(summary.get("episode_count")),
        realized_cell_count=_int(summary.get("realized_cell_count")),
        no_degrade_positive_rate=_num(summary.get("no_degrade_positive_rate")),
        explored_guard_positive_rate=_num(summary.get("explored_guard_positive_rate")),
        quality_delta_mean=_num(summary.get("quality_delta_mean")),
        landing_l2_mean=_num(summary.get("landing_l2_mean")),
    )


def _metric(data: dict[str, Any], key: str) -> float | None:
    item = data.get(key)
    if isinstance(item, dict):
        return _num(item.get("balanced_accuracy") if "balanced_accuracy" in item else item.get("recall"))
    return None


def _audit_guard(path: Path) -> GuardAudit:
    data = _read_json(path)
    val = data.get("val_episode_classification", {})
    cal = data.get("val_episode_classification_calibrated", {})
    val_bal_acc = _num(val.get("balanced_accuracy")) if isinstance(val, dict) else None
    val_recall = _num(val.get("recall")) if isinstance(val, dict) else None
    val_auc = _num(val.get("pairwise_auc")) if isinstance(val, dict) else None
    cal_bal_acc = _num(cal.get("balanced_accuracy")) if isinstance(cal, dict) else None
    cal_recall = _num(cal.get("recall")) if isinstance(cal, dict) else None
    return GuardAudit(
        tag=path.parent.name,
        path=str(path),
        split_mode=str(data.get("split_mode", "")),
        episode_count=_int(data.get("episode_count")),
        pair_count=_int(data.get("pair_count")),
        train_rows=_int(data.get("train_rows")),
        val_rows=_int(data.get("val_rows")),
        val_balanced_accuracy=val_bal_acc,
        val_recall=val_recall,
        val_pairwise_auc=val_auc,
        calibrated_balanced_accuracy=cal_bal_acc,
        calibrated_recall=cal_recall,
        diagnostic_signal=bool(
            val_bal_acc is not None
            and val_auc is not None
            and val_bal_acc >= 0.70
            and val_auc >= 0.70
        ),
    )


def _mean(values: list[float | None]) -> float | None:
    items = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(mean(items)) if items else None


def _load_optional(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return _read_json(path)


def build_contract(
    *,
    index_reports: list[Path],
    guard_reports: list[Path],
    p0_filter_path: Path | None,
    p0_failure_path: Path | None,
) -> dict[str, Any]:
    index_audits = [_audit_index_report(path) for path in index_reports]
    guard_audits = [_audit_guard(path) for path in guard_reports]
    p0_filter = _load_optional(p0_filter_path)
    p0_failure = _load_optional(p0_failure_path)

    total_transitions = sum(item.indexed_transition_count for item in index_audits)
    total_episodes = sum(item.episode_count for item in index_audits)
    positive_rates = [item.no_degrade_positive_rate for item in index_audits]
    nontrivial_sources = [
        item
        for item in index_audits
        if item.no_degrade_positive_rate is not None
        and 0.05 <= item.no_degrade_positive_rate <= 0.95
    ]
    source_holdouts = [item for item in guard_audits if item.split_mode.startswith("source_holdout")]
    source_holdout_passes = [item for item in source_holdouts if item.diagnostic_signal]
    p0_selected = int((p0_filter or {}).get("selected_count", 0) or 0)
    p0_passed = bool((p0_failure or {}).get("p0_passed_for_scaleup", False))

    blockers: list[str] = []
    if not p0_passed:
        blockers.append("P0 official alignment is not passed")
    if p0_selected <= 0:
        blockers.append("P0 multi-run no-degrade candidate filter selected zero candidates")
    if source_holdouts and len(source_holdout_passes) < max(1, len(source_holdouts) // 2):
        blockers.append("A3 source-holdout guard is unstable")
    if total_transitions <= 0:
        blockers.append("no residual no-degrade transition index data found")
    if len(nontrivial_sources) < 2:
        blockers.append("not enough nontrivial positive/negative residual sources")

    ready_for_guard_training = (
        total_transitions > 0
        and len(nontrivial_sources) >= 2
        and len(source_holdout_passes) >= max(1, len(source_holdouts) // 2)
    )
    ready_for_official_scaleup = ready_for_guard_training and p0_selected > 0 and p0_passed

    return {
        "schema": "md_qd_swarm_marvel_learned_executor_repair_contract_v1",
        "index_report_count": len(index_audits),
        "guard_report_count": len(guard_audits),
        "total_indexed_transitions": total_transitions,
        "total_indexed_episodes": total_episodes,
        "mean_no_degrade_positive_rate": _mean(positive_rates),
        "nontrivial_source_count": len(nontrivial_sources),
        "source_holdout_count": len(source_holdouts),
        "source_holdout_pass_count": len(source_holdout_passes),
        "p0_selected_count": p0_selected,
        "p0_passed_for_scaleup": p0_passed,
        "ready_for_guard_training": ready_for_guard_training,
        "ready_for_official_scaleup": ready_for_official_scaleup,
        "blockers": blockers,
        "index_reports": [asdict(item) for item in index_audits],
        "guard_reports": [asdict(item) for item in guard_audits],
        "next_data_requirements": [
            "collect residual replay on multiple official maps with same-seed official checkpoint comparison",
            "include deliberately mixed safe/unsafe residual strengths so each source has both labels",
            "record official PolicyNet graph/action context and desc_prime for every transition",
            "hold out entire residual configurations and map indices, not random rows only",
            "require P0 no-degrade filter to select at least one candidate before scale-up",
        ],
        "decision": (
            "repair_data_ready_for_guard_training_only"
            if ready_for_guard_training and not ready_for_official_scaleup
            else "repair_data_not_ready_for_scaleup"
            if not ready_for_official_scaleup
            else "ready_for_small_official_learned_executor_gate"
        ),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(contract: dict[str, Any], output: Path) -> None:
    rows: list[str] = [
        "# MARVEL Learned Executor Repair Contract Audit",
        "",
        f"Schema: `{contract['schema']}`",
        "",
        f"Decision: `{contract['decision']}`",
        f"Ready for guard training: `{contract['ready_for_guard_training']}`",
        f"Ready for official scale-up: `{contract['ready_for_official_scaleup']}`",
        "",
        "## Aggregate",
        "",
        "```text",
        f"index_report_count = {contract['index_report_count']}",
        f"guard_report_count = {contract['guard_report_count']}",
        f"total_indexed_transitions = {contract['total_indexed_transitions']}",
        f"total_indexed_episodes = {contract['total_indexed_episodes']}",
        f"mean_no_degrade_positive_rate = {_fmt(contract['mean_no_degrade_positive_rate'])}",
        f"nontrivial_source_count = {contract['nontrivial_source_count']}",
        f"source_holdout_count = {contract['source_holdout_count']}",
        f"source_holdout_pass_count = {contract['source_holdout_pass_count']}",
        f"p0_selected_count = {contract['p0_selected_count']}",
        f"p0_passed_for_scaleup = {contract['p0_passed_for_scaleup']}",
        "```",
        "",
        "## Blockers",
        "",
        "```text",
        *(contract["blockers"] or ["none"]),
        "```",
        "",
        "## Index Sources",
        "",
        "| Source | Transitions | Episodes | Pos rate | Quality delta | Landing L2 | Cells |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in contract["index_reports"]:
        rows.append(
            "| {tag} | {transitions} | {episodes} | {pos} | {quality} | {landing} | {cells} |".format(
                tag=item["tag"],
                transitions=item["indexed_transition_count"],
                episodes=item["episode_count"],
                pos=_fmt(item["no_degrade_positive_rate"]),
                quality=_fmt(item["quality_delta_mean"]),
                landing=_fmt(item["landing_l2_mean"]),
                cells=item["realized_cell_count"],
            )
        )
    rows.extend(
        [
            "",
            "## Source-Holdout Guards",
            "",
            "| Guard | Split | Pairs | Val rows | Bal acc | Recall | Pairwise AUC | Signal |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for item in contract["guard_reports"]:
        rows.append(
            "| {tag} | {split} | {pairs} | {rows} | {bal} | {recall} | {auc} | {signal} |".format(
                tag=item["tag"],
                split=item["split_mode"],
                pairs=item["pair_count"],
                rows=item["val_rows"],
                bal=_fmt(item["val_balanced_accuracy"]),
                recall=_fmt(item["val_recall"]),
                auc=_fmt(item["val_pairwise_auc"]),
                signal=item["diagnostic_signal"],
            )
        )
    rows.extend(
        [
            "",
            "## Next Data Requirements",
            "",
            "```text",
            *contract["next_data_requirements"],
            "```",
            "",
        ]
    )
    output.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-report", nargs="*", default=None)
    parser.add_argument("--guard-report", nargs="*", default=None)
    parser.add_argument(
        "--p0-filter",
        default="paper_notes/abc_exec_20260626_P0_no_degrade_candidate_filter_v1/marvel_p0_no_degrade_candidate_filter.json",
    )
    parser.add_argument(
        "--p0-failure",
        default="paper_notes/abc_exec_20260626_P0_alignment_failure_audit_v2/marvel_p0_alignment_failure_audit.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_learned_executor_repair_contract_v1")
    args = parser.parse_args()

    if args.index_report:
        index_reports = [Path(item) if Path(item).is_absolute() else ROOT / item for item in args.index_report]
    else:
        index_reports = _glob_existing(
            [
                "paper_notes/*residual_no_degrade_index*/marvel_a2_transition_no_degrade_index_report.json",
                "paper_notes/*targeted_residual_index*/marvel_a2_transition_no_degrade_index_report.json",
            ]
        )
    if args.guard_report:
        guard_reports = [Path(item) if Path(item).is_absolute() else ROOT / item for item in args.guard_report]
    else:
        guard_reports = _glob_existing(["paper_notes/*contextual*guard*/marvel_a3_contextual_residual_guard.json"])

    p0_filter = Path(args.p0_filter)
    if not p0_filter.is_absolute():
        p0_filter = ROOT / p0_filter
    p0_failure = Path(args.p0_failure)
    if not p0_failure.is_absolute():
        p0_failure = ROOT / p0_failure

    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    contract = build_contract(
        index_reports=index_reports,
        guard_reports=guard_reports,
        p0_filter_path=p0_filter,
        p0_failure_path=p0_failure,
    )
    (output_dir / "marvel_learned_executor_repair_contract.json").write_text(
        json.dumps(contract, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(contract, output_dir / "marvel_learned_executor_repair_contract.md")
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": contract["decision"],
                "ready_for_guard_training": contract["ready_for_guard_training"],
                "ready_for_official_scaleup": contract["ready_for_official_scaleup"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
