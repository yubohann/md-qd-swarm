"""Audit MARVEL A5 z-budget sweep evidence.

This script accepts an A5/A4 collection plan and any executed index/smoke/guard
reports it can find.  It decides whether the z/alpha sweep has enough ordered
signal to justify further learned-executor work.  It never authorizes budget
scale-up while P0 remains failed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SweepSource:
    tag: str
    split: str
    z_budget: float | None
    residual_alpha: float | None
    blend_alpha: float | None
    maps: list[int]
    smoke_path: str | None
    index_report_path: str | None
    ok: bool | None
    pass_no_degrade_smoke: bool | None
    mean_residual_delta_vs_official: float | None
    transition_count: int
    episode_count: int
    no_degrade_positive_rate: float | None
    quality_delta_mean: float | None
    landing_l2_mean: float | None


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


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


def _infer_alpha(tag: str) -> float | None:
    match = re.search(r"alpha(\d+)", tag)
    if not match:
        return None
    raw = match.group(1)
    if len(raw) == 3:
        return float(raw) / 100.0
    if len(raw) == 2:
        return float(raw) / 10.0
    return float(raw)


def _infer_z(tag: str, residual_alpha: float | None) -> float | None:
    match = re.search(r"z(\d+)", tag)
    if match:
        return float(match.group(1)) / 100.0
    if residual_alpha is None:
        return None
    # Legacy A4 alpha sweeps are treated as an ordered proxy only.
    return float(residual_alpha)


def _safe_mean(values: list[float | None]) -> float | None:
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
    vx = sum((v - mx) ** 2 for v in x)
    vy = sum((v - my) ** 2 for v in y)
    if vx <= 1.0e-12 or vy <= 1.0e-12:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / math.sqrt(vx * vy)


def _spearman(pairs: list[tuple[float, float]]) -> float | None:
    rows = [(float(x), float(y)) for x, y in pairs if math.isfinite(float(x)) and math.isfinite(float(y))]
    if len(rows) < 3:
        return None
    xs, ys = zip(*rows)
    return _pearson(_rank(list(xs)), _rank(list(ys)))


def _plan_configs(plan: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not plan:
        return []
    configs = plan.get("configs", [])
    rows = [dict(cfg) for cfg in configs if isinstance(cfg, dict)]
    collection_dirs = plan.get("collection_dirs", [])
    index_dirs = plan.get("index_dirs", [])
    if isinstance(collection_dirs, list):
        for idx, value in enumerate(collection_dirs):
            if idx < len(rows) and "collection_dir" not in rows[idx]:
                rows[idx]["collection_dir"] = value
    if isinstance(index_dirs, list):
        for idx, value in enumerate(index_dirs):
            if idx < len(rows) and "index_dir" not in rows[idx]:
                rows[idx]["index_dir"] = value
    return rows


def _source_from_config(config: dict[str, Any]) -> SweepSource:
    tag = str(config.get("tag", ""))
    collection_dir = _resolve(f"paper_notes/abc_exec_20260626_{tag}_replay")
    index_dir = _resolve(f"paper_notes/abc_exec_20260626_{tag}_index")
    # A4 plans store full collection/index dirs; prefer them when present.
    if config.get("collection_dir"):
        collection_dir = _resolve(str(config["collection_dir"]))
    if config.get("index_dir"):
        index_dir = _resolve(str(config["index_dir"]))
    smoke_path = collection_dir / "marvel_descriptor_residual_policy_smoke.json"
    index_path = index_dir / "marvel_a2_transition_no_degrade_index_report.json"
    residual_alpha = _num(config.get("residual_alpha")) or _infer_alpha(tag)
    z_budget = _num(config.get("z_budget")) or _infer_z(tag, residual_alpha)
    smoke = _read_json(smoke_path) if smoke_path.exists() else {}
    index = _read_json(index_path) if index_path.exists() else {}
    summary = index.get("summary", {}) if isinstance(index.get("summary"), dict) else {}
    guard = smoke.get("guard", {}) if isinstance(smoke.get("guard"), dict) else {}
    return SweepSource(
        tag=tag,
        split=str(config.get("split", "legacy_or_unknown")),
        z_budget=z_budget,
        residual_alpha=residual_alpha,
        blend_alpha=_num(config.get("blend_alpha")) or _num((smoke.get("config") or {}).get("blend_alpha")),
        maps=[int(item) for item in config.get("maps", []) if isinstance(item, (int, float))],
        smoke_path=str(smoke_path) if smoke_path.exists() else None,
        index_report_path=str(index_path) if index_path.exists() else None,
        ok=bool(smoke.get("ok")) if smoke else None,
        pass_no_degrade_smoke=bool(guard.get("pass_no_degrade")) if guard else None,
        mean_residual_delta_vs_official=_num(guard.get("mean_residual_delta_vs_official")),
        transition_count=_int(summary.get("indexed_transition_count")),
        episode_count=_int(summary.get("episode_count")),
        no_degrade_positive_rate=_num(summary.get("no_degrade_positive_rate")),
        quality_delta_mean=_num(summary.get("quality_delta_mean")),
        landing_l2_mean=_num(summary.get("landing_l2_mean")),
    )


def _source_from_index(path: Path) -> SweepSource:
    tag = path.parent.name.replace("_index", "")
    index = _read_json(path)
    summary = index.get("summary", {}) if isinstance(index.get("summary"), dict) else {}
    residual_alpha = _infer_alpha(tag)
    z_budget = _infer_z(tag, residual_alpha)
    return SweepSource(
        tag=tag,
        split="ad_hoc_index",
        z_budget=z_budget,
        residual_alpha=residual_alpha,
        blend_alpha=None,
        maps=[],
        smoke_path=None,
        index_report_path=str(path),
        ok=None,
        pass_no_degrade_smoke=None,
        mean_residual_delta_vs_official=None,
        transition_count=_int(summary.get("indexed_transition_count")),
        episode_count=_int(summary.get("episode_count")),
        no_degrade_positive_rate=_num(summary.get("no_degrade_positive_rate")),
        quality_delta_mean=_num(summary.get("quality_delta_mean")),
        landing_l2_mean=_num(summary.get("landing_l2_mean")),
    )


def _glob_default_index_reports() -> list[Path]:
    return sorted(ROOT.glob("paper_notes/*targeted_residual_index/marvel_a2_transition_no_degrade_index_report.json"))


def build_report(plan: dict[str, Any] | None, explicit_reports: list[Path]) -> dict[str, Any]:
    sources: list[SweepSource] = []
    if plan is not None:
        for cfg in _plan_configs(plan):
            sources.append(_source_from_config(cfg))
    if explicit_reports:
        seen = {item.index_report_path for item in sources if item.index_report_path}
        for path in explicit_reports:
            if str(path) not in seen:
                sources.append(_source_from_index(path))
    if not sources and plan is None:
        sources = [_source_from_index(path) for path in _glob_default_index_reports()]

    executed = [item for item in sources if item.index_report_path or item.smoke_path]
    z_quality_pairs = [
        (float(item.z_budget), float(item.quality_delta_mean))
        for item in executed
        if item.z_budget is not None and item.quality_delta_mean is not None
    ]
    z_pos_pairs = [
        (float(item.z_budget), float(item.no_degrade_positive_rate))
        for item in executed
        if item.z_budget is not None and item.no_degrade_positive_rate is not None
    ]
    z_landing_pairs = [
        (float(item.z_budget), -float(item.landing_l2_mean))
        for item in executed
        if item.z_budget is not None and item.landing_l2_mean is not None
    ]
    quality_spearman = _spearman(z_quality_pairs)
    positive_rate_spearman = _spearman(z_pos_pairs)
    landing_spearman = _spearman(z_landing_pairs)
    z_levels = sorted({item.z_budget for item in sources if item.z_budget is not None})
    missing_sources = [item.tag for item in sources if not item.index_report_path and not item.smoke_path]
    executed_count = len(executed)
    ordered_signal = bool(
        executed_count >= 3
        and (
            (quality_spearman is not None and abs(quality_spearman) >= 0.5)
            or (positive_rate_spearman is not None and abs(positive_rate_spearman) >= 0.5)
            or (landing_spearman is not None and abs(landing_spearman) >= 0.5)
        )
    )
    true_z_actor = bool((plan or {}).get("true_z_conditioned_actor_evidence", False))
    # The current A5 planner documents a runner gap, so this normally remains false.
    if plan and plan.get("runner_gap"):
        true_z_actor = False
    p0_selected = (plan or {}).get("input_contract_p0_selected_count")
    p0_selected_int = int(p0_selected) if isinstance(p0_selected, (int, float)) else 0
    ready_for_scaleup = bool(ordered_signal and true_z_actor and p0_selected_int >= 1)
    blockers: list[str] = []
    if not true_z_actor:
        blockers.append("A5 true z-conditioned actor is not implemented; current sweep is alpha/blend proxy only")
    if p0_selected_int <= 0:
        blockers.append("P0 selected_count is zero")
    if not ordered_signal:
        blockers.append("z/alpha sweep has no sufficient ordered signal yet")
    if missing_sources:
        blockers.append("planned A5 sources have not all been executed")

    return {
        "schema": "md_qd_swarm_marvel_a5_z_sweep_audit_v1",
        "source_count": len(sources),
        "executed_source_count": executed_count,
        "missing_source_count": len(missing_sources),
        "missing_sources": missing_sources,
        "z_level_count": len(z_levels),
        "z_levels": z_levels,
        "mean_positive_rate": _safe_mean([item.no_degrade_positive_rate for item in executed]),
        "mean_quality_delta": _safe_mean([item.quality_delta_mean for item in executed]),
        "mean_landing_l2": _safe_mean([item.landing_l2_mean for item in executed]),
        "quality_spearman_vs_z": quality_spearman,
        "positive_rate_spearman_vs_z": positive_rate_spearman,
        "negative_landing_l2_spearman_vs_z": landing_spearman,
        "ordered_signal": ordered_signal,
        "true_z_conditioned_actor_evidence": true_z_actor,
        "p0_selected_count": p0_selected_int,
        "ready_for_scaleup": ready_for_scaleup,
        "blockers": blockers,
        "sources": [asdict(item) for item in sources],
        "decision": "a5_z_sweep_ready_for_small_gate" if ready_for_scaleup else "a5_z_sweep_not_ready_for_scaleup",
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(report: dict[str, Any], output: Path) -> None:
    lines = [
        "# MARVEL A5 z-Sweep Audit",
        "",
        f"Decision: `{report['decision']}`",
        f"Ready for scale-up: `{report['ready_for_scaleup']}`",
        "",
        "## Aggregate",
        "",
        "```text",
        f"source_count = {report['source_count']}",
        f"executed_source_count = {report['executed_source_count']}",
        f"missing_source_count = {report['missing_source_count']}",
        f"z_level_count = {report['z_level_count']}",
        f"mean_positive_rate = {_fmt(report['mean_positive_rate'])}",
        f"mean_quality_delta = {_fmt(report['mean_quality_delta'])}",
        f"mean_landing_l2 = {_fmt(report['mean_landing_l2'])}",
        f"quality_spearman_vs_z = {_fmt(report['quality_spearman_vs_z'])}",
        f"positive_rate_spearman_vs_z = {_fmt(report['positive_rate_spearman_vs_z'])}",
        f"negative_landing_l2_spearman_vs_z = {_fmt(report['negative_landing_l2_spearman_vs_z'])}",
        f"ordered_signal = {report['ordered_signal']}",
        f"true_z_conditioned_actor_evidence = {report['true_z_conditioned_actor_evidence']}",
        f"p0_selected_count = {report['p0_selected_count']}",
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
        "| Source | Split | z | alpha | Transitions | Episodes | Pos rate | Quality delta | Landing L2 | Smoke pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["sources"]:
        lines.append(
            "| {tag} | {split} | {z} | {alpha} | {trans} | {eps} | {pos} | {quality} | {landing} | {smoke} |".format(
                tag=item["tag"],
                split=item["split"],
                z=_fmt(item["z_budget"]),
                alpha=_fmt(item["residual_alpha"]),
                trans=item["transition_count"],
                eps=item["episode_count"],
                pos=_fmt(item["no_degrade_positive_rate"]),
                quality=_fmt(item["quality_delta_mean"]),
                landing=_fmt(item["landing_l2_mean"]),
                smoke=item["pass_no_degrade_smoke"],
            )
        )
    lines.append("")
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", default="")
    parser.add_argument("--index-report", action="append", default=[])
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_A5_z_sweep_audit")
    args = parser.parse_args()

    plan = _read_json(_resolve(args.plan)) if args.plan else None
    explicit_reports = [_resolve(item) for item in args.index_report]
    report = build_report(plan, explicit_reports)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_a5_z_sweep_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(report, output_dir / "marvel_a5_z_sweep_audit.md")
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "ready_for_scaleup": report["ready_for_scaleup"],
                "ordered_signal": report["ordered_signal"],
                "executed_source_count": report["executed_source_count"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
