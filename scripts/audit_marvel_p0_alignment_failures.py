"""Audit MARVEL P0 official-alignment failures from existing gate JSON files.

The goal is to make the stop-and-audit rule mechanical: when official
alignment fails, this script summarizes where the failure happened before any
budget scale-up or broad dataset migration is allowed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALIGNMENT_JSONS = [
    "paper_notes/abc_exec_20260626_P0_official_alignment_matrix_e2_k2/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_P0_alignment_diagnostic_nagent4_e2_k2/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_P0_mdqd_official_cell_pool_n6_e1_k12/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_P0_mdqd_official_cell_top3_holdout_n6_e2/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_C_official_robust_alignment_e2_top1_modal_v2/marvel_official_alignment_gate.json",
]


@dataclass(frozen=True)
class GroupAudit:
    algorithm: str
    candidates: int
    explored: float | None
    quality: float | None
    success: float | None
    repertoire_cells: int | None
    repertoire_qd: float | None
    robust_qd: float | None
    explored_gap_to_official: float | None
    quality_gap_to_official: float | None
    descriptor_uncertainty: float | None
    cell_stability: float | None
    modal_fraction: float | None


@dataclass(frozen=True)
class RunAudit:
    name: str
    path: str
    episodes: int
    episode_start: int | None
    n_agent: int | None
    selection_mode: str
    candidate_pool_multiplier: int | None
    gate: dict[str, Any]
    official_explored: float | None
    official_quality: float | None
    official_success: float | None
    groups: list[GroupAudit]
    decision: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _gap(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None:
        return None
    return float(value - reference)


def _run_name(path: Path) -> str:
    try:
        return path.parent.name
    except Exception:
        return path.stem


def _summarize_run(path: Path) -> RunAudit:
    data = _read_json(path)
    official = data.get("official_checkpoint_summary", {})
    official_explored = _num(official.get("explored_rate_mean"))
    official_quality = _num(official.get("quality_mean"))
    official_success = _num(official.get("success_rate_mean"))
    groups: list[GroupAudit] = []

    for algorithm, summary in sorted(data.get("algorithm_summaries", {}).items()):
        explored = _num(summary.get("explored_rate_mean"))
        quality = _num(summary.get("quality_mean"))
        groups.append(
            GroupAudit(
                algorithm=str(algorithm),
                candidates=int(summary.get("candidate_count", 0) or 0),
                explored=explored,
                quality=quality,
                success=_num(summary.get("success_rate_mean")),
                repertoire_cells=_int(summary.get("official_repertoire_cells")),
                repertoire_qd=_num(summary.get("official_repertoire_qd")),
                robust_qd=_num(summary.get("official_repertoire_robust_qd")),
                explored_gap_to_official=_gap(explored, official_explored),
                quality_gap_to_official=_gap(quality, official_quality),
                descriptor_uncertainty=_num(summary.get("official_descriptor_uncertainty_mean")),
                cell_stability=_num(summary.get("official_cell_stability_mean")),
                modal_fraction=_num(summary.get("official_modal_cell_fraction_mean")),
            )
        )

    gate = data.get("gate", {}) if isinstance(data.get("gate"), dict) else {}
    mdqd = next((item for item in groups if item.algorithm == "md_qd_swarm"), None)
    decision_bits: list[str] = []
    if not gate.get("pass_official_explored_margin", False):
        decision_bits.append("official_explored_margin_failed")
    if not gate.get("pass_weak_repertoire_gate", False):
        decision_bits.append("weak_repertoire_gate_failed")
    if not gate.get("pass_strong_repertoire_gate", False):
        decision_bits.append("strong_repertoire_gate_failed")
    if mdqd and mdqd.explored_gap_to_official is not None and mdqd.explored_gap_to_official < -0.10:
        decision_bits.append("mdqd_explored_more_than_10pp_below_official")
    if mdqd and mdqd.descriptor_uncertainty is not None and mdqd.descriptor_uncertainty > 0.15:
        decision_bits.append("mdqd_descriptor_uncertainty_high")
    decision = ",".join(decision_bits) if decision_bits else "diagnostic_pass_or_official_only"

    config = data.get("official_test_config", {})
    return RunAudit(
        name=_run_name(path),
        path=str(path),
        episodes=int(data.get("episodes", 0) or 0),
        episode_start=_int(data.get("episode_start")),
        n_agent=_int(config.get("requested_n_agent") or config.get("n_agent")),
        selection_mode=str(data.get("selection_mode", "")),
        candidate_pool_multiplier=_int(data.get("candidate_pool_multiplier")),
        gate=gate,
        official_explored=official_explored,
        official_quality=official_quality,
        official_success=official_success,
        groups=groups,
        decision=decision,
    )


def _candidate_rows(path: Path, algorithm: str = "md_qd_swarm") -> dict[str, dict[str, Any]]:
    data = _read_json(path)
    summary = data.get("algorithm_summaries", {}).get(algorithm, {})
    rows = summary.get("candidate_rows", [])
    out: dict[str, dict[str, Any]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        policy_id = row.get("policy_id")
        if not policy_id:
            continue
        metrics = row.get("episode_metrics", {})
        out[str(policy_id)] = {
            "policy_id": str(policy_id),
            "quality": _num(metrics.get("quality_mean")),
            "explored": _num(metrics.get("explored_rate_mean")),
            "success": _num(metrics.get("success_rate_mean")),
            "cell": row.get("official_cell_id"),
            "archive_cell": row.get("archive_cell_id"),
            "descriptor_uncertainty": _num(row.get("official_descriptor_std_mean")),
            "cell_stability": _num(row.get("official_cell_stability")),
        }
    return out


def _pool_holdout_audit(paths: list[Path]) -> dict[str, Any]:
    pool = next((p for p in paths if "official_cell_pool" in str(p)), None)
    holdout = next((p for p in paths if "official_cell_top3_holdout" in str(p)), None)
    if pool is None or holdout is None or not pool.exists() or not holdout.exists():
        return {"available": False, "reason": "pool_or_holdout_json_missing"}

    pool_rows = _candidate_rows(pool)
    holdout_rows = _candidate_rows(holdout)
    overlaps = sorted(set(pool_rows).intersection(holdout_rows))
    rows: list[dict[str, Any]] = []
    for policy_id in overlaps:
        pool_row = pool_rows[policy_id]
        holdout_row = holdout_rows[policy_id]
        rows.append(
            {
                "policy_id": policy_id,
                "pool_quality": pool_row["quality"],
                "holdout_quality": holdout_row["quality"],
                "quality_delta": _gap(holdout_row["quality"], pool_row["quality"]),
                "pool_explored": pool_row["explored"],
                "holdout_explored": holdout_row["explored"],
                "explored_delta": _gap(holdout_row["explored"], pool_row["explored"]),
                "pool_cell": pool_row["cell"],
                "holdout_cell": holdout_row["cell"],
                "cell_changed": pool_row["cell"] != holdout_row["cell"],
            }
        )
    mean_quality_delta = None
    mean_explored_delta = None
    if rows:
        qd = [row["quality_delta"] for row in rows if row["quality_delta"] is not None]
        ed = [row["explored_delta"] for row in rows if row["explored_delta"] is not None]
        mean_quality_delta = sum(qd) / len(qd) if qd else None
        mean_explored_delta = sum(ed) / len(ed) if ed else None
    overfit_or_shift = (
        (mean_quality_delta is not None and mean_quality_delta < -0.05)
        or (mean_explored_delta is not None and mean_explored_delta < -0.10)
    )
    return {
        "available": True,
        "pool": str(pool),
        "holdout": str(holdout),
        "overlap_count": len(overlaps),
        "mean_quality_delta": mean_quality_delta,
        "mean_explored_delta": mean_explored_delta,
        "cell_change_rate": (
            sum(1 for row in rows if row["cell_changed"]) / len(rows)
            if rows
            else None
        ),
        "rows": rows,
        "decision": "official_prescreen_overfits_or_shifts" if overfit_or_shift else "no_large_pool_holdout_drop",
    }


def build_audit(paths: list[Path]) -> dict[str, Any]:
    existing = [path.resolve() for path in paths if path.exists()]
    missing = [str(path) for path in paths if not path.exists()]
    runs = [_summarize_run(path) for path in existing]
    p0_passed = any(
        run.gate.get("pass_official_explored_margin")
        and run.gate.get("pass_weak_repertoire_gate")
        and run.gate.get("pass_strong_repertoire_gate")
        for run in runs
        if "P0" in run.name
    )
    pool_holdout = _pool_holdout_audit(existing)
    global_blockers: list[str] = []
    if not p0_passed:
        global_blockers.append("P0 official alignment is not passed")
    if pool_holdout.get("decision") == "official_prescreen_overfits_or_shifts":
        global_blockers.append("single-map official prescreen does not generalize to holdout")
    global_blockers.append("local descriptor-conditioned executor is still not a learned SAC actor")

    return {
        "schema": "md_qd_swarm_marvel_p0_alignment_failure_audit_v1",
        "alignment_jsons": [str(path) for path in existing],
        "missing_alignment_jsons": missing,
        "p0_passed_for_scaleup": p0_passed,
        "scaleup_allowed_now": False,
        "runs": [asdict(run) for run in runs],
        "pool_holdout_audit": pool_holdout,
        "global_blockers": global_blockers,
        "next_legal_actions": [
            "do not run b80/b120/b160 or 10-seed formal tables",
            "repair learned executor so desc_prime enters official-compatible actor/critic/executor",
            "use multi-map or no-degrade official diagnostics before selecting elites",
            "keep C modal/stability-weighted archive reporting for descriptor noise",
        ],
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def write_markdown(audit: dict[str, Any], output: Path) -> None:
    rows: list[str] = [
        "# MARVEL P0 Alignment Failure Audit",
        "",
        f"Schema: `{audit['schema']}`",
        "",
        f"P0 passed for scale-up: `{audit['p0_passed_for_scaleup']}`",
        f"Scale-up allowed now: `{audit['scaleup_allowed_now']}`",
        "",
        "## Run Summary",
        "",
        "| Run | n_agent | Episodes | Selection | Official explored | MD-QD explored gap | MD-QD quality gap | Weak gate | Strong gate | Decision |",
        "|---|---:|---:|---|---:|---:|---:|---|---|---|",
    ]
    for run in audit["runs"]:
        mdqd = next((item for item in run["groups"] if item["algorithm"] == "md_qd_swarm"), None)
        rows.append(
            "| {name} | {n_agent} | {episodes} | {selection} | {official} | {egap} | {qgap} | {weak} | {strong} | {decision} |".format(
                name=run["name"],
                n_agent=_fmt(run["n_agent"], 0),
                episodes=run["episodes"],
                selection=run["selection_mode"],
                official=_fmt(run["official_explored"]),
                egap=_fmt(mdqd["explored_gap_to_official"] if mdqd else None),
                qgap=_fmt(mdqd["quality_gap_to_official"] if mdqd else None),
                weak=run["gate"].get("pass_weak_repertoire_gate"),
                strong=run["gate"].get("pass_strong_repertoire_gate"),
                decision=run["decision"],
            )
        )

    pool = audit["pool_holdout_audit"]
    rows.extend(["", "## Pool/Holdout Signal", ""])
    if pool.get("available"):
        rows.extend(
            [
                f"Overlap candidates: `{pool['overlap_count']}`",
                f"Mean quality delta holdout-pool: `{_fmt(pool['mean_quality_delta'])}`",
                f"Mean explored delta holdout-pool: `{_fmt(pool['mean_explored_delta'])}`",
                f"Cell change rate: `{_fmt(pool['cell_change_rate'])}`",
                f"Decision: `{pool['decision']}`",
                "",
                "| Policy | Pool explored | Holdout explored | Explored delta | Pool quality | Holdout quality | Quality delta | Cell changed |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in pool["rows"]:
            rows.append(
                "| {policy} | {pe} | {he} | {ed} | {pq} | {hq} | {qd} | {cell_changed} |".format(
                    policy=row["policy_id"],
                    pe=_fmt(row["pool_explored"]),
                    he=_fmt(row["holdout_explored"]),
                    ed=_fmt(row["explored_delta"]),
                    pq=_fmt(row["pool_quality"]),
                    hq=_fmt(row["holdout_quality"]),
                    qd=_fmt(row["quality_delta"]),
                    cell_changed=row["cell_changed"],
                )
            )
    else:
        rows.append(f"Pool/holdout audit unavailable: `{pool.get('reason')}`")

    rows.extend(
        [
            "",
            "## Blockers",
            "",
            "```text",
            *audit["global_blockers"],
            "```",
            "",
            "## Next Legal Actions",
            "",
            "```text",
            *audit["next_legal_actions"],
            "```",
            "",
        ]
    )
    output.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment-json", nargs="*", default=DEFAULT_ALIGNMENT_JSONS)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_P0_alignment_failure_audit_v1")
    args = parser.parse_args()

    paths = [Path(item) if Path(item).is_absolute() else ROOT / item for item in args.alignment_json]
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = build_audit(paths)
    (output_dir / "marvel_p0_alignment_failure_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(audit, output_dir / "marvel_p0_alignment_failure_audit.md")
    print(json.dumps({"output_dir": str(output_dir), "runs": len(audit["runs"])}, indent=2))


if __name__ == "__main__":
    main()
