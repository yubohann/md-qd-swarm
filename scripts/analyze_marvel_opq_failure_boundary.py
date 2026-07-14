"""Aggregate MARVEL OPQ descriptor-boundary evidence into paper-note tables.

This is a reporting script for the current negative-result / boundary-analysis
mode. It reads existing audit JSON files only. It does not start official
rollouts, train models, or unlock any OPQ gate.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--controllability-json",
        default="paper_notes/marvel_opq_20260627_descriptor_bank_controllability_audit_with_targeted_m3_blend1_blend2/marvel_descriptor_bank_controllability_audit.json",
    )
    parser.add_argument(
        "--independence-json",
        default="paper_notes/marvel_opq_20260627_descriptor_bank_independence_audit/marvel_descriptor_bank_independence_audit.json",
    )
    parser.add_argument(
        "--targeted-json",
        nargs="+",
        default=[
            "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3/marvel_descriptor_bank_targeted_telemetry.json",
            "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3_blend2/marvel_descriptor_bank_targeted_telemetry.json",
        ],
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_failure_boundary_analysis",
    )
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _read_json(path: str | Path) -> dict[str, Any]:
    resolved = _resolve(path)
    if not resolved.is_file():
        return {"_missing": True, "_path": str(resolved)}
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload["_path"] = str(resolved)
        return payload
    return {"_invalid": True, "_path": str(resolved)}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _axis_rows(controllability: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in controllability.get("axis_rows", []):
        if not isinstance(row, Mapping):
            continue
        best = row.get("best_feature") if isinstance(row.get("best_feature"), Mapping) else {}
        rows.append(
            {
                "axis": str(row.get("name", "")),
                "accepted": bool(row.get("accepted", False)),
                "reason": str(row.get("reason", "")),
                "best_feature": str(best.get("name", "")),
                "abs_correlation": _float(best.get("abs_correlation", 0.0)),
                "directional_hit_rate": _float(best.get("directional_hit_rate", 0.0)),
                "directional_observed": int(_float(best.get("directional_observed", 0))),
                "realized_std": _float(row.get("realized_std", 0.0)),
                "realized_minimum": _float(row.get("realized_minimum", 0.0)),
                "realized_maximum": _float(row.get("realized_maximum", 0.0)),
            }
        )
    rows.sort(key=lambda item: (not bool(item["accepted"]), -float(item["abs_correlation"]), str(item["axis"])))
    return rows


def _subset_rows(controllability: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in controllability.get("candidate_subsets", []):
        if not isinstance(row, Mapping):
            continue
        rows.append(
            {
                "axes": "; ".join(str(axis) for axis in row.get("axes", [])),
                "independence_eligible": bool(row.get("independence_eligible", False)),
                "realized_delta_rank": int(_float(row.get("realized_delta_rank", 0))),
                "controllability_pass": bool(row.get("controllability_pass", False)),
                "failed_axes": "; ".join(str(axis) for axis in row.get("failed_axes", [])),
                "independence_max_pairwise_corr": row.get("independence_max_pairwise_corr", ""),
                "independence_max_quality_corr": row.get("independence_max_quality_corr", ""),
            }
        )
    return rows


def _telemetry_rows(payloads: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for payload in payloads:
        label = Path(str(payload.get("_path", "telemetry"))).parent.name
        config = payload.get("config") if isinstance(payload.get("config"), Mapping) else {}
        for name, row in sorted((payload.get("variant_summary") or {}).items()):
            if not isinstance(row, Mapping):
                continue
            rows.append(
                {
                    "run": label,
                    "blend_scale": config.get("blend_scale", ""),
                    "variant": str(name),
                    "feature_name": str(row.get("feature_name", "")),
                    "sign": int(_float(row.get("sign", 0))),
                    "episode_count": int(_float(row.get("episode_count", 0))),
                    "action_change_rate": _float(row.get("mean_action_change_rate_vs_official", 0.0)),
                    "mask_violation_rate": _float(row.get("mean_mask_violation_rate", 1.0)),
                    "explored_rate": _float(row.get("mean_explored_rate", 0.0)),
                    "overlap_ratio": _float(row.get("mean_overlap_ratio", 0.0)),
                    "travel_dist": _float(row.get("mean_travel_dist", 0.0)),
                }
            )
    return rows


def _failure_chain_rows() -> list[dict[str, Any]]:
    return [
        {
            "stage": "original_opq_lite",
            "artifact": "MARVEL_OPQ_LITE_DESCRIPTOR_CAUSALITY_FAILURE_AUDIT_2026-06-26.md",
            "finding": "descriptor causality failed after no-degrade/interface repairs",
            "allowed_next": "redesign descriptor/G0 only",
        },
        {
            "stage": "redesigned_opq_lite",
            "artifact": "MARVEL_OPQ_REDESIGNED_LITE_CAUSALITY_FAILURE_AUDIT_2026-06-26.md",
            "finding": "redesigned axes still produced generic or weak descriptor response",
            "allowed_next": "mechanism search, not scale-up",
        },
        {
            "stage": "o_bounded_scorer",
            "artifact": "MARVEL_O_LITE_BOUNDED_SCORER_SPECIFICITY_FAILURE_AUDIT_2026-06-27.md",
            "finding": "nonneutral response was not specific relative to shuffled controls",
            "allowed_next": "stop O bounded scorer",
        },
        {
            "stage": "p_mid_contrastive",
            "artifact": "MARVEL_P_MID_CONTRASTIVE_SEQUENCE_FAILURE_AUDIT_2026-06-27.md",
            "finding": "full variant drifted generically; retained variant stayed inert",
            "allowed_next": "stop P-mid under current descriptor",
        },
        {
            "stage": "safe_intervention_rank",
            "artifact": "MARVEL_SAFE_INTERVENTION_DESCRIPTOR_RANK_FAILURE_AUDIT_2026-06-27.md",
            "finding": "safe interventions had effective rank 1, required 3",
            "allowed_next": "descriptor bank sweep",
        },
        {
            "stage": "descriptor_bank_independence",
            "artifact": "paper_notes/marvel_opq_20260627_descriptor_bank_independence_audit/",
            "finding": "rank-3 independent subsets exist in realized telemetry",
            "allowed_next": "candidate controllability audit",
        },
        {
            "stage": "descriptor_bank_controllability",
            "artifact": "paper_notes/marvel_opq_20260627_descriptor_bank_controllability_audit_with_targeted_m3_blend1_blend2/",
            "finding": "only travel_intensity and communication_density are candidate-controllable",
            "allowed_next": "failure-boundary analysis",
        },
    ]


def _axis_svg(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    width = 920
    row_h = 34
    margin_l = 210
    margin_t = 36
    chart_w = 460
    height = margin_t + row_h * len(rows) + 64
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="20" y="24" font-family="Arial" font-size="16" font-weight="700">MARVEL OPQ Descriptor Candidate Controllability</text>',
        f'<line x1="{margin_l}" y1="{margin_t - 8}" x2="{margin_l + chart_w}" y2="{margin_t - 8}" stroke="#999"/>',
    ]
    for tick in (0.0, 0.3, 0.5, 1.0):
        x = margin_l + tick * chart_w
        parts.append(f'<line x1="{x:.1f}" y1="{margin_t - 12}" x2="{x:.1f}" y2="{height - 36}" stroke="#e0e0e0"/>')
        parts.append(f'<text x="{x - 8:.1f}" y="{height - 16}" font-family="Arial" font-size="11" fill="#555">{tick:.1f}</text>')
    for idx, row in enumerate(rows):
        y = margin_t + idx * row_h
        axis = str(row.get("axis", ""))
        accepted = bool(row.get("accepted", False))
        corr = max(0.0, min(1.0, _float(row.get("abs_correlation", 0.0))))
        hit = max(0.0, min(1.0, _float(row.get("directional_hit_rate", 0.0))))
        color = "#2e7d32" if accepted else "#b23a48"
        parts.append(f'<text x="20" y="{y + 18}" font-family="Arial" font-size="12" fill="#222">{axis}</text>')
        parts.append(f'<rect x="{margin_l}" y="{y + 5}" width="{corr * chart_w:.1f}" height="10" fill="{color}" opacity="0.85"/>')
        parts.append(f'<rect x="{margin_l}" y="{y + 19}" width="{hit * chart_w:.1f}" height="6" fill="#4d7ea8" opacity="0.65"/>')
        parts.append(f'<text x="{margin_l + chart_w + 12}" y="{y + 18}" font-family="Arial" font-size="11" fill="#333">corr={corr:.3f}, hit={hit:.3f}</text>')
    parts.extend(
        [
            f'<text x="{margin_l}" y="{height - 2}" font-family="Arial" font-size="11" fill="#333">Thick bar: abs candidate correlation; thin blue bar: directional hit rate. Green axes pass current G0 controllability thresholds.</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def _markdown_table(rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> list[str]:
    lines = ["| " + " | ".join(fields) + " |", "|" + "|".join("---" for _ in fields) + "|"]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def _write_markdown(path: Path, report: Mapping[str, Any], axis_rows: Sequence[Mapping[str, Any]], subset_rows: Sequence[Mapping[str, Any]], telemetry_rows: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        "# MARVEL OPQ Failure-Boundary Analysis",
        "",
        f"Boundary verdict: `{report.get('boundary_verdict')}`",
        f"G0 bank controllability pass: `{report.get('g0_bank_controllability_pass')}`",
        f"Controllable axes: `{', '.join(report.get('controllable_axes') or [])}`",
        f"Passing independent controllable subsets: `{report.get('passing_subset_count')}`",
        "",
        "## Evidence Chain",
        "",
        *_markdown_table(_failure_chain_rows(), ("stage", "artifact", "finding", "allowed_next")),
        "",
        "## Axis Controllability",
        "",
        *_markdown_table(
            axis_rows,
            (
                "axis",
                "accepted",
                "best_feature",
                "abs_correlation",
                "directional_hit_rate",
                "directional_observed",
                "reason",
            ),
        ),
        "",
        "## Independent Subset Boundary",
        "",
        *_markdown_table(
            subset_rows[:10],
            (
                "axes",
                "independence_eligible",
                "realized_delta_rank",
                "controllability_pass",
                "failed_axes",
            ),
        ),
        "",
        "## Targeted Telemetry Summary",
        "",
        *_markdown_table(
            telemetry_rows,
            (
                "run",
                "blend_scale",
                "variant",
                "feature_name",
                "action_change_rate",
                "mask_violation_rate",
                "explored_rate",
                "overlap_ratio",
            ),
        ),
        "",
        "## Claim Boundary",
        "",
        "The current evidence supports a negative/boundary claim only: episode-level MARVEL descriptors can be measurable and independent while still lacking enough candidate-level controllability to train a 3D+ descriptor-conditioned OPQ repertoire under official no-degrade discipline.",
        "",
        "Forbidden until a materially new G0 passes:",
        "",
        "```text",
        "no OPQ-lite training under current descriptor bank",
        "no weak gate / b48",
        "no O-full/P-full/Q-full escalation",
        "no paper claim of MARVEL OPQ repertoire success",
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    controllability = _read_json(args.controllability_json)
    independence = _read_json(args.independence_json)
    targeted = [_read_json(path) for path in args.targeted_json]

    axis_rows = _axis_rows(controllability)
    subset_rows = _subset_rows(controllability)
    telemetry_rows = _telemetry_rows(targeted)
    failure_chain = _failure_chain_rows()
    report = {
        "schema": "md_qd_swarm_marvel_opq_failure_boundary_analysis_v1",
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "source_official_smoke_rollouts": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "controllability_source": controllability.get("_path"),
        "independence_source": independence.get("_path"),
        "targeted_sources": [row.get("_path") for row in targeted],
        "record_count": controllability.get("record_count"),
        "pair_count": controllability.get("pair_count"),
        "g0_bank_controllability_pass": bool(controllability.get("g0_bank_controllability_pass", False)),
        "controllable_axes": list(controllability.get("controllable_axes") or []),
        "passing_subset_count": int(controllability.get("passing_subset_count") or 0),
        "independent_subset_count": int(independence.get("passing_subset_count") or 0),
        "axis_rows": axis_rows,
        "subset_rows": subset_rows,
        "targeted_telemetry_rows": telemetry_rows,
        "failure_chain": failure_chain,
        "boundary_verdict": (
            "current_descriptor_bank_cannot_reopen_g0"
            if not bool(controllability.get("g0_bank_controllability_pass", False))
            else "g0_reopen_candidate_requires_manual_review"
        ),
        "next_allowed_mode": "failure_boundary_analysis",
    }

    (output_dir / "marvel_opq_failure_boundary_analysis.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "table_axis_controllability.csv",
        axis_rows,
        (
            "axis",
            "accepted",
            "reason",
            "best_feature",
            "abs_correlation",
            "directional_hit_rate",
            "directional_observed",
            "realized_std",
            "realized_minimum",
            "realized_maximum",
        ),
    )
    _write_csv(
        output_dir / "table_independent_subset_boundary.csv",
        subset_rows,
        (
            "axes",
            "independence_eligible",
            "realized_delta_rank",
            "controllability_pass",
            "failed_axes",
            "independence_max_pairwise_corr",
            "independence_max_quality_corr",
        ),
    )
    _write_csv(
        output_dir / "table_targeted_telemetry.csv",
        telemetry_rows,
        (
            "run",
            "blend_scale",
            "variant",
            "feature_name",
            "sign",
            "episode_count",
            "action_change_rate",
            "mask_violation_rate",
            "explored_rate",
            "overlap_ratio",
            "travel_dist",
        ),
    )
    _write_csv(
        output_dir / "table_failure_chain.csv",
        failure_chain,
        ("stage", "artifact", "finding", "allowed_next"),
    )
    _axis_svg(output_dir / "figure_axis_controllability.svg", axis_rows)
    _write_markdown(output_dir / "marvel_opq_failure_boundary_analysis.md", report, axis_rows, subset_rows, telemetry_rows)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "boundary_verdict": report["boundary_verdict"],
                "controllable_axes": report["controllable_axes"],
                "passing_subset_count": report["passing_subset_count"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
