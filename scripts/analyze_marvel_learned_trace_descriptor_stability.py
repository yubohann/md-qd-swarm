"""Summarize MARVEL learned-trace descriptor G0 stability audits.

This script is report-only.  It reads existing G0 audit JSON files and writes
compact tables showing which trace-latent variants survive quality, candidate,
source, and heldout checks.  It starts no rollout and trains no model.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "paper_notes" / "marvel_opq_20260627_learned_trace_descriptor_stability_analysis"

AUDITS = [
    (
        "original_candidate_in_latent_strict",
        ROOT / "paper_notes" / "marvel_opq_20260627_learned_trace_descriptor_g0" / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "original_candidate_in_latent_lenient",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_g0_lenient_qleak075"
        / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "original_no_candidate_latent_strict",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_g0_no_candidate_latent"
        / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "original_no_candidate_quality_resid",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_g0_no_candidate_quality_resid"
        / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "heldout_no_candidate_quality_resid",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_g0_heldout_m3_blend1_blend2_quality_resid"
        / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "train_heldout_no_candidate_quality_resid",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_g0_train_heldout_blend1_blend2_quality_resid"
        / "descriptor_trace_latent_v0_audit.json",
    ),
    (
        "frozen_train_projection_quality_resid",
        ROOT
        / "paper_notes"
        / "marvel_opq_20260627_learned_trace_descriptor_frozen_g0"
        / "descriptor_trace_latent_frozen_g0_audit.json",
    ),
]


def _read(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _axis_summary(label: str, payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for axis in payload.get("axis_audits", []):
        axis_split = axis.get("split")
        audit_label = f"{label}:{axis_split}" if axis_split else label
        rows.append(
            {
                "audit": audit_label,
                "axis": axis.get("axis"),
                "accepted": bool(axis.get("accepted")),
                "best_candidate_feature": axis.get("best_candidate_feature"),
                "best_candidate_abs_correlation": axis.get("best_candidate_abs_correlation"),
                "best_directional_hit_rate": axis.get("best_directional_hit_rate"),
                "best_directional_observed": axis.get("best_directional_observed"),
                "consistent_sources": axis.get("consistent_sources"),
                "best_quality_abs_correlation": axis.get("best_quality_abs_correlation"),
                "failure_reasons": ";".join(str(item) for item in axis.get("failure_reasons", [])),
            }
        )
    return rows


def _include_candidate_in_latent(label: str, payload: Mapping[str, Any]) -> Any:
    value = payload.get("include_candidate_in_latent")
    if value is not None:
        return value
    if "candidate_in_latent" in label and "no_candidate" not in label:
        return True
    if "no_candidate" in label or "frozen" in label:
        return False
    return value


def _residualize_quality(label: str, payload: Mapping[str, Any]) -> Any:
    value = payload.get("residualize_quality")
    if value is not None:
        return value
    if "quality_resid" in label or "frozen" in label:
        return True
    return False


def _audit_row(label: str, path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    if "split_summary" in payload:
        combined = next(
            (
                item
                for item in payload.get("split_summary", [])
                if item.get("split") == "combined_frozen"
            ),
            {},
        )
        stable_axes = payload.get("stable_axes", [])
        return {
            "audit": label,
            "path": str(path.relative_to(ROOT)),
            "record_count": combined.get("record_count"),
            "pair_count": combined.get("pair_count"),
            "feature_count": payload.get("feature_count"),
            "include_candidate_in_latent": _include_candidate_in_latent(label, payload),
            "residualize_quality": _residualize_quality(label, payload),
            "quality_controls": ";".join(payload.get("quality_residualization_controls", [])),
            "max_quality_leakage": payload.get("max_quality_leakage"),
            "accepted_axis_count": combined.get("accepted_axis_count", len(stable_axes)),
            "accepted_axes": ";".join(stable_axes),
            "preliminary_candidate_pass": combined.get("preliminary_candidate_pass"),
            "g0_pass": payload.get("frozen_g0_pass"),
            "paper_table_eligible": payload.get("paper_table_eligible"),
        }
    accepted_axes = payload.get("controllable_latent_axes", [])
    return {
        "audit": label,
        "path": str(path.relative_to(ROOT)),
        "record_count": payload.get("record_count"),
        "pair_count": payload.get("pair_count"),
        "feature_count": payload.get("feature_count"),
        "include_candidate_in_latent": _include_candidate_in_latent(label, payload),
        "residualize_quality": _residualize_quality(label, payload),
        "quality_controls": ";".join(payload.get("quality_residualization_controls", [])),
        "max_quality_leakage": payload.get("max_quality_leakage"),
        "accepted_axis_count": payload.get("accepted_axis_count"),
        "accepted_axes": ";".join(accepted_axes),
        "preliminary_candidate_pass": payload.get("preliminary_trace_latent_v0_candidate_pass"),
        "g0_pass": payload.get("g0_trace_latent_v0_pass"),
        "paper_table_eligible": payload.get("paper_table_eligible"),
    }


def _markdown(rows: list[dict[str, Any]], axis_rows: list[dict[str, Any]]) -> str:
    lines = [
        "# MARVEL Learned Trace Descriptor Stability Analysis",
        "",
        "Verdict: `learned_trace_descriptor_v0_failed_repeated_heldout_g0`",
        "",
        "## Audit Summary",
        "",
        "| Audit | Records | Pairs | Candidate in latent | Quality residualized | Accepted axes | Preliminary pass | G0 pass |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {audit} | {record_count} | {pair_count} | `{candidate}` | `{resid}` | {axes} | `{pre}` | `{g0}` |".format(
                audit=row["audit"],
                record_count=row["record_count"],
                pair_count=row["pair_count"],
                candidate=row["include_candidate_in_latent"],
                resid=row["residualize_quality"],
                axes=row["accepted_axis_count"],
                pre=row["preliminary_candidate_pass"],
                g0=row["g0_pass"],
            )
        )
    lines.extend(
        [
            "",
            "## Accepted Axis Details",
            "",
            "| Audit | Axis | Feature | Abs corr | Hit | Sources | Quality leak |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in axis_rows:
        if not bool(row["accepted"]):
            continue
        lines.append(
            "| {audit} | {axis} | {feature} | {corr:.4f} | {hit:.4f} | {sources} | {quality:.4f} |".format(
                audit=row["audit"],
                axis=row["axis"],
                feature=row["best_candidate_feature"],
                corr=float(row["best_candidate_abs_correlation"] or 0.0),
                hit=float(row["best_directional_hit_rate"] or 0.0),
                sources=row["consistent_sources"],
                quality=float(row["best_quality_abs_correlation"] or 0.0),
            )
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The trace-latent mechanism is useful as a diagnostic but failed the OPQ G0 reopening standard.",
            "The train/source-local quality-residualized variant produced three preliminary axes, but repeated heldout telemetry produced only two, and the combined train+heldout audit retained only one stable controllable axis.",
            "The frozen train-projection audit confirmed the same boundary: train_fit accepted three axes, but heldout_frozen and combined_frozen retained only latent_pc1.",
            "",
            "```text",
            "g0_reopened = false",
            "opq_lite_training_allowed = false",
            "weak_gate_allowed = false",
            "paper_claim_allowed = false",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    rows: list[dict[str, Any]] = []
    axis_rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for label, path in AUDITS:
        if not path.exists():
            missing.append(str(path.relative_to(ROOT)))
            continue
        payload = _read(path)
        rows.append(_audit_row(label, path, payload))
        axis_rows.extend(_axis_summary(label, payload))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(OUTPUT_DIR / "table_learned_trace_audit_summary.csv", rows)
    _write_csv(OUTPUT_DIR / "table_learned_trace_axis_summary.csv", axis_rows)
    report = _markdown(rows, axis_rows)
    if missing:
        report += "\n## Missing Inputs\n\n" + "\n".join(f"- `{item}`" for item in missing) + "\n"
    (OUTPUT_DIR / "marvel_learned_trace_descriptor_stability_analysis.md").write_text(
        report, encoding="utf-8"
    )
    with (OUTPUT_DIR / "marvel_learned_trace_descriptor_stability_analysis.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump({"rows": rows, "axis_rows": axis_rows, "missing": missing}, handle, indent=2)
        handle.write("\n")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
