"""Patch264 MPE linear-vs-MLP actor audit.

This analyzer asks a narrow question: whether replacing the Patch235 linear
gene executor with a plain MLP actor is enough to repair the low-dimensional
behavior bottleneck observed in MPE.  It only reads already-completed real MPE
rollout summaries.  Descriptor targets are not actor inputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_ROOT = ROOT / "results" / "patch235_mpe_gene_executor_axis_gate"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch264_mpe_mlp_actor_audit_2026-06-23"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--linear-glob", default="patch264_linear_b72_s*/run_summary.json")
    parser.add_argument("--mlp-glob", default="patch264_mlp_h64_b72_s*/run_summary.json")
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _seed_from_run(run_name: str) -> str:
    marker = "_s"
    if marker not in run_name:
        return run_name
    return run_name.rsplit(marker, 1)[-1]


def _row(path: Path, architecture: str) -> dict[str, Any]:
    payload = _read_json(path)
    archive = payload.get("archive") or {}
    stats = (payload.get("stats_by_mode") or {}).get("per_agent_gene") or {}
    hidden = (payload.get("stats_by_mode") or {}).get("hidden_gene") or {}
    variance = ((payload.get("variance_dashboard") or {}).get("per_agent_gene") or {})
    return {
        "run_name": str(payload.get("run_name", path.parent.name)),
        "seed": _seed_from_run(str(payload.get("run_name", path.parent.name))),
        "architecture": architecture,
        "passed": bool(payload.get("passed", False)),
        "cell_count": int(archive.get("cell_count", 0)),
        "qd_score": float(archive.get("qd_score", 0.0)),
        "expected_l2_mean": float(stats.get("expected_l2_mean", 0.0)),
        "descriptor_spread_mean": float(stats.get("descriptor_pairwise_l2_mean", 0.0)),
        "quality_mean": float(stats.get("quality_mean", 0.0)),
        "same_cell": float(stats.get("same_cell", 0.0)),
        "adjacent_cell": float(stats.get("adjacent_cell", 0.0)),
        "gene_realized_corr_mean": float(stats.get("gene_realized_corr_mean", 0.0)),
        "hidden_expected_l2_mean": float(hidden.get("expected_l2_mean", 0.0)),
        "hidden_descriptor_spread_mean": float(hidden.get("descriptor_pairwise_l2_mean", 0.0)),
        "l2_gap_vs_best_ablation": float(payload.get("expected_l2_gap_vs_best_ablation", 0.0)),
        "spread_gap_vs_hidden_or_no_gene": float(
            payload.get("descriptor_spread_gap_vs_best_hidden_or_no_gene", 0.0)
        ),
        "quality_gap_vs_best_ablation": float(payload.get("quality_gap_vs_best_ablation", 0.0)),
        "per_agent_contribution_variance": float(variance.get("mean_per_agent_contribution_variance", 0.0)),
        "per_step_action_variance_mean": float(variance.get("mean_per_step_action_variance_mean", 0.0)),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    keys = [
        "passed",
        "cell_count",
        "qd_score",
        "expected_l2_mean",
        "descriptor_spread_mean",
        "quality_mean",
        "same_cell",
        "adjacent_cell",
        "gene_realized_corr_mean",
        "l2_gap_vs_best_ablation",
        "spread_gap_vs_hidden_or_no_gene",
        "quality_gap_vs_best_ablation",
        "per_agent_contribution_variance",
        "per_step_action_variance_mean",
    ]
    out: dict[str, Any] = {"count": len(rows)}
    for key in keys:
        values = [float(row[key]) for row in rows]
        out[f"{key}_mean"] = float(mean(values))
        out[f"{key}_min"] = float(min(values))
        out[f"{key}_max"] = float(max(values))
    return out


def _paired(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_seed: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(str(row["seed"]), {})[str(row["architecture"])] = row
    pairs = []
    for seed, group in sorted(by_seed.items()):
        linear = group.get("linear")
        mlp = group.get("mlp")
        if not linear or not mlp:
            continue
        pairs.append(
            {
                "seed": seed,
                "delta_cell_count_mlp_minus_linear": int(mlp["cell_count"]) - int(linear["cell_count"]),
                "delta_qd_score_mlp_minus_linear": float(mlp["qd_score"]) - float(linear["qd_score"]),
                "delta_expected_l2_linear_minus_mlp": float(linear["expected_l2_mean"]) - float(mlp["expected_l2_mean"]),
                "delta_descriptor_spread_mlp_minus_linear": float(mlp["descriptor_spread_mean"])
                - float(linear["descriptor_spread_mean"]),
                "delta_quality_mlp_minus_linear": float(mlp["quality_mean"]) - float(linear["quality_mean"]),
                "delta_adjacent_cell_mlp_minus_linear": float(mlp["adjacent_cell"]) - float(linear["adjacent_cell"]),
            }
        )
    return pairs


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}"


def _write_markdown(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Patch264 MPE MLP actor audit",
        "",
        "Date: 2026-06-23",
        "",
        "## Question",
        "",
        "Is the weak 2D MPE result mainly caused by the Patch235 linear actor, and does a plain MLP actor fix it?",
        "",
        "## Setup",
        "",
        "Both variants use real `mpe2.simple_spread_v3` rollout, the Patch235 gene-conditioned executor contract, and no descriptor target in actor input.",
        "",
        "```text",
        "linear: train_episodes=72, eval_genes=6, seeds=235001/235002/235003",
        "mlp:    train_episodes=72, eval_genes=6, hidden_dim=64, seeds=235001/235002/235003",
        "```",
        "",
        "## Aggregate",
        "",
        "| architecture | pass | cells | QD | L2 | spread | quality | same | adjacent | L2 gap vs ablation | spread gap | action var |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for architecture in ("linear", "mlp"):
        agg = payload["aggregate"][architecture]
        lines.append(
            "| "
            + architecture
            + " | "
            + " | ".join(
                [
                    _fmt(agg["passed_mean"]),
                    _fmt(agg["cell_count_mean"]),
                    _fmt(agg["qd_score_mean"]),
                    _fmt(agg["expected_l2_mean_mean"]),
                    _fmt(agg["descriptor_spread_mean_mean"]),
                    _fmt(agg["quality_mean_mean"]),
                    _fmt(agg["same_cell_mean"]),
                    _fmt(agg["adjacent_cell_mean"]),
                    _fmt(agg["l2_gap_vs_best_ablation_mean"]),
                    _fmt(agg["spread_gap_vs_hidden_or_no_gene_mean"]),
                    _fmt(agg["per_step_action_variance_mean_mean"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Paired deltas",
            "",
            "| seed | Δcells | ΔQD | ΔL2(linear-MLP) | Δspread | Δquality | Δadjacent |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["paired_deltas"]:
        lines.append(
            "| "
            + str(row["seed"])
            + " | "
            + " | ".join(
                [
                    _fmt(row["delta_cell_count_mlp_minus_linear"]),
                    _fmt(row["delta_qd_score_mlp_minus_linear"]),
                    _fmt(row["delta_expected_l2_linear_minus_mlp"]),
                    _fmt(row["delta_descriptor_spread_mlp_minus_linear"]),
                    _fmt(row["delta_quality_mlp_minus_linear"]),
                    _fmt(row["delta_adjacent_cell_mlp_minus_linear"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "Accept the user's correction in a bounded form: the earlier low-dimensional 2D diagnosis was too broad. The current MPE executor was also limited by a small linear actor, so actor expressivity deserves a real ablation.",
            "",
            "Do not keep plain MLP as the next default. It improves mean L2, quality, QD, cells, and adjacent-cell rate, but it also reduces descriptor spread and nearly matches hidden-gene behavior in most rows. This is not yet a gene-controllable repertoire executor.",
            "",
            "Next mechanism: test a gene-gated or FiLM-style MLP actor that makes gene/subtarget modulation explicit, before scaling the actor change to VMAS.",
        ]
    )
    (output_dir / "patch264_mpe_mlp_actor_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    rows.extend(_row(path, "linear") for path in sorted(results_root.glob(str(args.linear_glob))))
    rows.extend(_row(path, "mlp") for path in sorted(results_root.glob(str(args.mlp_glob))))
    aggregate = {
        "linear": _aggregate([row for row in rows if row["architecture"] == "linear"]),
        "mlp": _aggregate([row for row in rows if row["architecture"] == "mlp"]),
    }
    paired = _paired(rows)
    decision = {
        "plain_mlp_kept_as_default": False,
        "user_2d_linear_bottleneck_claim": "partially_supported",
        "reason": (
            "MLP improves mean L2/QD/cells/adjacent-cell but compresses spread and remains nearly tied "
            "to hidden-gene ablations; the next actor must force gene-conditioned modulation."
        ),
        "next_patch": "gene_gated_or_film_mlp_actor_before_vmas_scaling",
    }
    payload = {
        "schema": "md_qd_swarm_patch264_mpe_mlp_actor_audit_v1",
        "rows": rows,
        "aggregate": aggregate,
        "paired_deltas": paired,
        "decision": decision,
        "artifact_paths": {
            "summary_json": str(output_dir / "patch264_mpe_mlp_actor_audit_summary.json"),
            "summary_md": str(output_dir / "patch264_mpe_mlp_actor_audit.md"),
        },
    }
    write_json(output_dir / "patch264_mpe_mlp_actor_audit_summary.json", payload)
    _write_markdown(output_dir, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
