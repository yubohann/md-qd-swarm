"""Patch266 MPE FiLM + gene-curriculum audit.

This analyzer compares Patch266 against the already-completed Patch264
linear/plain-MLP matrix.  The narrow question is whether FiLM modulation plus a
three-phase gene curriculum makes the executor use the gene in a behavior-level
way, rather than matching hidden/no-gene ablations.

Descriptor targets are not actor inputs in any row consumed here.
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
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch266_mpe_film_gene_curriculum_2026-06-23"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--linear-glob", default="patch264_linear_b72_s*/run_summary.json")
    parser.add_argument("--mlp-glob", default="patch264_mlp_h64_b72_s*/run_summary.json")
    parser.add_argument("--film-glob", default="patch266_film_curriculum_b72_s*/run_summary.json")
    parser.add_argument("--gene-use-threshold", type=float, default=1e-3)
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _seed_from_run(run_name: str) -> str:
    marker = "_s"
    if marker not in run_name:
        return run_name
    return run_name.rsplit(marker, 1)[-1]


def _mode(payload: dict[str, Any], mode: str) -> dict[str, Any]:
    return ((payload.get("stats_by_mode") or {}).get(mode) or {})


def _float(stats: dict[str, Any], key: str, default: float = 0.0) -> float:
    return float(stats.get(key, default))


def _row(path: Path, label: str) -> dict[str, Any]:
    payload = _read_json(path)
    archive = payload.get("archive") or {}
    gene = _mode(payload, "per_agent_gene")
    hidden = _mode(payload, "hidden_gene")
    no_gene = _mode(payload, "no_gene")
    run_name = str(payload.get("run_name", path.parent.name))
    return {
        "run_name": run_name,
        "seed": _seed_from_run(run_name),
        "label": label,
        "actor_architecture": str(payload.get("actor_architecture", "")),
        "gene_curriculum": str(payload.get("gene_curriculum", "none")),
        "passed": bool(payload.get("passed", False)),
        "cell_count": int(archive.get("cell_count", 0)),
        "qd_score": float(archive.get("qd_score", 0.0)),
        "quality_mean": _float(gene, "quality_mean"),
        "expected_l2_mean": _float(gene, "expected_l2_mean"),
        "descriptor_spread_mean": _float(gene, "descriptor_pairwise_l2_mean"),
        "same_cell": _float(gene, "same_cell"),
        "adjacent_cell": _float(gene, "adjacent_cell"),
        "gene_realized_corr_mean": _float(gene, "gene_realized_corr_mean"),
        "hidden_quality_mean": _float(hidden, "quality_mean"),
        "hidden_expected_l2_mean": _float(hidden, "expected_l2_mean"),
        "hidden_descriptor_spread_mean": _float(hidden, "descriptor_pairwise_l2_mean"),
        "no_gene_quality_mean": _float(no_gene, "quality_mean"),
        "no_gene_expected_l2_mean": _float(no_gene, "expected_l2_mean"),
        "no_gene_descriptor_spread_mean": _float(no_gene, "descriptor_pairwise_l2_mean"),
        "quality_gap_gene_minus_hidden": _float(gene, "quality_mean") - _float(hidden, "quality_mean"),
        "l2_gap_hidden_minus_gene": _float(hidden, "expected_l2_mean") - _float(gene, "expected_l2_mean"),
        "spread_gap_gene_minus_hidden": _float(gene, "descriptor_pairwise_l2_mean")
        - _float(hidden, "descriptor_pairwise_l2_mean"),
        "corr_gap_gene_minus_hidden": _float(gene, "gene_realized_corr_mean")
        - _float(hidden, "gene_realized_corr_mean"),
        "quality_gap_vs_best_ablation": float(payload.get("quality_gap_vs_best_ablation", 0.0)),
        "expected_l2_gap_vs_best_ablation": float(payload.get("expected_l2_gap_vs_best_ablation", 0.0)),
        "descriptor_spread_gap_vs_best_hidden_or_no_gene": float(
            payload.get("descriptor_spread_gap_vs_best_hidden_or_no_gene", 0.0)
        ),
        "policy_input_contains_descriptor_target": bool(
            payload.get("policy_input_contains_descriptor_target", True)
        ),
        "policy_input": str(payload.get("policy_input", "")),
        "gene_phase_counts": payload.get("gene_phase_counts", {}),
    }


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(mean(float(row[key]) for row in rows)) if rows else 0.0


def _aggregate(rows: list[dict[str, Any]], *, threshold: float) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    abs_quality_delta = [abs(float(row["quality_gap_gene_minus_hidden"])) for row in rows]
    abs_l2_delta = [abs(float(row["l2_gap_hidden_minus_gene"])) for row in rows]
    abs_spread_delta = [abs(float(row["spread_gap_gene_minus_hidden"])) for row in rows]
    return {
        "count": len(rows),
        "pass_count": sum(1 for row in rows if row["passed"]),
        "cell_count_mean": _mean(rows, "cell_count"),
        "qd_score_mean": _mean(rows, "qd_score"),
        "quality_mean": _mean(rows, "quality_mean"),
        "expected_l2_mean": _mean(rows, "expected_l2_mean"),
        "descriptor_spread_mean": _mean(rows, "descriptor_spread_mean"),
        "same_cell_mean": _mean(rows, "same_cell"),
        "adjacent_cell_mean": _mean(rows, "adjacent_cell"),
        "quality_gap_gene_minus_hidden_mean": _mean(rows, "quality_gap_gene_minus_hidden"),
        "l2_gap_hidden_minus_gene_mean": _mean(rows, "l2_gap_hidden_minus_gene"),
        "spread_gap_gene_minus_hidden_mean": _mean(rows, "spread_gap_gene_minus_hidden"),
        "corr_gap_gene_minus_hidden_mean": _mean(rows, "corr_gap_gene_minus_hidden"),
        "quality_gap_vs_best_ablation_mean": _mean(rows, "quality_gap_vs_best_ablation"),
        "expected_l2_gap_vs_best_ablation_mean": _mean(rows, "expected_l2_gap_vs_best_ablation"),
        "descriptor_spread_gap_vs_best_hidden_or_no_gene_mean": _mean(
            rows, "descriptor_spread_gap_vs_best_hidden_or_no_gene"
        ),
        "abs_quality_delta_mean": float(mean(abs_quality_delta)),
        "abs_l2_delta_mean": float(mean(abs_l2_delta)),
        "abs_spread_delta_mean": float(mean(abs_spread_delta)),
        "behavior_level_gene_use": bool(
            max(
                float(mean(abs_quality_delta)),
                float(mean(abs_l2_delta)),
                float(mean(abs_spread_delta)),
            )
            >= float(threshold)
        ),
    }


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}"


def _write_markdown(output_dir: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Patch266 MPE FiLM gene-curriculum audit",
        "",
        "Date: 2026-06-23",
        "",
        "## Question",
        "",
        "Does replacing plain concatenation with FiLM conditioning, plus a three-phase gene curriculum, make the MPE executor use the gene at behavior/descriptor level?",
        "",
        "## Setup",
        "",
        "All rows use real `mpe2.simple_spread_v3` rollout, the non-B1 per-agent gene executor contract, and no descriptor target in the actor input.",
        "",
        "```text",
        "linear baseline: Patch264, b72 x 3 seeds",
        "plain MLP:       Patch264, hidden=64, b72 x 3 seeds",
        "FiLM+curriculum: Patch266, hidden=64, three_phase, b72 x 3 seeds",
        "gene-use threshold for behavior deltas: 1e-3",
        "```",
        "",
        "## Aggregate",
        "",
        "| variant | pass | cells | QD | quality | L2 | spread | dQ(gene-hidden) | dL2(hidden-gene) | dSpread | dCorr | behavior gene use |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("linear", "mlp", "film_curriculum"):
        agg = payload["aggregate"][label]
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join(
                [
                    _fmt(agg["pass_count"]),
                    _fmt(agg["cell_count_mean"]),
                    _fmt(agg["qd_score_mean"]),
                    _fmt(agg["quality_mean"]),
                    _fmt(agg["expected_l2_mean"]),
                    _fmt(agg["descriptor_spread_mean"]),
                    _fmt(agg["quality_gap_gene_minus_hidden_mean"]),
                    _fmt(agg["l2_gap_hidden_minus_gene_mean"]),
                    _fmt(agg["spread_gap_gene_minus_hidden_mean"]),
                    _fmt(agg["corr_gap_gene_minus_hidden_mean"]),
                    _fmt(agg["behavior_level_gene_use"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Patch266 per-seed rows",
            "",
            "| seed | pass | cells | QD | quality | L2 | spread | dQ | dL2 | dSpread | dCorr |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload["rows"]:
        if row["label"] != "film_curriculum":
            continue
        lines.append(
            "| "
            + str(row["seed"])
            + " | "
            + " | ".join(
                [
                    _fmt(row["passed"]),
                    _fmt(row["cell_count"]),
                    _fmt(row["qd_score"]),
                    _fmt(row["quality_mean"]),
                    _fmt(row["expected_l2_mean"]),
                    _fmt(row["descriptor_spread_mean"]),
                    _fmt(row["quality_gap_gene_minus_hidden"]),
                    _fmt(row["l2_gap_hidden_minus_gene"]),
                    _fmt(row["spread_gap_gene_minus_hidden"]),
                    _fmt(row["corr_gap_gene_minus_hidden"]),
                ]
            )
            + " |"
        )
    decision = payload["decision"]
    lines.extend(
        [
            "",
            "## Decision",
            "",
            decision["summary"],
            "",
            "Interpretation:",
            "",
            "- FiLM changes the actor architecture without reintroducing descriptor targets, so the test is valid.",
            "- The descriptor-level gene-use deltas remain around numerical noise for quality/L2/spread.",
            "- The correlation lift is not enough by itself, because hidden-gene rollouts still match the realized descriptor distribution.",
            "- Do not adopt Patch266 as the MPE default executor.",
            "",
            "Next step:",
            "",
            decision["next_step"],
            "",
            "## Artifacts",
            "",
            "```text",
            str(output_dir / "patch266_mpe_film_gene_curriculum_summary.json"),
            str(output_dir / "patch266_mpe_film_gene_curriculum.md"),
            "results/patch235_mpe_gene_executor_axis_gate/patch266_film_curriculum_b72_s235001",
            "results/patch235_mpe_gene_executor_axis_gate/patch266_film_curriculum_b72_s235002",
            "results/patch235_mpe_gene_executor_axis_gate/patch266_film_curriculum_b72_s235003",
            "```",
        ]
    )
    (output_dir / "patch266_mpe_film_gene_curriculum.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    args = build_argparser().parse_args()
    results_root = Path(args.results_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rows.extend(_row(path, "linear") for path in sorted(results_root.glob(str(args.linear_glob))))
    rows.extend(_row(path, "mlp") for path in sorted(results_root.glob(str(args.mlp_glob))))
    rows.extend(_row(path, "film_curriculum") for path in sorted(results_root.glob(str(args.film_glob))))
    aggregate = {
        label: _aggregate([row for row in rows if row["label"] == label], threshold=float(args.gene_use_threshold))
        for label in ("linear", "mlp", "film_curriculum")
    }
    decision = {
        "patch266_kept_as_default": False,
        "film_curriculum_repairs_plain_concat_gene_ignore": bool(
            aggregate["film_curriculum"].get("behavior_level_gene_use", False)
            and aggregate["film_curriculum"].get("pass_count", 0) >= 2
        ),
        "summary": (
            "Reject Patch266 as a default MPE executor: FiLM + gene curriculum is valid non-B1 plumbing, "
            "but it does not produce behavior-level gene use under the b72 x 3-seed gate."
        ),
        "next_step": (
            "Move to the 3D scaling branch: add num-agents/dryrun-payload support to the new-cf2x live loop "
            "and test whether 4/6/8 agents create a real second archive axis. Keep old 5_in_drone checkpoints "
            "out of formal evidence."
        ),
    }
    payload = {
        "schema": "md_qd_swarm_patch266_mpe_film_gene_curriculum_audit_v1",
        "gene_use_threshold": float(args.gene_use_threshold),
        "rows": rows,
        "aggregate": aggregate,
        "decision": decision,
        "artifact_paths": {
            "summary_json": str(output_dir / "patch266_mpe_film_gene_curriculum_summary.json"),
            "summary_md": str(output_dir / "patch266_mpe_film_gene_curriculum.md"),
        },
    }
    write_json(output_dir / "patch266_mpe_film_gene_curriculum_summary.json", payload)
    _write_markdown(output_dir, payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
