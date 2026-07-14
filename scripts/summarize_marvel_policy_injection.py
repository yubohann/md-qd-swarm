"""Summarize Patch113 MARVEL candidate-policy injection audits."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        default="results/public_benchmarks/marvel_policy_injection_patch113_*_s*_top*/marvel_policy_injection_audit.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch113_marvel_policy_injection_audit")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def _stdev(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _label(path: Path) -> str:
    name = path.parent.name
    match = re.search(r"patch113_(mdqd|random|age2)_s", name)
    if not match:
        return name
    return {"mdqd": "MD-QD-Swarm", "random": "random", "age2": "pymoo AGE2"}[match.group(1)]


def _seed(path: Path) -> int | None:
    match = re.search(r"_s(\d+)_", path.parent.name)
    return int(match.group(1)) if match else None


def _rows_for_report(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows: list[dict[str, Any]] = []
    for candidate in payload.get("candidate_summaries") or []:
        aggregates = candidate.get("policy_aggregates") or {}
        for policy_label, aggregate in sorted(aggregates.items()):
            rows.append(
                {
                    "path": str(path),
                    "source": _label(path),
                    "seed": _seed(path),
                    "ok": bool(payload.get("ok")),
                    "candidate_id": candidate.get("candidate_id"),
                    "policy": policy_label,
                    "mean_explored_rate": float(aggregate.get("mean_explored_rate", 0.0)),
                    "mean_success_rate": float(aggregate.get("mean_success_rate", 0.0)),
                    "mean_overlap_ratio": float(aggregate.get("mean_overlap_ratio", 0.0)),
                    "mean_injected_policy_score": float(aggregate.get("mean_injected_policy_score", 0.0)),
                }
            )
    return rows


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["source"]), str(row["policy"])), []).append(row)
    out = []
    for (source, policy), items in sorted(grouped.items()):
        explored = [float(item["mean_explored_rate"]) for item in items]
        success = [float(item["mean_success_rate"]) for item in items]
        overlap = [float(item["mean_overlap_ratio"]) for item in items]
        score = [float(item["mean_injected_policy_score"]) for item in items]
        out.append(
            {
                "source": source,
                "policy": policy,
                "row_count": len(items),
                "seeds": sorted({item.get("seed") for item in items if item.get("seed") is not None}),
                "mean_explored_rate_mean": _mean(explored),
                "mean_explored_rate_stdev": _stdev(explored),
                "mean_success_rate_mean": _mean(success),
                "mean_success_rate_stdev": _stdev(success),
                "mean_overlap_ratio_mean": _mean(overlap),
                "mean_overlap_ratio_stdev": _stdev(overlap),
                "mean_injected_policy_score_mean": _mean(score),
                "mean_injected_policy_score_stdev": _stdev(score),
            }
        )
    return out


def _write_markdown(payload: dict[str, Any], output_dir: Path) -> None:
    lines = [
        "# Patch113 MARVEL Policy Injection Audit Summary",
        "",
        "This patch checks whether the official MARVEL `TestWorker` can execute a candidate-specific policy object.",
        "The injected policy is a deterministic candidate-gene heuristic, not a trained MARVEL neural checkpoint.",
        "",
        "| Source | Policy | Rows | Seeds | Explored | Success | Overlap | Score |",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for row in sorted(
        payload.get("aggregates", []),
        key=lambda item: (item.get("source", ""), item.get("policy", "")),
    ):
        lines.append(
            "| "
            f"{row['source']} | "
            f"{row['policy']} | "
            f"{row['row_count']} | "
            f"{','.join(str(item) for item in row['seeds'])} | "
            f"{row['mean_explored_rate_mean']:.6f} +/- {row['mean_explored_rate_stdev']:.6f} | "
            f"{row['mean_success_rate_mean']:.6f} +/- {row['mean_success_rate_stdev']:.6f} | "
            f"{row['mean_overlap_ratio_mean']:.6f} +/- {row['mean_overlap_ratio_stdev']:.6f} | "
            f"{row['mean_injected_policy_score_mean']:.6f} +/- {row['mean_injected_policy_score_stdev']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            "- Keep as API feasibility evidence: candidate-specific policy objects can be injected into the official MARVEL TestWorker.",
            "- Do not promote as an optimizer win: the heuristic injected policies are weaker than the official checkpoint in this smoke.",
            "- Direct local MD-QD/MAPPO checkpoint injection remains unsupported because MARVEL uses a graph/frontier observation and action-logit contract.",
            "- The next credible MARVEL policy-level route is MARVEL-compatible retraining, fine-tuning, or distillation conditioned by MD-QD candidate genes.",
        ]
    )
    (output_dir / "marvel_policy_injection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    decision = [
        "# Patch113 Decision",
        "",
        "Patch113 is kept as benchmark-interface evidence, not as algorithmic superiority evidence.",
        "",
        "The unmodified official MARVEL `TestWorker` accepts a candidate-specific policy object and runs it end to end. This closes the narrow API feasibility question left by Patch111/112, where every candidate reused the official checkpoint and only changed official parameters.",
        "",
        "The result is also a limitation: the injected candidate-gene heuristic policy is weaker than the official checkpoint in the seed-7 smoke for MD-QD, random, and pymoo AGE2 sources. Therefore the paper must still state that policy-level official MARVEL evaluation needs MARVEL-compatible retraining, fine-tuning, or distillation before it can support a candidate-policy benchmark claim.",
        "",
        "Decision: keep Patch113 as a verified official policy-object injection path and a future-work contract; do not use it as a performance win.",
    ]
    (output_dir / "patch113_decision.md").write_text("\n".join(decision) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    paths = sorted(root.glob(args.pattern))
    rows = []
    for path in paths:
        rows.extend(_rows_for_report(path))
    payload = {
        "schema": "md_qd_swarm_marvel_policy_injection_summary_v1",
        "paths": [str(path) for path in paths],
        "rows": rows,
        "aggregates": _aggregate(rows),
        "ok": bool(paths and rows and all(row.get("ok") for row in rows)),
        "claim_boundary": [
            "candidate policy object injection into official MARVEL TestWorker is executable",
            "injected policy is deterministic heuristic, not trained official MARVEL PolicyNet",
            "direct local MD-QD/MAPPO checkpoint injection remains unsupported without translation",
            "not an optimizer win; official checkpoint remains stronger in the smoke",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_policy_injection_summary.json", payload)
    _write_markdown(payload, output_dir)
    write_json(
        output_dir / "patch113_decision.json",
        {
            "schema": "md_qd_swarm_patch_decision_v1",
            "patch": 113,
            "decision": "keep_interface_evidence_not_optimizer_default",
            "summary": payload,
        },
    )
    print({"count": len(rows), "output": str(output_dir), "ok": payload["ok"]})
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
