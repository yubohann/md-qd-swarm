"""Patch203 DNS-style unstructured QD pressure audit.

This is a retrospective audit over real RL rollout records.  It does not create
new controller evidence.  Its purpose is to test whether the unstable spread in
Patch195/201/202 is mainly caused by fixed grid competition, or by the RL
executor failing to produce a broad enough realized-descriptor cloud.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


DEFAULT_GLOBS = [
    "results/patch192_per_agent_gene_executor_smoke/patch195_component_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch201_archive_cell_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch202_patch195_fixed_b72_10seed_s2314*/evaluations.jsonl",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch203_dns_unstructured_qd_pressure_2026-06-23")
    parser.add_argument("--bins", default="3,4,6")
    parser.add_argument("--novelty-k", type=int, default=5)
    return parser


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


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


def _descriptor(record: dict[str, Any]) -> tuple[float, ...]:
    values = ((record.get("descriptor") or {}).get("values") or record.get("descriptor_values") or [])
    if not values:
        raise ValueError(f"record lacks descriptor values: {record.get('candidate_id')}")
    return tuple(float(x) for x in values)


def _quality(record: dict[str, Any]) -> float:
    if "quality" in record:
        return float(record["quality"])
    metrics = record.get("metrics") or {}
    return float(metrics.get("success_rate", 0.0)) + 0.35 * float(metrics.get("coverage_rate", 0.0))


def _run_id_from_path(path: Path) -> str:
    return path.parent.name


def _family_from_run(run_id: str) -> str:
    if run_id.startswith("patch195_"):
        return "patch195_recent_memory"
    if run_id.startswith("patch201_"):
        return "patch201_archive_cell"
    if run_id.startswith("patch202_"):
        return "patch202_patch195_10seed"
    return "other"


def _cell_id(descriptor: tuple[float, ...], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, value * bins))) for value in descriptor)


def _pairwise_mean(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    distances = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            distances.append(float(np.linalg.norm(arr[i] - arr[j])))
    return float(np.mean(distances)) if distances else 0.0


def _novelty_scores(descriptors: np.ndarray, k: int) -> np.ndarray:
    if len(descriptors) <= 1:
        return np.zeros(len(descriptors), dtype=float)
    scores = []
    nearest_count = max(1, min(int(k), len(descriptors) - 1))
    for i, current in enumerate(descriptors):
        distances = [
            float(np.linalg.norm(current - descriptors[j]))
            for j in range(len(descriptors))
            if j != i
        ]
        scores.append(float(np.mean(sorted(distances)[:nearest_count])))
    return np.asarray(scores, dtype=float)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo = float(np.min(values)) if len(values) else 0.0
    hi = float(np.max(values)) if len(values) else 0.0
    if hi - lo <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def _grid_elites(records: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    cells: dict[tuple[int, ...], dict[str, Any]] = {}
    for record in records:
        descriptor = record["_descriptor"]
        cell = _cell_id(descriptor, bins)
        old = cells.get(cell)
        if old is None or record["_quality"] > old["_quality"]:
            cells[cell] = record
    return list(cells.values())


def _quality_top(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    return sorted(records, key=lambda row: row["_quality"], reverse=True)[:count]


def _novelty_top(records: list[dict[str, Any]], count: int, novelty: np.ndarray) -> list[dict[str, Any]]:
    indexed = list(enumerate(records))
    return [row for _, row in sorted(indexed, key=lambda item: (novelty[item[0]], item[1]["_quality"]), reverse=True)[:count]]


def _dns_like_top(records: list[dict[str, Any]], count: int, novelty: np.ndarray) -> list[dict[str, Any]]:
    qualities = np.asarray([row["_quality"] for row in records], dtype=float)
    qn = _normalize(qualities)
    nn = _normalize(novelty)
    dominated_counts = []
    for i in range(len(records)):
        dominated = 0
        for j in range(len(records)):
            if i == j:
                continue
            better_or_equal = qn[j] >= qn[i] and nn[j] >= nn[i]
            strictly_better = qn[j] > qn[i] or nn[j] > nn[i]
            dominated += int(better_or_equal and strictly_better)
        dominated_counts.append(dominated)
    max_dom = max(1, max(dominated_counts) if dominated_counts else 1)
    scored = []
    for idx, row in enumerate(records):
        density_penalty = dominated_counts[idx] / float(max_dom)
        score = 0.55 * qn[idx] + 0.45 * nn[idx] - 0.20 * density_penalty
        scored.append((score, nn[idx], qn[idx], row))
    return [row for _, _, _, row in sorted(scored, reverse=True)[:count]]


def _summarize_selection(
    *,
    label: str,
    records: list[dict[str, Any]],
    bins: int,
) -> dict[str, Any]:
    if not records:
        return {
            "selector": label,
            "selected_count": 0,
            "grid_cell_count": 0,
            "qd_score": 0.0,
            "quality_mean": 0.0,
            "expected_l2_mean": 0.0,
            "descriptor_pairwise_l2_mean": 0.0,
        }
    descriptors = np.asarray([row["_descriptor"] for row in records], dtype=float)
    cells = {_cell_id(row["_descriptor"], bins) for row in records}
    return {
        "selector": label,
        "selected_count": int(len(records)),
        "grid_cell_count": int(len(cells)),
        "qd_score": float(sum(max(0.0, row["_quality"]) for row in records)),
        "quality_mean": float(np.mean([row["_quality"] for row in records])),
        "expected_l2_mean": float(np.mean([float(row.get("expected_l2", 0.0)) for row in records])),
        "descriptor_pairwise_l2_mean": _pairwise_mean(descriptors),
    }


def _audit_contract(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": int(len(records)),
        "uses_rl_policy_true": int(sum(1 for row in records if row.get("uses_rl_policy") is True)),
        "uses_analytic_trajectory_false": int(sum(1 for row in records if row.get("uses_analytic_trajectory") is False)),
        "uses_handwritten_controller_false": int(sum(1 for row in records if row.get("uses_handwritten_controller") is False)),
        "policy_input_excludes_descriptor_target": int(
            sum(1 for row in records if row.get("policy_input_contains_descriptor_target") is False)
        ),
    }


def _load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path_text in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(path_text)
            run_id = _run_id_from_path(path)
            for index, record in enumerate(_read_jsonl(path)):
                item = dict(record)
                item["_source_path"] = str(path)
                item["_run_id"] = run_id
                item["_family"] = _family_from_run(run_id)
                item["_row_index"] = index
                item["_descriptor"] = _descriptor(item)
                item["_quality"] = _quality(item)
                rows.append(item)
    return rows


def main() -> int:
    args = build_argparser().parse_args()
    patterns = args.input_glob or DEFAULT_GLOBS
    bins_values = [int(item.strip()) for item in str(args.bins).split(",") if item.strip()]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(patterns)
    if not records:
        raise RuntimeError("no records matched Patch203 input globs")
    contract = _audit_contract(records)
    contract_ok = (
        contract["records"]
        == contract["uses_rl_policy_true"]
        == contract["uses_analytic_trajectory_false"]
        == contract["uses_handwritten_controller_false"]
        == contract["policy_input_excludes_descriptor_target"]
    )
    if not contract_ok:
        raise RuntimeError(f"contract failed; refusing DNS audit over mixed/non-RL records: {contract}")

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        groups.setdefault((row["_family"], row["_run_id"]), []).append(row)

    for bins in bins_values:
        for (family, run_id), rows in sorted(groups.items()):
            descriptors = np.asarray([row["_descriptor"] for row in rows], dtype=float)
            novelty = _novelty_scores(descriptors, int(args.novelty_k))
            grid_records = _grid_elites(rows, bins)
            count = max(1, len(grid_records))
            selectors = {
                "grid_map_elites": grid_records,
                "quality_top_k": _quality_top(rows, count),
                "novelty_top_k": _novelty_top(rows, count, novelty),
                "dns_like_qn_novelty": _dns_like_top(rows, count, novelty),
            }
            for selector, selected in selectors.items():
                summary = _summarize_selection(label=selector, records=selected, bins=bins)
                summary.update(
                    {
                        "family": family,
                        "run_id": run_id,
                        "bins": int(bins),
                        "candidate_count": int(len(rows)),
                        "selection_budget": int(count),
                    }
                )
                summary_rows.append(summary)
                for item in selected:
                    detail_rows.append(
                        {
                            "family": family,
                            "run_id": run_id,
                            "bins": int(bins),
                            "selector": selector,
                            "candidate_id": item.get("candidate_id", f"{run_id}:{item['_row_index']}"),
                            "quality": float(item["_quality"]),
                            "expected_l2": float(item.get("expected_l2", 0.0)),
                            "descriptor": json.dumps(item["_descriptor"]),
                            "grid_cell": json.dumps(_cell_id(item["_descriptor"], bins)),
                        }
                    )

    aggregate_rows: list[dict[str, Any]] = []
    by_key: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in summary_rows:
        by_key.setdefault((row["family"], int(row["bins"]), row["selector"]), []).append(row)
    for (family, bins, selector), rows in sorted(by_key.items()):
        aggregate_rows.append(
            {
                "family": family,
                "bins": bins,
                "selector": selector,
                "runs": int(len(rows)),
                "selected_count_mean": float(np.mean([row["selected_count"] for row in rows])),
                "grid_cell_count_mean": float(np.mean([row["grid_cell_count"] for row in rows])),
                "qd_score_mean": float(np.mean([row["qd_score"] for row in rows])),
                "quality_mean": float(np.mean([row["quality_mean"] for row in rows])),
                "expected_l2_mean": float(np.mean([row["expected_l2_mean"] for row in rows])),
                "descriptor_pairwise_l2_mean": float(np.mean([row["descriptor_pairwise_l2_mean"] for row in rows])),
            }
        )

    payload = {
        "schema": "md_qd_swarm_patch203_dns_unstructured_qd_pressure_v1",
        "description": "Retrospective DNS-style pressure test over real RL rollout records.",
        "contract": contract,
        "input_globs": patterns,
        "bins": bins_values,
        "novelty_k": int(args.novelty_k),
        "aggregate": aggregate_rows,
    }
    _write_json(output_dir / "patch203_dns_unstructured_qd_pressure.json", payload)
    _write_csv(output_dir / "summary_by_run.csv", summary_rows)
    _write_csv(output_dir / "aggregate.csv", aggregate_rows)
    _write_csv(output_dir / "selected_records.csv", detail_rows)

    md_lines = [
        "# Patch203 DNS-style unstructured QD pressure audit",
        "",
        "This audit uses only records that satisfy the real RL rollout contract.",
        "",
        "```text",
        f"records = {contract['records']}",
        f"uses_rl_policy_true = {contract['uses_rl_policy_true']}",
        f"uses_analytic_trajectory_false = {contract['uses_analytic_trajectory_false']}",
        f"uses_handwritten_controller_false = {contract['uses_handwritten_controller_false']}",
        f"policy_input_excludes_descriptor_target = {contract['policy_input_excludes_descriptor_target']}",
        "```",
        "",
        "| Family | Bins | Selector | Runs | Mean cells | Mean QD | Mean quality | Mean L2 | Mean spread |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        md_lines.append(
            "| {family} | {bins} | {selector} | {runs} | {grid_cell_count_mean:.2f} | "
            "{qd_score_mean:.4f} | {quality_mean:.4f} | {expected_l2_mean:.4f} | "
            "{descriptor_pairwise_l2_mean:.4f} |".format(**row)
        )
    md_lines.extend(
        [
            "",
            "Interpretation rule:",
            "",
            "```text",
            "If DNS/novelty selectors strongly improve spread at similar quality, fixed grid competition is a likely bottleneck.",
            "If they do not, the RL executor itself is not producing enough usable descriptor diversity.",
            "This audit is not a new training result and cannot justify IsaacLab promotion by itself.",
            "```",
            "",
        ]
    )
    (output_dir / "patch203_dns_unstructured_qd_pressure.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
