"""Patch179 coarse-discretization gate for descriptor-conditioned actors.

Patch171 and Patch175 showed nonzero target-realized correlation but zero
same/adjacent-cell landing at 6 bins per descriptor dimension. This audit
recomputes landing statistics from the saved per-target rows at coarser archive
resolutions. The goal is to decide whether B1/B1R failed because the descriptor
grid was too fine, or because the inner actor cannot land descriptors even at
coarse resolution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_BINS = "6,4,3,2"
PATCH171_PATTERN = "results/b1_descriptor_conditioned_actor_smoke/patch171_*"
PATCH175_PATTERN = "results/patch175_behavior_decomposed_actor_gate/patch175_*"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins", default=DEFAULT_BINS)
    parser.add_argument("--patch171-pattern", default=PATCH171_PATTERN)
    parser.add_argument("--patch175-pattern", default=PATCH175_PATTERN)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper_notes/patch179_coarse_discretization_gate"),
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def parse_bins(text: str) -> list[int]:
    bins = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not bins:
        raise ValueError("at least one bin count is required")
    return bins


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def descriptor_values(row: dict[str, Any], key: str) -> list[float]:
    value = row.get(key, {})
    if isinstance(value, dict):
        raw = value.get("values", [])
    else:
        raw = getattr(value, "values", [])
    return [float(item) for item in raw[:4]]


def cell_coords(values: list[float], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, value * bins))) for value in values)


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def rankdata(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(indexed):
        end = start + 1
        while end < len(indexed) and indexed[end][1] == indexed[start][1]:
            end += 1
        avg_rank = (start + 1 + end) / 2.0
        for idx in range(start, end):
            ranks[indexed[idx][0]] = avg_rank
        start = end
    return ranks


def corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    x_mean = mean(xs)
    y_mean = mean(ys)
    x_dev = [x - x_mean for x in xs]
    y_dev = [y - y_mean for y in ys]
    x_var = sum(x * x for x in x_dev)
    y_var = sum(y * y for y in y_dev)
    if x_var <= 1e-12 or y_var <= 1e-12:
        return 0.0
    return float(sum(x * y for x, y in zip(x_dev, y_dev)) / math.sqrt(x_var * y_var))


def pearson_by_dim(targets: list[list[float]], realized: list[list[float]]) -> list[float]:
    if not targets or not realized:
        return []
    dim_count = min(len(targets[0]), len(realized[0]))
    return [corr([row[d] for row in targets], [row[d] for row in realized]) for d in range(dim_count)]


def spearman_by_dim(targets: list[list[float]], realized: list[list[float]]) -> list[float]:
    if not targets or not realized:
        return []
    dim_count = min(len(targets[0]), len(realized[0]))
    values: list[float] = []
    for d in range(dim_count):
        target_ranks = rankdata([row[d] for row in targets])
        realized_ranks = rankdata([row[d] for row in realized])
        values.append(corr(target_ranks, realized_ranks))
    return values


def row_l2(target: list[float], realized: list[float]) -> float:
    return float(math.sqrt(sum((a - b) ** 2 for a, b in zip(target, realized))))


def stats_for_rows(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    targets: list[list[float]] = []
    realized: list[list[float]] = []
    l2s: list[float] = []
    cell_l1s: list[float] = []
    cell_linfs: list[float] = []
    same = 0
    adjacent_l1 = 0
    adjacent_linf = 0
    for row in rows:
        target = descriptor_values(row, "target_descriptor")
        desc = descriptor_values(row, "descriptor")
        if len(target) < 4 or len(desc) < 4:
            continue
        target = target[:4]
        desc = desc[:4]
        targets.append(target)
        realized.append(desc)
        l2s.append(float(row.get("descriptor_l2", row_l2(target, desc))))
        target_cell = cell_coords(target, bins)
        realized_cell = cell_coords(desc, bins)
        shifts = [abs(a - b) for a, b in zip(target_cell, realized_cell)]
        cell_l1 = float(sum(shifts))
        cell_linf = float(max(shifts) if shifts else 0.0)
        cell_l1s.append(cell_l1)
        cell_linfs.append(cell_linf)
        same += int(cell_l1 == 0.0)
        adjacent_l1 += int(cell_l1 <= 1.0)
        adjacent_linf += int(cell_linf <= 1.0)

    pearsons = pearson_by_dim(targets, realized)
    spearmans = spearman_by_dim(targets, realized)
    count = len(l2s)
    cell_edge = 1.0 / float(bins)
    cell_diag = math.sqrt(4.0) * cell_edge
    l2_mean = mean(l2s)
    return {
        "count": count,
        "bins": bins,
        "cell_edge": cell_edge,
        "cell_diagonal_4d": cell_diag,
        "same_cell_hit_rate": same / max(1, count),
        "adjacent_l1_le_1_hit_rate": adjacent_l1 / max(1, count),
        "adjacent_linf_le_1_hit_rate": adjacent_linf / max(1, count),
        "cell_l1_mean": mean(cell_l1s),
        "cell_linf_mean": mean(cell_linfs),
        "descriptor_l2_mean": l2_mean,
        "descriptor_l2_median": median(l2s),
        "descriptor_l2_per_cell_edge": l2_mean / cell_edge if cell_edge else 0.0,
        "descriptor_l2_per_cell_diagonal": l2_mean / cell_diag if cell_diag else 0.0,
        "pearson_mean": mean(pearsons),
        "pearson_min": min(pearsons) if pearsons else 0.0,
        "spearman_mean": mean(spearmans),
        "spearman_min": min(spearmans) if spearmans else 0.0,
        "pearson_by_dim": pearsons,
        "spearman_by_dim": spearmans,
    }


def parse_run_name(path: Path, patch: str) -> tuple[str, int | None]:
    name = path.name
    seed_match = re.search(r"_s(\d+)$", name)
    seed = int(seed_match.group(1)) if seed_match else None
    variant = name
    prefix = f"patch{patch}_"
    if variant.startswith(prefix):
        variant = variant[len(prefix) :]
    variant = re.sub(r"_s\d+$", "", variant)
    return variant, seed


def discover_runs(root: Path, pattern: str, patch: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for directory in sorted(root.glob(pattern)):
        if not directory.is_dir():
            continue
        conditioned_path = directory / "conditioned_rows.json"
        hidden_path = directory / "hidden_target_rows.json"
        if not conditioned_path.is_file():
            continue
        variant, seed = parse_run_name(directory, patch)
        run_summary_path = directory / "run_summary.json"
        run_summary: dict[str, Any] = {}
        if run_summary_path.is_file():
            try:
                run_summary = load_json(run_summary_path)
            except json.JSONDecodeError:
                run_summary = {}
        runs.append(
            {
                "patch": patch,
                "variant": variant,
                "seed": seed,
                "run_dir": str(directory),
                "run_summary": run_summary,
                "conditioned_rows": load_json(conditioned_path),
                "hidden_rows": load_json(hidden_path) if hidden_path.is_file() else [],
            }
        )
    return runs


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["patch"], row["variant"], row["mode"], row["bins"])].append(row)

    output: list[dict[str, Any]] = []
    numeric_fields = [
        "same_cell_hit_rate",
        "adjacent_l1_le_1_hit_rate",
        "adjacent_linf_le_1_hit_rate",
        "cell_l1_mean",
        "cell_linf_mean",
        "descriptor_l2_mean",
        "descriptor_l2_median",
        "descriptor_l2_per_cell_edge",
        "descriptor_l2_per_cell_diagonal",
        "pearson_mean",
        "pearson_min",
        "spearman_mean",
        "spearman_min",
    ]
    for key, items in sorted(grouped.items()):
        patch, variant, mode, bins = key
        out: dict[str, Any] = {
            "patch": patch,
            "variant": variant,
            "mode": mode,
            "bins": bins,
            "seeds": sorted(item["seed"] for item in items if item["seed"] is not None),
            "run_count": len(items),
            "target_count_total": sum(int(item["count"]) for item in items),
        }
        for field in numeric_fields:
            out[field] = mean([float(item[field]) for item in items])
        output.append(out)
    return output


def add_conditioned_vs_hidden(aggregate_rows: list[dict[str, Any]]) -> None:
    by_key = {(r["patch"], r["variant"], r["bins"], r["mode"]): r for r in aggregate_rows}
    for row in aggregate_rows:
        if row["mode"] != "conditioned":
            row["adjacent_l1_improvement_vs_hidden"] = 0.0
            row["same_improvement_vs_hidden"] = 0.0
            row["l2_improvement_vs_hidden"] = 0.0
            row["coarse_rescue_gate"] = False
            row["strict_landing_gate"] = False
            continue
        hidden = by_key.get((row["patch"], row["variant"], row["bins"], "hidden"))
        hidden_adj = float(hidden["adjacent_l1_le_1_hit_rate"]) if hidden else 0.0
        hidden_same = float(hidden["same_cell_hit_rate"]) if hidden else 0.0
        hidden_l2 = float(hidden["descriptor_l2_mean"]) if hidden else 0.0
        row["adjacent_l1_improvement_vs_hidden"] = float(row["adjacent_l1_le_1_hit_rate"] - hidden_adj)
        row["same_improvement_vs_hidden"] = float(row["same_cell_hit_rate"] - hidden_same)
        row["l2_improvement_vs_hidden"] = float(hidden_l2 - row["descriptor_l2_mean"])
        row["strict_landing_gate"] = bool(
            row["same_cell_hit_rate"] >= 0.30
            and row["adjacent_l1_le_1_hit_rate"] >= 0.75
            and row["descriptor_l2_per_cell_edge"] <= 0.50
        )
        row["coarse_rescue_gate"] = bool(
            row["bins"] in {3, 4}
            and row["adjacent_l1_le_1_hit_rate"] >= max(0.20, hidden_adj + 0.10)
            and row["same_cell_hit_rate"] >= hidden_same
            and row["descriptor_l2_mean"] <= max(1e-9, hidden_l2 * 0.95)
            and row["spearman_mean"] > 0.20
        )


def write_outputs(root: Path, output_dir: Path, run_rows: list[dict[str, Any]], aggregate_rows: list[dict[str, Any]]) -> None:
    output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    add_conditioned_vs_hidden(aggregate_rows)

    coarse_passes = [
        row
        for row in aggregate_rows
        if row["mode"] == "conditioned" and row.get("coarse_rescue_gate")
    ]
    strict_passes = [
        row
        for row in aggregate_rows
        if row["mode"] == "conditioned" and row.get("strict_landing_gate")
    ]
    best_by_adjacent = sorted(
        [row for row in aggregate_rows if row["mode"] == "conditioned"],
        key=lambda row: (
            float(row["adjacent_l1_le_1_hit_rate"]),
            float(row["same_cell_hit_rate"]),
            -float(row["descriptor_l2_mean"]),
        ),
        reverse=True,
    )[:8]

    decision = {
        "strict_b1_b1r_status": "allow" if strict_passes else "blocked",
        "coarse_to_fine_smoke_status": "allow" if coarse_passes else "blocked",
        "reason": (
            "coarse bins show descriptor-conditioned landing beyond hidden-target control"
            if coarse_passes
            else "even coarse bins do not show enough conditioned landing to justify B1/B1R scaling"
        ),
        "next_action": (
            "run a bounded coarse-to-fine smoke with per-agent contribution control"
            if coarse_passes
            else "keep B1/B1R as boundary negative result and prioritize mixed inverse proposal plus rule-hardened missions"
        ),
    }
    summary = {
        "schema": "md_qd_swarm_patch179_coarse_discretization_gate_v1",
        "decision": decision,
        "strict_passes": strict_passes,
        "coarse_rescue_passes": coarse_passes,
        "best_by_adjacent": best_by_adjacent,
        "aggregate": aggregate_rows,
        "runs": run_rows,
    }
    (output_dir / "patch179_coarse_discretization_gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    csv_path = output_dir / "patch179_coarse_discretization_gate_rows.csv"
    fieldnames = [
        "patch",
        "variant",
        "mode",
        "bins",
        "seeds",
        "run_count",
        "target_count_total",
        "same_cell_hit_rate",
        "adjacent_l1_le_1_hit_rate",
        "adjacent_linf_le_1_hit_rate",
        "cell_l1_mean",
        "cell_linf_mean",
        "descriptor_l2_mean",
        "descriptor_l2_per_cell_edge",
        "pearson_mean",
        "spearman_mean",
        "adjacent_l1_improvement_vs_hidden",
        "same_improvement_vs_hidden",
        "l2_improvement_vs_hidden",
        "strict_landing_gate",
        "coarse_rescue_gate",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(aggregate_rows)

    lines = [
        "# Patch179 coarse-discretization gate",
        "",
        "日期：2026-06-22",
        "",
        "## 结论",
        "",
        f"- strict B1/B1R gate：`{decision['strict_b1_b1r_status']}`。",
        f"- coarse-to-fine smoke gate：`{decision['coarse_to_fine_smoke_status']}`。",
        f"- 机械判定：{decision['reason']}。",
        f"- 下一步：{decision['next_action']}。",
        "",
        "这个审计只读取 Patch171/175 已保存的 `conditioned_rows.json` 和 `hidden_target_rows.json`，没有重新训练。它回答一个窄问题：如果把 archive 从 6 bins/dim 放粗到 4、3、2 bins/dim，descriptor-conditioned actor 是否真的开始落到目标 cell 附近。",
        "",
        "## Gate 定义",
        "",
        "- strict landing gate：same-cell >= 0.30，adjacent-L1<=1 >= 0.75，且 L2/cell_edge <= 0.50。",
        "- coarse rescue gate：只看 bins=3/4；conditioned adjacent 至少 0.20 且比 hidden 高 0.10，same 不低于 hidden，L2 至少改善 5%，Spearman mean > 0.20。",
        "- adjacent 使用既有协议的 cell L1<=1；同时保留 Linf<=1 作为参考，但不作为通过条件。",
        "",
        "## 最强 conditioned 结果（按 adjacent 排序）",
        "",
        "| Patch | Variant | bins | same | adjacent-L1 | adjacent-Linf | L2 | L2/h | Spearman | vs hidden adjacent | Gate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in best_by_adjacent:
        gate = "strict" if row.get("strict_landing_gate") else ("coarse" if row.get("coarse_rescue_gate") else "blocked")
        lines.append(
            f"| {row['patch']} | `{row['variant']}` | {row['bins']} | "
            f"{row['same_cell_hit_rate']:.4f} | {row['adjacent_l1_le_1_hit_rate']:.4f} | "
            f"{row['adjacent_linf_le_1_hit_rate']:.4f} | {row['descriptor_l2_mean']:.4f} | "
            f"{row['descriptor_l2_per_cell_edge']:.2f} | {row['spearman_mean']:.4f} | "
            f"{row.get('adjacent_l1_improvement_vs_hidden', 0.0):+.4f} | {gate} |"
        )

    lines.extend(
        [
            "",
            "## 完整聚合表",
            "",
            "| Patch | Variant | Mode | bins | same | adjacent-L1 | L2 | L2/h | Pearson | Spearman | runs | targets |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate_rows:
        lines.append(
            f"| {row['patch']} | `{row['variant']}` | {row['mode']} | {row['bins']} | "
            f"{row['same_cell_hit_rate']:.4f} | {row['adjacent_l1_le_1_hit_rate']:.4f} | "
            f"{row['descriptor_l2_mean']:.4f} | {row['descriptor_l2_per_cell_edge']:.2f} | "
            f"{row['pearson_mean']:.4f} | {row['spearman_mean']:.4f} | "
            f"{row['run_count']} | {row['target_count_total']} |"
        )

    lines.extend(
        [
            "",
            "## 解释",
            "",
            "如果 bins=3/4 仍然不能通过 coarse rescue gate，就说明 Patch171/175 的问题不只是“6 bins 太细”。更准确的表述是：当前内层 actor 可以学到某些 descriptor 方向相关性，但不能把集体轨迹稳定压进目标 cell 的邻域。此时继续上 B1R、HyperMARL、MAC-Flow 或 diffusion actor 都会把训练成本压到一个未通过的基础假设上。",
            "",
            "若未来要恢复 actor 主线，先做两件小事：1）per-agent contribution target，把 4D collective descriptor 拆成每机可控贡献；2）coarse-to-fine switch，只在 coarse gate 已经稳定通过后再尝试 6-bin 精控。",
            "",
            "Supporting artifacts:",
            "",
            "```text",
            str(output_dir / "patch179_coarse_discretization_gate_summary.json"),
            str(output_dir / "patch179_coarse_discretization_gate_rows.csv"),
            "```",
            "",
        ]
    )
    (output_dir / "patch179_coarse_discretization_gate.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    bins_values = parse_bins(args.bins)
    runs = discover_runs(root, args.patch171_pattern, "171")
    runs.extend(discover_runs(root, args.patch175_pattern, "175"))
    if not runs:
        raise SystemExit("no Patch171/Patch175 run rows found")

    run_rows: list[dict[str, Any]] = []
    for run in runs:
        for mode, rows_key in [("conditioned", "conditioned_rows"), ("hidden", "hidden_rows")]:
            rows = run.get(rows_key, [])
            if not rows:
                continue
            for bins in bins_values:
                stats = stats_for_rows(rows, bins)
                stats.update(
                    {
                        "patch": run["patch"],
                        "variant": run["variant"],
                        "seed": run["seed"],
                        "mode": mode,
                        "run_dir": run["run_dir"],
                    }
                )
                run_rows.append(stats)
    aggregate_rows = aggregate(run_rows)
    write_outputs(root, args.output_dir, run_rows, aggregate_rows)
    print(json.dumps({"runs": len(runs), "aggregate_rows": len(aggregate_rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
