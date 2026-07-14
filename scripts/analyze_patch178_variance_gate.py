"""Patch178 variance/cell-width gate for descriptor-conditioned MARL routes.

This script converts the Patch177 literature lesson into a mechanical audit:
if descriptor-realization error is larger than the archive cell scale, heavier
shared-actor, B1R, HyperMARL, or diffusion-policy routes are blocked until the
landing gate is repaired.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


DEFAULT_PATCH171 = Path("paper_notes/patch171_miqd_lite_b1_gate/patch171_miqd_lite_b1_gate_summary.json")
DEFAULT_PATCH175 = Path("paper_notes/patch175_behavior_decomposed_actor_gate/patch175_behavior_decomposed_actor_gate_summary.json")
DEFAULT_PATCH177 = Path("paper_notes/patch177_diffusion_inverse_gate/patch177_diffusion_inverse_gate_summary.json")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch171", type=Path, default=DEFAULT_PATCH171)
    parser.add_argument("--patch175", type=Path, default=DEFAULT_PATCH175)
    parser.add_argument("--patch177", type=Path, default=DEFAULT_PATCH177)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=Path("paper_notes/patch178_variance_gate_solution"))
    return parser


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def collect_rows(root: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    patch171 = load_json(root / args.patch171)
    for item in patch171.get("aggregate", []):
        rows.append(
            {
                "patch": "171",
                "family": "MIQD-lite shared actor",
                "variant": item["variant"],
                "same": as_float(item.get("same_mean")),
                "adjacent": as_float(item.get("adjacent_mean")),
                "l2": as_float(item.get("l2_mean")),
                "corr": as_float(item.get("corr_mean")),
                "cells": as_float(item.get("archive_cells_mean")),
                "qd": as_float(item.get("archive_qd_mean")),
                "claim": "dense descriptor feedback helps coarse direction but not cell landing",
            }
        )

    patch175 = load_json(root / args.patch175)
    for item in patch175.get("aggregate", []):
        rows.append(
            {
                "patch": "175",
                "family": "behavior-decomposed actor",
                "variant": item["variant"],
                "same": as_float(item.get("same_mean")),
                "adjacent": as_float(item.get("adjacent_mean")),
                "l2": as_float(item.get("l2_mean")),
                "corr": as_float(item.get("corr_mean")),
                "cells": as_float(item.get("archive_cells_mean")),
                "qd": as_float(item.get("archive_qd_mean")),
                "claim": "behavior heads improve interpretability/correlation but not cell landing",
            }
        )

    patch177 = load_json(root / args.patch177)
    for item in patch177.get("aggregate", []):
        rows.append(
            {
                "patch": "177",
                "family": "inverse proposal",
                "variant": item["variant"],
                "same": as_float(item.get("same_cell_hit_mean")),
                "adjacent": as_float(item.get("adjacent_l1_le_1_hit_mean")),
                "l2": as_float(item.get("mean_descriptor_l2_mean")),
                "corr": as_float(item.get("target_realized_spearman_mean_mean")),
                "cells": as_float(item.get("cells_mean")),
                "qd": as_float(item.get("qd_mean")),
                "claim": "proposal-level inverse landing can pass the cell-width gate",
            }
        )
    return rows


def annotate_rows(rows: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    cell_edge = 1.0 / float(bins)
    cell_diagonal = math.sqrt(4.0) / float(bins)
    for row in rows:
        l2 = row["l2"]
        row["cell_edge"] = cell_edge
        row["cell_diagonal"] = cell_diagonal
        row["l2_per_cell_edge"] = l2 / cell_edge if cell_edge else 0.0
        row["l2_per_cell_diagonal"] = l2 / cell_diagonal if cell_diagonal else 0.0
        row["passes_landing_gate"] = bool(
            row["same"] >= 0.30
            and row["adjacent"] >= 0.75
            and row["l2_per_cell_edge"] <= 0.50
        )
        if row["passes_landing_gate"]:
            row["diagnosis"] = "PASS: cell-accurate enough for descriptor-targeted proposal use"
        elif row["corr"] >= 0.50 and row["same"] <= 0.01 and row["adjacent"] <= 0.01:
            row["diagnosis"] = "direction-only: correlation improves but variance exceeds cell resolution"
        elif row["l2_per_cell_diagonal"] > 1.0:
            row["diagnosis"] = "blocked: descriptor error exceeds 4D cell diagonal"
        else:
            row["diagnosis"] = "blocked: landing/QD gate not enough for method promotion"
    return rows


def write_outputs(root: Path, output_dir: Path, rows: list[dict[str, Any]], bins: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cell_edge = 1.0 / float(bins)
    cell_diagonal = math.sqrt(4.0) / float(bins)
    passed = [row for row in rows if row["passes_landing_gate"]]
    actor_rows = [row for row in rows if row["patch"] in {"171", "175"}]
    actor_best_l2 = min((row["l2"] for row in actor_rows), default=0.0)
    actor_best_scaled = actor_best_l2 / cell_edge if cell_edge else 0.0
    best_proposal = max([row for row in rows if row["patch"] == "177"], key=lambda row: row["qd"], default=None)

    summary = {
        "schema": "md_qd_swarm_patch178_variance_gate_v1",
        "bins": bins,
        "cell_edge": cell_edge,
        "cell_diagonal_4d": cell_diagonal,
        "actor_best_l2": actor_best_l2,
        "actor_best_l2_per_cell_edge": actor_best_scaled,
        "passed_variants": [row["variant"] for row in passed],
        "decision": {
            "b1r_status": "blocked",
            "full_diffusion_marl_status": "blocked",
            "current_mainline": "Patch170/174/176 mixed Sobol + learned inverse proposal",
            "next_layer": "rule-hardened urban/indoor or mission-variant validation",
        },
        "rows": rows,
    }
    (output_dir / "patch178_variance_gate_solution.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with (output_dir / "patch178_variance_gate_rows.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "patch",
            "family",
            "variant",
            "same",
            "adjacent",
            "l2",
            "corr",
            "cells",
            "qd",
            "l2_per_cell_edge",
            "l2_per_cell_diagonal",
            "passes_landing_gate",
            "diagnosis",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Patch178：七篇方差缩减/扩散 MARL 文献后的解决方案与执行判定",
        "",
        "日期：2026-06-22",
        "",
        "本补丁不是重新启动一个 full diffusion MARL 工程，而是把 DVDN、DG-PG、Bayesian-network P-DTDE、OMAD、CoDi、CHDP、MIMIC-D 给出的启发落成一个可执行 gate：先判断 descriptor realization error 是否已经小于 archive cell 尺度，再决定是否允许 B1R、HyperMARL 或扩散 actor 升级。",
        "",
        "## 1. 核心判断",
        "",
        f"- 当前 archive bins = `{bins}`，单维 cell 宽度 `h = {cell_edge:.4f}`，4D cell 对角线约为 `{cell_diagonal:.4f}`。",
        f"- Patch171/175 actor 路线的最好 L2 仍约为 `{actor_best_l2:.4f}`，约等于 `{actor_best_scaled:.2f} * h`。",
        "- 这意味着 shared actor 即使提高 target-realized correlation，也没有把 collective descriptor 方差压到 cell 尺度内。",
        "- 因此当前失败应解释为结构性 credit/variance boundary，而不是继续调学习率、行为头权重或 MIQD reward 权重。",
        "",
        "## 2. 量化结果",
        "",
        "| Patch | Family | Variant | same | adjacent | L2 | L2/h | corr | cells | QD | Gate | Diagnosis |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        gate = "PASS" if row["passes_landing_gate"] else "BLOCK"
        lines.append(
            f"| {row['patch']} | {row['family']} | `{row['variant']}` | "
            f"{row['same']:.4f} | {row['adjacent']:.4f} | {row['l2']:.4f} | "
            f"{row['l2_per_cell_edge']:.2f} | {row['corr']:.4f} | {row['cells']:.4f} | "
            f"{row['qd']:.4f} | {gate} | {row['diagnosis']} |"
        )

    best_name = best_proposal["variant"] if best_proposal else "none"
    lines.extend(
        [
            "",
            "## 3. 对七篇文献的批判性吸收",
            "",
            "1. **DVDN / DG-PG / Bayesian-network P-DTDE**：采纳其方差/credit 解释，但不直接移植完整算法。它们给我们的价值是证明 shared-reward multi-agent descriptor learning 的噪声会随 agent 数量和依赖结构放大，所以必须先做 cell-width gate。",
            "2. **OMAD / CoDi / CHDP / MIMIC-D**：采纳其多模态生成思想，但不在当前阶段训练 full diffusion policy。当前数据只支持 proposal-level 测试；Patch177 已显示简单 gene-space diffusion guidance 会损害 descriptor landing。",
            "3. **对当前项目的最小解决办法**：保留 Patch170/174/176 mixed inverse 主线；把 B1R、HyperMARL、full diffusion actor 放到 landing gate 之后；用方差尺度诊断和反作弊/Regret_QD 作为论文理论支撑。",
            "",
            "## 4. 立即执行规则",
            "",
            "1. B1R 不重启，除非同一协议下 same-cell >= 0.30、adjacent-cell >= 0.75、L2/h <= 0.50，且 QD/Regret_QD 不恶化。",
            "2. full diffusion MARL 不重启，除非先有 trajectory/action-sequence replay 数据，并且 diffusion proposal 在 QD、landing、Regret_QD 三项同时不弱于 KNN mixed inverse。",
            "3. 当前主候选保持为 Patch170/174/176 mixed inverse；Patch177 diffusion-guided inverse 进入 negative/boundary table。",
            "4. 后续只允许一个有限关键参数小扫；若最优设置仍不能超过 KNN mixed inverse，就停止该支线。",
            "5. 下一层实验优先做 rule-hardened urban/indoor 或 cf2x mission variant，检查真实任务和反投机规则，而不是继续堆 actor 架构。",
            "",
            "## 5. 当前保留方案",
            "",
            f"- 当前 proposal-level 最强变体仍是 `{best_name}`。",
            "- 论文主 claim 应写为：coverage-regret repair / cross-cell repertoire coverage。",
            "- 不写：已经完成去中心化 diffusion MARL、已经完成 rotor-level IsaacLab closed-loop training、或者所有指标全面优于强基线。",
            "",
            "## 6. 可写入论文的理论句子",
            "",
            "```text",
            "When the expected descriptor-realization error exceeds the archive cell scale, descriptor-conditioned shared actors may improve rank correlation without improving cell-accurate archive coverage. We therefore gate policy-level descriptor conditioning by a cell-width realization test before scaling to decentralized or diffusion-based MARL.",
            "```",
            "",
            "Supporting artifacts:",
            "",
            "```text",
            "paper_notes/patch171_miqd_lite_b1_gate/patch171_miqd_lite_b1_gate_summary.json",
            "paper_notes/patch175_behavior_decomposed_actor_gate/patch175_behavior_decomposed_actor_gate_summary.json",
            "paper_notes/patch177_diffusion_inverse_gate/patch177_diffusion_inverse_gate_summary.json",
            "paper_notes/patch178_variance_gate_solution/patch178_variance_gate_solution.json",
            "paper_notes/patch178_variance_gate_solution/patch178_variance_gate_rows.csv",
            "```",
        ]
    )
    (output_dir / "patch178_variance_gate_solution.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = annotate_rows(collect_rows(root, args), args.bins)
    write_outputs(root, root / args.output_dir, rows, args.bins)
    print(
        json.dumps(
            {
                "rows": len(rows),
                "passed": [row["variant"] for row in rows if row["passes_landing_gate"]],
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
