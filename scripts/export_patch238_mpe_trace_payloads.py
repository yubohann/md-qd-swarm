"""Patch238 MPE per-step trace exporter.

Replays existing Patch235 MPE checkpoints/eval genes and exports per-step
positions/actions/rewards.  This repairs the trace contract for the low-cost
MPE bridge only; it is not IsaacLab execution evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from mdqd.io import read_json, read_jsonl, write_json
from scripts.run_patch235_mpe_gene_executor_axis_gate import _actor_from_checkpoint, _rollout


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch238_mpe_trace_export_2026-06-23"
DEFAULT_RUNS = (
    ROOT / "results" / "patch235_mpe_gene_executor_axis_gate" / "patch235_mpe_gene_axis_b72_s235001",
    ROOT / "results" / "patch235_mpe_gene_executor_axis_gate" / "patch235_mpe_gene_axis_b72_s235002",
    ROOT / "results" / "patch235_mpe_gene_executor_axis_gate" / "patch235_mpe_gene_axis_b72_s235003",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", action="append", default=None)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    return parser


def _rel(path: Path | str) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _gene_array(record: dict[str, Any]) -> np.ndarray:
    gene = record.get("gene") if isinstance(record.get("gene"), dict) else {}
    values = gene.get("values")
    if not isinstance(values, list) or len(values) != 4:
        raise ValueError(f"record {record.get('candidate_id')} does not contain a 4D gene")
    return np.asarray([float(x) for x in values], dtype=np.float32)


def _descriptor_l2(a: dict[str, Any], b: Any) -> float:
    a_values = [float(x) for x in a.get("values", [])]
    b_values = [float(x) for x in getattr(b, "values", [])]
    usable = min(len(a_values), len(b_values))
    if usable == 0:
        return math.inf
    return float(math.sqrt(sum((a_values[i] - b_values[i]) ** 2 for i in range(usable))))


def _load_weights(checkpoint: dict[str, Any]) -> Any:
    return _actor_from_checkpoint(checkpoint, device="cpu")


def _export_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = read_json(run_dir / "manifest.json")
    summary = read_json(run_dir / "run_summary.json")
    checkpoint = read_json(run_dir / "checkpoint.json")
    records = read_jsonl(run_dir / "evaluations.jsonl")
    weights = _load_weights(checkpoint)
    payloads: list[dict[str, Any]] = []
    drifts: list[float] = []
    steps: list[int] = []
    for record in records:
        rollout = _rollout(
            weights=weights,
            gene=_gene_array(record),
            seed=int(record["rollout_seed"]),
            n_agents=int(summary.get("agents", 3)),
            horizon=int(summary.get("horizon", 16)),
            std=0.0,
            train=False,
            policy_gene_mode="per_agent_gene",
            include_trace=True,
        )
        drift = _descriptor_l2(record.get("descriptor", {}), rollout["descriptor"])
        trace = rollout.get("trajectory_trace", [])
        drifts.append(drift)
        steps.append(len(trace))
        payloads.append(
            {
                "schema": "md_qd_swarm_patch238_mpe_trace_payload_v1",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "source_run": _rel(run_dir),
                "candidate_id": record.get("candidate_id"),
                "source_env": record.get("source_env"),
                "policy_id": record.get("policy_id"),
                "checkpoint_id": record.get("checkpoint_id"),
                "controller": record.get("controller"),
                "uses_rl_policy": record.get("uses_rl_policy"),
                "uses_analytic_trajectory": record.get("uses_analytic_trajectory"),
                "uses_handwritten_controller": record.get("uses_handwritten_controller"),
                "policy_input_contains_descriptor_target": record.get("policy_input_contains_descriptor_target"),
                "gene": record.get("gene"),
                "source_descriptor": record.get("descriptor"),
                "replayed_descriptor": rollout["descriptor"].to_dict(),
                "descriptor_replay_l2": drift,
                "source_quality": record.get("quality"),
                "trajectory_summary": rollout["trajectory_summary"],
                "trace_step_count": len(trace),
                "trace": trace,
                "messages_available": False,
                "message_channel": "not_available_in_mpe_simple_spread",
                "claim_scope": "MPE per-step trace export only; not IsaacLab execution",
            }
        )
    run_summary = {
        "run_dir": _rel(run_dir),
        "manifest_status": manifest.get("status"),
        "record_count": len(records),
        "trace_payload_count": len(payloads),
        "mean_trace_steps": mean(steps) if steps else 0.0,
        "max_descriptor_replay_l2": max(drifts) if drifts else math.inf,
        "mean_descriptor_replay_l2": mean(drifts) if drifts else math.inf,
    }
    return run_summary, payloads


def _write_markdown(output_dir: Path, payload: dict[str, Any]) -> None:
    summary = payload["summary"]
    lines = [
        "# Patch238 MPE Trace Export",
        "",
        "## 问题",
        "",
        "Patch237 发现 12/12 bridge payload 都缺少 per-step trajectory/action trace。Patch238 先修最便宜的一部分：对 Patch235 MPE checkpoint 和 eval gene 做 deterministic replay，导出每步 positions/actions/rewards。",
        "",
        "## 结果",
        "",
        f"- Source runs: `{summary['source_run_count']}`.",
        f"- Trace payloads: `{summary['trace_payload_count']}`.",
        f"- Trace-ready payloads: `{summary['trace_ready_payload_count']}`.",
        f"- Mean trace steps: `{summary['mean_trace_steps']:.2f}`.",
        f"- Max descriptor replay L2: `{summary['max_descriptor_replay_l2']:.8f}`.",
        f"- Formal 3D validation pass: `{summary['formal_3d_validation_pass']}`.",
        "",
        "## 判定",
        "",
        "Patch238 修复了 MPE 子集的 trace-export contract，但没有修复 3D transfer：MPE observation/action space 仍不等于 IsaacLab，gene 语义仍未映射到 Urban SAR，且没有 IsaacLab policy executor。",
        "",
        "## 下一步",
        "",
        "Patch239 应实现 IsaacLab dry-run executor schema：加载 frozen checkpoint，构造 IsaacLab local observation stub / scene observation adapter，输出 high-level action trace，并保持 descriptor target 不进入 actor。",
    ]
    (output_dir / "patch238_mpe_trace_export.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dirs = [Path(item) for item in args.source_run] if args.source_run else list(DEFAULT_RUNS)
    run_dirs = [path if path.is_absolute() else ROOT / path for path in run_dirs]

    run_summaries: list[dict[str, Any]] = []
    trace_payloads: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        run_summary, payloads = _export_run(run_dir)
        run_summaries.append(run_summary)
        trace_payloads.extend(payloads)

    trace_steps = [int(item.get("trace_step_count", 0)) for item in trace_payloads]
    drifts = [float(item.get("descriptor_replay_l2", math.inf)) for item in trace_payloads]
    summary = {
        "schema": "md_qd_swarm_patch238_mpe_trace_export_summary_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_run_count": len(run_summaries),
        "trace_payload_count": len(trace_payloads),
        "trace_ready_payload_count": sum(1 for item in trace_payloads if int(item.get("trace_step_count", 0)) > 0),
        "mean_trace_steps": mean(trace_steps) if trace_steps else 0.0,
        "max_descriptor_replay_l2": max(drifts) if drifts else math.inf,
        "mean_descriptor_replay_l2": mean(drifts) if drifts else math.inf,
        "formal_3d_validation_pass": False,
        "claim_scope": "MPE trace contract repair only; no IsaacLab policy rollout",
    }
    payload = {
        "summary": summary,
        "runs": run_summaries,
        "trace_payloads_path": _rel(output_dir / "trace_payloads.jsonl"),
    }
    write_json(output_dir / "patch238_mpe_trace_export_summary.json", payload)
    _write_jsonl(output_dir / "trace_payloads.jsonl", trace_payloads)
    _write_markdown(output_dir, payload)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
