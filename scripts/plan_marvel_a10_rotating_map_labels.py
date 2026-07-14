"""Create a targeted rotating-map label plan for A10 risk calibration.

The plan is deliberately non-executing. It writes a manifest and command list
for additional A9 residual P0 runner jobs that can expand the A10 calibration
set without pretending that more data alone is a result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10_rotating_map_label_plan_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def _existing_runs(paths: list[str]) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    for item in paths:
        runner_dir = _resolve(item)
        report_path = runner_dir / "marvel_a9_residual_p0_runner.json"
        report = _read_json(report_path)
        candidate_reports = report.get("candidate_reports") or []
        candidate_ids = [
            str(row.get("candidate_id"))
            for row in candidate_reports
            if isinstance(row, dict) and row.get("candidate_id") is not None
        ]
        runs.append(
            {
                "runner_dir": str(runner_dir),
                "eval_map_indices": report.get("config", {}).get("eval_map_indices", []),
                "seed_mode": report.get("config", {}).get("seed_mode"),
                "seed": report.get("config", {}).get("seed"),
                "candidate_ids": sorted(set(candidate_ids)),
                "selected_count": report.get("selected_count", 0),
                "official_scaleup_allowed": bool(report.get("official_scaleup_allowed", False)),
            }
        )
    return runs


def _chunks(start: int, count: int, size: int) -> list[list[int]]:
    return [
        list(range(start + i * size, start + (i + 1) * size))
        for i in range(count)
    ]


def _command(run: dict[str, Any], args: argparse.Namespace) -> str:
    maps = " ".join(str(x) for x in run["eval_map_indices"])
    candidates = " ".join(str(x) for x in run["candidate_ids"])
    parts = [
        "& 'C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe'",
        "-m scripts.run_marvel_a9_residual_p0_runner",
        f"--smoke-dir {args.smoke_dir}",
        f"--output-dir {run['output_dir']}",
        f"--candidate-id {candidates}",
        f"--eval-map-indices {maps}",
        "--seed-mode fresh",
        f"--seed {run['seed']}",
        "--safe-action-set-mode official_topk_margin",
        f"--safe-action-top-k {args.safe_action_top_k}",
        f"--safe-action-logp-margin {args.safe_action_logp_margin}",
        f"--residual-alpha {args.residual_alpha}",
        f"--z-budget {args.z_budget}",
        f"--eval-device {args.eval_device}",
    ]
    return " ".join(parts)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A10 Rotating-Map Label Plan",
        "",
        f"Schema: `{payload['schema']}`",
        f"Existing rows: `{payload['existing']['rows']}`",
        f"Existing runs: `{payload['existing']['runs']}`",
        f"Planned rows: `{payload['planned']['rows']}`",
        f"Total rows after plan: `{payload['planned']['total_rows_after_plan']}`",
        f"Decision: `{payload['decision']}`",
        "",
        "## Boundary",
        "",
        payload["boundary"],
        "",
        "## Requirements",
        "",
        "```text",
    ]
    for key, value in payload["requirements"].items():
        lines.append(f"{key} = {value}")
    lines.extend(
        [
            "```",
            "",
            "## Planned Runs",
            "",
            "| Label | Maps | Seed | Output dir | Role |",
            "|---|---|---:|---|---|",
        ]
    )
    for run in payload["planned"]["runs"]:
        maps = " ".join(str(x) for x in run["eval_map_indices"])
        lines.append(
            f"| `{run['label']}` | `{maps}` | {run['seed']} | `{run['output_dir']}` | {run['role']} |"
        )
    lines.extend(
        [
            "",
            "## Commands",
            "",
            "These commands are not executed by this planner.",
            "",
        ]
    )
    for run in payload["planned"]["runs"]:
        lines.extend(["```powershell", run["command"], "```", ""])
    lines.extend(
        [
            "## After Collection",
            "",
            "```text",
            "1. Rebuild the A10 support-risk dataset with old + new runner dirs.",
            "2. Re-run scripts.calibrate_marvel_a10_risk_critic.",
            "3. Stop if leave-one-run precision/recall remains unstable.",
            "4. Only if calibration passes, run guarded same-seed/fresh m10.",
            "```",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--existing-runner-dir",
        nargs="+",
        default=[
            "paper_notes/abc_exec_20260626_a9_residual_p0_runner_margin6_m10",
            "paper_notes/abc_exec_20260626_a9_residual_p0_runner_margin6_m10_fresh_seed",
        ],
    )
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a10_rotating_map_label_plan")
    parser.add_argument("--smoke-dir", default="paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m10_s32_margin6")
    parser.add_argument("--candidate-id", default="g005_0011_1e64df27ec")
    parser.add_argument("--start-map-index", type=int, default=10)
    parser.add_argument("--map-count-per-run", type=int, default=10)
    parser.add_argument("--new-run-count", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=280625)
    parser.add_argument("--seed-step", type=int, default=10000)
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument("--residual-alpha", type=float, default=1.5)
    parser.add_argument("--z-budget", type=float, default=0.5)
    parser.add_argument("--eval-device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--min-total-runs", type=int, default=3)
    parser.add_argument("--min-total-rows", type=int, default=60)
    parser.add_argument("--min-total-failures", type=int, default=10)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = _existing_runs(args.existing_runner_dir)
    existing_rows = sum(len(run.get("eval_map_indices") or []) for run in existing)
    chunks = _chunks(int(args.start_map_index), int(args.new_run_count), int(args.map_count_per_run))
    runs: list[dict[str, Any]] = []
    for i, maps in enumerate(chunks):
        label = f"a10_rotmap_r{i + 1:02d}_m{maps[0]:03d}_{maps[-1]:03d}"
        role = "calibration" if i < max(0, int(args.new_run_count) - 1) else "heldout"
        run = {
            "label": label,
            "role": role,
            "eval_map_indices": maps,
            "seed": int(args.seed_start) + i * int(args.seed_step),
            "candidate_ids": [str(args.candidate_id)],
            "output_dir": f"paper_notes/abc_exec_20260626_{label}",
        }
        run["command"] = _command(run, args)
        runs.append(run)

    planned_rows = sum(len(run["eval_map_indices"]) for run in runs)
    total_rows = existing_rows + planned_rows
    total_runs = len(existing) + len(runs)
    decision = (
        "rotating_map_label_plan_ready"
        if total_runs >= int(args.min_total_runs) and total_rows >= int(args.min_total_rows)
        else "rotating_map_label_plan_insufficient"
    )
    payload = {
        "schema": SCHEMA,
        "existing": {
            "runs": len(existing),
            "rows": existing_rows,
            "runner_dirs": existing,
        },
        "planned": {
            "runs": runs,
            "rows": planned_rows,
            "total_runs_after_plan": total_runs,
            "total_rows_after_plan": total_rows,
        },
        "requirements": {
            "min_total_runs": int(args.min_total_runs),
            "min_total_rows": int(args.min_total_rows),
            "min_total_failures_after_relabel": int(args.min_total_failures),
        },
        "decision": decision,
        "boundary": (
            "This planner does not run MARVEL and does not authorize scale-up. "
            "The generated runs are targeted labels for risk calibration only."
        ),
    }
    json_path = output_dir / "marvel_a10_rotating_map_label_plan.json"
    md_path = output_dir / "marvel_a10_rotating_map_label_plan.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown(md_path, payload)
    print(
        json.dumps(
            {
                "json": str(json_path),
                "md": str(md_path),
                "decision": decision,
                "planned_runs": len(runs),
                "planned_rows": planned_rows,
                "total_rows_after_plan": total_rows,
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
