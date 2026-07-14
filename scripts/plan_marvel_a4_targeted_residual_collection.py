"""Plan A4 targeted residual data collection for MARVEL learned executor repair.

The plan is generated from the current repair contract.  It writes concrete
PowerShell commands for collection, indexing, and source-holdout guard audits,
but does not execute them.  This keeps the next data collection deliberate and
reproducible.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RUN = "results/patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _ps_python() -> str:
    return "& 'C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe'"


def _collection_command(
    *,
    source_run: str,
    output_dir: str,
    residual_alpha: float,
    blend_alpha: float,
    seed: int,
    collect_maps: list[int],
    eval_maps: list[int],
) -> str:
    collect = " ".join(str(item) for item in collect_maps)
    evals = " ".join(str(item) for item in eval_maps)
    return (
        f"{_ps_python()} -m scripts.run_marvel_descriptor_residual_policy_smoke "
        f"--source-run {source_run} "
        f"--output-dir {output_dir} "
        "--top-k 2 "
        "--selection official_proxy_diverse "
        f"--collect-map-indices {collect} "
        f"--eval-map-indices {evals} "
        "--max-episode-step 32 "
        "--num-sim-steps 2 "
        "--same-seed-eval "
        "--record-residual-eval-transitions "
        "--record-policy-embeddings "
        "--residual-target-gating candidate_no_degrade "
        "--descriptor-target-mode official_proxy "
        "--official-param-mode benchmark_default "
        "--epochs 20 "
        "--learning-rate 0.003 "
        f"--blend-alpha {blend_alpha:.3f} "
        f"--residual-alpha {residual_alpha:.3f} "
        "--official-kl-coef 0.08 "
        "--residual-l2-coef 0.0001 "
        "--hidden-dim 48 "
        f"--seed {seed} "
        "--collect-device cpu --train-device cpu --eval-device cpu"
    )


def _index_command(collection_dir: str, output_dir: str) -> str:
    return (
        f"{_ps_python()} -m scripts.build_marvel_a2_transition_no_degrade_index "
        f"--transition-replay {collection_dir}/marvel_abc_replay_transitions.jsonl "
        f"--episode-replay {collection_dir}/marvel_abc_replay_episodes.jsonl "
        f"--output-dir {output_dir} "
        "--candidate-route A_eval_descriptor_residual_policy "
        "--official-route A_eval_official_checkpoint "
        "--explored-absolute-margin 0.05 "
        "--travel-ratio-margin 1.25 "
        "--overlap-absolute-margin 0.08"
    )


def _guard_command(index_dirs: list[str], output_dir: str, holdout: str) -> str:
    reports = " ".join(
        f"--index-report {item}/marvel_a2_transition_no_degrade_index_report.json"
        for item in index_dirs
    )
    return (
        f"{_ps_python()} -m scripts.train_marvel_a3_contextual_residual_guard_diagnostic "
        f"{reports} "
        f"--output-dir {output_dir} "
        f"--holdout-source-contains {holdout} "
        "--epochs 80 "
        "--hidden-dim 128 "
        "--device cpu"
    )


def build_plan(contract: dict[str, Any], *, source_run: str) -> dict[str, Any]:
    source_run_path = _resolve(source_run)
    # The alpha sweep is centered on prior evidence: A315 at 1.45 was all
    # negative, A316 at 1.25 was mixed, and A36/A37 around 1.45-1.6 exposed
    # source shift.  A4 adds lower/mid strengths and map holdouts.
    configs = [
        {"tag": "A401_alpha095_maps01", "residual_alpha": 0.95, "blend_alpha": 0.16, "seed": 260801},
        {"tag": "A402_alpha110_maps01", "residual_alpha": 1.10, "blend_alpha": 0.16, "seed": 260802},
        {"tag": "A403_alpha125_maps01", "residual_alpha": 1.25, "blend_alpha": 0.16, "seed": 260803},
        {"tag": "A404_alpha145_maps01", "residual_alpha": 1.45, "blend_alpha": 0.16, "seed": 260804},
    ]
    collection_dirs: list[str] = []
    index_dirs: list[str] = []
    collection_commands: list[str] = []
    index_commands: list[str] = []
    for cfg in configs:
        collection_dir = f"paper_notes/abc_exec_20260626_{cfg['tag']}_targeted_residual_replay"
        index_dir = f"paper_notes/abc_exec_20260626_{cfg['tag']}_targeted_residual_index"
        collection_dirs.append(collection_dir)
        index_dirs.append(index_dir)
        collection_commands.append(
            _collection_command(
                source_run=source_run,
                output_dir=collection_dir,
                residual_alpha=float(cfg["residual_alpha"]),
                blend_alpha=float(cfg["blend_alpha"]),
                seed=int(cfg["seed"]),
                collect_maps=[0, 1],
                eval_maps=[0, 1],
            )
        )
        index_commands.append(_index_command(collection_dir, index_dir))

    guard_commands = [
        _guard_command(index_dirs, "paper_notes/abc_exec_20260626_A4_contextual_guard_holdout_A401", "A401"),
        _guard_command(index_dirs, "paper_notes/abc_exec_20260626_A4_contextual_guard_holdout_A402", "A402"),
        _guard_command(index_dirs, "paper_notes/abc_exec_20260626_A4_contextual_guard_holdout_A403", "A403"),
        _guard_command(index_dirs, "paper_notes/abc_exec_20260626_A4_contextual_guard_holdout_A404", "A404"),
    ]

    return {
        "schema": "md_qd_swarm_marvel_a4_targeted_residual_collection_plan_v1",
        "source_run": source_run,
        "source_run_exists": source_run_path.exists(),
        "input_contract_decision": contract.get("decision"),
        "input_contract_ready_for_guard_training": contract.get("ready_for_guard_training"),
        "input_contract_ready_for_official_scaleup": contract.get("ready_for_official_scaleup"),
        "configs": configs,
        "collection_dirs": collection_dirs,
        "index_dirs": index_dirs,
        "collection_commands": collection_commands,
        "index_commands": index_commands,
        "guard_commands": guard_commands,
        "success_gate": {
            "each_source_has_both_labels": True,
            "source_holdout_balanced_accuracy_min": 0.70,
            "source_holdout_recall_min": 0.70,
            "source_holdout_pairwise_auc_min": 0.70,
            "p0_no_degrade_selected_count_min_before_scaleup": 1,
        },
        "stop_rule": (
            "If A4 source-holdout guard still fails or P0 no-degrade filter selects zero candidates, "
            "do not train full SAC and do not run b80/b120/b160."
        ),
    }


def write_markdown(plan: dict[str, Any], output: Path) -> None:
    lines = [
        "# MARVEL A4 Targeted Residual Collection Plan",
        "",
        f"Schema: `{plan['schema']}`",
        "",
        f"Source run exists: `{plan['source_run_exists']}`",
        f"Input contract decision: `{plan['input_contract_decision']}`",
        f"Input ready for official scale-up: `{plan['input_contract_ready_for_official_scaleup']}`",
        "",
        "## Rationale",
        "",
        "A3 source-holdout is unstable and P0 selected zero stable candidates. A4 collects deliberately mixed residual strengths on official maps 0/1 with same-seed official comparison and policy embeddings.",
        "",
        "## Configs",
        "",
        "| Tag | Residual alpha | Blend alpha | Seed |",
        "|---|---:|---:|---:|",
    ]
    for cfg in plan["configs"]:
        lines.append(f"| {cfg['tag']} | {cfg['residual_alpha']} | {cfg['blend_alpha']} | {cfg['seed']} |")
    lines.extend(
        [
            "",
            "## Success Gate",
            "",
            "```text",
            *[f"{key} = {value}" for key, value in plan["success_gate"].items()],
            "```",
            "",
            "## Stop Rule",
            "",
            "```text",
            plan["stop_rule"],
            "```",
            "",
            "## Commands",
            "",
            "Written to `commands.ps1`.",
            "",
        ]
    )
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--contract",
        default="paper_notes/abc_exec_20260626_learned_executor_repair_contract_v1/marvel_learned_executor_repair_contract.json",
    )
    parser.add_argument("--source-run", default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_A4_targeted_residual_collection_plan")
    args = parser.parse_args()

    contract_path = _resolve(args.contract)
    contract = _read_json(contract_path)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(contract, source_run=args.source_run)
    (output_dir / "marvel_a4_targeted_residual_collection_plan.json").write_text(
        json.dumps(plan, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(plan, output_dir / "marvel_a4_targeted_residual_collection_plan.md")
    commands = ["# A4 targeted residual collection plan", ""]
    commands.extend(plan["collection_commands"])
    commands.append("")
    commands.extend(plan["index_commands"])
    commands.append("")
    commands.extend(plan["guard_commands"])
    commands.append("")
    (output_dir / "commands.ps1").write_text("\n\n".join(commands), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "commands": len(commands)}, indent=2))


if __name__ == "__main__":
    main()
