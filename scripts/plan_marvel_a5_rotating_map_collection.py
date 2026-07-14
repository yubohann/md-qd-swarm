"""Plan A5 rotating-map z-budget data collection for MARVEL.

The script writes a concrete, non-executing command plan.  It deliberately
keeps P0 scale-up blocked and only prepares targeted diagnostic data collection
for the next A-route repair.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from method.marvel_epigraph_residual_sac import Z_SIGN_CONTRACT, default_a5_z_sweep, z_sweep_manifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_RUN = "results/patch358_marvel_direct_executor_gate4_b120_full_mdqd_b120_s7"
DEFAULT_CONTRACT = (
    "paper_notes/abc_exec_20260626_learned_executor_repair_contract_after_A4_full/"
    "marvel_learned_executor_repair_contract.json"
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _ps_python() -> str:
    return "& 'C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe'"


def _map_window(start: int, count: int) -> list[int]:
    return [int(start) + offset for offset in range(int(count))]


def _collection_command(
    *,
    source_run: str,
    output_dir: str,
    maps: list[int],
    seed: int,
    point: Any,
    top_k: int,
    epochs: int,
) -> str:
    map_args = " ".join(str(item) for item in maps)
    return (
        f"{_ps_python()} -m scripts.run_marvel_descriptor_residual_policy_smoke "
        f"--source-run {source_run} "
        f"--output-dir {output_dir} "
        f"--top-k {int(top_k)} "
        "--selection official_proxy_diverse "
        f"--collect-map-indices {map_args} "
        f"--eval-map-indices {map_args} "
        "--max-episode-step 32 "
        "--num-sim-steps 2 "
        "--same-seed-eval "
        "--record-residual-eval-transitions "
        "--record-policy-embeddings "
        "--residual-target-gating candidate_no_degrade "
        "--descriptor-target-mode official_proxy "
        "--official-param-mode benchmark_default "
        f"--epochs {int(epochs)} "
        "--learning-rate 0.003 "
        f"--blend-alpha {float(point.blend_alpha):.3f} "
        f"--residual-alpha {float(point.residual_alpha):.3f} "
        f"--z-budget {float(point.z_budget):.3f} "
        f"--snd-desired {float(point.snd_desired):.3f} "
        f"--official-kl-coef {float(point.official_kl_coef):.4f} "
        f"--residual-l2-coef {float(point.residual_l2_coef):.6f} "
        f"--safe-target-loss-weight {float(point.safe_target_loss_weight):.3f} "
        "--hidden-dim 48 "
        f"--seed {int(seed)} "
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


def _audit_command(plan_json: str, output_dir: str) -> str:
    return (
        f"{_ps_python()} -m scripts.audit_marvel_a5_z_sweep "
        f"--plan {plan_json} "
        f"--output-dir {output_dir}"
    )


def build_plan(
    contract: dict[str, Any],
    *,
    source_run: str,
    train_map_start: int,
    train_map_count: int,
    holdout_map_count: int,
    top_k: int,
    epochs: int,
    seed_base: int,
) -> dict[str, Any]:
    train_maps = _map_window(train_map_start, train_map_count)
    holdout_maps = _map_window(train_map_start + train_map_count, holdout_map_count)
    points = default_a5_z_sweep()
    collection_commands: list[str] = []
    index_commands: list[str] = []
    collection_dirs: list[str] = []
    index_dirs: list[str] = []
    configs: list[dict[str, Any]] = []
    source_run_exists = _resolve(source_run).exists()

    for split_name, maps, split_offset in (
        ("train", train_maps, 0),
        ("holdout_source", holdout_maps, 100),
    ):
        for point_id, point in enumerate(points, start=1):
            prefix = f"A5{point_id:02d}" if split_name == "train" else f"A5H{point_id:02d}"
            tag = f"{prefix}_{point.tag}_{split_name}_m{'-'.join(str(x) for x in maps)}"
            collection_dir = f"paper_notes/abc_exec_20260626_{tag}_replay"
            index_dir = f"paper_notes/abc_exec_20260626_{tag}_index"
            seed = int(seed_base) + split_offset + point_id
            point_payload = point.to_dict()
            point_payload["z_tag"] = str(point_payload.pop("tag"))
            collection_dirs.append(collection_dir)
            index_dirs.append(index_dir)
            configs.append(
                {
                    "tag": tag,
                    "split": split_name,
                    "maps": maps,
                    "seed": seed,
                    **point_payload,
                }
            )
            collection_commands.append(
                _collection_command(
                    source_run=source_run,
                    output_dir=collection_dir,
                    maps=maps,
                    seed=seed,
                    point=point,
                    top_k=top_k,
                    epochs=epochs,
                )
            )
            index_commands.append(_index_command(collection_dir, index_dir))

    guard_commands = [
        _guard_command(index_dirs, "paper_notes/abc_exec_20260626_A5_contextual_guard_holdout_source_maps", "holdout_source"),
        *[
            _guard_command(
                index_dirs,
                f"paper_notes/abc_exec_20260626_A5_contextual_guard_holdout_{point.tag}",
                point.tag,
            )
            for point in points
        ],
    ]
    plan_json = "paper_notes/abc_exec_20260626_A5_rotating_map_collection_plan/marvel_a5_rotating_map_collection_plan.json"
    audit_commands = [
        _audit_command(
            plan_json,
            "paper_notes/abc_exec_20260626_A5_z_sweep_audit_after_collection",
        )
    ]

    return {
        "schema": "md_qd_swarm_marvel_a5_rotating_map_collection_plan_v1",
        "source_run": source_run,
        "source_run_exists": source_run_exists,
        "input_contract_decision": contract.get("decision"),
        "input_contract_ready_for_guard_training": contract.get("ready_for_guard_training"),
        "input_contract_ready_for_official_scaleup": contract.get("ready_for_official_scaleup"),
        "input_contract_p0_selected_count": contract.get("p0_selected_count"),
        "train_maps": train_maps,
        "holdout_source_maps": holdout_maps,
        "z_sign_contract": Z_SIGN_CONTRACT,
        "z_sweep_manifest": z_sweep_manifest(),
        "true_z_conditioned_actor_evidence": True,
        "runner_boundary": (
            "The current runner exposes policy(obs, desc_prime, z_budget) through "
            "the learned residual actor head. residual_alpha/blend_alpha/KL/L2 still "
            "set the training/search envelope, so this remains diagnostic smoke data "
            "rather than full epigraph SAC."
        ),
        "configs": configs,
        "collection_dirs": collection_dirs,
        "index_dirs": index_dirs,
        "collection_commands": collection_commands,
        "index_commands": index_commands,
        "guard_commands": guard_commands,
        "audit_commands": audit_commands,
        "success_gate": {
            "p0_selected_count_min_before_scaleup": 1,
            "source_holdout_balanced_accuracy_min": 0.70,
            "source_holdout_recall_min": 0.70,
            "z_sweep_monotonic_or_ordered_signal_required": True,
            "official_explored_gap_must_not_worsen_vs_A4": True,
            "descriptor_landing_or_compactness_must_improve": True,
        },
        "stop_rule": (
            "If A5 z sweep has no ordered signal, source-holdout remains unstable, or P0 selected_count stays zero, "
            "do not train full SAC and do not run b80/b120/b160."
        ),
    }


def write_markdown(plan: dict[str, Any], output: Path) -> None:
    lines = [
        "# MARVEL A5 Rotating-Map z-Budget Collection Plan",
        "",
        f"Schema: `{plan['schema']}`",
        f"Source run exists: `{plan['source_run_exists']}`",
        f"Input contract decision: `{plan['input_contract_decision']}`",
        f"Input P0 selected count: `{plan['input_contract_p0_selected_count']}`",
        "",
        "## Boundary",
        "",
        "```text",
        plan["runner_boundary"],
        "```",
        "",
        "## z Sign Contract",
        "",
        "```text",
        plan["z_sign_contract"],
        "```",
        "",
        "## Map Rotation",
        "",
        f"- train maps: `{plan['train_maps']}`",
        f"- holdout-source maps: `{plan['holdout_source_maps']}`",
        "",
        "## Configs",
        "",
        "| Tag | Split | Maps | z_budget | Residual alpha | Blend alpha | KL coef | SND_des |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for cfg in plan["configs"]:
        lines.append(
            "| {tag} | {split} | {maps} | {z:.2f} | {ra:.3f} | {ba:.3f} | {kl:.4f} | {snd:.3f} |".format(
                tag=cfg["tag"],
                split=cfg["split"],
                maps=",".join(str(item) for item in cfg["maps"]),
                z=float(cfg["z_budget"]),
                ra=float(cfg["residual_alpha"]),
                ba=float(cfg["blend_alpha"]),
                kl=float(cfg["official_kl_coef"]),
                snd=float(cfg["snd_desired"]),
            )
        )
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
    parser.add_argument("--contract", default=DEFAULT_CONTRACT)
    parser.add_argument("--source-run", default=DEFAULT_SOURCE_RUN)
    parser.add_argument("--train-map-start", type=int, default=2)
    parser.add_argument("--train-map-count", type=int, default=2)
    parser.add_argument("--holdout-map-count", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=260850)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_A5_rotating_map_collection_plan")
    args = parser.parse_args()

    contract_path = _resolve(args.contract)
    contract = _read_json(contract_path)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = build_plan(
        contract,
        source_run=args.source_run,
        train_map_start=int(args.train_map_start),
        train_map_count=int(args.train_map_count),
        holdout_map_count=int(args.holdout_map_count),
        top_k=int(args.top_k),
        epochs=int(args.epochs),
        seed_base=int(args.seed_base),
    )
    plan_path = output_dir / "marvel_a5_rotating_map_collection_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(plan, output_dir / "marvel_a5_rotating_map_collection_plan.md")
    commands = ["# A5 rotating-map z-budget collection plan", ""]
    commands.extend(plan["collection_commands"])
    commands.append("")
    commands.extend(plan["index_commands"])
    commands.append("")
    commands.extend(plan["guard_commands"])
    commands.append("")
    commands.extend(plan["audit_commands"])
    commands.append("")
    (output_dir / "commands.ps1").write_text("\n\n".join(commands), encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "config_count": len(plan["configs"]),
                "source_run_exists": plan["source_run_exists"],
                "input_contract_decision": plan["input_contract_decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
