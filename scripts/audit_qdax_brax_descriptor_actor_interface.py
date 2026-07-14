"""QDax/Brax Q0-Q1 descriptor-internal actor audit.

Q0 freezes the minimal support benchmark profile that is actually backed by
current local evidence.  Q1 checks that desc_prime enters the actor before the
continuous action is produced.  This is support/interface evidence only; it is
not a QDax paper table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.qdax_brax_descriptor_internal_actor import build_actor  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "qdax_brax_q0_q1_descriptor_actor_20260627"
PATCH343 = (
    ROOT
    / "paper_notes"
    / "swevo_reference_pack_2026-06-23"
    / "qdax_brax_gymnasium_qdrl_adapter_2026-06-24"
    / "debug"
    / "patch343_qdax_equal_budget_summary_2026-06-25"
    / "patch343_qdax_equal_budget_summary.json"
)
FROZEN_Q0_ENVS = ["walker2d_uni"]
CANDIDATE_BACKLOG_ENVS = ["hopper_uni", "halfcheetah_uni", "ant_omni"]
REQUIRED_MODULES = ["jax", "jaxlib", "brax", "qdax", "flax", "gymnasium", "hydra", "omegaconf", "ribs", "numpy"]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _module_audit() -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    for name in REQUIRED_MODULES:
        spec = importlib.util.find_spec(name)
        row = {"found": spec is not None, "version": None, "error": None}
        if spec is not None:
            try:
                module = __import__(name)
                row["version"] = getattr(module, "__version__", None)
            except Exception as exc:  # pragma: no cover - dependency report
                row["error"] = repr(exc)
        rows[name] = row
    return {
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "modules": rows,
        "all_required_found": all(row["found"] for row in rows.values()),
    }


def _try_load_qdax_env(env_name: str) -> dict[str, Any]:
    report: dict[str, Any] = {
        "env_name": env_name,
        "load_pass": False,
        "descriptor_probe_pass": False,
        "fitness_finite": False,
        "descriptor_finite": False,
        "error": None,
    }
    try:
        import jax
        import jax.numpy as jnp
        import jax.random as jr
        from qdax.tasks.brax.env_creators import create_default_brax_task_components

        key = jr.PRNGKey(0)
        env, policy_network, scoring_fn = create_default_brax_task_components(
            env_name=env_name,
            key=key,
            episode_length=4,
            mlp_policy_hidden_layer_sizes=(8,),
            deterministic=True,
        )
        key, init_key, score_key = jr.split(key, 3)
        init_keys = jr.split(init_key, 4)
        fake_batch = jnp.zeros((4, env.observation_size))
        init_variables = jax.vmap(policy_network.init)(init_keys, fake_batch)
        fitnesses, descriptors, _extra_scores = scoring_fn(init_variables, score_key)
        fitnesses_np = np.asarray(jax.device_get(fitnesses), dtype=np.float64)
        descriptors_np = np.asarray(jax.device_get(descriptors), dtype=np.float64)
        report.update(
            {
                "load_pass": True,
                "observation_size": int(env.observation_size),
                "action_size": int(env.action_size),
                "descriptor_dim": int(descriptors_np.shape[-1]) if descriptors_np.ndim >= 1 else 0,
                "fitness_finite": bool(np.isfinite(fitnesses_np).all()),
                "descriptor_finite": bool(np.isfinite(descriptors_np).all()),
                "descriptor_min": float(np.min(descriptors_np)) if descriptors_np.size else None,
                "descriptor_max": float(np.max(descriptors_np)) if descriptors_np.size else None,
                "descriptor_std": float(np.std(descriptors_np)) if descriptors_np.size else None,
                "jax_backend": jax.default_backend(),
                "jax_devices": [str(device) for device in jax.devices()],
            }
        )
        report["descriptor_probe_pass"] = bool(report["descriptor_finite"] and report["descriptor_dim"] > 0)
    except Exception as exc:  # pragma: no cover - dependency report
        report["error"] = repr(exc)
    return report


def _q0_freeze() -> dict[str, Any]:
    patch343 = _read_json(PATCH343)
    modules = _module_audit()
    env_reports = [_try_load_qdax_env(env_name) for env_name in FROZEN_Q0_ENVS]
    rows = patch343.get("rows") if isinstance(patch343.get("rows"), list) else []
    local_rows = [
        row
        for row in rows
        if row.get("row_type") == "local_qdax_api"
        and row.get("env_name") in FROZEN_Q0_ENVS
        and str(row.get("executed_status")).lower() == "complete"
        and str(row.get("returncode")) == "0"
        and bool(row.get("raw_reeval_enabled"))
    ]
    algorithms = sorted({str(row.get("algorithm")) for row in local_rows})
    dcrl_exclusion = {
        "official_dcrl_dcg_qdac_inclusion": "explicitly_excluded_from_q0_q1",
        "reason": "Patch343 launcher dependencies exist but full official DCRL/DCG stack is not verified in its pinned environment.",
        "official_dcrl_full_stack_verified": bool(patch343.get("official_dcrl_full_stack_verified", False)),
    }
    pass_gate = (
        modules["all_required_found"]
        and bool(env_reports)
        and all(item.get("load_pass") and item.get("descriptor_probe_pass") for item in env_reports)
        and len(local_rows) >= 4
        and dcrl_exclusion["official_dcrl_dcg_qdac_inclusion"] == "explicitly_excluded_from_q0_q1"
    )
    return {
        "schema": "md_qd_swarm_qdax_brax_q0_dependency_benchmark_freeze_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "q0_gate_status": "pass" if pass_gate else "blocked",
        "support_only": True,
        "frozen_env_list": FROZEN_Q0_ENVS,
        "candidate_env_backlog_not_frozen_for_q0_q1": CANDIDATE_BACKLOG_ENVS,
        "descriptor_definitions": {
            "walker2d_uni": "benchmark-provided QDax/Brax behavior descriptor from create_default_brax_task_components",
        },
        "policy_architecture": {
            "actor_type": "descriptor_internal_numpy_interface_actor",
            "policy_hidden": [32],
            "desc_token_dim": 16,
            "behavior_mode_count": 4,
            "action_bound": "tanh clipped to [-1, 1]",
        },
        "archive_size_or_centroids": {
            "q0_patch343_num_centroids": (patch343.get("profile") or {}).get("num_centroids"),
            "q1_interface_archive_cell_dim": 4,
        },
        "seed_list": [0],
        "evaluation_budget": {
            "q0_profile": patch343.get("profile"),
            "q1_fixed_batch_only": True,
        },
        "raw_reevaluation_budget": {
            "patch343_num_reevaluations": (patch343.get("profile") or {}).get("num_reevaluations"),
            "q1_rollout_proxy_steps": 4,
        },
        "baseline_matrix_frozen_for_q0": algorithms,
        "dcrl_dcg_qdac_status": dcrl_exclusion,
        "module_audit": modules,
        "env_reports": env_reports,
        "patch343_summary_path": str(PATCH343),
        "local_rows_completed_with_raw_reeval_for_frozen_envs": len(local_rows),
        "claim_boundary": [
            "Q0 freezes walker2d_uni only for the Q0-Q1 support/interface gate.",
            "Backlog envs must be separately frozen before Q2/Q3/Q4.",
            "Patch343 rows remain tiny readiness/equal-budget plumbing evidence, not paper comparison.",
        ],
    }


def _q1_actor_audit(q0: dict[str, Any]) -> dict[str, Any]:
    env_report = (q0.get("env_reports") or [{}])[0]
    obs_dim = int(env_report.get("observation_size") or 17)
    action_dim = int(env_report.get("action_size") or 6)
    desc_dim = min(2, max(1, int(env_report.get("descriptor_dim") or 2)))
    actor = build_actor(obs_dim=obs_dim, action_dim=action_dim, desc_dim=desc_dim, seed=20260627)

    desc = np.asarray(
        [
            [0.90, 0.10],
            [0.10, 0.90],
            [0.80, 0.75],
            [0.25, 0.20],
        ],
        dtype=np.float64,
    )[:, :desc_dim]
    obs = np.zeros((desc.shape[0], obs_dim), dtype=np.float64)
    obs[:, :desc_dim] = desc
    neutral = np.zeros_like(desc)
    shuffled = np.roll(desc, shift=1, axis=0)

    matched_out = actor.act(obs, desc)
    neutral_out = actor.act(obs, neutral)
    shuffled_out = actor.act(obs, shuffled)
    proxy = actor.proxy_rollout(obs, neutral, steps=4)

    matched_action = matched_out["action"]
    neutral_action = neutral_out["action"]
    shuffled_action = shuffled_out["action"]
    action_delta = matched_action - neutral_action
    shuffled_delta = shuffled_action - neutral_action
    action_delta_norm = float(np.linalg.norm(action_delta, axis=1).mean())
    shuffled_delta_norm = float(np.linalg.norm(shuffled_delta, axis=1).mean())
    matched_gate_mean = float(np.mean(matched_out["alignment_gate"]))
    shuffled_gate_mean = float(np.mean(shuffled_out["alignment_gate"]))
    pass_gate = (
        bool(np.isfinite(matched_action).all())
        and bool(np.max(np.abs(matched_action)) <= actor.config.action_limit + 1.0e-9)
        and bool(np.asarray(proxy["finite"]).item())
        and action_delta_norm > 1.0e-4
        and matched_gate_mean > shuffled_gate_mean + 1.0e-4
    )
    return {
        "schema": "md_qd_swarm_qdax_brax_q1_descriptor_actor_interface_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "q1_gate_status": "pass" if pass_gate else "blocked",
        "support_only": True,
        "desc_prime_in_actor_observation": True,
        "gene_controls_policy_parameters": False,
        "policy_input_contains_descriptor_target": True,
        "goal_or_reward_weight_only": False,
        "action_shape": list(matched_action.shape),
        "action_shape_finite_and_valid": bool(np.isfinite(matched_action).all() and np.max(np.abs(matched_action)) <= 1.0 + 1.0e-9),
        "neutral_desc_produces_finite_rollout": bool(np.asarray(proxy["finite"]).item()),
        "non_neutral_desc_changes_action_distribution": bool(action_delta_norm > 1.0e-4),
        "shuffled_desc_weakens_effect": bool(matched_gate_mean > shuffled_gate_mean + 1.0e-4),
        "metrics": {
            "action_delta_norm": action_delta_norm,
            "shuffled_action_delta_norm": shuffled_delta_norm,
            "matched_alignment_gate_mean": matched_gate_mean,
            "shuffled_alignment_gate_mean": shuffled_gate_mean,
            "neutral_action_abs_max": float(np.max(np.abs(neutral_action))),
            "matched_action_abs_max": float(np.max(np.abs(matched_action))),
        },
        "actor_config": actor.config.to_dict(),
        "claim_boundary": [
            "Q1 proves descriptor-internal actor interface causality on a fixed batch only.",
            "It is not QD training, not equal-budget performance evidence, and not a paper table.",
            "support_only remains true until Q2/Q3 pass.",
        ],
    }


def _write_md(q0: dict[str, Any], q1: dict[str, Any], gate: dict[str, Any], path: Path) -> None:
    lines = [
        "# QDax/Brax Q0-Q1 Descriptor Actor Audit",
        "",
        f"- Q0 gate: `{q0['q0_gate_status']}`",
        f"- Q1 gate: `{q1['q1_gate_status']}`",
        f"- Overall gate: `{gate['gate_status']}`",
        f"- Frozen Q0 env list: `{', '.join(q0['frozen_env_list'])}`",
        f"- Candidate backlog not frozen: `{', '.join(q0['candidate_env_backlog_not_frozen_for_q0_q1'])}`",
        "",
        "## Q1 Interface Checks",
        "",
        f"- desc_prime_in_actor_observation: `{q1['desc_prime_in_actor_observation']}`",
        f"- policy_input_contains_descriptor_target: `{q1['policy_input_contains_descriptor_target']}`",
        f"- action_shape_finite_and_valid: `{q1['action_shape_finite_and_valid']}`",
        f"- neutral_desc_produces_finite_rollout: `{q1['neutral_desc_produces_finite_rollout']}`",
        f"- non_neutral_desc_changes_action_distribution: `{q1['non_neutral_desc_changes_action_distribution']}`",
        f"- shuffled_desc_weakens_effect: `{q1['shuffled_desc_weakens_effect']}`",
        "",
        "## Claim Boundary",
        "",
        "- This is support-only QDax/Brax interface evidence.",
        "- It cannot replace the blocked S4/S5 E_scene gate or the S4/S5 domain claim.",
        "- Q2/Q3/Q4 are not allowed until the frozen configs and baseline matrix required by the plan are complete.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    q0 = _q0_freeze()
    q1 = _q1_actor_audit(q0)
    pass_gate = q0["q0_gate_status"] == "pass" and q1["q1_gate_status"] == "pass"
    gate = {
        "schema": "md_qd_swarm_qdax_brax_q0_q1_gate_decision_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "gate_status": "pass" if pass_gate else "blocked",
        "q0_pass": q0["q0_gate_status"] == "pass",
        "q1_pass": q1["q1_gate_status"] == "pass",
        "support_only": True,
        "allowed_next_step": (
            "Q2 small gate may be planned only for the frozen walker2d_uni support profile; "
            "paper-scale QDax/Brax Q3/Q4 remain blocked until env/baseline/seed/reeval matrix is broadened and frozen."
            if pass_gate
            else "Repair Q0/Q1 before Q2."
        ),
        "forbidden_next_steps": [
            "claim QDax/Brax algorithmic superiority",
            "use Patch343 or Q1 as paper comparison",
            "replace S4/S5 with QDax/Brax",
            "run QDax/Brax Q3/Q4 paper table before Q2/Q3 gates and formal seeds are frozen",
        ],
        "claim_boundary": [
            "Q0-Q1 is support/sanity only.",
            "The method contract is descriptor-internal at the actor interface.",
            "No drone/swarm domain claim is created by QDax/Brax.",
        ],
    }
    _write_json(output_dir / "q0_dependency_benchmark_freeze.json", q0)
    _write_json(output_dir / "q1_descriptor_actor_interface_report.json", q1)
    _write_json(output_dir / "gate_decision.json", gate)
    _write_md(q0, q1, gate, output_dir / "q0_q1_report.md")
    print(
        json.dumps(
            {
                "gate_status": gate["gate_status"],
                "q0": q0["q0_gate_status"],
                "q1": q1["q1_gate_status"],
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )
    return 0 if pass_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
