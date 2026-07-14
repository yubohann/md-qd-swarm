"""Patch282E descriptor noise floor and hidden-gene leakage audit.

This is a diagnostic script, not a new method.  It checks three failure modes
that can make the Route-B executor evidence look weaker or stronger than it is:

1. Short-rollout descriptor noise can exceed the gene-induced descriptor signal.
2. The compact_comm archive projection can be effectively one-dimensional.
3. Hidden-gene ablations can leak role/neighbor information.

The output is intended to decide how much weight VMAS/MPE mechanism gates should
receive relative to IsaacLab 3D evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mdqd.descriptors import Descriptor, project_descriptor
from mdqd.io import read_json, write_json
from run_patch235_mpe_gene_executor_axis_gate import _gene_payload, _policy_gene_for_mode
from run_patch280c_role_gnn_ctde_gene_use_gate import (
    CentralGraphCritic,
    RoleGNNFiLMActor,
    _descriptor_l2,
    _expected_descriptor_from_gene,
    _mpe_action_xy,
    _quality,
    _roles_tensor,
    _rollout_metrics_from_history,
    _subtargets_tensor,
    _target_independent_descriptor,
)


DEFAULT_MPE_RUNS = (
    "patch280e_true_ppo_v9_conservative_seed280451_2026-06-23",
    "patch280e_true_ppo_v8_descriptor_seed280451_2026-06-23",
    "patch280e_true_ppo_v7_seed280451_2026-06-23",
)

DEFAULT_VMAS_TABLE = "results/patch282c_vmas_table_c_baselines_v2_2026-06-23/summary.json"


@dataclass
class MPEContext:
    run_dir: Path
    summary: dict[str, Any]
    actor: Any
    critic: Any
    genes: list[np.ndarray]
    device: Any


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpe-runs", default=",".join(DEFAULT_MPE_RUNS))
    parser.add_argument("--mpe-result-root", default="results/patch280c_role_gnn_ctde_gene_use_gate")
    parser.add_argument("--vmas-table-summary", default=DEFAULT_VMAS_TABLE)
    parser.add_argument("--output-name", default="patch282e_descriptor_noise_floor_leakage_2026-06-23")
    parser.add_argument("--horizons", default="10,16,32,64")
    parser.add_argument("--eval-genes", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed-offset", type=int, default=28250000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-mpe-rollouts", action="store_true")
    return parser


def _parse_ints(raw: str) -> list[int]:
    values: list[int] = []
    for item in str(raw).split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    return sorted(set(value for value in values if value > 0))


def _read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _mpe_run_dir(root: Path, run_name: str) -> Path:
    direct = root / run_name
    if direct.exists():
        return direct
    rooted = ROOT / root / run_name
    if rooted.exists():
        return rooted
    raise FileNotFoundError(f"cannot find MPE run directory: {run_name}")


def _tensor_state(state: dict[str, Any], *, device: str) -> dict[str, Any]:
    import torch

    return {key: torch.as_tensor(value, dtype=torch.float32, device=torch.device(device)) for key, value in state.items()}


def _load_mpe_context(run_dir: Path, *, device_name: str, eval_genes: int) -> MPEContext:
    import torch

    summary = read_json(run_dir / "run_summary.json")
    checkpoint = read_json(run_dir / "checkpoint.json")
    device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
    actor = RoleGNNFiLMActor(
        obs_dim=int(checkpoint["obs_dim"]),
        act_dim=int(checkpoint["act_dim"]),
        hidden_dim=int(checkpoint["actor_hidden_dim"]),
        device=device,
    )
    critic = CentralGraphCritic(
        obs_dim=int(checkpoint["obs_dim"]),
        hidden_dim=int(checkpoint["critic_hidden_dim"]),
        device=device,
    )
    actor.module.load_state_dict(_tensor_state(checkpoint["actor_state_dict"], device=str(device)))
    critic.module.load_state_dict(_tensor_state(checkpoint["critic_state_dict"], device=str(device)))
    rows = _read_rows(run_dir / "per_agent_gene_rows.json")
    genes = [np.asarray(row["gene"]["values"], dtype=np.float32) for row in rows[: int(eval_genes)]]
    return MPEContext(run_dir=run_dir, summary=summary, actor=actor, critic=critic, genes=genes, device=device)


def _mask_neighbor_tail(obs_batch: Any) -> Any:
    """Mask MPE simple_spread neighbor/communication-like tail features.

    For N=3 simple_spread, obs is usually self vel(2), self pos(2), landmark
    rel pos(6), other-agent rel pos and comm-like tail.  Zeroing from index 10
    is deliberately conservative and used only for leakage diagnosis.
    """

    if int(obs_batch.shape[1]) <= 10:
        return obs_batch
    masked = obs_batch.clone()
    masked[:, 10:] = 0.0
    return masked


def _mpe_rollout_variant(
    *,
    context: MPEContext,
    gene: np.ndarray,
    seed: int,
    horizon: int,
    policy_gene_mode: str,
    mask_role: bool = False,
    mask_neighbor_obs: bool = False,
    zero_subtargets: bool = False,
) -> dict[str, Any]:
    import torch
    from mpe2 import simple_spread_v3

    actor = context.actor
    device = context.device
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    env = simple_spread_v3.parallel_env(
        N=int(context.summary.get("agents", 3)),
        continuous_actions=True,
        max_cycles=max(1, int(horizon)),
    )
    obs, _infos = env.reset(seed=int(seed))
    agents = list(env.agents)
    expected = _expected_descriptor_from_gene(gene)
    policy_gene = _policy_gene_for_mode(mode=str(policy_gene_mode), gene=gene, shuffled_gene=None)
    gene_tensor = torch.as_tensor(policy_gene, dtype=torch.float32, device=device)
    subtargets_tensor = _subtargets_tensor(policy_gene, len(agents), device)
    if bool(zero_subtargets):
        subtargets_tensor = torch.zeros_like(subtargets_tensor)
    roles_tensor = _roles_tensor(len(agents), device)
    if bool(mask_role):
        roles_tensor = torch.zeros_like(roles_tensor)

    env_rewards: list[float] = []
    positions_history: list[np.ndarray] = []
    actions_history: list[np.ndarray] = []
    action_norm_history: list[list[float]] = []
    slot_tracking_errors: list[float] = []
    anchor_action_alignments: list[float] = []

    for _step in range(max(1, int(horizon))):
        if not agents:
            break
        positions_xy = np.stack([np.asarray(obs[a], dtype=float)[2:4] for a in agents], axis=0)
        positions_history.append(positions_xy)
        obs_batch = torch.as_tensor(
            np.asarray([np.asarray(obs[a], dtype=np.float32) for a in agents], dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        if bool(mask_neighbor_obs):
            obs_batch = _mask_neighbor_tail(obs_batch)
        if subtargets_tensor.shape[0] != len(agents):
            subtargets_tensor = _subtargets_tensor(policy_gene, len(agents), device)
            if bool(zero_subtargets):
                subtargets_tensor = torch.zeros_like(subtargets_tensor)
            roles_tensor = _roles_tensor(len(agents), device)
            if bool(mask_role):
                roles_tensor = torch.zeros_like(roles_tensor)
        with torch.no_grad():
            action_tensor = torch.sigmoid(actor(obs_batch, gene_tensor, subtargets_tensor, roles_tensor))
        action_np = action_tensor.detach().cpu().numpy().astype(np.float32)
        actions_history.append(action_np)
        action_norm_history.append([float(np.linalg.norm(row)) for row in action_np])
        center_xy = np.mean(positions_xy, axis=0)
        sub_np = subtargets_tensor.detach().cpu().numpy()
        step_slot_errors = []
        step_alignments = []
        for idx in range(min(len(agents), len(sub_np))):
            desired_offset = np.asarray(sub_np[idx, :2], dtype=float)
            slot_error_vec = (positions_xy[idx] - center_xy) - desired_offset
            step_slot_errors.append(float(np.linalg.norm(slot_error_vec)))
            desired_motion = np.asarray(sub_np[idx, 2:4], dtype=float) - 0.95 * slot_error_vec
            action_vec = _mpe_action_xy(action_np[idx])
            denom = float(np.linalg.norm(desired_motion) * np.linalg.norm(action_vec))
            step_alignments.append(float(np.dot(desired_motion, action_vec) / denom) if denom > 1e-9 else 0.0)
        slot_tracking_errors.append(float(np.mean(step_slot_errors)) if step_slot_errors else 0.0)
        anchor_action_alignments.append(float(np.mean(step_alignments)) if step_alignments else 0.0)
        actions = {agent: action_np[idx] for idx, agent in enumerate(agents)}
        obs, rewards, terminations, truncations, _infos = env.step(actions)
        env_rewards.append(float(np.mean([float(rewards[a]) for a in rewards])) if rewards else -4.0)
        agents = [a for a in agents if not bool(terminations.get(a, False)) and not bool(truncations.get(a, False))]

    env.close()
    metrics = _rollout_metrics_from_history(positions=positions_history, actions=actions_history, rewards=env_rewards)
    descriptor = _target_independent_descriptor(metrics)
    metrics["slot_tracking_error_mean"] = float(np.mean(slot_tracking_errors)) if slot_tracking_errors else 0.0
    metrics["anchor_action_alignment_mean"] = float(np.mean(anchor_action_alignments)) if anchor_action_alignments else 0.0
    metrics["role_action_variance_norm"] = (
        max(0.0, min(1.0, float(np.mean([np.var(x) for x in action_norm_history])) / 0.18))
        if action_norm_history
        else 0.0
    )
    row = {
        "gene": tuple(float(x) for x in gene),
        "policy_gene": tuple(float(x) for x in policy_gene),
        "policy_gene_mode": policy_gene_mode,
        "expected_descriptor": expected,
        "descriptor": descriptor,
        "expected_l2": _descriptor_l2(descriptor, expected),
        "metrics": metrics,
        "trajectory_summary": {"steps": len(positions_history)},
    }
    row["quality"] = _quality(row)
    return row


def _pairwise_l2(values: np.ndarray) -> list[float]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] <= 1:
        return []
    out: list[float] = []
    for i in range(arr.shape[0]):
        for j in range(i + 1, arr.shape[0]):
            out.append(float(np.linalg.norm(arr[i] - arr[j])))
    return out


def _effective_rank(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return {
            "sample_count": int(arr.shape[0]) if arr.ndim else 0,
            "dim": int(arr.shape[1]) if arr.ndim == 2 else 0,
            "variance": [],
            "eigenvalues": [],
            "pc1_ratio": 0.0,
            "effective_rank": 0.0,
            "low_dimensional": True,
        }
    variances = np.var(arr, axis=0).astype(float)
    centered = arr - np.mean(arr, axis=0, keepdims=True)
    cov = np.cov(centered, rowvar=False)
    eigvals = np.linalg.eigvalsh(np.atleast_2d(cov)).astype(float)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    total = float(np.sum(eigvals))
    if total <= 1e-12:
        return {
            "sample_count": int(arr.shape[0]),
            "dim": int(arr.shape[1]),
            "variance": variances.tolist(),
            "eigenvalues": eigvals.tolist(),
            "pc1_ratio": 1.0,
            "effective_rank": 0.0,
            "low_dimensional": True,
        }
    probs = eigvals / total
    entropy = -float(np.sum([p * math.log(max(float(p), 1e-12)) for p in probs if p > 0.0]))
    effective_rank = float(math.exp(entropy))
    pc1_ratio = float(eigvals[0] / total)
    return {
        "sample_count": int(arr.shape[0]),
        "dim": int(arr.shape[1]),
        "variance": variances.tolist(),
        "eigenvalues": eigvals.tolist(),
        "pc1_ratio": pc1_ratio,
        "effective_rank": effective_rank,
        "low_dimensional": bool(effective_rank < min(1.5, arr.shape[1] - 0.25) or pc1_ratio >= 0.85),
    }


def _rows_to_values(rows: list[dict[str, Any]], *, mode: str = "original4d") -> np.ndarray:
    values = []
    for row in rows:
        descriptor = row["descriptor"]
        if isinstance(descriptor, dict):
            descriptor = Descriptor(
                names=tuple(str(x) for x in descriptor["names"]),
                values=tuple(float(x) for x in descriptor["values"]),
            )
        metrics = row.get("metrics", {})
        projected = descriptor if mode == "original4d" else project_descriptor(descriptor, metrics, mode)
        values.append([float(x) for x in projected.values])
    return np.asarray(values, dtype=float)


def _stats_for_rows(rows: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    values = _rows_to_values(rows, mode=mode)
    return {
        "count": int(len(rows)),
        "descriptor_pairwise_l2_mean": float(np.mean(_pairwise_l2(values))) if len(rows) > 1 else 0.0,
        "descriptor_pairwise_l2_max": float(np.max(_pairwise_l2(values))) if len(rows) > 1 else 0.0,
        "quality_mean": float(np.mean([float(row.get("quality", 0.0)) for row in rows])) if rows else 0.0,
        "expected_l2_mean": float(np.mean([float(row.get("expected_l2", 0.0)) for row in rows])) if rows else 0.0,
        "dimensionality": _effective_rank(values),
    }


def _mpe_noise_and_leakage(
    context: MPEContext,
    *,
    horizons: list[int],
    repeats: int,
    seed_offset: int,
) -> dict[str, Any]:
    run_results: dict[str, Any] = {
        "run_name": str(context.summary.get("run_name", context.run_dir.name)),
        "source_horizon": int(context.summary.get("horizon", 0)),
        "eval_gene_count": int(len(context.genes)),
        "horizon_audit": [],
        "leakage_audit": {},
    }
    for horizon in horizons:
        per_gene_repeat_descriptors: list[np.ndarray] = []
        gene_mean_descriptors: list[np.ndarray] = []
        per_gene_noise: list[float] = []
        all_rows = []
        for gene_idx, gene in enumerate(context.genes):
            rows = [
                _mpe_rollout_variant(
                    context=context,
                    gene=gene,
                    seed=int(seed_offset) + 1000 * gene_idx + repeat_idx,
                    horizon=int(horizon),
                    policy_gene_mode="per_agent_gene",
                )
                for repeat_idx in range(int(repeats))
            ]
            all_rows.extend(rows)
            desc = _rows_to_values(rows, mode="original4d")
            per_gene_repeat_descriptors.append(desc)
            gene_mean_descriptors.append(np.mean(desc, axis=0))
            per_gene_noise.append(float(np.mean(_pairwise_l2(desc))) if len(rows) > 1 else 0.0)
        gene_signal_values = np.asarray(gene_mean_descriptors, dtype=float)
        gene_signal = float(np.mean(_pairwise_l2(gene_signal_values))) if len(gene_mean_descriptors) > 1 else 0.0
        noise_floor = float(np.mean(per_gene_noise)) if per_gene_noise else 0.0
        snr = float(gene_signal / max(1e-9, noise_floor))
        run_results["horizon_audit"].append(
            {
                "horizon": int(horizon),
                "noise_floor_same_gene_seed_pairwise_l2": noise_floor,
                "gene_signal_between_gene_mean_pairwise_l2": gene_signal,
                "signal_to_noise_ratio": snr,
                "noise_floor_ge_gene_signal": bool(noise_floor >= gene_signal),
                "descriptor_original4d_dimensionality": _effective_rank(_rows_to_values(all_rows, mode="original4d")),
                "descriptor_compact_comm_dimensionality": _effective_rank(_rows_to_values(all_rows, mode="compact_comm")),
            }
        )

    source_horizon = int(context.summary.get("horizon", horizons[0] if horizons else 16))
    variants = {
        "per_agent_gene": dict(policy_gene_mode="per_agent_gene"),
        "hidden_gene_standard": dict(policy_gene_mode="hidden_gene"),
        "hidden_gene_role_masked": dict(policy_gene_mode="hidden_gene", mask_role=True),
        "hidden_gene_role_neighbor_obs_masked": dict(
            policy_gene_mode="hidden_gene",
            mask_role=True,
            mask_neighbor_obs=True,
        ),
        "strong_no_gene_role_neighbor_obs_subtarget_zero": dict(
            policy_gene_mode="no_gene",
            mask_role=True,
            mask_neighbor_obs=True,
            zero_subtargets=True,
        ),
    }
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for name, kwargs in variants.items():
        rows = []
        for gene_idx, gene in enumerate(context.genes):
            rows.append(
                _mpe_rollout_variant(
                    context=context,
                    gene=gene,
                    seed=int(seed_offset) + 70000 + gene_idx,
                    horizon=source_horizon,
                    **kwargs,
                )
            )
        variant_rows[name] = rows
    variant_stats = {name: _stats_for_rows(rows, mode="original4d") for name, rows in variant_rows.items()}
    compact_stats = {name: _stats_for_rows(rows, mode="compact_comm") for name, rows in variant_rows.items()}
    standard = variant_stats["hidden_gene_standard"]
    strong = variant_stats["hidden_gene_role_neighbor_obs_masked"]
    run_results["leakage_audit"] = {
        "source_horizon": source_horizon,
        "variant_stats_original4d": variant_stats,
        "variant_stats_compact_comm": compact_stats,
        "hidden_standard_minus_strong_quality": float(standard["quality_mean"] - strong["quality_mean"]),
        "hidden_standard_minus_strong_descriptor_spread": float(
            standard["descriptor_pairwise_l2_mean"] - strong["descriptor_pairwise_l2_mean"]
        ),
        "hidden_standard_minus_strong_expected_l2": float(strong["expected_l2_mean"] - standard["expected_l2_mean"]),
        "leakage_suspected": bool(
            (standard["quality_mean"] - strong["quality_mean"] > 0.02)
            or (standard["descriptor_pairwise_l2_mean"] - strong["descriptor_pairwise_l2_mean"] > 0.02)
            or (strong["expected_l2_mean"] - standard["expected_l2_mean"] > 0.03)
        ),
        "diagnostic_note": (
            "MPE strong-hidden masks role token and zeroes the neighbor/comm-like obs tail. "
            "It is intentionally harsher than the saved hidden_gene ablation."
        ),
    }
    return run_results


def _vmas_table_audit(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"available": False, "path": str(path), "reason": "summary file not found"}
    payload = read_json(path)
    aggregate = payload.get("aggregate", {})
    method_agg = aggregate.get("method_aggregate", {})
    selected = method_agg.get("selected_patch282_executor", {})
    hidden = method_agg.get("hidden_gene_saved", {})
    strong = method_agg.get("strong_hidden_role_and_local_error_masked", {})
    no_sub = method_agg.get("no_subtarget_saved", {})
    compact_values = []
    for run in payload.get("run_results", []):
        for method_name, stats in (run.get("method_stats") or {}).items():
            if method_name not in {"selected_patch282_executor", "hidden_gene_saved", "strong_hidden_role_and_local_error_masked"}:
                continue
            for cell in (((stats.get("archive") or {}).get("cells")) or []):
                desc = cell.get("descriptor") or {}
                values = desc.get("values") or []
                if len(values) == 2:
                    compact_values.append([float(values[0]), float(values[1])])
    hidden_spread = float(hidden.get("archive_aligned_descriptor_spread_mean", 0.0))
    strong_spread = float(strong.get("archive_aligned_descriptor_spread_mean", 0.0))
    selected_spread = float(selected.get("archive_aligned_descriptor_spread_mean", 0.0))
    return {
        "available": True,
        "path": str(path),
        "eval_genes": int(payload.get("eval_genes", 0)),
        "bins": int(payload.get("bins", 0)),
        "selected_vs_hidden_mean": aggregate.get("selected_vs_hidden_mean", {}),
        "selected_archive_spread": selected_spread,
        "hidden_archive_spread": hidden_spread,
        "no_subtarget_archive_spread": float(no_sub.get("archive_aligned_descriptor_spread_mean", 0.0)),
        "strong_hidden_archive_spread": strong_spread,
        "hidden_minus_strong_spread": float(hidden_spread - strong_spread),
        "selected_not_better_than_hidden": bool(selected_spread <= hidden_spread + 1e-9),
        "strong_hidden_reduces_spread": bool(strong_spread < hidden_spread),
        "compact_comm_dimensionality_from_archive_cells": _effective_rank(np.asarray(compact_values, dtype=float)),
        "diagnostic_note": (
            "VMAS Patch282C already masks role token and local formation error in strong-hidden, "
            "but does not rerun a horizon sweep here."
        ),
    }


def _aggregate_mpe(mpe_runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not mpe_runs:
        return {}
    by_horizon: dict[int, list[dict[str, Any]]] = {}
    for run in mpe_runs:
        for row in run.get("horizon_audit", []):
            by_horizon.setdefault(int(row["horizon"]), []).append(row)
    horizon_summary = []
    for horizon, rows in sorted(by_horizon.items()):
        horizon_summary.append(
            {
                "horizon": int(horizon),
                "noise_floor_mean": float(np.mean([float(row["noise_floor_same_gene_seed_pairwise_l2"]) for row in rows])),
                "gene_signal_mean": float(np.mean([float(row["gene_signal_between_gene_mean_pairwise_l2"]) for row in rows])),
                "snr_mean": float(np.mean([float(row["signal_to_noise_ratio"]) for row in rows])),
                "noise_ge_signal_rate": float(np.mean([float(bool(row["noise_floor_ge_gene_signal"])) for row in rows])),
                "compact_low_dimensional_rate": float(
                    np.mean([float(bool(row["descriptor_compact_comm_dimensionality"]["low_dimensional"])) for row in rows])
                ),
                "original4d_low_dimensional_rate": float(
                    np.mean([float(bool(row["descriptor_original4d_dimensionality"]["low_dimensional"])) for row in rows])
                ),
            }
        )
    leakage_rows = [run.get("leakage_audit", {}) for run in mpe_runs]
    return {
        "horizon_summary": horizon_summary,
        "leakage_suspected_rate": float(np.mean([float(bool(row.get("leakage_suspected"))) for row in leakage_rows])),
        "hidden_standard_minus_strong_quality_mean": float(
            np.mean([float(row.get("hidden_standard_minus_strong_quality", 0.0)) for row in leakage_rows])
        ),
        "hidden_standard_minus_strong_descriptor_spread_mean": float(
            np.mean([float(row.get("hidden_standard_minus_strong_descriptor_spread", 0.0)) for row in leakage_rows])
        ),
        "hidden_standard_minus_strong_expected_l2_mean": float(
            np.mean([float(row.get("hidden_standard_minus_strong_expected_l2", 0.0)) for row in leakage_rows])
        ),
    }


def _write_debug_files(output_dir: Path, summary: dict[str, Any]) -> None:
    debug_dir = output_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    hypotheses = [
        "# Patch282E hypotheses",
        "",
        "H-1: Short rollout descriptor noise causes false-negative gene-use evidence because same-gene descriptor variation is at least as large as between-gene descriptor signal.",
        "Test: repeated same-gene MPE rollouts across horizons; eliminate if SNR > 2 and noise < signal for all audited horizons.",
        "",
        "H-2: compact_comm is effectively low-dimensional because 2D short-horizon physics only occupies one dominant behavior direction.",
        "Test: covariance effective rank / PC1 ratio on original4d and compact_comm descriptors; eliminate if effective rank is clearly above 1.5 and PC1 ratio < 0.85.",
        "",
        "H-3: hidden-gene controls leak information because role token, soft-anchor graph, or neighbor-position observations remain available.",
        "Test: compare saved/standard hidden with strong-hidden masks; eliminate if strong-hidden does not reduce quality, spread, or L2 relative to standard hidden.",
        "",
    ]
    eliminated = [
        "# Patch282E eliminated hypotheses",
        "",
        "No hypothesis is eliminated until the JSON summary is inspected.",
        "",
    ]
    findings = [
        "# Patch282E findings",
        "",
        "## Symptom",
        "MPE/VMAS 2D mechanism gates can understate or overstate gene-use because short-rollout descriptors are noisy, compact_comm may be low-dimensional, and hidden-gene ablations may leak role/neighbor information.",
        "",
        "## Observed conditions",
        f"- Created at: {summary['created_at']}",
        f"- MPE runs audited: {len(summary.get('mpe_runs', []))}",
        f"- VMAS table available: {bool(summary.get('vmas_table_audit', {}).get('available'))}",
        "",
        "## Current result",
        f"- MPE aggregate: `{json.dumps(summary.get('mpe_aggregate', {}), ensure_ascii=False)}`",
        f"- VMAS audit: `{json.dumps(summary.get('vmas_table_audit', {}), ensure_ascii=False)}`",
        "",
    ]
    (debug_dir / "hypotheses.md").write_text("\n".join(hypotheses), encoding="utf-8")
    (debug_dir / "eliminated.md").write_text("\n".join(eliminated), encoding="utf-8")
    (debug_dir / "findings.md").write_text("\n".join(findings), encoding="utf-8")


def _markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Patch282E descriptor 噪声地板 / compact_comm 低维 / hidden-gene 泄露审计",
        "",
        f"- 创建时间: `{summary['created_at']}`",
        f"- 目的: `{summary['purpose']}`",
        "",
        "## 结论",
    ]
    mpe_agg = summary.get("mpe_aggregate", {})
    vmas = summary.get("vmas_table_audit", {})
    if mpe_agg:
        bad_horizons = [
            row
            for row in mpe_agg.get("horizon_summary", [])
            if float(row.get("snr_mean", 0.0)) < 2.0 or float(row.get("noise_ge_signal_rate", 0.0)) > 0.0
        ]
        lines.append(
            f"- MPE 短轨迹证据: `{len(bad_horizons)}` 个 horizon 的 SNR/噪声门不稳；因此 MPE 只能作为 executor 机制边界证据，不能作为 archive 多样性主证据。"
        )
        lines.append(
            f"- MPE hidden 泄露: suspected rate `{mpe_agg.get('leakage_suspected_rate', 0.0):.3f}`；后续 gene-use certificate 必须采用 strong-hidden，而不是只看 hidden_gene。"
        )
    if vmas.get("available"):
        lines.append(
            f"- VMAS compact_comm: selected spread `{vmas.get('selected_archive_spread', 0.0):.6f}`, hidden spread `{vmas.get('hidden_archive_spread', 0.0):.6f}`, strong-hidden spread `{vmas.get('strong_hidden_archive_spread', 0.0):.6f}`。selected 不优于 hidden 的标记为 `{vmas.get('selected_not_better_than_hidden')}`。"
        )
        dim = vmas.get("compact_comm_dimensionality_from_archive_cells", {})
        lines.append(
            f"- VMAS compact_comm 有效维度: rank `{dim.get('effective_rank', 0.0):.3f}`, PC1 `{dim.get('pc1_ratio', 0.0):.3f}`, low-dimensional `{dim.get('low_dimensional')}`。"
        )
    lines.extend(
        [
            "",
            "## 对 Route B 的处理",
            "",
            "- 不把 VMAS/MPE 的 compact_comm spread 当成主创新证据；它们只保留为 RL executor 是否能读 gene 的低成本边界测试。",
            "- hidden-gene 对照升级为 strong-hidden 协议：mask role token、mask local formation error / neighbor-position tail、必要时 zero subtarget。",
            "- 如果短 horizon SNR 不足，优先延长 rollout 或转向 IsaacLab 3D realized descriptor；不要继续靠调 compact_comm 轴制造表面 archive cell。",
            "- IsaacLab 3D 的 safety-diversity survival curve 和 room/medium scaling 仍是当前主证据；下一步 Patch281H 才接全局任务分配 / 局部 free-layout safety。",
            "",
            "## MPE horizon 审计",
            "",
            "| horizon | noise floor | gene signal | SNR | noise>=signal rate | compact low-dim rate | original4d low-dim rate |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in mpe_agg.get("horizon_summary", []):
        lines.append(
            "| {horizon} | {noise:.6f} | {signal:.6f} | {snr:.3f} | {rate:.3f} | {compact:.3f} | {orig:.3f} |".format(
                horizon=row.get("horizon"),
                noise=float(row.get("noise_floor_mean", 0.0)),
                signal=float(row.get("gene_signal_mean", 0.0)),
                snr=float(row.get("snr_mean", 0.0)),
                rate=float(row.get("noise_ge_signal_rate", 0.0)),
                compact=float(row.get("compact_low_dimensional_rate", 0.0)),
                orig=float(row.get("original4d_low_dimensional_rate", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## MPE hidden 泄露审计",
            "",
            f"- hidden standard - strong quality mean: `{mpe_agg.get('hidden_standard_minus_strong_quality_mean', 0.0):.6f}`",
            f"- hidden standard - strong descriptor spread mean: `{mpe_agg.get('hidden_standard_minus_strong_descriptor_spread_mean', 0.0):.6f}`",
            f"- strong expected_l2 - hidden standard expected_l2 mean: `{mpe_agg.get('hidden_standard_minus_strong_expected_l2_mean', 0.0):.6f}`",
            "",
            "## 限制",
            "",
            "- strong-hidden 的 neighbor tail mask 是诊断性强遮挡，不是正式 executor 输入设计。",
            "- VMAS 部分读取 Patch282C 表格结果，没有重新跑 horizon sweep；若之后还要保留 VMAS 表，应补 VMAS horizon sweep。",
            "- 这个审计不是负结果，而是证据权重校准：2D 短轨迹不稳时，主论文必须把三维 IsaacLab 结果放到中心。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / "results" / str(args.output_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    note_dir = ROOT / "paper_notes" / "swevo_reference_pack_2026-06-23"
    note_dir.mkdir(parents=True, exist_ok=True)

    horizons = _parse_ints(args.horizons)
    result_root = Path(args.mpe_result_root)
    if not result_root.is_absolute():
        result_root = ROOT / result_root
    mpe_runs: list[dict[str, Any]] = []
    if not bool(args.skip_mpe_rollouts):
        for run_name in [item.strip() for item in str(args.mpe_runs).split(",") if item.strip()]:
            context = _load_mpe_context(
                _mpe_run_dir(result_root, run_name),
                device_name=str(args.device),
                eval_genes=int(args.eval_genes),
            )
            mpe_runs.append(
                _mpe_noise_and_leakage(
                    context,
                    horizons=horizons,
                    repeats=int(args.repeats),
                    seed_offset=int(args.seed_offset),
                )
            )
    vmas_path = Path(str(args.vmas_table_summary))
    if not vmas_path.is_absolute():
        vmas_path = ROOT / vmas_path
    summary = {
        "schema": "md_qd_swarm_patch282e_descriptor_noise_floor_leakage_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_name": str(args.output_name),
        "run_dir": str(output_dir),
        "purpose": "diagnose descriptor noise floor, compact_comm effective dimensionality, and hidden-gene leakage before trusting 2D mechanism gates",
        "horizons": horizons,
        "eval_genes": int(args.eval_genes),
        "repeats": int(args.repeats),
        "mpe_runs": mpe_runs,
        "mpe_aggregate": _aggregate_mpe(mpe_runs),
        "vmas_table_audit": _vmas_table_audit(vmas_path),
        "route_b_decision": {
            "keep_mpe_vmas_as_mechanism_boundary": True,
            "do_not_use_compact_comm_as_main_paper_axis": True,
            "use_strong_hidden_for_future_gene_use_certificate": True,
            "move_main_archive_claim_to_isaaclab_3d": True,
        },
    }
    write_json(output_dir / "patch282e_descriptor_noise_floor_leakage.json", summary)
    (note_dir / "patch282e_descriptor_noise_floor_leakage_results_zh_2026-06-23.md").write_text(
        _markdown(summary),
        encoding="utf-8",
    )
    _write_debug_files(output_dir, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
