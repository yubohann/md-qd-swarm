"""Executed B1 smoke for MARVEL masked waypoint-heading imitation.

B0 is offline masked action imitation. This script checks the next required
step for the B route: can the non-leaking B0 model be executed inside the
official MARVEL TestWorker without using teacher log-probabilities as features?

This is intentionally a smoke test, not a paper result and not full diffusion.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Any

from mdqd.io import write_json
from method.marvel_descriptor_replay import (
    build_transition_record,
    observation_contract,
    validate_transition_record,
    write_jsonl,
)
from scripts.run_marvel_official_candidates import _compact_episode_metrics
from scripts.run_marvel_official_smoke import _jsonable
from scripts.run_marvel_policy_distillation import _aggregate
from scripts.train_marvel_b0_masked_action_imitation import _prefix


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--b0-model",
        default=str(
            root
            / "paper_notes"
            / "abc_exec_20260626_B0_masked_imitation_large_top6_m20_s48"
            / "marvel_b0_masked_action_imitation.pt"
        ),
    )
    parser.add_argument("--marvel-root", default=str(root / "external" / "public_benchmarks" / "MARVEL"))
    parser.add_argument("--output-dir", default=str(root / "paper_notes" / "abc_exec_20260626_B1_executed_sequence_smoke"))
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--max-episode-step", type=int, default=32)
    parser.add_argument("--num-sim-steps", type=int, default=2)
    parser.add_argument("--n-agent", type=int, default=4)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--explored-margin", type=float, default=0.05)
    parser.add_argument(
        "--allow-teacher-logp-model",
        action="store_true",
        help="Ablation only. Main B1 must reject B0 models trained with teacher logp features.",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _build_mlp_from_state(torch: Any, state: dict[str, Any]) -> Any:
    input_dim = int(state["0.weight"].shape[1])
    hidden_dim = int(state["0.weight"].shape[0])
    output_dim = int(state["4.weight"].shape[0])
    model = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_dim, hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden_dim, output_dim),
    )
    model.load_state_dict(state)
    model.eval()
    return model


def _infer_obs_width(feature_dim: int, use_teacher_logp_feature: bool) -> int:
    fixed = 8
    blocks = 7 if use_teacher_logp_feature else 6
    if feature_dim <= fixed or (feature_dim - fixed) % blocks != 0:
        raise ValueError(f"Cannot infer obs width from feature_dim={feature_dim}, teacher={use_teacher_logp_feature}")
    return int((feature_dim - fixed) // blocks)


class B1MaskedImitationPolicy:
    def __init__(
        self,
        *,
        torch: Any,
        official_policy: Any,
        model: Any,
        descriptor: list[float],
        obs_width: int,
        use_teacher_logp_feature: bool,
        n_agent: int,
    ):
        self.torch = torch
        self.official_policy = official_policy
        self.model = model
        self.descriptor = [float(x) for x in descriptor[:4]]
        self.obs_width = int(obs_width)
        self.use_teacher_logp_feature = bool(use_teacher_logp_feature)
        self.n_agent = int(n_agent)
        self.map_index: int | None = None
        self.map_file: str | None = None
        self.seed: int | None = None
        self.call_index = 0
        self.transition_records: list[dict[str, Any]] = []
        self.validation_errors: list[str] = []
        self.action_diff_count = 0
        self.action_total = 0

    def to(self, device: Any):
        self.official_policy.to(device)
        self.model.to(device)
        return self

    def eval(self):
        self.official_policy.eval()
        self.model.eval()
        return self

    def set_episode_context(self, *, map_index: int, map_file: str, seed: int) -> None:
        self.map_index = int(map_index)
        self.map_file = str(map_file)
        self.seed = int(seed)
        self.call_index = 0

    def _feature_row(self, observation: tuple[Any, ...], official_logp: Any, batch_index: int) -> list[float]:
        obs = observation_contract(observation)
        row = official_logp[batch_index]
        action_count = int(row.shape[0])
        valid_count = int((row > -1.0e7).sum().detach().cpu().item())
        step_index = int(self.call_index // max(1, self.n_agent))
        agent_id = int(self.call_index % max(1, self.n_agent))
        features: list[float] = []
        features.extend(_prefix(self.descriptor, 4, pad=0.5, low=0.0, high=1.0))
        features.extend(
            [
                float(step_index) / 128.0,
                float(agent_id) / 4.0,
                float(action_count) / 128.0,
                float(valid_count) / max(1.0, float(action_count)),
            ]
        )
        features.extend(_prefix(obs.get("node_inputs_prefix") or [], self.obs_width))
        features.extend(_prefix(obs.get("frontier_distribution_prefix") or [], self.obs_width))
        features.extend(_prefix(obs.get("current_edge_prefix") or [], self.obs_width))
        features.extend(_prefix(obs.get("edge_padding_mask_prefix") or [], self.obs_width, low=0.0, high=1.0))
        features.extend(_prefix(obs.get("headings_visited_prefix") or [], self.obs_width))
        features.extend(_prefix(obs.get("neighbor_best_headings_prefix") or [], self.obs_width))
        if self.use_teacher_logp_feature:
            features.extend(_prefix(row.detach().cpu().reshape(-1).tolist(), self.obs_width, pad=-30.0, low=-30.0, high=0.0))
        return features

    def __call__(self, *observation):
        with self.torch.no_grad():
            official_logp = self.official_policy(*observation)
            rows = [
                self._feature_row(observation, official_logp, batch_index)
                for batch_index in range(int(official_logp.shape[0]))
            ]
            x = self.torch.tensor(rows, dtype=self.torch.float32, device=official_logp.device)
            logits = self.model(x)
            if logits.shape[1] < official_logp.shape[1]:
                pad = self.torch.full(
                    (logits.shape[0], official_logp.shape[1] - logits.shape[1]),
                    -1.0e9,
                    dtype=logits.dtype,
                    device=logits.device,
                )
                logits = self.torch.cat([logits, pad], dim=1)
            logits = logits[:, : official_logp.shape[1]]
            logits = logits.masked_fill(official_logp < -1.0e7, -1.0e9)
            executed_logp = self.torch.nn.functional.log_softmax(logits, dim=1)
            official_action = official_logp.argmax(dim=1)
            b1_action = executed_logp.argmax(dim=1)
            self.action_diff_count += int((official_action != b1_action).sum().detach().cpu().item())
            self.action_total += int(official_action.numel())
            for batch_index in range(int(official_logp.shape[0])):
                record = build_transition_record(
                    route="B1_executed_masked_imitation",
                    policy_id="b1_masked_imitation",
                    candidate_id="b1_masked_imitation",
                    map_index=self.map_index,
                    map_file=self.map_file,
                    seed=self.seed,
                    call_index=self.call_index,
                    n_agent=self.n_agent,
                    descriptor_prime=self.descriptor,
                    descriptor_prime_source="b0_report_default",
                    observation=observation,
                    official_logp=official_logp,
                    residual_logp=executed_logp,
                    executed_logp=executed_logp,
                    executed_action_source="B1_masked_imitation_policy",
                    reward_components={
                        "teacher_logp_feature_used": 1.0 if self.use_teacher_logp_feature else 0.0,
                    },
                    batch_index=batch_index,
                )
                errors = validate_transition_record(record)
                if errors:
                    self.validation_errors.extend(errors)
                self.transition_records.append(record)
                self.call_index += 1
            return executed_logp


def _run_policy_rows(
    *,
    torch: Any,
    np: Any,
    tw: Any,
    tp: Any,
    policy: Any,
    policy_label: str,
    params: dict[str, Any],
    map_indices: list[int],
    map_order: list[str],
    episode_seeds_by_map: dict[int, int],
    device: Any,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for map_index in map_indices:
        episode_seed = int(episode_seeds_by_map[int(map_index)])
        random.seed(episode_seed)
        np.random.seed(episode_seed)
        torch.manual_seed(episode_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(episode_seed)
        tw.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tw.NUM_SIM_STEPS = int(params["num_sim_steps"])
        tp.MAX_EPISODE_STEP = int(params["max_episode_step"])
        tp.NUM_SIM_STEPS = int(params["num_sim_steps"])
        if hasattr(policy, "set_episode_context"):
            policy.set_episode_context(
                map_index=int(map_index),
                map_file=str(map_order[int(map_index)]),
                seed=int(episode_seed),
            )
        worker = tw.TestWorker(
            meta_agent_id=0,
            policy_net=policy,
            global_step=int(map_index),
            n_agent=int(params["n_agent"]),
            fov=int(params["fov"]),
            sensor_range=float(params["sensor_range"]),
            utility_range=float(params["utility_range"]),
            device=device,
            save_image=False,
            greedy=bool(params["greedy"]),
        )
        worker.run_episode()
        metrics = _jsonable(worker.perf_metrics)
        rows.append(
            {
                "policy": policy_label,
                "map_index": int(map_index),
                "map_file": str(map_order[int(map_index)]),
                "seed": int(episode_seed),
                "metrics": metrics,
                "compact_metrics": _compact_episode_metrics(metrics),
            }
        )
    return rows


def _policy_score(aggregate: dict[str, Any]) -> float:
    return (
        0.78 * float(aggregate.get("mean_explored_rate", 0.0))
        + 0.18 * float(aggregate.get("mean_success_rate", 0.0))
        - 0.04 * float(aggregate.get("mean_overlap_ratio", 0.0))
    )


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL B1 Executed Masked Imitation Smoke",
        "",
        f"OK: `{report.get('ok')}`",
        f"B0 model: `{report.get('b0_model')}`",
        f"Teacher logp feature used: `{(report.get('b0_report') or {}).get('use_teacher_logp_feature')}`",
        f"Action diff rate vs official: `{(report.get('b1_diagnostics') or {}).get('action_diff_rate')}`",
        "",
        "| Policy | Explored | Success | Overlap | Travel | Score |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, aggregate in sorted((report.get("policy_aggregates") or {}).items()):
        lines.append(
            "| "
            f"{label} | "
            f"{float(aggregate.get('mean_explored_rate', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_success_rate', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.6f} | "
            f"{float(aggregate.get('mean_travel_dist', 0.0)):.2f} | "
            f"{float(aggregate.get('mean_policy_score', 0.0)):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Pass no-degrade smoke: `{(report.get('gate') or {}).get('pass_no_degrade_smoke')}`",
            f"- Explored margin: `{(report.get('gate') or {}).get('explored_margin')}`",
            "",
            "## Claim Boundary",
            "",
            "- This is an executed B-route smoke, not diffusion and not a paper result.",
            "- The main path must not use a B0 model trained with teacher log-probability features.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    b0_model = Path(args.b0_model).resolve()
    marvel_root = Path(args.marvel_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_b1_executed_masked_imitation_smoke_v1",
        "ok": False,
        "b0_model": str(b0_model),
        "marvel_root": str(marvel_root),
        "config": vars(args),
    }
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        device = torch.device(args.device)
        payload = torch.load(b0_model, map_location=device)
        b0_report = dict(payload.get("report") or {})
        use_teacher_logp = bool(b0_report.get("use_teacher_logp_feature", False))
        if use_teacher_logp and not bool(args.allow_teacher_logp_model):
            raise RuntimeError("Refusing teacher-logp B0 model for main B1 smoke")
        model = _build_mlp_from_state(torch, payload["model"]).to(device)
        feature_dim = int(b0_report.get("feature_dim") or payload["model"]["0.weight"].shape[1])
        obs_width = _infer_obs_width(feature_dim, use_teacher_logp)
        descriptor = [0.5, 0.5, 0.5, 0.5]

        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        official_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        official_policy.load_state_dict(checkpoint["policy_model"])
        official_policy.eval()

        b1_official_base = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        b1_official_base.load_state_dict(checkpoint["policy_model"])
        b1_official_base.eval()
        b1_policy = B1MaskedImitationPolicy(
            torch=torch,
            official_policy=b1_official_base,
            model=model,
            descriptor=descriptor,
            obs_width=obs_width,
            use_teacher_logp_feature=use_teacher_logp,
            n_agent=int(args.n_agent),
        ).to(device)
        b1_policy.eval()

        map_order = list(os.listdir("maps_test"))
        map_indices = [int(x) for x in args.map_indices]
        for map_index in map_indices:
            if map_index < 0 or map_index >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")
        params = {
            "n_agent": int(args.n_agent),
            "fov": int(args.fov),
            "sensor_range": float(args.sensor_range),
            "utility_range": float(args.utility_range),
            "max_episode_step": int(args.max_episode_step),
            "num_sim_steps": int(args.num_sim_steps),
            "greedy": True,
        }
        episode_seeds_by_map = {int(map_index): int(args.seed) + int(map_index) * 1009 for map_index in map_indices}
        policy_rows = {
            "official_checkpoint": _run_policy_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=official_policy,
                policy_label="official_checkpoint",
                params=params,
                map_indices=map_indices,
                map_order=map_order,
                episode_seeds_by_map=episode_seeds_by_map,
                device=device,
            ),
            "b1_masked_imitation": _run_policy_rows(
                torch=torch,
                np=np,
                tw=tw,
                tp=tp,
                policy=b1_policy,
                policy_label="b1_masked_imitation",
                params=params,
                map_indices=map_indices,
                map_order=map_order,
                episode_seeds_by_map=episode_seeds_by_map,
                device=device,
            ),
        }
        aggregates = {label: _aggregate(rows) for label, rows in policy_rows.items()}
        for aggregate in aggregates.values():
            aggregate["mean_policy_score"] = _policy_score(aggregate)
        official = aggregates["official_checkpoint"]
        b1 = aggregates["b1_masked_imitation"]
        transition_path = output_dir / "marvel_b1_replay_transitions.jsonl"
        transition_count = write_jsonl(transition_path, b1_policy.transition_records)
        report.update(
            {
                "ok": True,
                "b0_report": b0_report,
                "obs_width": int(obs_width),
                "checkpoint_path": str(checkpoint_path),
                "policy_rows": policy_rows,
                "policy_aggregates": aggregates,
                "b1_diagnostics": {
                    "transition_count": int(transition_count),
                    "transition_replay_path": str(transition_path),
                    "schema_ok": not b1_policy.validation_errors,
                    "schema_validation_errors": sorted(set(b1_policy.validation_errors))[:20],
                    "action_diff_count": int(b1_policy.action_diff_count),
                    "action_total": int(b1_policy.action_total),
                    "action_diff_rate": float(b1_policy.action_diff_count / max(1, b1_policy.action_total)),
                },
                "gate": {
                    "explored_margin": float(args.explored_margin),
                    "pass_no_degrade_smoke": bool(
                        float(b1.get("mean_explored_rate", 0.0))
                        >= float(official.get("mean_explored_rate", 0.0)) - float(args.explored_margin)
                    ),
                    "teacher_logp_leakage_free": not use_teacher_logp,
                },
                "claim_boundary": "B1 executed masked imitation smoke only; not diffusion and not paper-scale evidence.",
            }
        )
    except Exception as exc:
        report.update({"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path

    jsonable = _jsonable(report)
    write_json(output_dir / "marvel_b1_sequence_policy_smoke.json", jsonable)
    _write_markdown(output_dir / "marvel_b1_sequence_policy_smoke.md", jsonable)
    print(json.dumps({"ok": jsonable.get("ok"), "output_dir": str(output_dir), "gate": jsonable.get("gate")}, indent=2))
    return 0 if jsonable.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
