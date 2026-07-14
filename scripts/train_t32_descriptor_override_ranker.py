"""Train a state-aware descriptor override ranker for T32 route-start diagnostics.

This model is not the final Phase03 RL Actor contract. It may be used as a
teacher, candidate generator, or rejected diagnostic. In final Phase03 rows it
must not directly override route starts unless the RL Actor chooses that
candidate from a logged candidate-action pool.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e10_target_visibility_reachability import (  # noqa: E402
    _load_opening_aware_audit_geometry,
    _point3_list,
)
from train_t32_descriptor_cell_ranker import (  # noqa: E402
    _public_cells_for_manifest,
    _resolve,
    _write_json,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_descriptor_override_ranker_20260708"


@dataclass(frozen=True)
class OverrideRankerConfig:
    desc_dim: int = 8
    pair_feature_dim: int = 53
    hidden_dim: int = 384


class T32DescriptorOverrideRanker(nn.Module):
    def __init__(self, config: OverrideRankerConfig | None = None) -> None:
        super().__init__()
        self.config = config or OverrideRankerConfig()
        cfg = self.config
        self.pair_encoder = nn.Sequential(
            nn.Linear(cfg.pair_feature_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
        )
        self.desc_film = nn.Sequential(
            nn.Linear(cfg.desc_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 2),
        )
        self.score_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.SiLU(),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, desc: torch.Tensor, pair_features: torch.Tensor) -> torch.Tensor:
        h = self.pair_encoder(pair_features)
        gamma_beta = self.desc_film(desc)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        conditioned = h * (1.0 + torch.tanh(gamma)) + beta
        return self.score_head(conditioned).squeeze(-1)

    def contract(self) -> dict[str, Any]:
        return {
            "schema": "md_qd_swarm_t32_descriptor_override_ranker_v1",
            "config": asdict(self.config),
            "desc_prime_enters_policy": True,
            "policy_output": "agent_base_candidate_override_score",
            "hidden_target_coordinates_at_inference": False,
            "final_phase03_rl_actor_contract": False,
            "allowed_final_use": "candidate_generator_or_teacher_warm_start_only",
            "state_aware_inputs": [
                "agent_id",
                "agent_start_xyz",
                "neutral_base_public_cell",
                "candidate_public_cell",
                "candidate_minus_base_features",
            ],
        }


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _read_rows_balanced(path: Path, *, max_samples: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(int(seed))
    positive: list[dict[str, Any]] = []
    negative: list[dict[str, Any]] = []
    target_each = max(1, int(max_samples) // 2)
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
                raise ValueError("Override teacher row is incorrectly policy/planner-loadable")
            if not bool(row.get("hidden_target_coordinates_redacted")):
                raise ValueError("Override teacher row leaks hidden target coordinates")
            bucket = positive if bool(row.get("teacher_candidate_is_positive_override")) else negative
            if len(bucket) < target_each:
                bucket.append(row)
            elif rng.random() < 0.02:
                bucket[rng.randrange(len(bucket))] = row
            if len(positive) >= target_each and len(negative) >= target_each:
                break
    rows = positive + negative
    rng.shuffle(rows)
    return rows[: int(max_samples)]


def _dist(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return float(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3])) ** 0.5)


def _norm(value: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (float(value) - float(lo)) / max(1.0e-6, float(hi) - float(lo))))


def _pair_feature(
    *,
    public: dict[str, Any],
    cell_features: torch.Tensor,
    cells: list[Any],
    starts: list[list[float]],
    agent_id: int,
    base_pos: int,
    candidate_pos: int,
) -> list[float]:
    volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("Public manifest lacks formal_scoring_volume_m")
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    diag = max(1.0e-6, _dist([xmin, ymin, zmin], [xmax, ymax, zmax]))
    candidate = cell_features[int(candidate_pos)].tolist()
    base = cell_features[int(base_pos)].tolist()
    delta = [float(a) - float(b) for a, b in zip(candidate, base)]
    start = [float(value) for value in starts[int(agent_id)][:3]]
    cand_xyz = [float(value) for value in cells[int(candidate_pos)].xyz[:3]]
    base_xyz = [float(value) for value in cells[int(base_pos)].xyz[:3]]
    side = [
        float(agent_id) / max(1.0, float(len(starts) - 1)),
        _norm(start[0], xmin, xmax),
        _norm(start[1], ymin, ymax),
        _norm(start[2], zmin, zmax),
        _dist(cand_xyz[:2] + [0.0], base_xyz[:2] + [0.0]) / diag,
        abs(float(cand_xyz[2]) - float(base_xyz[2])) / max(1.0e-6, float(zmax) - float(zmin)),
        _dist(start, cand_xyz) / diag,
        _dist(start, base_xyz) / diag,
    ]
    return [float(value) for value in candidate + base + delta + side]


def _build_tensors(rows: list[dict[str, Any]], args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["public_manifest"])].append(row)
    desc_values: list[list[float]] = []
    feature_values: list[list[float]] = []
    labels: list[float] = []
    manifest_cache: dict[str, tuple[dict[str, Any], torch.Tensor, list[Any], list[list[float]]]] = {}
    for manifest, manifest_rows in grouped.items():
        public, cell_features, _count = _public_cells_for_manifest(_resolve(manifest), geometry, args)
        cells = getattr(cell_features, "_cells", None)
        if cells is None:
            # Rebuild cells through the helper's local contract by calling again via public cells is not exposed.
            from run_s4_s5_e8_city_frontier_baseline import _make_public_frontier_cells, _public_frontier_staggered_xy_offsets

            offsets = _public_frontier_staggered_xy_offsets(
                xy_step_m=float(args.xy_step_m),
                enabled=bool(args.enable_public_frontier_staggered_cells),
                fraction=float(args.public_frontier_staggered_fraction),
            )
            cells = _make_public_frontier_cells(
                public,
                list(geometry["route_blocking_boxes"]),
                xy_step_m=float(args.xy_step_m),
                z_values_m=[float(value) for value in args.z_values_m],
                obstacle_clearance_m=float(args.obstacle_clearance_m),
                xy_offsets_m=offsets,
            )
        starts = _point3_list(public.get("drone_starts") or [], name="drone_starts")
        manifest_cache[manifest] = (public, cell_features, cells, starts)
        for row in manifest_rows:
            base_pos = int(row["teacher_base_public_cell_list_position"])
            candidate_pos = int(row["teacher_candidate_public_cell_list_position"])
            if not (0 <= base_pos < len(cells) and 0 <= candidate_pos < len(cells)):
                continue
            desc_values.append([float(value) for value in row["teacher_desc_prime_style"]])
            feature_values.append(
                _pair_feature(
                    public=public,
                    cell_features=cell_features,
                    cells=cells,
                    starts=starts,
                    agent_id=int(row["agent_id"]),
                    base_pos=base_pos,
                    candidate_pos=candidate_pos,
                )
            )
            labels.append(1.0 if bool(row.get("teacher_candidate_is_positive_override")) else 0.0)
    report = {
        "loaded_row_count": int(len(rows)),
        "tensor_row_count": int(len(labels)),
        "manifest_count": int(len(grouped)),
        "positive_rate": float(sum(labels) / max(1, len(labels))),
        "pair_feature_dim": int(len(feature_values[0]) if feature_values else 0),
    }
    return (
        torch.tensor(desc_values, dtype=torch.float32),
        torch.tensor(feature_values, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
        report,
    )


def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    pred = (probs >= 0.5).float()
    correct = (pred == labels).float().mean()
    pos_mask = labels > 0.5
    neg_mask = ~pos_mask
    return {
        "accuracy": float(correct.detach().cpu()),
        "positive_rate": float(labels.mean().detach().cpu()),
        "predicted_positive_rate": float(pred.mean().detach().cpu()),
        "positive_score_mean": float(probs[pos_mask].mean().detach().cpu()) if bool(pos_mask.any()) else 0.0,
        "negative_score_mean": float(probs[neg_mask].mean().detach().cpu()) if bool(neg_mask.any()) else 0.0,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows_balanced(_resolve(args.override_teacher_samples_jsonl), max_samples=int(args.max_samples), seed=int(args.seed))
    desc, features, labels, tensor_report = _build_tensors(rows, args)
    device = torch.device("cuda" if str(args.device) == "cuda" or (str(args.device) == "auto" and torch.cuda.is_available()) else "cpu")
    rng = random.Random(int(args.seed))
    indices = list(range(int(labels.shape[0])))
    rng.shuffle(indices)
    val_count = max(1, int(round(len(indices) * float(args.validation_fraction))))
    val_idx = torch.tensor(indices[:val_count], dtype=torch.long)
    train_idx = torch.tensor(indices[val_count:], dtype=torch.long)
    cfg = OverrideRankerConfig(pair_feature_dim=int(features.shape[1]), hidden_dim=int(args.hidden_dim))
    model = T32DescriptorOverrideRanker(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    desc = desc.to(device)
    features = features.to(device)
    labels = labels.to(device)
    train_idx = train_idx.to(device)
    val_idx = val_idx.to(device)
    batch_size = int(args.batch_size)
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(args.epochs) + 1):
        perm = train_idx[torch.randperm(int(train_idx.numel()), device=device)]
        losses: list[float] = []
        model.train()
        for start in range(0, int(perm.numel()), batch_size):
            idx = perm[start : start + batch_size]
            logits = model(desc[idx], features[idx])
            loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_logits = model(desc[val_idx], features[val_idx])
            train_probe = model(desc[train_idx[: min(20000, int(train_idx.numel()))]], features[train_idx[: min(20000, int(train_idx.numel()))]])
        epoch_report = {
            "epoch": int(epoch),
            "loss_mean": float(sum(losses) / max(1, len(losses))),
            "train_probe": _metrics(train_probe.detach(), labels[train_idx[: min(20000, int(train_idx.numel()))]].detach()),
            "validation": _metrics(val_logits.detach(), labels[val_idx].detach()),
        }
        history.append(epoch_report)
        print(json.dumps(epoch_report, sort_keys=True))
    checkpoint_path = output_dir / "t32_descriptor_override_ranker.pt"
    torch.save(
        {
            "schema": "md_qd_swarm_t32_descriptor_override_ranker_checkpoint_v1",
            "model_state_dict": model.cpu().state_dict(),
            "contract": model.contract(),
        },
        checkpoint_path,
    )
    final_val = history[-1]["validation"] if history else {}
    gate_checks = {
        "tensor_row_count_ge_min": tensor_report["tensor_row_count"] >= int(args.min_tensor_rows),
        "validation_accuracy_ge_min": float(final_val.get("accuracy", 0.0)) >= float(args.min_validation_accuracy),
        "positive_negative_score_gap": (
            float(final_val.get("positive_score_mean", 0.0)) - float(final_val.get("negative_score_mean", 0.0))
        )
        >= float(args.min_score_gap),
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_override_ranker_training_report_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "override_teacher_samples_jsonl": _rel(_resolve(args.override_teacher_samples_jsonl)),
        "checkpoint": _rel(checkpoint_path),
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "tensor_report": tensor_report,
        "history": history,
        "claim_boundary": [
            "Offline training pass only proves the state-aware ranker can learn the teacher labels.",
            "Direct route-start override is not final Phase03 RL Actor authority.",
            "Paper contribution still requires candidate-action RL-on vs actor-off validation64 and blind128 paired evaluation.",
        ],
    }
    _write_json(output_dir / "training_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    print(json.dumps({"gate_status": report["gate_status"], "checkpoint": report["checkpoint"], "final_validation": final_val}, indent=2, sort_keys=True))
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--override-teacher-samples-jsonl", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-samples", type=int, default=400000)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.50)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--min-tensor-rows", type=int, default=100000)
    parser.add_argument("--min-validation-accuracy", type=float, default=0.70)
    parser.add_argument("--min-score-gap", type=float, default=0.10)
    return parser


def main() -> None:
    train(build_argparser().parse_args())


if __name__ == "__main__":
    main()
