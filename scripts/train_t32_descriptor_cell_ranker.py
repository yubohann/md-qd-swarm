"""Train a descriptor-conditioned T32 public-cell ranker from formal teachers.

This is a diagnostic / teacher model, not the final Phase03 RL Actor contract.
It learns a target-free public-cell scoring helper:

    desc_prime + public layout/cell features -> ranked public search cells

The teacher jsonl is evaluator-only offline data.  The trained policy and live
runner must consume only public manifests, public cells, and desc_prime tokens.
For the rewritten Phase03, this ranker may generate candidate actions or warm
start a selector; it must not directly own route-start authority in final rows.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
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
from run_s4_s5_e8_city_frontier_baseline import (  # noqa: E402
    _make_public_frontier_cells,
    _public_frontier_staggered_xy_offsets,
)


DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_descriptor_cell_ranker_20260708_smoke"


@dataclass(frozen=True)
class RankerConfig:
    desc_dim: int = 8
    cell_feature_dim: int = 15
    hidden_dim: int = 192


class T32DescriptorCellRanker(nn.Module):
    def __init__(self, config: RankerConfig | None = None) -> None:
        super().__init__()
        self.config = config or RankerConfig()
        cfg = self.config
        self.cell_encoder = nn.Sequential(
            nn.Linear(cfg.cell_feature_dim, cfg.hidden_dim),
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

    def forward(self, desc: torch.Tensor, cell_features: torch.Tensor) -> torch.Tensor:
        cell_h = self.cell_encoder(cell_features)
        gamma_beta = self.desc_film(desc)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        conditioned = cell_h.unsqueeze(0) * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)
        return self.score_head(conditioned).squeeze(-1)

    def contract(self) -> dict[str, Any]:
        return {
            "schema": "md_qd_swarm_t32_descriptor_cell_ranker_v1",
            "config": asdict(self.config),
            "desc_prime_enters_policy": True,
            "policy_output": "ranked_public_search_cells",
            "hidden_target_coordinates_at_inference": False,
            "old_12_slot_residual_actor_replaced": True,
            "final_phase03_rl_actor_contract": False,
            "allowed_final_use": "candidate_generator_or_teacher_warm_start_only",
            "claim_boundary": (
                "This checkpoint is not sufficient Phase03 RL evidence. Paper "
                "success requires candidate-action RL Actor rows where actor-on "
                "selects from the same candidate pool as actor-off."
            ),
        }


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _norm(value: float, lo: float, hi: float) -> float:
    return max(0.0, min(1.0, (float(value) - float(lo)) / max(1.0e-6, float(hi) - float(lo))))


def _dist(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3])))


def _cell_features(public: dict[str, Any], cells: list[Any], starts: list[list[float]]) -> torch.Tensor:
    volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("Public manifest lacks formal_scoring_volume_m")
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    center = [(xmin + xmax) * 0.5, (ymin + ymax) * 0.5, (zmin + zmax) * 0.5]
    diag = max(1.0e-6, _dist([xmin, ymin, zmin], [xmax, ymax, zmax]))
    features: list[list[float]] = []
    denom = max(1, len(cells) - 1)
    for position, cell in enumerate(cells):
        x, y, z = [float(value) for value in cell.xyz[:3]]
        dists = [_dist([x, y, z], start) for start in starts] or [0.0]
        altitude = str(getattr(cell, "altitude_bin", "unknown"))
        features.append(
            [
                _norm(x, xmin, xmax),
                _norm(y, ymin, ymax),
                _norm(z, zmin, zmax),
                min(_norm(x, xmin, xmax), 1.0 - _norm(x, xmin, xmax)),
                min(_norm(y, ymin, ymax), 1.0 - _norm(y, ymin, ymax)),
                _norm(z, zmin, zmax),
                1.0 - _norm(z, zmin, zmax),
                min(1.0, _dist([x, y, z], center) / diag),
                min(1.0, min(dists) / diag),
                min(1.0, (sum(dists) / max(1, len(dists))) / diag),
                1.0 if altitude == "low" else 0.0,
                1.0 if altitude == "mid" else 0.0,
                1.0 if altitude == "upper" else 0.0,
                1.0 if altitude == "roof" else 0.0,
                float(position) / float(denom),
            ]
        )
    return torch.tensor(features, dtype=torch.float32)


def _public_cells_for_manifest(
    public_manifest_path: Path,
    geometry: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], torch.Tensor, int]:
    public = _read_json(public_manifest_path)
    if "targets" in public or "source_scene_manifest_path" in public:
        raise ValueError(f"Public manifest leaks hidden target fields: {public_manifest_path}")
    if bool(public.get("target_coordinates_available_to_policy")):
        raise ValueError(f"Public manifest exposes target coordinates: {public_manifest_path}")
    volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
    starts = _point3_list(public.get("drone_starts") or [], name="drone_starts")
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
    if not cells:
        raise ValueError(f"No public cells generated for {public_manifest_path}")
    return public, _cell_features(public, cells, starts), len(cells)


def _validate_sample(row: dict[str, Any]) -> None:
    if not bool(row.get("hidden_target_coordinates_redacted")):
        raise ValueError("Teacher sample leaks hidden target coordinates")
    if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
        raise ValueError("Teacher sample is incorrectly marked loadable by policy/planner")
    desc = row.get("teacher_desc_prime_style")
    if not isinstance(desc, list) or len(desc) != 8:
        raise ValueError("Teacher sample lacks 8D desc_prime style")


def _split_manifests(manifests: list[str], validation_fraction: float, seed: int) -> tuple[set[str], set[str]]:
    rng = random.Random(seed)
    values = list(manifests)
    rng.shuffle(values)
    val_count = max(1, int(round(len(values) * float(validation_fraction)))) if len(values) > 1 else 0
    val = set(values[:val_count])
    train = set(values[val_count:])
    if not train and val:
        train.add(val.pop())
    return train, val


def _topk_accuracy(scores: torch.Tensor, labels: torch.Tensor, k: int) -> float:
    k = min(int(k), int(scores.shape[-1]))
    top = torch.topk(scores, k=k, dim=-1).indices
    return float((top == labels.unsqueeze(-1)).any(dim=-1).float().mean().detach().cpu())


def _soft_label_targets(
    rows: list[dict[str, Any]],
    *,
    cell_count: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, float]:
    targets = torch.zeros((len(rows), int(cell_count)), dtype=torch.float32, device=device)
    available = 0
    for row_index, row in enumerate(rows):
        positions = row.get("teacher_public_cell_soft_label_positions")
        weights = row.get("teacher_public_cell_soft_label_weights")
        if not isinstance(positions, list) or not isinstance(weights, list):
            continue
        pairs: list[tuple[int, float]] = []
        for position, weight in zip(positions, weights):
            pos = int(position)
            value = max(0.0, float(weight))
            if 0 <= pos < int(cell_count) and value > 0.0:
                pairs.append((pos, value))
        weight_sum = sum(value for _pos, value in pairs)
        if weight_sum <= 0.0:
            continue
        for pos, value in pairs:
            targets[row_index, pos] = float(value) / float(weight_sum)
        available += 1
    if available <= 0:
        return None, 0.0
    return targets, float(available) / float(max(1, len(rows)))


def _mixed_ranker_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    rows: list[dict[str, Any]],
    *,
    soft_label_weight: float,
) -> tuple[torch.Tensor, float]:
    hard_loss = F.cross_entropy(scores, labels)
    weight = max(0.0, min(1.0, float(soft_label_weight)))
    if weight <= 0.0:
        return hard_loss, 0.0
    soft_targets, available_rate = _soft_label_targets(
        rows,
        cell_count=int(scores.shape[-1]),
        device=scores.device,
    )
    if soft_targets is None:
        return hard_loss, 0.0
    soft_loss = -(soft_targets * F.log_softmax(scores, dim=-1)).sum(dim=-1).mean()
    return (1.0 - weight) * hard_loss + weight * soft_loss, float(available_rate)


def _evaluate(
    model: T32DescriptorCellRanker,
    groups: dict[str, list[dict[str, Any]]],
    cell_cache: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    top1: list[float] = []
    top5: list[float] = []
    top16: list[float] = []
    desc_effects: list[float] = []
    soft_label_rates: list[float] = []
    with torch.no_grad():
        for manifest, rows in groups.items():
            cell_features = cell_cache[manifest].to(device)
            desc = torch.tensor([row["teacher_desc_prime_style"] for row in rows], dtype=torch.float32, device=device)
            labels = torch.tensor([int(row["teacher_public_cell_list_position"]) for row in rows], dtype=torch.long, device=device)
            scores = model(desc, cell_features)
            zero_scores = model(torch.zeros_like(desc), cell_features)
            shuffled = desc[:, [2, 0, 1, 4, 3, 7, 5, 6]]
            shuffled_scores = model(shuffled, cell_features)
            losses.append(float(F.cross_entropy(scores, labels).detach().cpu()))
            top1.append(_topk_accuracy(scores, labels, 1))
            top5.append(_topk_accuracy(scores, labels, 5))
            top16.append(_topk_accuracy(scores, labels, 16))
            _soft_targets, soft_rate = _soft_label_targets(
                rows,
                cell_count=int(scores.shape[-1]),
                device=device,
            )
            soft_label_rates.append(float(soft_rate))
            desc_effects.append(
                float(
                    (
                        torch.softmax(scores, dim=-1) - torch.softmax(zero_scores, dim=-1)
                    ).abs().mean().detach().cpu()
                    + (
                        torch.softmax(scores, dim=-1) - torch.softmax(shuffled_scores, dim=-1)
                    ).abs().mean().detach().cpu()
                )
            )
    denom = max(1, len(losses))
    return {
        "loss": sum(losses) / denom,
        "top1": sum(top1) / denom,
        "top5": sum(top5) / denom,
        "top16": sum(top16) / denom,
        "descriptor_effect_l1": sum(desc_effects) / denom,
        "soft_label_available_rate": sum(soft_label_rates) / denom,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    random.seed(int(args.rng_seed))
    torch.manual_seed(int(args.rng_seed))
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for path_text in args.teacher_samples_jsonl:
        rows.extend(_read_jsonl(_resolve(path_text)))
    if int(args.max_samples) > 0:
        rows = rows[: int(args.max_samples)]
    if len(rows) < int(args.min_samples):
        raise ValueError(f"Need at least {args.min_samples} samples, got {len(rows)}")
    for row in rows:
        _validate_sample(row)
    by_manifest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_manifest[str(row["public_manifest"])].append(row)

    geometry = _load_opening_aware_audit_geometry(_resolve(args.opening_aware_geometry_dir))
    cell_cache: dict[str, torch.Tensor] = {}
    cell_counts: dict[str, int] = {}
    for manifest in sorted(by_manifest):
        _public, features, count = _public_cells_for_manifest(_resolve(manifest), geometry, args)
        cell_cache[manifest] = features
        cell_counts[manifest] = int(count)
        for row in by_manifest[manifest]:
            label = int(row["teacher_public_cell_list_position"])
            if not (0 <= label < count):
                raise ValueError(f"Teacher cell position {label} outside public cell count {count}: {manifest}")

    train_manifests, val_manifests = _split_manifests(
        sorted(by_manifest),
        validation_fraction=float(args.validation_fraction),
        seed=int(args.rng_seed),
    )
    train_groups = {key: by_manifest[key] for key in sorted(train_manifests)}
    val_groups = {key: by_manifest[key] for key in sorted(val_manifests)}
    if not val_groups:
        val_groups = train_groups

    device = torch.device("cuda" if bool(args.cuda) and torch.cuda.is_available() else "cpu")
    model = T32DescriptorCellRanker(RankerConfig(hidden_dim=int(args.hidden_dim))).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    history: list[dict[str, Any]] = []
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        epoch_losses: list[float] = []
        order = list(train_groups.items())
        random.shuffle(order)
        for manifest, group_rows in order:
            cell_features = cell_cache[manifest].to(device)
            batch_rows = list(group_rows)
            random.shuffle(batch_rows)
            for start in range(0, len(batch_rows), int(args.batch_size)):
                chunk = batch_rows[start : start + int(args.batch_size)]
                desc = torch.tensor([row["teacher_desc_prime_style"] for row in chunk], dtype=torch.float32, device=device)
                labels = torch.tensor(
                    [int(row["teacher_public_cell_list_position"]) for row in chunk],
                    dtype=torch.long,
                    device=device,
                )
                scores = model(desc, cell_features)
                loss, _soft_rate = _mixed_ranker_loss(
                    scores,
                    labels,
                    chunk,
                    soft_label_weight=float(args.soft_label_weight),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % int(args.eval_every) == 0 or epoch == int(args.epochs):
            train_eval = _evaluate(model, train_groups, cell_cache, device)
            val_eval = _evaluate(model, val_groups, cell_cache, device)
            history.append(
                {
                    "epoch": int(epoch),
                    "mean_train_loss_step": sum(epoch_losses) / max(1, len(epoch_losses)),
                    "train": train_eval,
                    "validation": val_eval,
                }
            )
            print(json.dumps(history[-1], ensure_ascii=False), flush=True)

    final_train = _evaluate(model, train_groups, cell_cache, device)
    final_val = _evaluate(model, val_groups, cell_cache, device)
    checkpoint_path = output_dir / "t32_descriptor_cell_ranker.pt"
    torch.save(
        {
            "schema": "md_qd_swarm_t32_descriptor_cell_ranker_checkpoint_v1",
            "model_state_dict": model.state_dict(),
            "contract": model.contract(),
            "cell_feature_contract": {
                "feature_dim": RankerConfig().cell_feature_dim,
                "features": [
                    "x_norm",
                    "y_norm",
                    "z_norm",
                    "x_edge_margin_norm",
                    "y_edge_margin_norm",
                    "z_low_norm",
                    "z_high_norm",
                    "dist_center_norm",
                    "min_start_dist_norm",
                    "mean_start_dist_norm",
                    "alt_low",
                    "alt_mid",
                    "alt_upper",
                    "alt_roof",
                    "cell_position_norm",
                ],
            },
        },
        checkpoint_path,
    )
    gate_checks = {
        "checkpoint_written": checkpoint_path.is_file(),
        "min_sample_count": len(rows) >= int(args.min_samples),
        "validation_top16_ge_min": final_val["top16"] >= float(args.min_validation_top16),
        "descriptor_effect_ge_min": final_val["descriptor_effect_l1"] >= float(args.min_descriptor_effect_l1),
        "soft_label_available_if_enabled": (
            float(args.soft_label_weight) <= 0.0
            or final_train.get("soft_label_available_rate", 0.0) >= 0.99
        ),
        "public_only_training_inputs": True,
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_cell_ranker_training_report_v1",
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "sample_count": len(rows),
        "manifest_count": len(by_manifest),
        "train_manifest_count": len(train_groups),
        "validation_manifest_count": len(val_groups),
        "cell_count_min": min(cell_counts.values()) if cell_counts else 0,
        "cell_count_max": max(cell_counts.values()) if cell_counts else 0,
        "device": str(device),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "hidden_dim": int(args.hidden_dim),
        "soft_label_weight": float(args.soft_label_weight),
        "teacher_samples_jsonl": [_rel(_resolve(path)) for path in args.teacher_samples_jsonl],
        "opening_aware_geometry_dir": _rel(_resolve(args.opening_aware_geometry_dir)),
        "trained_checkpoint": _rel(checkpoint_path),
        "final_train": final_train,
        "final_validation": final_val,
        "history": history,
        "claim_boundary": [
            "This trains a descriptor-conditioned public-cell ranking helper.",
            "It is diagnostic/teacher evidence only, not final Phase03 RL Actor authority.",
            "It does not prove live superiority until candidate-action RL-on beats actor-off/no-desc/shuffled and strong baselines on validation/blind splits.",
            "Online policy must not load teacher_samples.jsonl or hidden manifests.",
        ],
    }
    _write_json(output_dir / "training_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-samples-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--min-samples", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--rng-seed", type=int, default=20260708)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--soft-label-weight",
        type=float,
        default=0.0,
        help=(
            "Mix hard best-cell cross-entropy with evaluator-only soft multi-cell "
            "teacher labels. 0 uses the legacy hard-label objective."
        ),
    )
    parser.add_argument("--min-validation-top16", type=float, default=0.05)
    parser.add_argument("--min-descriptor-effect-l1", type=float, default=1.0e-5)
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.5)
    parser.add_argument("--enable-public-frontier-staggered-cells", action="store_true")
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    return parser


def main() -> int:
    report = train(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "sample_count": report["sample_count"],
                "manifest_count": report["manifest_count"],
                "final_validation": report["final_validation"],
                "trained_checkpoint": report["trained_checkpoint"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
