"""Tiny official MARVEL axis-intervention smoke for redesigned descriptors.

This is a diagnostic after OPQ-lite redesigned causality failed. It does not
train a policy, does not run b48, and does not define a deployable route.  It
asks whether selecting legal waypoint-heading candidates by one redesigned
axis can move the realized episode descriptor in the intended direction.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_axis_intervention_smoke_m3")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=16)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--selection-mode", choices=["hard", "blend"], default="hard")
    parser.add_argument("--blend-scale", type=float, default=6.0)
    parser.add_argument("--include-combined-target", action="store_true")
    parser.add_argument("--combined-desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_mean(values: Sequence[Any]) -> float:
    rows = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if math.isfinite(number):
            rows.append(number)
    return float(sum(rows) / len(rows)) if rows else 0.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _load_grounding(path: Path) -> dict[str, Any]:
    report_path = path / "descriptor_distribution_report.json"
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"grounding report is not an object: {report_path}")
    if not bool(payload.get("g0_pass", False) or payload.get("g0_redesign_pass", False)):
        raise RuntimeError(f"G0 descriptor grounding did not pass: {path}")
    return payload


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    an = math.sqrt(sum(float(x) * float(x) for x in a))
    bn = math.sqrt(sum(float(x) * float(x) for x in b))
    if an <= 1.0e-12 or bn <= 1.0e-12:
        return 0.0
    return float(sum(float(x) * float(y) for x, y in zip(a, b)) / (an * bn))


def _axis_hit(target: Sequence[float], realized: Sequence[float]) -> tuple[float, int]:
    observed = 0
    hits = 0
    for target_value, realized_value in zip(target, realized):
        if abs(float(target_value)) <= 1.0e-9:
            continue
        observed += 1
        hits += int(float(target_value) * float(realized_value) > 0.0)
    return float(hits / max(1, observed)), int(observed)


def _variant_target_delta(axes: Sequence[str], axis_name: str, sign: int) -> list[float]:
    out = [0.0 for _ in axes[:4]]
    if axis_name in axes:
        out[list(axes).index(axis_name)] = float(sign)
    while len(out) < 4:
        out.append(0.0)
    return out[:4]


class AxisInterventionWrapper:
    def __init__(
        self,
        *,
        base_policy: Any,
        torch: Any,
        axis_name: str,
        sign: int,
        feature_weights: Sequence[float],
        selection_mode: str,
        blend_scale: float,
    ) -> None:
        self.base_policy = base_policy
        self.torch = torch
        self.axis_name = str(axis_name)
        self.sign = int(sign)
        self.feature_weights = [float(value) for value in feature_weights]
        self.selection_mode = str(selection_mode)
        self.blend_scale = float(blend_scale)
        self.call_count = 0
        self.mask_violation_count = 0
        self.action_change_count = 0
        self.action_count = 0
        self.extra_stats: dict[str, list[float]] = {"axis_score_delta_selected_vs_official": []}

    def eval(self) -> "AxisInterventionWrapper":
        self.base_policy.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        from scripts.run_marvel_opq_lite_no_degrade_smoke import (
            _append_feature_delta,
            _candidate_feature_tensor,
            _current_mask_from_logp,
        )

        with self.torch.no_grad():
            base_logp = self.base_policy(*observation)
            valid = _current_mask_from_logp(base_logp)
            action_count = int(base_logp.shape[1])
            features = _candidate_feature_tensor(
                self.torch,
                observation,
                valid[0],
                action_count=action_count,
                device=base_logp.device,
            ).squeeze(0)
            weights = self.torch.tensor(
                self.feature_weights[: int(features.shape[-1])],
                dtype=features.dtype,
                device=features.device,
            )
            if int(weights.numel()) < int(features.shape[-1]):
                weights = self.torch.cat(
                    (
                        weights,
                        self.torch.zeros(int(features.shape[-1]) - int(weights.numel()), dtype=features.dtype, device=features.device),
                    ),
                    dim=0,
                )
            score = (features * weights.reshape(1, -1)).sum(dim=-1).reshape(1, -1)
            score = score.masked_fill(~valid, -1.0e8)
            if self.selection_mode == "blend":
                finite = score.masked_select(valid)
                centered = score
                if finite.numel():
                    std = finite.std().clamp_min(1.0e-6)
                    centered = (score - finite.mean()) / std
                logits = base_logp + float(self.blend_scale) * centered.masked_fill(~valid, 0.0)
                logits = logits.masked_fill(~valid, -1.0e8)
                logp = self.torch.nn.functional.log_softmax(logits, dim=-1)
            else:
                selected_axis = score.argmax(dim=-1, keepdim=True)
                logits = self.torch.full_like(base_logp, -1.0e8)
                logits.scatter_(1, selected_axis, 0.0)
                logp = self.torch.nn.functional.log_softmax(logits, dim=-1)
            selected = logp.argmax(dim=-1, keepdim=True)
            official = base_logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_change_count += int((selected.reshape(-1) != official.reshape(-1)).sum().detach().cpu().item())
            _append_feature_delta(
                self.extra_stats,
                features,
                int(selected.detach().cpu().item()),
                int(official.detach().cpu().item()),
            )
            selected_score = float(score.gather(1, selected).detach().cpu().item())
            official_score = float(score.gather(1, official).detach().cpu().item())
            self.extra_stats["axis_score_delta_selected_vs_official"].append(selected_score - official_score)
            self.action_count += int(base_logp.shape[0])
            self.call_count += int(base_logp.shape[0])
            return logp


class OfficialPolicyWrapper:
    def __init__(self, *, base_policy: Any, torch: Any) -> None:
        self.base_policy = base_policy
        self.torch = torch
        self.call_count = 0
        self.mask_violation_count = 0
        self.action_change_count = 0
        self.action_count = 0
        self.extra_stats: dict[str, list[float]] = {}

    def eval(self) -> "OfficialPolicyWrapper":
        self.base_policy.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        from scripts.run_marvel_opq_lite_no_degrade_smoke import _current_mask_from_logp

        with self.torch.no_grad():
            logp = self.base_policy(*observation)
            valid = _current_mask_from_logp(logp)
            selected = logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_count += int(logp.shape[0])
            self.call_count += int(logp.shape[0])
            return logp


def _wrapper_stats(wrapper: Any) -> dict[str, Any]:
    out = {
        "policy_call_count": int(wrapper.call_count),
        "action_count": int(wrapper.action_count),
        "action_change_rate_vs_official": float(wrapper.action_change_count / max(1, wrapper.action_count)),
        "mask_violation_count": int(wrapper.mask_violation_count),
        "mask_violation_rate": float(wrapper.mask_violation_count / max(1, wrapper.action_count)),
    }
    for key, values in wrapper.extra_stats.items():
        out[key] = _safe_mean(values)
    return out


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Redesigned Axis Intervention Smoke",
        "",
        f"Axis intervention pass: `{report.get('axis_intervention_pass')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"weak_gate_started: `{report.get('weak_gate_started')}`",
        f"episodes: `{len(report.get('episodes', []))}`",
        "",
        "| Variant | Target axis | Sign | Action change | No-degrade | Cosine | Hit | Explored delta |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, row in sorted((report.get("intervention_summary") or {}).items()):
        lines.append(
            "| "
            f"`{key}` | "
            f"`{row.get('axis_name')}` | "
            f"{int(row.get('sign', 0))} | "
            f"{float(row.get('mean_action_change_rate_vs_official', 0.0)):.4f} | "
            f"`{row.get('no_degrade_smoke_pass')}` | "
            f"{float(row.get('mean_directional_cosine', 0.0)):.4f} | "
            f"{float(row.get('axis_direction_hit_rate', 0.0)):.4f} | "
            f"{float(row.get('mean_explored_delta_vs_official', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: diagnostic controlled intervention only. It is not OPQ training, not b48, not a weak gate, and not paper evidence.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_redesign import (
        accepted_axes_from_grounding_report,
        candidate_feature_weights_from_grounding_report,
        descriptor_axes_from_grounding_report,
        redesigned_descriptor_from_episode,
    )
    from scripts.run_marvel_opq_lite_no_degrade_smoke import (
        _aggregate,
        _compact_metrics,
        _metric_payload_from_worker,
        _sha256,
    )

    args = build_argparser().parse_args()
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    descriptor_axes = descriptor_axes_from_grounding_report(grounding)
    accepted_axes = accepted_axes_from_grounding_report(grounding)

    variants: list[dict[str, Any]] = [{"variant": "official", "axis_name": "official", "sign": 0, "target_delta": [0.0, 0.0, 0.0, 0.0]}]
    for axis_name in accepted_axes:
        for sign in (1, -1):
            target_delta = _variant_target_delta(descriptor_axes, axis_name, sign)
            variants.append(
                {
                    "variant": f"{axis_name}_{'pos' if sign > 0 else 'neg'}",
                    "axis_name": axis_name,
                    "sign": sign,
                    "target_delta": target_delta,
                    "feature_weights": candidate_feature_weights_from_grounding_report(grounding, target_delta, feature_dim=9),
                }
            )
    if bool(args.include_combined_target):
        combined_delta = [float(value) for value in list(args.combined_desc_delta)[:4]]
        while len(combined_delta) < 4:
            combined_delta.append(0.0)
        variants.append(
            {
                "variant": "combined_target",
                "axis_name": "combined_target",
                "sign": 1,
                "target_delta": combined_delta,
                "feature_weights": candidate_feature_weights_from_grounding_report(grounding, combined_delta, feature_dim=9),
            }
        )

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_redesigned_axis_intervention_smoke_v1",
        "purpose": "diagnostic_single_axis_valid_candidate_intervention_after_opq_lite_failure",
        "descriptor_grounding_dir": str(_resolve(args.descriptor_grounding_dir)),
        "descriptor_axes": descriptor_axes,
        "accepted_descriptor_dimensions": accepted_axes,
        "training_started": False,
        "official_rollouts_started": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "paper_table_eligible": False,
        "b80_b120_b160_allowed": False,
        "config": vars(args),
        "variants": variants,
        "ok": False,
    }

    old_cwd = Path.cwd()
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
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        map_order = list(os.listdir("maps_test"))
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        def fresh_base_policy() -> Any:
            policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
            policy.load_state_dict(checkpoint["policy_model"])
            policy.eval()
            return policy

        rows: list[dict[str, Any]] = []
        start_time = time.time()
        for variant in variants:
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = int(args.seed) + 1009 * int(map_index) + 97 * int(repeat)
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)

                    if variant["variant"] == "official":
                        policy = OfficialPolicyWrapper(base_policy=fresh_base_policy(), torch=torch).eval()
                    else:
                        policy = AxisInterventionWrapper(
                            base_policy=fresh_base_policy(),
                            torch=torch,
                            axis_name=str(variant["axis_name"]),
                            sign=int(variant["sign"]),
                            feature_weights=variant.get("feature_weights", []),
                            selection_mode=str(args.selection_mode),
                            blend_scale=float(args.blend_scale),
                        ).eval()
                    worker = tw.TestWorker(
                        meta_agent_id=0,
                        policy_net=policy,
                        global_step=int(map_index),
                        n_agent=int(args.n_agent),
                        fov=int(args.fov),
                        sensor_range=float(args.sensor_range),
                        utility_range=float(args.utility_range),
                        device=device,
                        save_image=bool(args.save_gifs),
                        greedy=True,
                    )
                    initial_explored_rate = float(worker.env.explored_rate)
                    worker.run_episode()
                    raw_metrics = _jsonable(worker.perf_metrics)
                    compact_metrics = _compact_metrics(raw_metrics if isinstance(raw_metrics, Mapping) else {})
                    descriptor_payload = _metric_payload_from_worker(
                        worker,
                        raw_metrics if isinstance(raw_metrics, Mapping) else {},
                        sensor_range=float(args.sensor_range),
                        previous_explored_rate=initial_explored_rate,
                    )
                    realized = redesigned_descriptor_from_episode({"episode": descriptor_payload})
                    rows.append(
                        {
                            "variant": str(variant["variant"]),
                            "axis_name": str(variant["axis_name"]),
                            "sign": int(variant["sign"]),
                            "target_delta": list(variant["target_delta"]),
                            "map_index": int(map_index),
                            "map_file": str(map_order[int(map_index)]),
                            "repeat": int(repeat),
                            "seed": int(episode_seed),
                            "raw_metrics": raw_metrics,
                            "compact_metrics": compact_metrics,
                            "descriptor_metric_payload": descriptor_payload,
                            "realized_descriptor_episode": list(realized),
                            "wrapper_stats": _wrapper_stats(policy),
                        }
                    )

        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["variant"]), []).append(row)
        aggregates = {key: _aggregate(value) for key, value in grouped.items()}
        official_rows = {
            (int(row["map_index"]), int(row["repeat"])): row
            for row in grouped.get("official", [])
        }
        official_explored = float(aggregates.get("official", {}).get("mean_explored_rate", 0.0))
        official_success = float(aggregates.get("official", {}).get("mean_success_rate", 0.0))
        intervention_summary: dict[str, Any] = {}
        for variant in variants:
            key = str(variant["variant"])
            if key == "official":
                continue
            paired = []
            for row in grouped.get(key, []):
                base = official_rows.get((int(row["map_index"]), int(row["repeat"])))
                if base is not None:
                    paired.append((row, base))
            target_delta = [float(value) for value in variant["target_delta"]]
            cosines = []
            hits = []
            explored_delta = []
            descriptor_delta_rows = []
            for row, base in paired:
                realized_delta = [
                    float(row["realized_descriptor_episode"][i]) - float(base["realized_descriptor_episode"][i])
                    for i in range(min(4, len(row["realized_descriptor_episode"]), len(base["realized_descriptor_episode"])))
                ]
                while len(realized_delta) < 4:
                    realized_delta.append(0.0)
                descriptor_delta_rows.append(realized_delta)
                cosines.append(_cosine(target_delta, realized_delta))
                hit, _observed = _axis_hit(target_delta, realized_delta)
                hits.append(hit)
                explored_delta.append(
                    _safe_float((row.get("compact_metrics") or {}).get("explored_rate"))
                    - _safe_float((base.get("compact_metrics") or {}).get("explored_rate"))
                )
            aggregate = aggregates.get(key, {})
            intervention_summary[key] = {
                "axis_name": str(variant["axis_name"]),
                "sign": int(variant["sign"]),
                "target_delta": target_delta,
                "episode_count": len(grouped.get(key, [])),
                "paired_episode_count": len(paired),
                "mean_action_change_rate_vs_official": float(aggregate.get("mean_action_change_rate_vs_official", 0.0)),
                "mean_mask_violation_rate": float(aggregate.get("mean_mask_violation_rate", 1.0)),
                "mean_explored_rate": float(aggregate.get("mean_explored_rate", 0.0)),
                "mean_explored_delta_vs_official": _safe_mean(explored_delta),
                "mean_directional_cosine": _safe_mean(cosines),
                "axis_direction_hit_rate": _safe_mean(hits),
                "mean_realized_delta": [
                    _safe_mean([row[i] for row in descriptor_delta_rows]) if descriptor_delta_rows else 0.0
                    for i in range(4)
                ],
                "no_degrade_smoke_pass": bool(
                    aggregate.get("mean_mask_violation_rate", 1.0) == 0.0
                    and aggregate.get("mean_explored_rate", 0.0) >= max(0.0, official_explored * 0.90)
                ),
            }
        candidates = [
            row
            for row in intervention_summary.values()
            if bool(row.get("no_degrade_smoke_pass"))
            and float(row.get("mean_action_change_rate_vs_official", 0.0)) >= 0.02
            and float(row.get("axis_direction_hit_rate", 0.0)) >= 0.50
            and float(row.get("mean_directional_cosine", 0.0)) > 0.0
        ]
        report.update(
            {
                "ok": bool(aggregates.get("official", {}).get("mean_mask_violation_rate", 1.0) == 0.0),
                "axis_intervention_pass": bool(len(candidates) >= 1),
                "elapsed_s": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": _sha256(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "map_order_sample": [str(map_order[int(idx)]) for idx in args.map_indices],
                "episodes": rows,
                "aggregates": aggregates,
                "intervention_summary": intervention_summary,
                "candidate_axis_directions": [
                    f"{row.get('axis_name')}:{row.get('sign')}"
                    for row in candidates
                ],
                "decision": (
                    "At least one single-axis valid-candidate intervention moved a redesigned descriptor in the target direction under no-degrade smoke. Use this only to design the next tiny mechanism test."
                    if len(candidates) >= 1
                    else "No single-axis valid-candidate intervention produced reliable target-direction descriptor movement. Do not repair OPQ with more single-step candidate scoring."
                ),
                "claim_boundary": "Axis intervention diagnostic only; no training, no weak gate, no paper evidence.",
            }
        )
    except Exception as exc:
        report.update({"error": repr(exc), "ok": False, "axis_intervention_pass": False})
        if bool(args.strict):
            raise
    finally:
        os.chdir(old_cwd)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_report = _jsonable(report)
    (output_dir / "marvel_redesigned_axis_intervention_smoke.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_redesigned_axis_intervention_smoke.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "axis_intervention_pass": report.get("axis_intervention_pass"), "episodes": len(report.get("episodes", []))}, indent=2))
    return 0 if bool(report.get("ok", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
