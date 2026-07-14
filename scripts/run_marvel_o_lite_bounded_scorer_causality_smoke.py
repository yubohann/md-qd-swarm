"""O-lite bounded scorer causality smoke for redesigned descriptors.

This is a tiny official TestWorker diagnostic after the axis-intervention
smoke found a safe blended candidate-score signal.  It is not a weak gate and
does not train a policy.  It tests descriptor specificity with
neutral/nonneutral/shuffled/zero variants.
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
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_o_lite_bounded_scorer_causality_m3")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=16)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--blend-scale", type=float, default=1.0)
    parser.add_argument("--min-action-change-rate", type=float, default=0.02)
    parser.add_argument("--min-directional-cosine", type=float, default=0.50)
    parser.add_argument("--min-axis-hit-rate", type=float, default=0.50)
    parser.add_argument("--min-specificity-margin", type=float, default=0.05)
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _safe_mean(values: Sequence[Any]) -> float:
    rows = [_safe_float(value, float("nan")) for value in values]
    rows = [value for value in rows if math.isfinite(value)]
    return float(sum(rows) / len(rows)) if rows else 0.0


def _clip_desc(values: Sequence[Any]) -> list[float]:
    out = []
    for value in list(values)[:4]:
        out.append(max(0.0, min(1.0, _safe_float(value))))
    while len(out) < 4:
        out.append(0.0)
    return out


def _bounds(grounding: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    envelope = grounding.get("feasible_envelope")
    if isinstance(envelope, Mapping):
        return _clip_desc(envelope.get("minimum") or [0, 0, 0, 0]), _clip_desc(envelope.get("maximum") or [1, 1, 1, 1])
    return [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]


def _clamp_to_feasible(values: Sequence[Any], grounding: Mapping[str, Any]) -> list[float]:
    clipped = _clip_desc(values)
    lo, hi = _bounds(grounding)
    return [max(float(lo[i]), min(float(hi[i]), float(clipped[i]))) for i in range(4)]


def _desc_variants(grounding: Mapping[str, Any], delta: Sequence[float]) -> dict[str, list[float]]:
    neutral = _clip_desc(grounding.get("neutral_desc") or [0, 0, 0, 0])
    nonneutral = _clamp_to_feasible([neutral[i] + float(delta[i]) for i in range(4)], grounding)
    shuffled = [nonneutral[0], nonneutral[3], nonneutral[1], nonneutral[2]]
    return {
        "neutral": neutral,
        "nonneutral": nonneutral,
        "shuffled": _clip_desc(shuffled),
        "zero": [0.0, 0.0, 0.0, 0.0],
    }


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


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL O-Lite Bounded Scorer Causality Smoke",
        "",
        f"OK for next minimum gate: `{report.get('ok_for_next_minimum_gate')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"weak_gate_started: `{report.get('weak_gate_started')}`",
        "",
        "| Variant | Action change | No-degrade | Cosine | Hit | Specificity control | Explored delta |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    controls = report.get("best_control_cosine", 0.0)
    for key, row in sorted((report.get("variant_summary") or {}).items()):
        lines.append(
            "| "
            f"`{key}` | "
            f"{float(row.get('mean_action_change_rate_vs_official', 0.0)):.4f} | "
            f"`{row.get('no_degrade_smoke_pass')}` | "
            f"{float(row.get('mean_directional_cosine', 0.0)):.4f} | "
            f"{float(row.get('axis_direction_hit_rate', 0.0)):.4f} | "
            f"{float(controls):.4f} | "
            f"{float(row.get('mean_explored_delta_vs_official', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: O-lite bounded scorer smoke only. It is not b48, not a weak gate, not a paper result, and not an O-full component.",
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
    from scripts.run_marvel_redesigned_axis_intervention_smoke import AxisInterventionWrapper, OfficialPolicyWrapper, _wrapper_stats
    from scripts.run_marvel_opq_lite_no_degrade_smoke import _aggregate, _compact_metrics, _metric_payload_from_worker, _sha256

    args = build_argparser().parse_args()
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    grounding_path = _resolve(args.descriptor_grounding_dir)
    grounding = json.loads((grounding_path / "descriptor_distribution_report.json").read_text(encoding="utf-8"))
    descriptor_axes = descriptor_axes_from_grounding_report(grounding)
    accepted_axes = accepted_axes_from_grounding_report(grounding)
    accepted_indices = [descriptor_axes.index(axis) for axis in accepted_axes if axis in descriptor_axes]
    desc_variants = _desc_variants(grounding, args.desc_delta)
    neutral_desc = desc_variants["neutral"]

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_o_lite_bounded_scorer_causality_smoke_v1",
        "purpose": "tiny_official_descriptor_specificity_test_for_bounded_candidate_scorer",
        "descriptor_grounding_dir": str(grounding_path),
        "descriptor_axes": descriptor_axes,
        "accepted_descriptor_dimensions": accepted_axes,
        "desc_variants": desc_variants,
        "training_started": False,
        "official_rollouts_started": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "paper_table_eligible": False,
        "b80_b120_b160_allowed": False,
        "config": vars(args),
        "ok_for_next_minimum_gate": False,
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

        route_rows: list[tuple[str, str, list[float]]] = [("official", "neutral", neutral_desc)]
        for desc_name, desc_prime in desc_variants.items():
            route_rows.append(("O_bounded", desc_name, desc_prime))

        rows: list[dict[str, Any]] = []
        start_time = time.time()
        for route, desc_name, desc_prime in route_rows:
            target_delta = [float(desc_prime[i]) - float(neutral_desc[i]) for i in range(4)]
            feature_weights = candidate_feature_weights_from_grounding_report(grounding, target_delta, feature_dim=9)
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = int(args.seed) + 1009 * int(map_index) + 97 * int(repeat)
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)
                    if route == "official":
                        policy = OfficialPolicyWrapper(base_policy=fresh_base_policy(), torch=torch).eval()
                    else:
                        policy = AxisInterventionWrapper(
                            base_policy=fresh_base_policy(),
                            torch=torch,
                            axis_name="bounded_descriptor",
                            sign=1,
                            feature_weights=feature_weights,
                            selection_mode="blend",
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
                            "route": route,
                            "desc_name": desc_name,
                            "desc_prime": list(desc_prime),
                            "target_delta": target_delta,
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
            grouped.setdefault(f"{row['route']}:{row['desc_name']}", []).append(row)
        aggregates = {key: _aggregate(value) for key, value in grouped.items()}
        official_rows = {
            (int(row["map_index"]), int(row["repeat"])): row
            for row in grouped.get("official:neutral", [])
        }
        neutral_rows = {
            (int(row["map_index"]), int(row["repeat"])): row
            for row in grouped.get("O_bounded:neutral", [])
        }
        official_explored = float(aggregates.get("official:neutral", {}).get("mean_explored_rate", 0.0))
        variant_summary: dict[str, Any] = {}
        for desc_name in ("neutral", "nonneutral", "shuffled", "zero"):
            key = f"O_bounded:{desc_name}"
            target = [
                float(desc_variants[desc_name][i]) - float(neutral_desc[i])
                for i in range(4)
            ]
            target_sel = [target[index] for index in accepted_indices]
            cosines = []
            hits = []
            explored_delta = []
            realized_delta_rows = []
            for row in grouped.get(key, []):
                base = neutral_rows.get((int(row["map_index"]), int(row["repeat"])))
                official = official_rows.get((int(row["map_index"]), int(row["repeat"])))
                if base is None or official is None:
                    continue
                realized = [
                    float(row["realized_descriptor_episode"][i]) - float(base["realized_descriptor_episode"][i])
                    for i in range(4)
                ]
                realized_sel = [realized[index] for index in accepted_indices]
                realized_delta_rows.append(realized)
                cosines.append(_cosine(target_sel, realized_sel))
                hit, _observed = _axis_hit(target_sel, realized_sel)
                hits.append(hit)
                explored_delta.append(
                    _safe_float((row.get("compact_metrics") or {}).get("explored_rate"))
                    - _safe_float((official.get("compact_metrics") or {}).get("explored_rate"))
                )
            aggregate = aggregates.get(key, {})
            variant_summary[key] = {
                "desc_name": desc_name,
                "target_delta": target,
                "mean_action_change_rate_vs_official": float(aggregate.get("mean_action_change_rate_vs_official", 0.0)),
                "mean_mask_violation_rate": float(aggregate.get("mean_mask_violation_rate", 1.0)),
                "mean_directional_cosine": _safe_mean(cosines),
                "axis_direction_hit_rate": _safe_mean(hits),
                "mean_explored_delta_vs_official": _safe_mean(explored_delta),
                "mean_realized_delta": [
                    _safe_mean([item[i] for item in realized_delta_rows]) if realized_delta_rows else 0.0
                    for i in range(4)
                ],
                "no_degrade_smoke_pass": bool(
                    aggregate.get("mean_mask_violation_rate", 1.0) == 0.0
                    and aggregate.get("mean_explored_rate", 0.0) >= max(0.0, official_explored * 0.90)
                ),
            }
        nonneutral = variant_summary.get("O_bounded:nonneutral", {})
        controls = [
            variant_summary.get("O_bounded:shuffled", {}),
            variant_summary.get("O_bounded:zero", {}),
        ]
        best_control_cosine = max((_safe_float(row.get("mean_directional_cosine", 0.0)) for row in controls), default=0.0)
        ok_for_next = bool(
            nonneutral.get("no_degrade_smoke_pass", False)
            and _safe_float(nonneutral.get("mean_action_change_rate_vs_official", 0.0)) >= float(args.min_action_change_rate)
            and _safe_float(nonneutral.get("mean_directional_cosine", 0.0)) >= float(args.min_directional_cosine)
            and _safe_float(nonneutral.get("axis_direction_hit_rate", 0.0)) >= float(args.min_axis_hit_rate)
            and _safe_float(nonneutral.get("mean_directional_cosine", 0.0)) >= best_control_cosine + float(args.min_specificity_margin)
        )
        report.update(
            {
                "ok": True,
                "ok_for_next_minimum_gate": ok_for_next,
                "best_control_cosine": best_control_cosine,
                "elapsed_s": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": _sha256(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "map_order_sample": [str(map_order[int(index)]) for index in args.map_indices],
                "episodes": rows,
                "aggregates": aggregates,
                "variant_summary": variant_summary,
                "decision": (
                    "O-lite bounded scorer has descriptor-specific tiny-smoke causality. Next legal step is an O-only minimum official no-degrade/causality repeat or a tiny adapter implementation; still not b48."
                    if ok_for_next
                    else "O-lite bounded scorer is not descriptor-specific under shuffled/zero controls. Do not use it as a route mechanism."
                ),
                "claim_boundary": "Tiny O-lite bounded scorer causality smoke only; no weak gate and no paper evidence.",
            }
        )
    except Exception as exc:
        report.update({"error": repr(exc), "ok": False, "ok_for_next_minimum_gate": False})
        if bool(args.strict):
            raise
    finally:
        os.chdir(old_cwd)

    json_report = _jsonable(report)
    (output_dir / "marvel_o_lite_bounded_scorer_causality_smoke.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_o_lite_bounded_scorer_causality_smoke.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "ok_for_next_minimum_gate": report.get("ok_for_next_minimum_gate"), "episodes": len(report.get("episodes", []))}, indent=2))
    return 0 if bool(report.get("ok", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
