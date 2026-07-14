"""Tiny official MARVEL option-segment interface smoke.

This is the first official execution after the scoped option-segment G0 reopen.
It maps frozen descriptor probe targets to fixed option-segment schedules, runs
the unmodified MARVEL TestWorker, and writes interface-retention/landing
diagnostics.

It does not train a model, does not run weak gate, and does not authorize b48+.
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


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_interface import (
    FROZEN_DESCRIPTOR_AXES,
    OPTION_SEGMENT_SCHEDULES,
    clamp_descriptor_target,
    schedule_for_target_delta,
    validate_g0_confirmation,
)
from method.marvel_option_segment_router import OptionSegmentRouterNet, predict_schedule
from scripts.audit_marvel_descriptor_bank_controllability import _axis_values
from scripts.run_marvel_descriptor_bank_targeted_telemetry import (
    OfficialPolicyWrapper,
    ScheduledCandidateSelector,
    _jsonable,
    _safe_mean,
)


DEFAULT_G0 = "paper_notes/marvel_opq_20260627_option_segment_descriptor_g0_confirmation/marvel_option_segment_descriptor_g0_confirmation.json"
DEFAULT_ENVELOPE = "paper_notes/marvel_opq_20260627_option_segment_descriptor_g0_confirmation/descriptor_feasible_envelope.json"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--g0-confirmation-json", default=DEFAULT_G0)
    parser.add_argument("--feasible-envelope-json", default=DEFAULT_ENVELOPE)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_interface_smoke_m2",
    )
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 3])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=12)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--option-segment-steps", type=int, default=4)
    parser.add_argument("--blend-scale", type=float, default=1.0)
    parser.add_argument("--min-per-probe-action-change", type=float, default=1.0e-6)
    parser.add_argument(
        "--router-checkpoint",
        default="",
        help="Optional target-delta -> schedule router checkpoint. If set, the official smoke executes router-predicted schedules.",
    )
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _schedule_lookup() -> dict[str, tuple[tuple[str, int], ...]]:
    return {
        schedule.name: tuple((segment.feature_name, segment.sign) for segment in schedule.segments)
        for schedule in OPTION_SEGMENT_SCHEDULES
    }


def _probe_targets(envelope: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    neutral = {
        axis: float((envelope.get(axis) or {}).get("neutral_median", 0.0))
        for axis in FROZEN_DESCRIPTOR_AXES
    }
    raw_probes = [
        ("neutral", neutral),
        ("higher_comm", {**neutral, "communication_density": neutral["communication_density"] + 0.05}),
        ("lower_final_overlap", {**neutral, "final_overlap_ratio": neutral["final_overlap_ratio"] - 0.05}),
        ("lower_revisit", {**neutral, "revisit_overlap_ratio": neutral["revisit_overlap_ratio"] - 0.05}),
    ]
    probes = []
    for name, target in raw_probes:
        clamped = clamp_descriptor_target(target, envelope)
        delta = {axis: clamped[axis] - neutral[axis] for axis in FROZEN_DESCRIPTOR_AXES}
        probes.append(
            {
                "probe_name": name,
                "target": target,
                "clamped_target": clamped,
                "target_delta": delta,
                "schedule_name": schedule_for_target_delta(delta),
            }
        )
    return probes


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


def _episode_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _summaries(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_probe: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_probe.setdefault(str(row.get("probe_name")), []).append(row)
    official_by_key = {
        _episode_key(row): row for row in rows if str(row.get("probe_name")) == "neutral"
    }
    probe_summary: dict[str, Any] = {}
    landing_rows: list[dict[str, Any]] = []
    for probe_name, items in sorted(by_probe.items()):
        action_change = [
            _safe_float((item.get("wrapper_stats") or {}).get("action_change_rate_vs_official"))
            for item in items
        ]
        mask = [
            _safe_float((item.get("wrapper_stats") or {}).get("mask_violation_rate"))
            for item in items
        ]
        explored = [_safe_float((item.get("compact_metrics") or {}).get("explored_rate")) for item in items]
        probe_summary[probe_name] = {
            "episode_count": len(items),
            "mean_action_change_rate_vs_official": _safe_mean(action_change),
            "max_mask_violation_rate": max(mask) if mask else 0.0,
            "mean_explored_rate": _safe_mean(explored),
        }
        for item in items:
            if probe_name == "neutral":
                continue
            official = official_by_key.get(_episode_key(item))
            if official is None:
                continue
            item_axes = _axis_values(item)
            official_axes = _axis_values(official)
            target_delta = item.get("target_delta") or {}
            for axis in FROZEN_DESCRIPTOR_AXES:
                td = _safe_float(target_delta.get(axis))
                rd = _safe_float(item_axes.get(axis)) - _safe_float(official_axes.get(axis))
                landing_rows.append(
                    {
                        "probe_name": probe_name,
                        "map_index": item.get("map_index"),
                        "axis": axis,
                        "target_delta": td,
                        "realized_delta": rd,
                        "direction_hit": None if abs(td) <= 1.0e-9 or abs(rd) <= 1.0e-9 else bool(td * rd > 0.0),
                    }
                )
    return probe_summary, landing_rows


def _markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Option-Segment Interface Smoke",
        "",
        f"Smoke pass: `{report.get('interface_smoke_pass')}`",
        "",
        "```text",
        "training_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        "## Probe Summary",
        "",
        "| Probe | Schedule | Episodes | Mask max | Action change | Explored |",
        "|---|---|---:|---:|---:|---:|",
    ]
    schedules = {row["probe_name"]: row["schedule_name"] for row in report.get("probes", [])}
    for probe, row in sorted((report.get("probe_summary") or {}).items()):
        lines.append(
            "| `{}` | `{}` | {} | {:.4f} | {:.4f} | {:.4f} |".format(
                probe,
                schedules.get(probe, ""),
                row.get("episode_count", 0),
                float(row.get("max_mask_violation_rate", 0.0)),
                float(row.get("mean_action_change_rate_vs_official", 0.0)),
                float(row.get("mean_explored_rate", 0.0)),
            )
        )
    lines.extend(["", "## Landing Direction", ""])
    for row in report.get("landing_summary", []):
        lines.append(
            "- `{probe}` `{axis}`: hits={hits}/{count}, mean_realized_delta={delta:.4f}".format(
                probe=row["probe_name"],
                axis=row["axis"],
                hits=row["direction_hits"],
                count=row["direction_observed"],
                delta=float(row["mean_realized_delta"]),
            )
        )
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    inert = report.get("inert_probes") or []
    if inert:
        lines.extend(["Inert probes:", ""])
        for probe in inert:
            lines.append(f"- `{probe}`")
        lines.append("")
    return "\n".join(lines)


def _landing_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    keys = sorted({(str(row.get("probe_name")), str(row.get("axis"))) for row in rows})
    for probe, axis in keys:
        local = [row for row in rows if str(row.get("probe_name")) == probe and str(row.get("axis")) == axis]
        observed = [row for row in local if row.get("direction_hit") is not None]
        hits = [row for row in observed if bool(row.get("direction_hit"))]
        out.append(
            {
                "probe_name": probe,
                "axis": axis,
                "direction_hits": len(hits),
                "direction_observed": len(observed),
                "mean_realized_delta": _safe_mean([_safe_float(row.get("realized_delta")) for row in local]),
            }
        )
    return out


def main() -> int:
    from scripts.run_marvel_opq_lite_no_degrade_smoke import (
        _compact_metrics,
        _metric_payload_from_worker,
        _sha256,
    )

    args = build_argparser().parse_args()
    g0_payload = _read(args.g0_confirmation_json)
    contract = validate_g0_confirmation(g0_payload)
    if not contract["valid"]:
        raise SystemExit("Option-segment G0 contract is invalid; refusing official smoke.")
    envelope = _read(args.feasible_envelope_json)
    probes = _probe_targets(envelope)
    router_used = bool(str(args.router_checkpoint).strip())
    router_prediction_all_match = True
    router_checkpoint_path = ""
    if router_used:
        import torch as router_torch

        router_checkpoint_path = str(_resolve(args.router_checkpoint))
        router_payload = router_torch.load(router_checkpoint_path, map_location="cpu")
        hidden_dim = int((router_payload.get("config") or {}).get("hidden_dim", 16))
        router = OptionSegmentRouterNet(hidden_dim=hidden_dim)
        router.load_state_dict(router_payload["state_dict"])
        router.eval()
        for probe in probes:
            hand_schedule = str(probe["schedule_name"])
            predicted_schedule = predict_schedule(router, probe["target_delta"], device="cpu")
            probe["hand_schedule_name"] = hand_schedule
            probe["router_schedule_name"] = predicted_schedule
            probe["router_prediction_match_hand"] = bool(predicted_schedule == hand_schedule)
            probe["schedule_name"] = predicted_schedule
        router_prediction_all_match = all(bool(probe.get("router_prediction_match_hand")) for probe in probes)
    schedule_lookup = _schedule_lookup()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    marvel_root = _resolve(args.marvel_root)
    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_option_segment_interface_smoke_v0",
        "purpose": "minimal_official_interface_smoke_no_training",
        "training_started": False,
        "official_rollouts_started": True,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "probes": probes,
        "router_used": router_used,
        "router_checkpoint_path": router_checkpoint_path,
        "router_prediction_all_match_hand": router_prediction_all_match,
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
        for probe in probes:
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = int(args.seed) + 1009 * int(map_index) + 97 * int(repeat)
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)
                    schedule_name = str(probe["schedule_name"])
                    if schedule_name == "official":
                        policy = OfficialPolicyWrapper(base_policy=fresh_base_policy(), torch=torch).eval()
                    else:
                        policy = ScheduledCandidateSelector(
                            base_policy=fresh_base_policy(),
                            torch=torch,
                            np=np,
                            schedule=schedule_lookup[schedule_name],
                            option_segment_steps=int(args.option_segment_steps),
                            blend_scale=float(args.blend_scale),
                            n_agent=int(args.n_agent),
                            sensor_range=float(args.sensor_range),
                            fov=int(args.fov),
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
                    if hasattr(policy, "attach_worker"):
                        policy.attach_worker(worker)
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
                    rows.append(
                        {
                            "probe_name": str(probe["probe_name"]),
                            "schedule_name": schedule_name,
                            "target": probe["target"],
                            "clamped_target": probe["clamped_target"],
                            "target_delta": probe["target_delta"],
                            "variant": str(probe["probe_name"]),
                            "feature_name": schedule_name,
                            "sign": 0,
                            "map_index": int(map_index),
                            "map_file": str(map_order[int(map_index)]),
                            "repeat": int(repeat),
                            "seed": int(episode_seed),
                            "raw_metrics": raw_metrics,
                            "compact_metrics": compact_metrics,
                            "descriptor_metric_payload": descriptor_payload,
                            "wrapper_stats": _wrapper_stats(policy),
                        }
                    )

        probe_summary, landing_rows = _summaries(rows)
        landing_summary = _landing_summary(landing_rows)
        mask_ok = all(float(row.get("max_mask_violation_rate", 1.0)) == 0.0 for row in probe_summary.values())
        neutral_ok = (
            "neutral" in probe_summary
            and float(probe_summary["neutral"].get("max_mask_violation_rate", 1.0)) == 0.0
            and float(probe_summary["neutral"].get("mean_action_change_rate_vs_official", 1.0)) == 0.0
        )
        scheduled = {name: row for name, row in probe_summary.items() if name != "neutral"}
        schedule_effect = _safe_mean([_safe_float(row.get("mean_action_change_rate_vs_official")) for row in scheduled.values()])
        inert_probes = [
            name
            for name, row in scheduled.items()
            if _safe_float(row.get("mean_action_change_rate_vs_official")) < float(args.min_per_probe_action_change)
        ]
        effect_ok = not inert_probes
        smoke_pass = bool(mask_ok and neutral_ok and effect_ok and router_prediction_all_match)
        report.update(
            {
                "ok": True,
                "elapsed_s": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": _sha256(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "map_order_sample": [str(map_order[int(index)]) for index in args.map_indices],
                "episodes": rows,
                "probe_summary": probe_summary,
                "landing_rows": landing_rows,
                "landing_summary": landing_summary,
                "mask_ok": mask_ok,
                "neutral_ok": neutral_ok,
                "scheduled_mean_action_change_rate": schedule_effect,
                "inert_probes": inert_probes,
                "effect_ok": effect_ok,
                "interface_smoke_pass": smoke_pass,
                "decision": (
                    (
                        "Router official interface smoke passes. Next legal step is a router-vs-hand corrected landing audit; weak gate remains forbidden."
                        if router_used
                        else "Minimal option-segment interface smoke passes. Next legal step is an offline target-conditioned sequence/option interface dataset; training remains forbidden."
                    )
                    if smoke_pass
                    else "Minimal option-segment interface smoke failed. Do not train."
                ),
            }
        )
    except Exception as exc:
        report.update({"error": repr(exc), "ok": False, "interface_smoke_pass": False})
        if bool(args.strict):
            raise
    finally:
        os.chdir(old_cwd)

    json_report = _jsonable(report)
    (output_dir / "marvel_option_segment_interface_smoke.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "marvel_option_segment_interface_smoke.md").write_text(
        _markdown(json_report), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), "pass": report.get("interface_smoke_pass"), "episodes": len(report.get("episodes", []))}, indent=2))
    return 0 if bool(report.get("interface_smoke_pass", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
