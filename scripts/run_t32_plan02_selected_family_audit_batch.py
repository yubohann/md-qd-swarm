"""Run Plan-02 selected-family T32 manifest generation and static audits.

This runner intentionally uses one IsaacSim process per heavy stage:
generation, obstacle audit, and visibility audit.  That is faster and less
error-prone than launching per-seed jobs.  Leakage and aggregate gates are pure
Python and run after the IsaacSim stages.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_BAT = Path(r"C:\Users\Administrator\IsaacLab\isaaclab.bat")
DEFAULT_HOST_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"
DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_FAMILY_STEM_LABEL = "selected_f1_f3_f6"
DEFAULT_SELECTED_COMPOSITE_PROFILE = "v2b_selected_f1_f3_f6_diagnostic_f2_f4_f5"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def _parse_seed_spec(spec: str) -> list[int]:
    seeds: list[int] = []
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if end < start:
                raise ValueError(f"Invalid decreasing seed range: {item}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(item))
    unique = sorted(dict.fromkeys(seeds))
    if not unique:
        raise ValueError("No seeds parsed")
    return unique


def _run_logged(name: str, command: list[str], log_path: Path) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.write(f"started_utc={datetime.now(timezone.utc).isoformat()}\n\n")
        log.flush()
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    duration_s = time.perf_counter() - started
    returncode = int(proc.returncode)
    try:
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        log_text = ""
    failure_markers = ("Traceback (most recent call last):", "JSONDecodeError", "ModuleNotFoundError", "FileNotFoundError")
    if returncode == 0 and any(marker in log_text for marker in failure_markers):
        returncode = 97
    return {
        "name": name,
        "returncode": returncode,
        "raw_returncode": int(proc.returncode),
        "log_failure_marker_detected": bool(returncode != int(proc.returncode)),
        "duration_s": float(duration_s),
        "log_path": _rel(log_path),
        "command": command,
    }


def _require_gate(path: Path, *, expected_status: str = "pass") -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing gate file: {path}")
    payload = _read_json(path)
    status = str(payload.get("gate_status") or "")
    if status != expected_status:
        raise RuntimeError(f"Gate is {status!r}, expected {expected_status!r}: {path}")
    return payload


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="2026070200-2026070211")
    parser.add_argument("--tag", default="12seed_20260707")
    parser.add_argument("--family-stem-label", default=DEFAULT_FAMILY_STEM_LABEL)
    parser.add_argument("--selected-composite-profile", default=DEFAULT_SELECTED_COMPOSITE_PROFILE)
    parser.add_argument("--target-counts", default="32")
    parser.add_argument("--target-candidate-xy-step-m", type=float, default=4.0)
    parser.add_argument("--max-selection-attempts", type=int, default=8)
    parser.add_argument("--nearest-challenge-selection-pool-size", type=int, default=6)
    parser.add_argument("--nearest-challenge-selection-score-window", type=float, default=0.12)
    parser.add_argument("--isaaclab-bat", default=str(DEFAULT_ISAACLAB_BAT))
    parser.add_argument(
        "--host-python",
        default=str(DEFAULT_HOST_PYTHON),
        help=(
            "Required interpreter for this runner and its pure-Python audits. "
            "Fail closed instead of inheriting an arbitrary PATH python."
        ),
    )
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-obstacle", action="store_true")
    parser.add_argument("--skip-visibility", action="store_true")
    parser.add_argument("--skip-leakage", action="store_true")
    parser.add_argument("--skip-aggregate", action="store_true")
    parser.add_argument("--skip-diversity", action="store_true")
    parser.add_argument("--min-diversity-layout-count", type=int, default=10)
    parser.add_argument("--max-diversity-pairwise-jaccard", type=float, default=0.85)
    parser.add_argument("--max-diversity-mean-jaccard", type=float, default=0.60)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    seeds = _parse_seed_spec(args.seeds)
    tag = str(args.tag).strip()
    family_stem_label = str(args.family_stem_label).strip()
    selected_composite_profile = str(args.selected_composite_profile).strip()
    if not tag:
        raise ValueError("--tag must be non-empty")
    if not family_stem_label:
        raise ValueError("--family-stem-label must be non-empty")
    if not selected_composite_profile:
        raise ValueError("--selected-composite-profile must be non-empty")

    isaaclab_bat = _resolve(args.isaaclab_bat)
    host_python = _resolve(args.host_python)
    geometry_dir = _resolve(args.opening_aware_geometry_dir)
    if not isaaclab_bat.is_file():
        raise FileNotFoundError(f"isaaclab.bat missing: {isaaclab_bat}")
    if not host_python.is_file():
        raise FileNotFoundError(f"host Python missing: {host_python}")
    # This runner launches the leakage/diversity/aggregate auditors itself.
    # Recording a preferred interpreter is insufficient: otherwise a PATH
    # collision can silently split a single artifact across environments.
    if Path(sys.executable).resolve() != host_python.resolve():
        raise RuntimeError(
            "Host interpreter mismatch. Launch this runner with "
            f"{host_python}, not {Path(sys.executable).resolve()}."
        )
    if not geometry_dir.is_dir():
        raise FileNotFoundError(f"opening-aware geometry dir missing: {geometry_dir}")

    stem = f"T32_{family_stem_label}_{tag}_openingaware_route_los"
    manifest_dir = ROOT / "paper_notes" / f"s4_s5_e10_target_density_{stem}"
    obstacle_dir = ROOT / "paper_notes" / f"s4_s5_e10_target_obstacle_{stem}_indexaudit"
    visibility_dir = ROOT / "paper_notes" / f"s4_s5_e10_target_visibility_{stem}_indexaudit"
    leakage_dir = ROOT / "paper_notes" / f"s4_s5_e10_target_leakage_{stem}_indexaudit"
    aggregate_dir = ROOT / "paper_notes" / f"t32_target_manifest_plan02_selected_family_audit_{tag}"
    diversity_dir = ROOT / "paper_notes" / f"t32_target_manifest_plan02_selected_family_diversity_{tag}"
    batch_dir = ROOT / "paper_notes" / f"plan02_selected_family_batch_{tag}"
    logs_dir = batch_dir / "logs"
    manifest_index = manifest_dir / "manifest_index.json"

    seed_csv = ",".join(str(seed) for seed in seeds)
    runs: list[dict[str, Any]] = []

    if not args.skip_generation:
        cmd = [
            "cmd.exe",
            "/c",
            str(isaaclab_bat),
            "-p",
            "scripts\\generate_s4_s5_city_target_density_manifolds.py",
            "--output-dir",
            _rel(manifest_dir),
            "--target-counts",
            str(args.target_counts),
            "--seeds",
            seed_csv,
            "--target-distribution-mode",
            "nearest_challenge",
            "--challenge-family",
            "f1_f6_composite",
            "--selected-composite-profile",
            selected_composite_profile,
            "--target-candidate-grid-mode",
            "dense",
            "--target-candidate-xy-step-m",
            str(float(args.target_candidate_xy_step_m)),
            "--max-selection-attempts",
            str(int(args.max_selection_attempts)),
            "--nearest-challenge-selection-pool-size",
            str(int(args.nearest_challenge_selection_pool_size)),
            "--nearest-challenge-selection-score-window",
            str(float(args.nearest_challenge_selection_score_window)),
            "--target-altitude-mode",
            "density_bins",
            "--allow-repeated-target-altitudes",
            "--target-ground-mode",
            "local_drivable_surface",
            "--enforce-target-placement-audit-filter",
            "--geometry-source",
            "opening_aware",
            "--opening-aware-geometry-dir",
            _rel(geometry_dir),
        ]
        runs.append(_run_logged("generation", cmd, logs_dir / "01_generation.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])
    if not manifest_index.is_file():
        raise FileNotFoundError(f"Generation did not produce manifest_index.json: {manifest_index}")

    if not args.skip_obstacle:
        cmd = [
            "cmd.exe",
            "/c",
            str(isaaclab_bat),
            "-p",
            "scripts\\audit_s4_s5_e8_city_target_obstacle_overlap.py",
            "--manifest-index",
            _rel(manifest_index),
            "--output-dir",
            _rel(obstacle_dir),
        ]
        runs.append(_run_logged("obstacle", cmd, logs_dir / "02_obstacle.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])

    if not args.skip_visibility:
        cmd = [
            "cmd.exe",
            "/c",
            str(isaaclab_bat),
            "-p",
            "scripts\\audit_s4_s5_e10_target_visibility_reachability.py",
            "--manifest-index",
            _rel(manifest_index),
            "--output-dir",
            _rel(visibility_dir),
            "--geometry-source",
            "opening_aware",
            "--opening-aware-geometry-dir",
            _rel(geometry_dir),
        ]
        runs.append(_run_logged("visibility", cmd, logs_dir / "03_visibility.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])

    if not args.skip_leakage:
        cmd = [
            str(host_python),
            "scripts\\audit_s4_s5_e8_city_manifest_leakage.py",
            "--manifest-index",
            _rel(manifest_index),
            "--output-dir",
            _rel(leakage_dir),
        ]
        runs.append(_run_logged("leakage", cmd, logs_dir / "04_leakage.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])

    if not args.skip_diversity:
        cmd = [
            str(host_python),
            "scripts\\audit_t32_target_manifest_diversity.py",
            "--manifest-index",
            _rel(manifest_index),
            "--output-dir",
            _rel(diversity_dir),
            "--min-layout-count",
            str(int(args.min_diversity_layout_count)),
            "--max-pairwise-jaccard",
            str(float(args.max_diversity_pairwise_jaccard)),
            "--max-mean-pairwise-jaccard",
            str(float(args.max_diversity_mean_jaccard)),
        ]
        runs.append(_run_logged("diversity", cmd, logs_dir / "05_diversity.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])

    if not args.skip_aggregate:
        cmd = [
            str(host_python),
            "scripts\\audit_t32_target_manifest_plan02.py",
            "--manifest-index",
            _rel(manifest_index),
            "--obstacle-gate",
            _rel(obstacle_dir / "gate_decision.json"),
            "--visibility-gate",
            _rel(visibility_dir / "gate_decision.json"),
            "--leakage-gate",
            _rel(leakage_dir / "gate_decision.json"),
            "--diversity-gate",
            _rel(diversity_dir / "gate_decision.json") if not args.skip_diversity else "",
            "--output-dir",
            _rel(aggregate_dir),
        ]
        runs.append(_run_logged("aggregate", cmd, logs_dir / "06_aggregate.log"))
        if runs[-1]["returncode"] != 0:
            raise SystemExit(runs[-1]["returncode"])

    manifest = _require_gate(manifest_index, expected_status="pass_static_generation")
    obstacle = _require_gate(obstacle_dir / "gate_decision.json")
    visibility = _require_gate(visibility_dir / "gate_decision.json")
    leakage = _require_gate(leakage_dir / "gate_decision.json")
    aggregate = _require_gate(aggregate_dir / "gate_decision.json", expected_status="pass_selected_family_static_audits")
    diversity = None
    if not args.skip_diversity:
        diversity = _require_gate(diversity_dir / "gate_decision.json")

    summary = {
        "schema": "md_qd_swarm_plan02_selected_family_batch_runner_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "family_stem_label": family_stem_label,
        "selected_composite_profile": selected_composite_profile,
        "host_python": str(host_python),
        "host_python_resolved": str(host_python.resolve()),
        "seeds": seeds,
        "seed_count": len(seeds),
        "target_counts": manifest.get("target_counts"),
        "manifest_index": _rel(manifest_index),
        "obstacle_gate": _rel(obstacle_dir / "gate_decision.json"),
        "visibility_gate": _rel(visibility_dir / "gate_decision.json"),
        "leakage_gate": _rel(leakage_dir / "gate_decision.json"),
        "aggregate_gate": _rel(aggregate_dir / "gate_decision.json"),
        "diversity_gate": _rel(diversity_dir / "gate_decision.json") if diversity is not None else None,
        "runs": runs,
        "gate_status": "pass",
        "manifest_gate_status": manifest.get("gate_status"),
        "aggregate_gate_status": aggregate.get("gate_status"),
        "component_totals": (manifest.get("constraints") or {}).get("challenge_family_component_totals"),
        "target_candidate_xy_step_m": float(args.target_candidate_xy_step_m),
        "max_selection_attempts": int(args.max_selection_attempts),
        "nearest_challenge_selection_pool_size": int(args.nearest_challenge_selection_pool_size),
        "nearest_challenge_selection_score_window": float(args.nearest_challenge_selection_score_window),
        "obstacle_summary": {
            "layout_count": obstacle.get("layout_count"),
            "obstacle_overlap_failure_count": obstacle.get("obstacle_overlap_failure_count"),
            "visual_obstacle_overlap_failure_count": obstacle.get("visual_obstacle_overlap_failure_count"),
            "ground_alignment_failure_count": obstacle.get("ground_alignment_failure_count"),
            "recommended_clearance_warning_count": obstacle.get("recommended_clearance_warning_count"),
        },
        "visibility_summary": {
            "layout_count": visibility.get("layout_count"),
            "public_frontier_contract_failure_count": visibility.get("public_frontier_contract_failure_count"),
            "public_frontier_executor_contract_required": visibility.get("public_frontier_executor_contract_required"),
        },
        "leakage_summary": {
            "layout_count": leakage.get("layout_count"),
            "forbidden_key_hit_count": leakage.get("forbidden_key_hit_count"),
            "forbidden_policy_field_hit_count": leakage.get("forbidden_policy_field_hit_count"),
            "hidden_target_coordinate_hit_count": leakage.get("hidden_target_coordinate_hit_count"),
        },
        "phase_lock_contract": {
            "static_gate_is_not_stage_unlock": True,
            "next_stage_runner_may_start": False,
            "aggregate_phase_lock_contract": aggregate.get("phase_lock_contract"),
        },
        "diversity_summary": None
        if diversity is None
        else {
            "layout_count": diversity.get("layout_count"),
            "duplicate_target_set_hash_count": diversity.get("duplicate_target_set_hash_count"),
            "max_pairwise_jaccard": diversity.get("max_pairwise_jaccard"),
            "mean_pairwise_jaccard": diversity.get("mean_pairwise_jaccard"),
            "max_pairwise_intersection_count": diversity.get("max_pairwise_intersection_count"),
        },
    }
    _write_json(batch_dir / "batch_summary.json", summary)
    print(
        json.dumps(
            {
                "gate_status": summary["gate_status"],
                "seed_count": summary["seed_count"],
                "manifest_index": summary["manifest_index"],
                "aggregate_gate_status": summary["aggregate_gate_status"],
                "component_totals": summary["component_totals"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
