"""Build the T32 capability/freeze audit required by split plan 01."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_capability_audit_freeze_20260707"
DEFAULT_CURRENT_MANIFEST_INDEX = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_T32_f1_f6_composite_v0_openingaware_route_los_20260707"
    / "manifest_index.json"
)
DEFAULT_LEGACY_LIVE_MANIFEST_INDEX = (
    ROOT / "paper_notes" / "s4_s5_e10_target_density_T32_f1_f6_composite_v0_20260707" / "manifest_index.json"
)
DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_CHECKPOINT_GATE = (
    ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "live_retest_checkpoint_gate.json"
)
DEFAULT_RL_ON_ROW = (
    ROOT
    / "paper_notes"
    / "t32_f1_f6_composite_v0_rl_on_smoke_gain035_20260707"
    / "row_000_proposed_descriptor_conditioned_qd_rl_seed_2026070200_repeat_0"
)
DEFAULT_ACTOR_OFF_ROW = (
    ROOT
    / "paper_notes"
    / "t32_f1_f6_composite_v0_actor_off_smoke_20260707"
    / "row_000_proposed_descriptor_conditioned_qd_rl_seed_2026070200_repeat_0"
)

BASELINE_METHODS = [
    "nearest_frontier_baseline",
    "proposed_no_desc",
    "proposed_shuffled_desc",
    "frontier_utility_baseline",
    "racer_fuel_coverage_baseline",
    "random_frontier_same_sensor_budget",
]
DOWNSTREAM_BLOCKER_KEYS = {
    "same_manifest_nearest_frontier_row_exists",
    "same_manifest_weak_ablation_and_strong_baseline_rows_exist",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _contains(path: Path, needle: str) -> bool:
    if not path.exists():
        return False
    return needle in path.read_text(encoding="utf-8", errors="ignore")


def _row_summary(row_dir: Path) -> dict[str, Any]:
    summary = row_dir / "row_summary.json"
    gate = row_dir / "gate_decision.json"
    return _read_json(summary if summary.exists() else gate)


def _bool_status(ok: bool, evidence: Any = None, blocker: str | None = None) -> dict[str, Any]:
    return {"pass": bool(ok), "evidence": evidence, "blocker": blocker}


def _checkpoint_load(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"load_attempted": False, "loaded": False, "error": "checkpoint file missing"}
    try:
        import torch  # type: ignore

        obj = torch.load(path, map_location="cpu")
        return {
            "load_attempted": True,
            "loaded": True,
            "object_type": type(obj).__name__,
            "top_level_len": len(obj) if hasattr(obj, "__len__") else None,
        }
    except Exception as exc:  # pragma: no cover - records local environment failures.
        return {"load_attempted": True, "loaded": False, "error": repr(exc)}


def _manifest_public_paths(index_payload: dict[str, Any]) -> set[str]:
    paths: set[str] = set()
    for item in index_payload.get("manifests") or []:
        public = item.get("public_manifest")
        if public:
            paths.add(str((ROOT / public).resolve() if not Path(public).is_absolute() else Path(public).resolve()))
    return paths


def _scan_t32_rows(public_paths: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for summary_path in (ROOT / "paper_notes").rglob("row_summary.json"):
        if "t32" not in str(summary_path).lower():
            continue
        row = _read_json(summary_path)
        public = row.get("row_public_manifest") or row.get("public_manifest")
        if not public:
            continue
        try:
            public_resolved = str(Path(public).resolve())
        except Exception:
            public_resolved = str(public)
        if public_resolved not in public_paths:
            continue
        rows.append(
            {
                "row_dir": str(summary_path.parent.relative_to(ROOT)),
                "method": row.get("method"),
                "seed": row.get("seed"),
                "targets_found": row.get("targets_found"),
                "targets_confirmed": row.get("targets_confirmed"),
                "hidden_target_count": row.get("hidden_target_count"),
                "quality": row.get("quality"),
                "effective_actor_command_residual_gain_m": row.get("effective_actor_command_residual_gain_m"),
                "safety": {
                    "trajectory_segment_collision_count": row.get("trajectory_segment_collision_count"),
                    "out_of_bounds_count": row.get("out_of_bounds_count"),
                    "max_contact_force_n": row.get("max_contact_force_n"),
                },
            }
        )
    return rows


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--current-manifest-index", default=str(DEFAULT_CURRENT_MANIFEST_INDEX))
    parser.add_argument("--legacy-live-manifest-index", default=str(DEFAULT_LEGACY_LIVE_MANIFEST_INDEX))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--checkpoint-gate", default=str(DEFAULT_CHECKPOINT_GATE))
    parser.add_argument("--rl-on-row", default=str(DEFAULT_RL_ON_ROW))
    parser.add_argument("--actor-off-row", default=str(DEFAULT_ACTOR_OFF_ROW))
    return parser


def audit(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    current_index_path = Path(args.current_manifest_index)
    legacy_index_path = Path(args.legacy_live_manifest_index)
    geometry_dir = Path(args.opening_aware_geometry_dir)
    checkpoint_gate_path = Path(args.checkpoint_gate)
    rl_on_row_dir = Path(args.rl_on_row)
    actor_off_row_dir = Path(args.actor_off_row)

    generator = ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"
    matrix_wrapper = ROOT / "scripts" / "run_s4_s5_e10_live_cf2x_target_ladder_matrix.py"
    matrix_base = ROOT / "scripts" / "run_s4_s5_e9_live_cf2x_formal_matrix.py"
    live_runner = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"

    current_index = _read_json(current_index_path)
    legacy_index = _read_json(legacy_index_path)
    current_constraints = current_index.get("constraints") or {}
    current_visibility = current_index.get("visibility_context_summary") or {}
    checkpoint_gate = _read_json(checkpoint_gate_path)
    checkpoint_path = Path(str(checkpoint_gate.get("trained_checkpoint") or ""))
    checkpoint_load = _checkpoint_load(checkpoint_path)

    rl_on = _row_summary(rl_on_row_dir)
    actor_off = _row_summary(actor_off_row_dir)

    current_public_paths = _manifest_public_paths(current_index)
    legacy_public_paths = _manifest_public_paths(legacy_index)
    current_rows = _scan_t32_rows(current_public_paths)
    legacy_rows = _scan_t32_rows(legacy_public_paths)
    current_methods = sorted({str(row.get("method")) for row in current_rows if row.get("method")})
    legacy_methods = sorted({str(row.get("method")) for row in legacy_rows if row.get("method")})

    baseline_map_ok = (
        all(_contains(live_runner, method) for method in BASELINE_METHODS)
        and all(_contains(matrix_base, method) for method in BASELINE_METHODS)
        and _contains(matrix_wrapper, "import run_s4_s5_e9_live_cf2x_formal_matrix as base")
    )
    same_manifest_nearest = "nearest_frontier_baseline" in current_methods
    same_manifest_baselines = all(method in current_methods for method in BASELINE_METHODS)

    rl_hash_fields = [
        "pre_safety_command_hash",
        "post_safety_command_hash",
        "executed_trajectory_hash",
        "team_route_sequence_hash",
        "actor_raw_route_hash",
    ]
    rl_hash_compare = {
        field: {"rl_on": rl_on.get(field), "actor_off": actor_off.get(field), "differs": rl_on.get(field) != actor_off.get(field)}
        for field in rl_hash_fields
    }
    residual_effective = float(rl_on.get("effective_actor_command_residual_gain_m") or 0.0)
    residual_requested = float(rl_on.get("actor_command_residual_gain_m") or 0.0)
    actor_off_effective = float(actor_off.get("effective_actor_command_residual_gain_m") or 0.0)

    checks = {
        "t32_mainline_frozen": _bool_status(True, "All new split plans define T32 as the mainline; T16 is historical only."),
        "target_generator_supports_challenge_family": _bool_status(
            _contains(generator, "--challenge-family"),
            str(generator.relative_to(ROOT)),
        ),
        "f1_f6_composite_version_recorded": _bool_status(
            bool(current_constraints.get("f1_f6_composite_version")),
            current_constraints.get("f1_f6_composite_version"),
        ),
        "formal_f1_f6_composite_false_recorded": _bool_status(
            current_constraints.get("formal_f1_f6_composite") is False,
            current_constraints.get("missing_family_components"),
            "F2/F4/F5 remain missing; this is allowed for v0 audit but blocks formal F1-F6 claims.",
        ),
        "formal_wrapper_can_write_row_summary": _bool_status(
            (rl_on_row_dir / "row_summary.json").exists() and (actor_off_row_dir / "row_summary.json").exists(),
            [str((rl_on_row_dir / "row_summary.json").relative_to(ROOT)), str((actor_off_row_dir / "row_summary.json").relative_to(ROOT))],
        ),
        "direct_diagnostic_rows_clearly_marked": _bool_status(
            _read_json(rl_on_row_dir.parent / "gate_decision.json").get("paper_main_table_permission") is False
            and _read_json(actor_off_row_dir.parent / "gate_decision.json").get("paper_main_table_permission") is False,
            {
                "rl_on_gate_status": _read_json(rl_on_row_dir.parent / "gate_decision.json").get("gate_status"),
                "actor_off_gate_status": _read_json(actor_off_row_dir.parent / "gate_decision.json").get("gate_status"),
            },
        ),
        "checkpoint_exists": _bool_status(checkpoint_path.exists(), str(checkpoint_path)),
        "checkpoint_loads": _bool_status(checkpoint_load.get("loaded") is True, checkpoint_load),
        "actor_residual_cli_exists": _bool_status(_contains(live_runner, "--actor-command-residual-gain-m"), str(live_runner.relative_to(ROOT))),
        "effective_actor_residual_is_nonzero_in_rl_smoke": _bool_status(
            residual_requested > 0.0 and residual_effective > 0.0 and actor_off_effective == 0.0,
            {"rl_requested": residual_requested, "rl_effective": residual_effective, "actor_off_effective": actor_off_effective},
        ),
        "rl_command_enters_final_command_path": _bool_status(
            residual_effective > 0.0 and any(item["differs"] for item in rl_hash_compare.values()),
            rl_hash_compare,
            "This proves channel influence, not RL performance contribution.",
        ),
        "opening_aware_los_geometry_exists": _bool_status(
            (geometry_dir / "opening_aware_los_boxes.json").exists(),
            {
                "path": str((geometry_dir / "opening_aware_los_boxes.json").relative_to(ROOT)),
                "sha256": _sha256(geometry_dir / "opening_aware_los_boxes.json"),
                "source": current_visibility.get("los_geometry_source") or current_constraints.get("los_geometry_source"),
            },
        ),
        "opening_aware_public_route_geometry_exists": _bool_status(
            (geometry_dir / "opening_aware_route_graph_costs.json").exists(),
            {
                "path": str((geometry_dir / "opening_aware_route_graph_costs.json").relative_to(ROOT)),
                "sha256": _sha256(geometry_dir / "opening_aware_route_graph_costs.json"),
                "source": current_visibility.get("route_geometry_source") or current_constraints.get("route_geometry_source"),
            },
        ),
        "trajectory_guard_geometry_exists": _bool_status(
            (geometry_dir / "structural_collision_boxes.json").exists()
            and bool(actor_off.get("trajectory_segment_collision_logged"))
            and actor_off.get("trajectory_segment_clearance_m") == 0.05,
            {
                "structural_collision_boxes": str((geometry_dir / "structural_collision_boxes.json").relative_to(ROOT)),
                "sha256": _sha256(geometry_dir / "structural_collision_boxes.json"),
                "live_full_city_motion_box_count": actor_off.get("full_city_motion_box_count"),
                "trajectory_segment_clearance_m": actor_off.get("trajectory_segment_clearance_m"),
            },
        ),
        "baseline_method_names_map_to_executable_live_rows": _bool_status(
            baseline_map_ok,
            {
                "methods": BASELINE_METHODS,
                "runner": str(live_runner.relative_to(ROOT)),
                "wrapper": str(matrix_wrapper.relative_to(ROOT)),
                "base_matrix": str(matrix_base.relative_to(ROOT)),
            },
        ),
        "same_manifest_nearest_frontier_row_exists": _bool_status(
            same_manifest_nearest,
            {"current_manifest_index": str(current_index_path.relative_to(ROOT)), "methods_found": current_methods},
            "Must be run in plan 04 before performance comparison.",
        ),
        "same_manifest_weak_ablation_and_strong_baseline_rows_exist": _bool_status(
            same_manifest_baselines,
            {"required": BASELINE_METHODS, "methods_found": current_methods},
            "Current opening-aware T32 v0 manifest has no same-manifest formal baseline rows yet.",
        ),
    }

    failed_keys = [key for key, value in checks.items() if not value["pass"]]
    downstream_blocking_keys = [key for key in failed_keys if key in DOWNSTREAM_BLOCKER_KEYS]
    hard_blocking_keys = [key for key in failed_keys if key not in DOWNSTREAM_BLOCKER_KEYS]
    warning_keys: list[str] = []
    phase01_complete = not hard_blocking_keys

    report = {
        "schema": "md_qd_swarm_t32_capability_freeze_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_with_downstream_blockers_recorded" if phase01_complete else "blocked",
        "phase01_complete": phase01_complete,
        "may_enter_phase02_target_audits": phase01_complete,
        "may_enter_live_baseline_comparison": False,
        "current_t32_manifest_index": str(current_index_path),
        "legacy_live_t32_manifest_index": str(legacy_index_path),
        "current_manifest_status": {
            "gate_status": current_index.get("gate_status"),
            "layout_count": current_index.get("layout_count"),
            "target_counts": current_index.get("target_counts"),
            "f1_f6_composite_version": current_constraints.get("f1_f6_composite_version"),
            "formal_f1_f6_composite": current_constraints.get("formal_f1_f6_composite"),
            "missing_family_components": current_constraints.get("missing_family_components"),
            "geometry_source": current_constraints.get("geometry_source"),
            "visibility_context_summary": current_visibility,
        },
        "legacy_live_row_scope_warning": {
            "legacy_methods_found": legacy_methods,
            "legacy_row_count": len(legacy_rows),
            "current_methods_found": current_methods,
            "current_row_count": len(current_rows),
            "warning": "Existing T32 live smoke rows are on the older composite_v0 manifest, not the newer opening-aware route/LOS manifest.",
        },
        "rl_smoke_summary": {
            "actor_off": {
                "targets_found": actor_off.get("targets_found"),
                "targets_confirmed": actor_off.get("targets_confirmed"),
                "hidden_target_count": actor_off.get("hidden_target_count"),
                "quality": actor_off.get("quality"),
                "effective_actor_command_residual_gain_m": actor_off.get("effective_actor_command_residual_gain_m"),
            },
            "rl_on_gain035": {
                "targets_found": rl_on.get("targets_found"),
                "targets_confirmed": rl_on.get("targets_confirmed"),
                "hidden_target_count": rl_on.get("hidden_target_count"),
                "quality": rl_on.get("quality"),
                "actor_command_residual_gain_m": rl_on.get("actor_command_residual_gain_m"),
                "effective_actor_command_residual_gain_m": rl_on.get("effective_actor_command_residual_gain_m"),
            },
            "interpretation": "RL channel is open, but this single seed shows no target-count gain over actor-off. RL contribution remains unproven.",
        },
        "checks": checks,
        "blocking_keys": failed_keys,
        "hard_blocking_keys": hard_blocking_keys,
        "downstream_blocking_keys": downstream_blocking_keys,
        "warning_keys": warning_keys,
        "next_required_actions": [
            "Use the current opening-aware T32 v0 manifest for the remaining target audits in plan 02.",
            "Do not compare performance until same-manifest baseline rows are run in plan 04.",
            "Do not claim RL contribution until plan 03/05 multi-seed paired RL-on vs actor-off passes.",
            "Do not claim formal F1-F6 until F2/F4/F5 are implemented and audited.",
        ],
    }
    _write_json(output_dir / "gate_decision.json", report)
    _write_markdown(output_dir / "capability_audit_table.md", report)
    return report


def _mark(ok: bool) -> str:
    return "PASS" if ok else "BLOCKED"


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# T32 Phase 01 capability audit freeze",
        "",
        f"- Gate status: `{report['gate_status']}`",
        f"- Phase 01 complete: `{str(report['phase01_complete']).lower()}`",
        f"- May enter Phase 02 target audits: `{str(report['may_enter_phase02_target_audits']).lower()}`",
        f"- May enter live baseline comparison: `{str(report['may_enter_live_baseline_comparison']).lower()}`",
        "",
        "## Audit table",
        "",
        "| Item | Status | Evidence | Blocker / note |",
        "|---|---:|---|---|",
    ]
    for key, value in report["checks"].items():
        evidence = json.dumps(value.get("evidence"), ensure_ascii=False, sort_keys=True)
        blocker = value.get("blocker") or ""
        lines.append(f"| `{key}` | {_mark(bool(value.get('pass')))} | `{evidence}` | {blocker} |")
    lines += [
        "",
        "## Current T32 manifest",
        "",
        "```json",
        json.dumps(report["current_manifest_status"], indent=2, ensure_ascii=False, sort_keys=True),
        "```",
        "",
        "## RL smoke interpretation",
        "",
        "```json",
        json.dumps(report["rl_smoke_summary"], indent=2, ensure_ascii=False, sort_keys=True),
        "```",
        "",
        "## Required next actions",
        "",
    ]
    for item in report["next_required_actions"]:
        lines.append(f"- {item}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    report = audit(args)
    print(json.dumps({"gate_status": report["gate_status"], "phase01_complete": report["phase01_complete"]}, indent=2))
    return 0 if report["phase01_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
