"""Short live-stage smoke for the E8g full-city RayCaster aggregate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.e8g_active_helpers import _read_json, _reference_city_scene
from method.t32_qd_rl.rivermark_full_city_geometry import _create_full_city_raycast_aggregate
from scripts import run_cf2x_multirotor_smoke as cf2x
from scripts.run_s4_s5_e8g_live_cf2x_city_policy_smoke import (
    _disable_referenced_presentation_drone_collisions,
)


DEFAULT_PUBLIC_MANIFEST = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "targets" / "L0" / "seed2026079400" / "L0"
    / "L0_seed2026079400_g0_public_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "e8g_l0_g0_live_stage_aggregate_smoke_v1.json"
)
SCHEMA = "md_qd_swarm_t32_e8g_layout_aggregate_live_smoke_v1"
GEOMETRY_MODULE = ROOT / "method" / "t32_qd_rl" / "rivermark_full_city_geometry.py"
HELPER_MODULE = ROOT / "method" / "t32_qd_rl" / "e8g_active_helpers.py"
E8G_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CONTROLLER_BRIDGE = ROOT / "scripts" / "t32_phase0_controller_bridge.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(public_manifest_path: Path, output: Path) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": started,
        "isaac_started": True,
        "rollout_started": False,
        "target_coordinates_loaded": False,
        "source_hashes": {
            "live_stage_smoke": _sha(Path(__file__).resolve()),
            "geometry_module": _sha(GEOMETRY_MODULE),
            "helper_module": _sha(HELPER_MODULE),
            "e8g_runner": _sha(E8G_RUNNER),
            "controller_bridge": _sha(CONTROLLER_BRIDGE),
        },
        "claim_boundary": (
            "Live USD-reference and RayCaster AABB-aggregate execution only; no target discovery, "
            "CandidateSet, forced return, RL, QD, or performance result is produced."
        ),
    }
    try:
        public = _read_json(public_manifest_path)
        if public.get("policy_loadable") is not True or public.get("target_coordinates_present") is not False:
            raise ValueError("public manifest violates E8g live-stage smoke boundary")
        usd_path = Path(str(public.get("usd_path") or "")).resolve()
        if not usd_path.is_file() or str(public.get("usd_sha256") or "") != _sha(usd_path):
            raise ValueError("public manifest USD binding is missing or stale")
        # AppLauncher can return before the USD context is ready for a new stage.
        # The live runner reaches this state through its full initialization path;
        # the focused smoke must make the lifecycle transition explicit.
        cf2x.simulation_app.update()
        report["simulation_app_bootstrap_update"] = True
        report["public_manifest"] = {"path": str(public_manifest_path), "sha256": _sha(public_manifest_path)}
        report["layout_usd"] = {"path": str(usd_path), "sha256": _sha(usd_path)}
        report["scene_reference_report"] = _reference_city_scene(usd_path)
        report["presentation_drone_collision_isolation"] = (
            _disable_referenced_presentation_drone_collisions()
        )
        selected, aggregate = _create_full_city_raycast_aggregate(
            public,
            max_boxes=2048,
            volume_margin_m=2.0,
            min_box_extent_m=0.05,
            max_box_extent_m=500.0,
        )
        report["selected_raycast_mesh_prims"] = selected
        report["aggregate_report"] = aggregate
        passed = (
            len(selected) == 1
            and int(aggregate.get("aggregate_source_box_count", 0)) > 0
            and int(aggregate.get("aggregate_rivermark_box_count", 0)) > 0
            and int(aggregate.get("aggregate_vertex_count", 0)) == 8 * int(aggregate.get("aggregate_source_box_count", 0))
            and int(aggregate.get("aggregate_triangle_count", 0)) == 12 * int(aggregate.get("aggregate_source_box_count", 0))
            and int(report["presentation_drone_collision_isolation"].get("presentation_drone_count", 0)) == 8
            and int(report["presentation_drone_collision_isolation"].get("collision_path_count", 0)) == 8
            and not report["presentation_drone_collision_isolation"].get("layout_collision_proxy_paths_modified")
            and report["presentation_drone_collision_isolation"].get("source_usd_modified") is False
        )
        report["gate_status"] = "pass_e8g_layout_aggregate_live_smoke" if passed else "fail_e8g_layout_aggregate_live_smoke"
    except Exception as exc:
        report["gate_status"] = "fail_e8g_layout_aggregate_live_smoke"
        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
    finally:
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        report["artifact_committed_before_app_close"] = True
        report["simulation_app_close_requested"] = True
        _write(output.resolve(), report)
        try:
            cf2x.simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
            close_receipt = {
                "schema": "md_qd_swarm_t32_e8g_layout_aggregate_close_receipt_v1",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "result_artifact": {"path": str(output.resolve()), "sha256": _sha(output.resolve())},
                "simulation_app_close_returned": True,
            }
            _write(output.with_name(output.stem + "_close_receipt.json").resolve(), close_receipt)
        except Exception as exc:
            close_receipt = {
                "schema": "md_qd_swarm_t32_e8g_layout_aggregate_close_receipt_v1",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "result_artifact": {"path": str(output.resolve()), "sha256": _sha(output.resolve())},
                "simulation_app_close_returned": False,
                "error": repr(exc),
            }
            _write(output.with_name(output.stem + "_close_receipt.json").resolve(), close_receipt)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.public_manifest.resolve(), args.output)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if result["gate_status"] == "pass_e8g_layout_aggregate_live_smoke" else 1


if __name__ == "__main__":
    raise SystemExit(main())
