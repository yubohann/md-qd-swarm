"""Minimal live semantic-render ABI smoke: one camera, one marker, no city.

This is deliberately outside the C3 performance path.  It creates an empty
stage, one evaluator-only marker and one TiledCamera, then verifies that the
current LabelsAPI annotation reaches the live camera metadata, semantic pixels
and finite depth.  No vehicle, target manifest, route, seed or rollout is used.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Do not let this focused smoke's own output flag reach Kit's command parser.
PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("--output", required=True, type=Path)
PARSER.add_argument("--device", default="cuda:0")
ARGS, _UNKNOWN = PARSER.parse_known_args()
sys.argv = [sys.argv[0], *_UNKNOWN]

from isaaclab.app import AppLauncher  # noqa: E402


simulation_app = AppLauncher(headless=True, enable_cameras=True).app


import torch  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import TiledCamera, TiledCameraCfg  # noqa: E402
import isaacsim.core.utils.stage as stage_utils  # noqa: E402

from method.t32_qd_rl.camera_semantic_discovery import semantic_class_ids_from_metadata  # noqa: E402
from scripts.s4_s5_city_rescue_sensor_mounts import spawn_evaluator_semantic_target_markers  # noqa: E402


SCHEMA = "md_qd_swarm_t32_semantic_marker_renderer_abi_smoke_v1"


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _translation_op(prim: Any) -> Any:
    xform = UsdGeom.Xformable(prim)
    for operation in xform.GetOrderedXformOps():
        if operation.GetOpType() == UsdGeom.XformOp.TypeTranslate:
            return operation
    return xform.AddTranslateOp()


def _semantic_snapshot(camera: TiledCamera, *, class_ids: set[int]) -> dict[str, Any]:
    output = dict(camera.data.output)
    semantic = output.get("semantic_segmentation")
    depth = output.get("distance_to_image_plane")
    if semantic is None or depth is None:
        raise RuntimeError("TiledCamera did not expose semantic segmentation and image-plane depth")
    if semantic.ndim != 4 or depth.ndim != 4 or semantic.shape[-1] != 1 or depth.shape[-1] != 1:
        raise RuntimeError("TiledCamera semantic/depth tensors have an unexpected shape")
    mask = torch.zeros_like(semantic[0, ..., 0], dtype=torch.bool)
    for class_id in class_ids:
        mask |= semantic[0, ..., 0] == int(class_id)
    values = depth[0, ..., 0][mask]
    finite = values[torch.isfinite(values)]
    return {
        "semantic_pixel_count": int(mask.sum().detach().cpu()),
        "finite_semantic_depth_present": bool(finite.numel()),
        "median_semantic_depth_m": float(finite.median().detach().cpu()) if finite.numel() else None,
    }


def _render_frames(*, sim: sim_utils.SimulationContext, camera: TiledCamera, frame_count: int) -> None:
    for _ in range(int(frame_count)):
        sim.step(render=True)
        camera.update(sim.cfg.dt, force_recompute=True)


def _run() -> dict[str, Any]:
    started = time.perf_counter()
    created = datetime.now(timezone.utc).isoformat()
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": created,
        "claim_boundary": "One-camera, one-marker empty-stage renderer ABI verification only; no city, drone, route, target manifest, C3 action, seed, label or performance result.",
        "target_coordinates_emitted": False,
        "online_mapping": False,
        "point_cloud_retained": False,
        "semantic_camera_outputs": ["semantic_segmentation", "distance_to_image_plane"],
    }
    sim: sim_utils.SimulationContext | None = None
    try:
        # The installed IsaacLab release exposes stage creation through the
        # Isaac Sim stage utility, not through isaaclab.sim.  Refresh once
        # after AppLauncher before creating the empty renderer stage.
        simulation_app.update()
        stage_utils.create_new_stage()
        sim_cfg = sim_utils.SimulationCfg(dt=0.01, device=str(ARGS.device))
        sim = sim_utils.SimulationContext(sim_cfg)
        marker_contract = spawn_evaluator_semantic_target_markers(
            target_xyz_w=[(5.0, 0.0, 0.0)], radius_m=0.35
        )
        marker_prim = stage_utils.get_current_stage().GetPrimAtPath(marker_contract["marker_paths"][0])
        if not marker_prim.IsValid():
            raise RuntimeError("semantic marker prim was not created")
        marker_translation = _translation_op(marker_prim)

        occluder = UsdGeom.Cube.Define(stage_utils.get_current_stage(), "/World/RendererAbiOccluder")
        occluder.CreateSizeAttr(1.5)
        occluder_xform = UsdGeom.Xformable(occluder.GetPrim())
        occluder_xform.AddTranslateOp().Set(Gf.Vec3d(2.5, 0.0, 0.0))
        UsdGeom.Imageable(occluder.GetPrim()).MakeInvisible()
        stage_utils.update_stage()
        stage_utils.update_stage()

        camera = TiledCamera(
            TiledCameraCfg(
                prim_path="/World/RendererAbiCamera",
                offset=TiledCameraCfg.OffsetCfg(
                    pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
                ),
                spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.05, 8.0)),
                width=160,
                height=120,
                data_types=["semantic_segmentation", "distance_to_image_plane"],
                colorize_semantic_segmentation=False,
                depth_clipping_behavior="max",
            )
        )
        sim.reset()
        camera.reset()
        _render_frames(sim=sim, camera=camera, frame_count=6)
        class_ids = semantic_class_ids_from_metadata(
            info=camera.data.info, semantic_class="rescue_target"
        )

        cases: dict[str, dict[str, Any]] = {}

        def render_case(name: str, *, translation: tuple[float, float, float], occluded: bool) -> None:
            marker_translation.Set(Gf.Vec3d(*translation))
            if occluded:
                UsdGeom.Imageable(occluder.GetPrim()).MakeVisible()
            else:
                UsdGeom.Imageable(occluder.GetPrim()).MakeInvisible()
            stage_utils.update_stage()
            stage_utils.update_stage()
            _render_frames(sim=sim, camera=camera, frame_count=3)
            cases[name] = _semantic_snapshot(camera, class_ids=class_ids)

        render_case("front", translation=(5.0, 0.0, 0.0), occluded=False)
        render_case("rear", translation=(-5.0, 0.0, 0.0), occluded=False)
        render_case("edge", translation=(5.0, 8.0, 0.0), occluded=False)
        render_case("occluded", translation=(5.0, 0.0, 0.0), occluded=True)

        outputs = sorted(str(key) for key in camera.data.output)
        checks = {
            "semantic_class_metadata_present": bool(class_ids),
            "semantic_camera_has_no_rgb_output": "rgb" not in outputs,
            "front_marker_has_required_pixels_and_depth": int(cases["front"]["semantic_pixel_count"]) >= 9 and bool(cases["front"]["finite_semantic_depth_present"]),
            "rear_marker_not_detected": int(cases["rear"]["semantic_pixel_count"]) == 0,
            "edge_marker_not_detected": int(cases["edge"]["semantic_pixel_count"]) == 0,
            "occluded_marker_not_detected": int(cases["occluded"]["semantic_pixel_count"]) == 0,
            "single_marker_contract": int(marker_contract["target_count"]) == 1,
            "no_target_coordinates_in_result": True,
        }
        report.update(
            {
                "marker_contract": {
                    "schema": marker_contract["schema"],
                    "semantic_class": marker_contract["semantic_class"],
                    "semantic_label_api": marker_contract["semantic_label_api"],
                    "target_count": marker_contract["target_count"],
                    "policy_target_coordinates_available": marker_contract["policy_target_coordinates_available"],
                },
                "semantic_class_id_count": len(class_ids),
                "camera_output_names": outputs,
                "camera_image_shape": [int(value) for value in camera.data.image_shape],
                "cases": cases,
                "checks": checks,
                "result": "pass" if all(checks.values()) else "fail",
            }
        )
    # Kit may signal an early stage-lifecycle failure through SystemExit
    # rather than Exception.  This is still a failed ABI smoke and must leave
    # a durable result instead of looking like a clean child exit.
    except BaseException as exc:
        report.update(
            {
                "result": "fail",
                "error": repr(exc),
                "error_type": type(exc).__name__,
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        report["elapsed_seconds"] = round(float(time.perf_counter() - started), 3)
        if torch.cuda.is_available():
            report["cuda_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        report["completed_utc"] = datetime.now(timezone.utc).isoformat()
        # SimulationApp.close() may terminate the interpreter immediately.
        # Commit the evidence before any Isaac/Kit cleanup, as the live-stage
        # runners do, so a native shutdown cannot masquerade as a clean run.
        report["artifact_committed_before_app_close"] = True
        _write(ARGS.output.resolve(), report)
        try:
            if sim is not None:
                sim._timeline.stop()
                sim.clear_all_callbacks()
                sim.clear_instance()
        finally:
            simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
    return report


def main() -> int:
    result = _run()
    print(json.dumps({"result": result["result"], "output": str(ARGS.output.resolve()), "elapsed_seconds": result["elapsed_seconds"]}, sort_keys=True))
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
