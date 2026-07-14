"""Render a manifest-bound Phase-1 CF2X physical trace in a fresh Isaac process.

The companion physical runner owns physics, contact, clearance, and the
per-step trace.  This runner owns only a deterministic visual replay of that
immutable trace.  Separating them prevents Replicator from attaching to a
live SimulationContext after PhysX has completed, which can stall rendering
without changing the underlying flight result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RESULT_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_guard_result_v1"
EXECUTION_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_execution_result_v1"
TRACE_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_flight_trace_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--input-dir", type=Path, help="Immutable static/physical execution artifact directory.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--command-only", action="store_true")
    parser.add_argument("--smoke-output", type=Path, help="Write a manifest-bound command smoke artifact.")
    return parser.parse_args()


def _normalize(vector: Any, fallback: tuple[float, float, float], np: Any) -> Any:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1.0e-9 else np.asarray(fallback, dtype=float)


def _matrix_to_quat_wxyz(matrix: Any, np: Any) -> tuple[float, float, float, float]:
    m = np.asarray(matrix, dtype=float)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        values = (0.25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale)
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        values = ((m[2, 1] - m[1, 2]) / scale, 0.25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale)
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        values = ((m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, 0.25 * scale, (m[1, 2] - m[2, 1]) / scale)
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        values = ((m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, 0.25 * scale)
    quat = np.asarray(values, dtype=float)
    quat /= max(float(np.linalg.norm(quat)), 1.0e-9)
    return tuple(float(value) for value in quat)


def _look_at_quat(eye: tuple[float, float, float], target: tuple[float, float, float], np: Any) -> tuple[float, float, float, float]:
    forward = _normalize(np.asarray(target, dtype=float) - np.asarray(eye, dtype=float), (0.0, 0.0, -1.0), np)
    up_ref = np.asarray((0.0, 0.0, 1.0), dtype=float)
    right = np.cross(forward, up_ref)
    if float(np.linalg.norm(right)) < 1.0e-7:
        right = np.cross(forward, np.asarray((0.0, 1.0, 0.0), dtype=float))
    right = _normalize(right, (1.0, 0.0, 0.0), np)
    up = _normalize(np.cross(right, forward), (0.0, 0.0, 1.0), np)
    backward = -forward
    return _matrix_to_quat_wxyz(np.asarray([
        [right[0], up[0], backward[0]],
        [right[1], up[1], backward[1]],
        [right[2], up[2], backward[2]],
    ], dtype=float), np)


def _image_nonblank(image: Any, np: Any) -> bool:
    from PIL import Image, ImageStat

    array = np.asarray(image)
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]
    if array.dtype != np.uint8:
        maximum = float(np.nanmax(array)) if array.size else 0.0
        array = np.clip(array * 255.0 if maximum <= 1.5 else array, 0, 255).astype(np.uint8)
    picture = Image.fromarray(array)
    gray = np.asarray(picture.convert("L"), dtype=np.uint8)
    center = gray[gray.shape[0] // 4: 3 * gray.shape[0] // 4, gray.shape[1] // 4: 3 * gray.shape[1] // 4]
    stats = ImageStat.Stat(picture.convert("L"))
    return bool(float(stats.stddev[0]) > 4.0 and float(np.std(center)) > 3.0 and float(np.mean(gray <= 5)) < 0.98)


def _open_stage(app: Any, path: Path) -> Any:
    import omni.usd

    context = omni.usd.get_context()
    if not context.open_stage(str(path)):
        raise RuntimeError(f"failed to open final USD stage: {path}")
    for _ in range(900):
        app.update()
        stage = context.get_stage()
        loading = context.get_stage_loading_status()
        pending = int(loading[2]) if len(loading) >= 3 else 0
        if pending == 0 and stage is not None and stage.GetPseudoRoot().IsValid():
            for _ in range(24):
                app.update()
            return stage
    raise TimeoutError(f"timed out opening final USD stage: {path}")


def _load_job(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], Path, Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    manifest_path = args.job_manifest.resolve()
    raw = _read(manifest_path)
    if str(dict(raw.get("physical_execution") or {}).get("controller")) == "deterministic_velocity_limited_position_pd_v2_not_learned":
        from scripts.amend_t32_phase0_physical_arrival_gate_manifest import validate
    else:
        from scripts.build_t32_rivermark_layout_live_target_guard_manifest import validate
    manifest = validate(manifest_path)
    jobs = [dict(row) for row in list(manifest.get("jobs") or []) if str(row.get("job_id")) == str(args.job_id)]
    if len(jobs) != 1:
        raise ValueError(f"expected exactly one manifest job {args.job_id!r}, found {len(jobs)}")
    job = jobs[0]
    physical = dict(manifest.get("physical_execution") or {})
    physical_outputs = dict(physical.get("output_dirs") or {})
    expected_input_dir = Path(str(physical_outputs.get(str(job["job_id"])) or job["output_dir"])).resolve()
    input_dir = args.input_dir.resolve() if args.input_dir else expected_input_dir
    if input_dir != expected_input_dir:
        raise ValueError("trace replay input directory differs from the physical evidence overlay")
    replay_outputs = dict(dict(manifest.get("physical_execution") or {}).get("replay_output_dirs") or {})
    expected_output_dir = Path(str(replay_outputs[str(job["job_id"])] )).resolve()
    output_dir = args.output_dir.resolve() if args.output_dir else expected_output_dir
    if output_dir != expected_output_dir:
        raise ValueError("trace replay output directory differs from the replay overlay")
    static_path = Path(str(job["output_dir"])).resolve() / "target_live_guard_result.json"
    execution_path = input_dir / "physical_live_flight_execution_result.json"
    if not static_path.is_file() or not execution_path.is_file():
        raise FileNotFoundError("trace replay requires passing static and physical-execution artifacts")
    static, execution = _read(static_path), _read(execution_path)
    physical_evidence_manifest = dict(physical.get("physical_evidence_manifest") or {})
    execution_manifest = dict(execution.get("job_manifest") or {})
    if physical_evidence_manifest and (
        execution_manifest.get("path") != physical_evidence_manifest.get("path")
        or execution_manifest.get("sha256") != physical_evidence_manifest.get("sha256")
    ):
        raise ValueError("physical execution result is not bound to the replay overlay's evidence manifest")
    static_contract_sha = str(manifest.get("static_contract_sha256") or "")
    if str(static.get("gate_status")) != "pass_final_stage_target_geometry_render_guard_contact_pending":
        raise ValueError("trace replay requires a passing static guard")
    if not static_contract_sha or str(static.get("static_contract_sha256") or "") != static_contract_sha:
        raise ValueError("static guard is stale relative to the static geometry/render contract")
    if (
        str(execution.get("schema")) != EXECUTION_SCHEMA
        or str(execution.get("gate_status")) != "pass_phase1_physical_execution_guard_video_pending"
        or execution.get("physical_execution_guard_passed") is not True
        or str(execution.get("static_contract_sha256") or "") != static_contract_sha
    ):
        raise ValueError("physical execution is absent, failed, or stale relative to the static contract")
    trace_binding = dict(execution.get("trace") or {})
    trace_path = Path(str(trace_binding.get("path") or "")).resolve()
    if not trace_path.is_file() or str(trace_binding.get("sha256") or "") != _sha256(trace_path):
        raise ValueError("physical execution trace is absent or stale")
    trace = _read(trace_path)
    if str(trace.get("schema")) != TRACE_SCHEMA or str(trace.get("job_id")) != str(job["job_id"]):
        raise ValueError("physical trace schema or job identity is invalid")
    records = list(trace.get("records") or [])
    if not records or int(trace.get("steps_recorded", -1)) != len(records):
        raise ValueError("physical trace has no complete per-step records")
    return manifest, job, input_dir, output_dir, static, execution, trace


def _target_xyz(execution: dict[str, Any]) -> tuple[float, float, float]:
    audit_binding = dict(execution.get("audit_manifest") or {})
    audit_path = Path(str(audit_binding.get("path") or "")).resolve()
    if not audit_path.is_file() or str(audit_binding.get("sha256") or "") != _sha256(audit_path):
        raise ValueError("execution audit-manifest binding is absent or stale")
    audit = _read(audit_path)
    target_id = str(dict(execution.get("representative_route") or {}).get("target_id") or "")
    matches = [dict(row) for row in list(audit.get("targets") or []) if str(row.get("candidate_id")) == target_id]
    if len(matches) != 1:
        raise ValueError("physical representative target is absent from its audit manifest")
    xyz = [float(value) for value in list(matches[0].get("xyz_m") or [])]
    if len(xyz) != 3:
        raise ValueError("audit representative target has invalid coordinates")
    return tuple(xyz)


def _resolve_replay_drone_asset(execution: dict[str, Any]) -> tuple[Path, dict[str, Any], str]:
    executor = dict(execution.get("physical_executor") or {})
    drone_binding = dict(executor.get("asset") or {})
    drone_path = Path(str(drone_binding.get("path") or "")).resolve()
    asset_binding_origin = "physical_execution_result"
    if not drone_path.is_file():
        # The durable CPU finalizer intentionally keeps presentation assets out
        # of the checkpoint. This derives only the fixed CF2X replay asset,
        # never a trace, route, safety value, or task result.
        drone_path = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
        drone_binding = _binding(drone_path) if drone_path.is_file() else {}
        asset_binding_origin = "canonical_replay_asset_for_durable_finalizer_result"
    if not drone_path.is_file():
        raise FileNotFoundError("CF2X replay asset is absent")
    return drone_path, drone_binding, asset_binding_origin


def _render(app: Any, *, manifest: dict[str, Any], job: dict[str, Any], output_dir: Path, execution: dict[str, Any], trace: dict[str, Any], np: Any) -> dict[str, Any]:
    import carb
    import imageio
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    scene_path = Path(str(dict(job["scene_usda"])["path"])).resolve()
    drone_path, drone_binding, asset_binding_origin = _resolve_replay_drone_asset(execution)
    if not scene_path.is_file():
        raise FileNotFoundError("final USD binding is absent")
    contract = dict(manifest.get("physical_execution") or {}).get("video") or {}
    width, height = int(contract.get("width", 0)), int(contract.get("height", 0))
    frame_count = int(contract.get("frame_count", 0))
    fps = int(contract.get("fps", 0))
    warmup = int(contract.get("warmup_frames", 0))
    subframes = int(contract.get("rt_subframes", 0))
    if min(width, height, frame_count, fps, warmup, subframes) < 1:
        raise ValueError("manifest trace-replay video contract is invalid")
    records = [dict(row) for row in list(trace["records"])]
    selected = sorted({round(index * (len(records) - 1) / max(1, frame_count - 1)) for index in range(max(3, min(frame_count, len(records))))})
    stage = _open_stage(app, scene_path)
    replay = UsdGeom.Xform.Define(stage, "/World/Phase1TraceReplay/MeasuredCF2X")
    replay.GetPrim().GetReferences().AddReference(str(drone_path))
    replay.ClearXformOpOrder()
    translate = replay.AddTranslateOp()
    target = _target_xyz(execution)
    marker = UsdGeom.Sphere.Define(stage, "/World/Phase1TraceReplay/RepresentativeTarget")
    marker.CreateRadiusAttr(0.35)
    target_xform = UsdGeom.Xformable(marker.GetPrim())
    target_xform.ClearXformOpOrder()
    target_xform.AddTranslateOp().Set(Gf.Vec3d(*target))
    UsdGeom.Gprim(marker.GetPrim()).CreateDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.1, 0.08)])
    camera_path = "/World/Phase1TraceReplay/Camera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateFocalLengthAttr(14.0)
    camera.CreateHorizontalApertureAttr(28.0)
    camera.CreateVerticalApertureAttr(18.0)
    eye = (68.0, -82.0, 58.0)
    camera_xform = UsdGeom.Xformable(camera.GetPrim())
    camera_xform.ClearXformOpOrder()
    camera_xform.AddTranslateOp().Set(Gf.Vec3d(*eye))
    quat = _look_at_quat(eye, (0.0, 0.0, 8.0), np)
    camera_xform.AddOrientOp().Set(Gf.Quatf(quat[0], Gf.Vec3f(quat[1], quat[2], quat[3])))
    carb.settings.get_settings().set("/omni/replicator/captureOnPlay", False)
    carb.settings.get_settings().set("rtx/post/dlss/execMode", 2)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(camera_path, (width, height))
    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    annotator.attach(product)
    video_path = output_dir / "physical_route_trace_replay.mp4"
    frame_dir = output_dir / "physical_trace_replay_keyframes"
    frame_dir.mkdir(parents=True, exist_ok=True)
    # The result binds only this render's three keyframes. Remove prior replay
    # frames so a rerun cannot leave visually plausible but stale evidence.
    for stale_frame in frame_dir.glob("trace_*.png"):
        stale_frame.unlink()
    progress_path = output_dir / "physical_trace_replay_progress.json"
    _write(progress_path, {"schema": "md_qd_swarm_t32_rivermark_trace_replay_progress_v1", "created_utc": _utc_now(), "job_id": job["job_id"], "status": "render_initializing", "requested_frame_count": len(selected)})
    frames_written = 0
    nonblank: list[bool] = []
    keyframes: list[dict[str, Any]] = []
    writer = imageio.get_writer(str(video_path), fps=fps, codec="libx264", quality=8, macro_block_size=16)
    try:
        rep.orchestrator.preview()
        _write(progress_path, {"schema": "md_qd_swarm_t32_rivermark_trace_replay_progress_v1", "updated_utc": _utc_now(), "job_id": job["job_id"], "status": "render_warmup", "requested_frame_count": len(selected)})
        for _ in range(warmup):
            rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
            app.update()
        key_indices = {selected[0], selected[len(selected) // 2], selected[-1]}
        for frame_number, source_index in enumerate(selected, start=1):
            xyz = [float(value) for value in list(records[source_index]["root_pos_w"])]
            translate.Set(Gf.Vec3d(*xyz))
            _write(progress_path, {"schema": "md_qd_swarm_t32_rivermark_trace_replay_progress_v1", "updated_utc": _utc_now(), "job_id": job["job_id"], "status": "rendering_frame", "frame_number": frame_number, "source_trace_index": source_index, "requested_frame_count": len(selected)})
            rep.orchestrator.step(rt_subframes=subframes, delta_time=0.0, pause_timeline=False)
            app.update()
            frame = annotator.get_data()
            if frame is None or not hasattr(frame, "shape") or not frame.size:
                raise RuntimeError(f"Replicator returned an empty frame at trace index {source_index}")
            image = np.asarray(frame)
            if image.ndim == 3 and image.shape[-1] == 4:
                image = image[..., :3]
            if image.dtype != np.uint8:
                maximum = float(np.nanmax(image)) if image.size else 0.0
                image = np.clip(image * 255.0 if maximum <= 1.5 else image, 0, 255).astype(np.uint8)
            writer.append_data(image.copy())
            frames_written += 1
            nonblank.append(_image_nonblank(image, np))
            if source_index in key_indices:
                keyframe_path = frame_dir / f"trace_{source_index:06d}.png"
                imageio.imwrite(keyframe_path, image)
                keyframes.append(_binding(keyframe_path))
        _write(progress_path, {"schema": "md_qd_swarm_t32_rivermark_trace_replay_progress_v1", "updated_utc": _utc_now(), "job_id": job["job_id"], "status": "render_complete", "frames_written": frames_written, "nonblank_frame_count": int(sum(nonblank))})
    finally:
        writer.close()
        try:
            annotator.detach(product)
        except Exception:
            pass
        try:
            rep.orchestrator.stop()
        except Exception:
            pass
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise RuntimeError("trace replay did not produce an MP4")
    result = {
        "kind": "fresh_process_replay_from_per_step_measured_physical_root_states",
        "video": _binding(video_path),
        "frames_written": int(frames_written),
        "requested_frame_count": len(selected),
        "nonblank_frame_count": int(sum(nonblank)),
        "all_rendered_frames_nonblank": bool(nonblank and all(nonblank)),
        "keyframes": keyframes,
        "progress": _binding(progress_path),
        "drone_asset": drone_binding,
        "drone_asset_binding_origin": asset_binding_origin,
        "claim_boundary": "Replay visuals use only recorded physical root states; they are not actor-on policy footage or a substitute for the contact/clearance trace.",
    }
    return result


def _run(app: Any, args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    manifest, job, input_dir, output_dir, static, execution, trace = _load_job(args)
    video = _render(app, manifest=manifest, job=job, output_dir=output_dir, execution=execution, trace=trace, np=np)
    checks = dict(execution.get("checks") or {})
    expected_frame_count = int(dict(manifest["physical_execution"]["video"])["frame_count"])
    checks.update({
        "physical_trace_video_nonblank": bool(
            video["all_rendered_frames_nonblank"]
            and int(video["frames_written"]) == expected_frame_count
            and int(video["requested_frame_count"]) == expected_frame_count
            and int(video["nonblank_frame_count"]) == expected_frame_count
        ),
        "physical_video_has_three_keyframes": len(list(video.get("keyframes") or [])) == 3,
    })
    passed = bool(execution.get("physical_execution_guard_passed")) and bool(checks) and all(bool(value) for value in checks.values())
    return {
        "schema": RESULT_SCHEMA,
        "created_utc": _utc_now(),
        "gate_status": "pass_phase1_physical_layout_flight_guard" if passed else "fail_phase1_physical_layout_flight_guard",
        "job_manifest": _binding(args.job_manifest.resolve()),
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "job_id": str(job["job_id"]),
        "layout_id": str(job["layout_id"]),
        "layout_split_role": str(job["layout_split_role"]),
        "geometry_owner": str(job["geometry_owner"]),
        "base_seed": int(dict(job["target"])["base_seed"]),
        "static_contract_sha256": str(manifest["static_contract_sha256"]),
        "final_scene_usda": dict(execution["final_scene_usda"]),
        "static_guard_result": _binding(Path(str(job["output_dir"])).resolve() / "target_live_guard_result.json"),
        "physical_execution_result": _binding(input_dir / "physical_live_flight_execution_result.json"),
        "input_artifact_dir": str(input_dir),
        "replay_output_dir": str(output_dir),
        "final_stage_bounds_audit": dict(execution["final_stage_bounds_audit"]),
        "audit_manifest": dict(execution["audit_manifest"]),
        "hidden_manifest_evaluator_only": dict(execution["hidden_manifest_evaluator_only"]),
        "representative_route": dict(execution["representative_route"]),
        "physical_executor": dict(execution["physical_executor"]),
        "run_config": {"fresh_process_trace_replay": True, "video": dict(manifest["physical_execution"]["video"])},
        "segments": list(execution.get("segments") or []),
        "observed": dict(execution.get("observed") or {}),
        "trace": dict(execution["trace"]),
        "video": video,
        "checks": checks,
        "physical_execution_guard_passed": bool(execution.get("physical_execution_guard_passed")),
        "physical_contact_trajectory_video_guard_passed": bool(passed),
        "diagnostic_only_scene_feasibility": True,
        "training_or_oracle_permission": False,
        "claim_boundary": "One physical representative-route scene guard only. It validates neither a learned policy nor all 32 live routes, and it grants no C3/C4/C5/formal-QD permission.",
    }


def _ensure_fresh_output_dir(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"trace replay output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def _command_smoke(args: argparse.Namespace) -> dict[str, Any]:
    manifest, job, input_dir, output_dir, _static, execution, _trace = _load_job(args)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"trace replay output directory is not fresh: {output_dir}")
    _drone_path, drone_binding, asset_binding_origin = _resolve_replay_drone_asset(execution)
    return {
        "schema": "md_qd_swarm_t32_rivermark_trace_replay_command_smoke_v1",
        "created_utc": _utc_now(),
        "gate_status": "pass_phase1_trace_replay_command_smoke",
        "runner": str(Path(__file__).resolve()),
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "job_manifest": {
            "path": str(args.job_manifest.resolve()),
            "sha256": _sha256(args.job_manifest.resolve()),
            "payload_sha256": str(manifest["payload_sha256"]),
        },
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "job_id": str(job["job_id"]),
        "input_artifact_dir": str(input_dir),
        "replay_output_dir": str(output_dir),
        "checks": {
            "static_and_execution_artifacts_current": True,
            "static_contract_bound": True,
            "output_dir_fresh": True,
            "replay_output_dir_separate_from_inputs": output_dir != input_dir,
            "replay_drone_asset_available": True,
        },
        "replay_drone_asset": drone_binding,
        "replay_drone_asset_binding_origin": asset_binding_origin,
        "claim_boundary": "Dispatch smoke only; no Isaac render, physical replay, or method evidence is produced.",
    }


def main() -> int:
    args = _parse_args()
    if bool(args.command_only):
        try:
            smoke = _command_smoke(args)
            if args.smoke_output:
                _write(args.smoke_output.resolve(), smoke)
            print(json.dumps({"gate_status": smoke["gate_status"], "output": str(args.smoke_output.resolve()) if args.smoke_output else None, "job_id": smoke["job_id"]}, indent=2))
            return 0
        except Exception as exc:
            print(json.dumps({"gate_status": "fail_phase1_trace_replay_command_smoke", "error": repr(exc)}, indent=2))
            return 2
    output_dir: Path | None = None
    result_path: Path | None = None
    app = None
    result: dict[str, Any]
    try:
        _manifest, _job, _input_dir, output_dir, _static, _execution, _trace = _load_job(args)
        _ensure_fresh_output_dir(output_dir)
        result_path = output_dir / "physical_live_flight_guard_result.json"
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
        result = _run(app, args)
    except Exception as exc:
        result = {"schema": RESULT_SCHEMA, "created_utc": _utc_now(), "gate_status": "fail_phase1_physical_layout_flight_guard", "job_id": str(args.job_id), "error": repr(exc), "traceback": traceback.format_exc(), "physical_contact_trajectory_video_guard_passed": False, "training_or_oracle_permission": False}
    finally:
        # Isaac may terminate process-local Python state during close.  The
        # complete pass or failure artifact must therefore exist before that
        # lifecycle boundary, including a traceback from a post-render error.
        if result_path is not None:
            _write(result_path, result)
        if app is not None:
            app.close()
    print(json.dumps({"job_id": str(args.job_id), "gate_status": result["gate_status"], "output": str(result_path) if result_path else None}, indent=2))
    return 0 if result["gate_status"] == "pass_phase1_physical_layout_flight_guard" else 2


if __name__ == "__main__":
    raise SystemExit(main())
