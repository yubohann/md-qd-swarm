"""Fail-closed C2 scene asset, sensor and A-B-A reset audit."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.contracts.io import read_json_object, require_identifier

C2_SCENE_RESET_SCHEMA_VERSION = "c2-scene-reset-gate-v1"
C2_RESET_FINGERPRINT_SCHEMA = "c2-reset-fingerprint-v1"
PUBLIC_TOPICS = {
    "odometry": "/lidar_slam/odom_<agent_id>",
    "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
    "geometry_cloud": "/quad_<agent_id>/pcl_render_node/cloud",
}
ASSET_KINDS = frozenset({"map_point_cloud", "upstream_scene_launch", "map_parameters"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _relative_path(value: Any, name: str) -> str:
    path = Path(str(value))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a relative path without parent traversal")
    return path.as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pcd_points(path: Path) -> int:
    header = path.read_bytes()[:65536].decode("ascii", errors="ignore")
    match = re.search(r"(?m)^POINTS\s+(\d+)\s*$", header)
    return int(match.group(1)) if match else 0


def _read_reset_witness(root: Path, case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = root / "reports" / "benchmark-qualification" / "c2" / case_id
    summary_path = directory / "case-summary.json"
    witness_path = directory / "reset-fingerprint.json"
    summary = read_json_object(summary_path) if summary_path.is_file() else {}
    witness = read_json_object(witness_path) if witness_path.is_file() else {}
    return summary, witness


def _historical_workspace_mount_exists(root: Path, case_id: str) -> bool:
    inspect_path = (
        root
        / "reports"
        / "benchmark-qualification"
        / "c2"
        / case_id
        / "container-inspect.json"
    )
    if not inspect_path.is_file():
        return False
    try:
        payload = json.loads(inspect_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, list):
        return False
    for container in payload:
        if not isinstance(container, dict):
            continue
        mounts = container.get("Mounts")
        if not isinstance(mounts, list):
            continue
        if any(
            isinstance(mount, dict)
            and mount.get("Destination") == "/workspace"
            and isinstance(mount.get("Source"), str)
            and mount["Source"].replace("\\", "/").endswith("/c2-explorer-docker")
            for mount in mounts
        ):
            return True
    return False


def _audit_scene(root: Path, scene: dict[str, Any]) -> dict[str, Any]:
    scene_id = str(scene.get("scene", ""))
    errors: list[str] = []
    try:
        require_identifier(scene_id, "C2 scene")
    except ValueError as exc:
        errors.append(str(exc))
    assets = scene.get("assets", ())
    if not isinstance(assets, list):
        assets = []
        errors.append("ASSETS_NOT_LIST")
    seen_kinds: set[str] = set()
    asset_rows: list[dict[str, Any]] = []
    for index, raw in enumerate(assets):
        if not isinstance(raw, dict):
            errors.append(f"ASSET_{index}_NOT_OBJECT")
            continue
        try:
            kind = str(raw["kind"])
            checkout_path = _relative_path(raw["checkout_path"], "checkout_path")
            runtime_path = _relative_path(raw["runtime_path"], "runtime_path")
            expected_hash = str(raw["sha256"]).lower()
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"ASSET_{index}_SCHEMA:{type(exc).__name__}")
            continue
        if kind not in ASSET_KINDS:
            errors.append(f"ASSET_{index}_UNKNOWN_KIND")
        if kind in seen_kinds:
            errors.append(f"ASSET_{index}_DUPLICATE_KIND")
        seen_kinds.add(kind)
        if not SHA256_RE.fullmatch(expected_hash):
            errors.append(f"ASSET_{index}_SHA256_INVALID")
        checkout = (
            root / str(raw.get("checkout_root", "external/baselines/c2-explorer")) / checkout_path
        )
        runtime = (
            root / str(raw.get("runtime_root", "external/build/c2-explorer-docker")) / runtime_path
        )
        row: dict[str, Any] = {
            "kind": kind,
            "checkout_path": checkout_path,
            "runtime_path": runtime_path,
            "expected_sha256": expected_hash,
            "checkout_exists": checkout.is_file(),
            "runtime_exists": runtime.is_file(),
            "checkout_sha256": _sha256(checkout) if checkout.is_file() else None,
            "runtime_sha256": _sha256(runtime) if runtime.is_file() else None,
        }
        if not row["checkout_exists"]:
            errors.append(f"{kind}:CHECKOUT_ASSET_MISSING")
        if row["checkout_sha256"] != expected_hash:
            errors.append(f"{kind}:CHECKOUT_HASH_MISMATCH")
        if kind == "map_point_cloud" and row["checkout_exists"] and _pcd_points(checkout) <= 0:
            errors.append("map_point_cloud:POINT_COUNT_MISSING_OR_ZERO")
        asset_rows.append(row)
    missing_kinds = sorted(ASSET_KINDS - seen_kinds)
    errors.extend(f"MISSING_ASSET_KIND:{kind}" for kind in missing_kinds)

    reset_witnesses = scene.get("reset_witnesses", ())
    if not isinstance(reset_witnesses, list) or len(reset_witnesses) != 3:
        errors.append("RESET_SEQUENCE_MUST_HAVE_THREE_RUNS")
        reset_witnesses = []
    expected_labels = ("a", "b", "a2")
    fingerprints: list[str] = []
    witness_rows: list[dict[str, Any]] = []
    expected_positions = {
        f"agent_{index}": list(position)
        for index, position in enumerate(scene.get("initial_positions", ()), 1)
    }
    for index, raw in enumerate(reset_witnesses):
        if not isinstance(raw, dict):
            errors.append(f"RESET_{index}_NOT_OBJECT")
            continue
        label = str(raw.get("label", ""))
        case_id = str(raw.get("case_id", ""))
        if label != expected_labels[index]:
            errors.append(f"RESET_{index}_LABEL_MISMATCH")
        try:
            require_identifier(case_id, "reset case_id")
        except ValueError:
            errors.append(f"RESET_{index}_CASE_ID_INVALID")
            continue
        summary, witness = _read_reset_witness(root, case_id)
        case_errors: list[str] = []
        if not summary:
            case_errors.append("CASE_SUMMARY_MISSING")
        if not witness:
            case_errors.append("RESET_WITNESS_MISSING")
        if not _historical_workspace_mount_exists(root, case_id):
            case_errors.append("HISTORICAL_WORKSPACE_MOUNT_MISSING")
        expected_summary = {
            "case_id": case_id,
            "map": scene_id,
            "agents": int(scene.get("agents", 0)),
            "initial_positions_source": "upstream_scene_launch",
            "probe_mode": "ResetFingerprint",
            "planner_source_modified": False,
            "controller_equations_modified": False,
            "dynamics_equations_modified": False,
            "launch_alive_after_probe": True,
            "oom_killed": False,
            "runtime_artifact": "reset-fingerprint.json",
            "runtime_artifact_exists": True,
            "probe_exit_code": 0,
            "status": "PASS",
        }
        for name, expected in expected_summary.items():
            if summary.get(name) != expected:
                case_errors.append(f"SUMMARY_{name.upper()}_MISMATCH")
        expected_witness = {
            "schema_version": C2_RESET_FINGERPRINT_SCHEMA,
            "case_id": case_id,
            "map": scene_id,
            "agents": int(scene.get("agents", 0)),
            "renderer": "upstream-pcl-cpu-compatibility",
            "initial_positions": expected_positions,
            "public_topics": {
                "odometry": PUBLIC_TOPICS["odometry"],
                "sensor_pose": PUBLIC_TOPICS["sensor_pose"],
            },
            "status": "PASS",
        }
        for name, expected in expected_witness.items():
            if witness.get(name) != expected:
                case_errors.append(f"WITNESS_{name.upper()}_MISMATCH")
        stream_summary = witness.get("stream_summary")
        fingerprint = (
            stream_summary.get("reset_fingerprint")
            if isinstance(stream_summary, dict)
            else None
        )
        if not isinstance(fingerprint, str) or not SHA256_RE.fullmatch(fingerprint):
            case_errors.append("RESET_FINGERPRINT_MISSING")
        else:
            fingerprints.append(fingerprint)
        if (
            not isinstance(stream_summary, dict)
            or stream_summary.get("all_agents_ready") is not True
        ):
            case_errors.append("RESET_STREAM_NOT_READY")
        witness_rows.append(
            {
                "label": label,
                "case_id": case_id,
                "status": "PASS" if not case_errors else "FAIL",
                "errors": sorted(set(case_errors)),
                "fingerprint": fingerprint,
            }
        )
        errors.extend(f"{case_id}:{error}" for error in case_errors)
    if len(fingerprints) == 3 and len(set(fingerprints)) != 1:
        errors.append("RESET_FINGERPRINT_MISMATCH")
    return {
        "scene": scene_id,
        "agents": int(scene.get("agents", 0)),
        "status": "PASS" if not errors else "NOT_READY",
        "errors": sorted(set(errors)),
        "asset_references": len(assets),
        "resolved_assets": sum(
            row["checkout_exists"]
            and row["checkout_sha256"] == row["expected_sha256"]
            for row in asset_rows
        ),
        "runtime_workspace_cached": any(row["runtime_exists"] for row in asset_rows),
        "historical_runtime_asset_evidence_passed": all(
            row["status"] == "PASS" for row in witness_rows
        ),
        "collision_geometry_assets": sum(row["kind"] == "map_point_cloud" for row in asset_rows),
        "asset_rows": asset_rows,
        "reset_witnesses": witness_rows,
        "reset_fingerprint": (
            fingerprints[0]
            if len(fingerprints) == 3 and len(set(fingerprints)) == 1
            else None
        ),
    }


def audit_c2_scene_reset(root: Path, config_path: Path) -> dict[str, Any]:
    root = root.resolve()
    config = read_json_object(config_path)
    errors: list[str] = []
    if config.get("schema_version") != C2_SCENE_RESET_SCHEMA_VERSION:
        errors.append("SCHEMA_VERSION_MISMATCH")
    protocol = None
    try:
        protocol = C2Protocol.load(root / str(config["protocol_path"]))
    except (KeyError, ValueError, FileNotFoundError) as exc:
        errors.append(f"PROTOCOL_LOAD_FAILED:{type(exc).__name__}")
    required_topics = config.get("required_public_topics")
    if required_topics != PUBLIC_TOPICS:
        errors.append("PUBLIC_TOPIC_CONTRACT_MISMATCH")
    observation_path = root / str(config.get("observation_schema_gate_path", ""))
    observation = read_json_object(observation_path) if observation_path.is_file() else {}
    observation_passed = observation.get("status") == "PASS"
    if not observation_passed:
        errors.append("OBSERVATION_SCHEMA_GATE_NOT_PASS")
    if protocol is not None and config.get("upstream_commit") != protocol.upstream_commit:
        errors.append("UPSTREAM_COMMIT_MISMATCH")
    wrapper_path = root / str(config.get("qualification_wrapper_path", ""))
    wrapper_hash = str(config.get("qualification_wrapper_sha256", "")).lower()
    if not wrapper_path.is_file():
        errors.append("QUALIFICATION_WRAPPER_MISSING")
    elif not SHA256_RE.fullmatch(wrapper_hash) or _sha256(wrapper_path) != wrapper_hash:
        errors.append("QUALIFICATION_WRAPPER_HASH_MISMATCH")
    scenes = config.get("scenes", ())
    if not isinstance(scenes, list) or not scenes:
        errors.append("SCENES_EMPTY")
        scenes = []
    scene_names = {str(scene.get("scene")) for scene in scenes if isinstance(scene, dict)}
    protocol_names = (
        {scene for _, scene_rows in protocol.scene_splits for scene in scene_rows}
        if protocol is not None
        else set()
    )
    if scene_names != protocol_names:
        errors.append("SCENE_COVERAGE_MISMATCH")
    protocol_progress = {
        row.scene: row
        for row in protocol.task_progress_cases
    } if protocol is not None else {}
    for scene in scenes:
        if not isinstance(scene, dict):
            continue
        scene_id = str(scene.get("scene", ""))
        expected = protocol_progress.get(scene_id)
        if expected is None:
            errors.append(f"{scene_id}:TASK_PROGRESS_REQUIREMENT_MISSING")
            continue
        configured_positions = tuple(
            tuple(float(value) for value in position)
            for position in scene.get("initial_positions", ())
        )
        if int(scene.get("agents", 0)) != expected.agents:
            errors.append(f"{scene_id}:AGENT_COUNT_MISMATCH")
        if configured_positions != expected.initial_positions:
            errors.append(f"{scene_id}:INITIAL_POSITIONS_MISMATCH")
    scene_rows = [_audit_scene(root, scene) for scene in scenes if isinstance(scene, dict)]
    errors.extend(f"{row['scene']}:{error}" for row in scene_rows for error in row["errors"])
    status = "PASS" if not errors else "NOT_READY"
    return {
        "schema_version": C2_SCENE_RESET_SCHEMA_VERSION,
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": status,
        "observation_schema_gate_passed": observation_passed,
        "scene_validator_passed": status == "PASS",
        "asset_closure_passed": status == "PASS",
        "reset_stable": status == "PASS",
        "errors": sorted(set(errors)),
        "scenes": scene_rows,
        "claim_limit": (
            "Static scene asset and public startup-state audit only. Runtime workspaces may be "
            "cleaned after evidence collection: this audit verifies pinned checkout assets and "
            "historical /workspace container mounts, not a currently cached runtime directory. "
            "The map point cloud is treated as upstream occupancy/collision geometry; this report "
            "does not claim a physics-engine collider count, target validity, overlay safety or "
            "method result."
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit C2 scene assets and A-B-A reset witnesses")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_scene_reset(args.root, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "scene_count": len(report["scenes"])}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
