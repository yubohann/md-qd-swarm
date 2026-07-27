"""Build an honest diagnostic native slice from project-native evidence.

The factory never turns diagnostic N1/N2 inputs into formal admissions.  Its
output is useful for reset/executor development while remaining structurally
incapable of starting a frozen formal job.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from .contracts import MethodSpec, PublicEpisodeSpec
from .experiment_runtime import canonical_sha256, write_json_atomic
from .method.policy_contract import (
    bind_rb_sf_sac_policy_abi,
    default_rb_sf_sac_config,
    policy_abi_payload_sha256,
    rb_sf_sac_policy_abi_payload,
)
from .native_artifacts import (
    ARTIFACT_ASSIGNMENT_SCHEMA,
    BASELINE_POLICY_ABI_SCHEMA,
    CANDIDATE_CONFIG_ARTIFACT_SCHEMA,
    EVALUATOR_PRIVATE_ARTIFACT_KINDS,
    NATIVE_N1_ADMISSION_SCHEMA,
    NATIVE_N2_ADMISSION_SCHEMA,
    PUBLIC_CATALOGUE_ARTIFACT_SCHEMA,
    PUBLIC_EPISODE_ARTIFACT_SCHEMA,
    PUBLIC_METHOD_ARTIFACT_SCHEMA,
    NativeArtifactAssignmentResolver,
)
from .native_evidence import NativeGeometryScan, load_json, parse_native_manifest
from .runtime.local_belief import (
    ONLINE_CANDIDATE_GENERATOR_ID,
    OnlineCandidateConfig,
)

SOURCE_MANIFEST_SCHEMA = "md-qd-swarm.native-artifact-sources"
MapPriorMode = Literal["no-prior", "coarse-prior", "oracle-map"]
_CF2X_DEPENDENCY_PATHS = (Path("configuration") / "cf2x_robot_schema.usd",)

_COMMUNICATION = {
    "full": (2048.0, 0.0, 0.0, 60.0),
    "delayed": (512.0, 250.0, 0.05, 40.0),
    "limited": (64.0, 1000.0, 0.25, 20.0),
}

_MANIFEST_CONDITION_FIELDS = {
    "target_count": "target_count",
    "spatial_pattern": "spatial_pattern",
    "vertical_profile": "vertical_profile",
    "occlusion": "occlusion",
    "cluster_count": "cluster_count",
    "cluster_radius_m": "cluster_radius_m",
    "cluster_fraction": "cluster_fraction",
    "min_target_separation_m": "min_target_separation_m",
    "minimum_obstacle_clearance_m": "obstacle_clearance_m",
    "max_structure_clearance_m": "max_structure_clearance_m",
    "minimum_local_occupancy": "minimum_occupancy_fraction",
}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _robot_asset_dependency_hashes(robot_asset_path: Path) -> dict[str, str]:
    """Freeze the USD layer closure required by the project CF2X asset."""

    dependencies: dict[str, str] = {}
    for relative in _CF2X_DEPENDENCY_PATHS:
        source = robot_asset_path.parent / relative
        if not source.is_file():
            raise FileNotFoundError(
                f"CF2X USD dependency is missing: {relative.as_posix()}"
            )
        dependencies[relative.as_posix()] = _file_sha256(source)
    return dependencies


def _compact_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _inside_expanded_box(
    point: tuple[float, float, float],
    minimum: tuple[float, float, float],
    maximum: tuple[float, float, float],
    margin: float,
) -> bool:
    return all(
        minimum[axis] - margin <= point[axis] <= maximum[axis] + margin
        for axis in range(3)
    )


def _safe_start_poses(scan: NativeGeometryScan, fleet_size: int) -> list[dict[str, Any]]:
    minimum = scan.bounds.minimum
    maximum = scan.bounds.maximum
    z_values = (
        minimum[2] + min(1.0, (maximum[2] - minimum[2]) * 0.25),
        (minimum[2] + maximum[2]) / 2.0,
    )
    fractions = (0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92)
    candidates: list[tuple[float, float, float]] = []
    for z in z_values:
        for fx in fractions:
            for fy in fractions:
                point = (
                    minimum[0] + fx * (maximum[0] - minimum[0]),
                    minimum[1] + fy * (maximum[1] - minimum[1]),
                    z,
                )
                if any(
                    _inside_expanded_box(
                        point,
                        box.minimum,
                        box.maximum,
                        0.75,
                    )
                    for box in scan.protected_boxes
                ):
                    continue
                if any(
                    sum((point[axis] - other[axis]) ** 2 for axis in range(3)) < 9.0
                    for other in candidates
                ):
                    continue
                candidates.append(point)
    if len(candidates) < fleet_size:
        raise ValueError("native scan has insufficient collision-clear deterministic starts")
    return [
        {
            "pose_id": f"native-start-{index:02d}",
            "position_w_m": list(point),
            "heading_deg": 0.0,
            "diagnostic_aabb_screen": "native protected-box AABBs expanded by 0.75 m",
            "native_collision_clearance_verified": False,
        }
        for index, point in enumerate(candidates[:fleet_size])
    ]


def _prior_rows(scan: NativeGeometryScan, mode: MapPriorMode) -> list[dict[str, Any]]:
    if mode == "no-prior":
        return []
    if mode == "oracle-map":
        return [
            {
                "prior_id": f"protected-{index:04d}",
                "minimum_w_m": list(box.minimum),
                "maximum_w_m": list(box.maximum),
                "uncertainty_m": 0.0,
                "source_kind": box.source_kind,
            }
            for index, box in enumerate(scan.protected_boxes)
        ]

    def quantize(value: float) -> float:
        return round(value / 2.0) * 2.0

    return [
        {
            "prior_id": f"coarse-{index:04d}",
            "minimum_w_m": [quantize(value) for value in box.minimum],
            "maximum_w_m": [quantize(value) for value in box.maximum],
            "uncertainty_m": 2.0,
            "source_kind": "coarse-remote-envelope",
        }
        for index, box in enumerate(scan.protected_boxes)
    ]


def _public_episode(
    job: Mapping[str, Any], scenario_public_hash: str, start_poses: list[dict[str, Any]]
) -> PublicEpisodeSpec:
    condition = job.get("condition")
    if not isinstance(condition, Mapping):
        raise ValueError("diagnostic template job condition must be an object")
    communication = str(condition["communication"])
    bandwidth, latency, loss, radio_range = _COMMUNICATION[communication]
    fleet_size = int(condition["fleet_size"])
    return PublicEpisodeSpec(
        scenario_public_hash=scenario_public_hash,
        fleet_size=fleet_size,
        agent_start_pose_ids=tuple(
            str(row["pose_id"]) for row in start_poses[:fleet_size]
        ),
        recognition_range_m=float(condition["recognition_range_m"]),
        camera_pitch_deg=float(condition["camera_pitch_deg"]),
        time_budget_s=float(condition["time_budget_s"]),
        communication=communication,
        confirmation_frames=int(condition["confirmation_frames"]),
        camera_horizontal_fov_deg=float(condition["camera_horizontal_fov_deg"]),
        camera_vertical_fov_deg=float(condition["camera_vertical_fov_deg"]),
        fleet_profile="homogeneous-cf2x",
        communication_bandwidth_kbps=bandwidth,
        communication_latency_ms=latency,
        communication_packet_loss_rate=loss,
        communication_range_m=radio_range,
        controller_version="controller-1",
        guard_version="guard-1",
        energy_budget_j=fleet_size * float(condition["time_budget_s"]) * 25.0,
        visibility_profile=str(condition.get("visibility_profile", "clear")),
        minimum_rgb_contrast=float(condition.get("minimum_rgb_contrast", 0.05)),
    )


def _method_payloads(
    job: Mapping[str, Any], episode: PublicEpisodeSpec
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    method_id = str(job["method_id"])
    factor_arm = job.get("factor_arm")
    if factor_arm is None:
        policy = {
            "schema": BASELINE_POLICY_ABI_SCHEMA,
            "algorithm_id": method_id,
            "method": {"method_id": method_id, "factor_arm": None},
            "configuration": {"candidate_selector": method_id},
        }
        policy_digest = _compact_sha256(policy)
        method_row = {
            "episode_public_hash": episode.public_hash,
            "method_id": method_id,
            "factor_arm": None,
            "method_version": "baseline-adapter-v1",
            "candidate_budget": 32,
            "policy_abi_sha256": policy_digest,
        }
        method_hash = canonical_sha256(method_row)
    else:
        unbound = MethodSpec(episode.public_hash, method_id, str(factor_arm))
        method = bind_rb_sf_sac_policy_abi(unbound)
        policy = rb_sf_sac_policy_abi_payload(method, default_rb_sf_sac_config())
        policy_digest = policy_abi_payload_sha256(policy)
        method_row = method.canonical_dict()
        method_hash = method.method_hash

    method_base = {
        "schema": PUBLIC_METHOD_ARTIFACT_SCHEMA,
        "method": method_row,
        "method_hash": method_hash,
    }
    method_artifact = {
        **method_base,
        "artifact_sha256": canonical_sha256(method_base),
    }
    online_candidate_config = OnlineCandidateConfig(
        candidate_count=int(method_row["candidate_budget"]),
        waypoints_per_agent=2,
        endpoint_mode="rolling-frontier",
    )
    candidate_base = {
        "schema": CANDIDATE_CONFIG_ARTIFACT_SCHEMA,
        "method_artifact_sha256": method_artifact["artifact_sha256"],
        "policy_abi_sha256": policy_digest,
        "candidate_budget": int(method_row["candidate_budget"]),
        "generator_id": ONLINE_CANDIDATE_GENERATOR_ID,
        "representation_version": "route-candidate-v2",
        "online_candidate_config": asdict(online_candidate_config),
    }
    candidate = {**candidate_base, "config_sha256": canonical_sha256(candidate_base)}
    return method_artifact, policy, candidate


def _diagnostic_ids(
    evidence_path: Path | None,
    *,
    candidates: tuple[str, ...],
) -> tuple[list[str], str, dict[str, Any]]:
    if evidence_path is None:
        blocker = {
            "schema": "md-qd-swarm.native-admission-blocker.v1",
            "status": "not-computed",
            "formal": False,
        }
        return [], canonical_sha256(blocker), blocker
    payload = load_json(evidence_path)
    ids: list[str] = []
    for path in candidates:
        value: Any = payload
        for key in path.split("."):
            value = value.get(key) if isinstance(value, Mapping) else None
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            ids = list(value)
            break
    return ids, _file_sha256(evidence_path), dict(payload)


def _validate_diagnostic_evidence_binding(
    payload: Mapping[str, Any],
    *,
    label: str,
    scan: NativeGeometryScan,
    manifest: Mapping[str, Any],
    expected_n0_ids: list[str],
    expected_n1_ids: list[str] | None = None,
) -> None:
    """Reject evidence that cannot be attributed to this native task."""

    scan_digests = [
        payload.get(field) for field in ("source_scan_sha256", "scan_sha256")
    ]
    supplied_scan_digests = [value for value in scan_digests if value is not None]
    if not supplied_scan_digests:
        raise ValueError(f"{label} evidence lacks a native scan binding")
    if any(value != scan.scan_sha256 for value in supplied_scan_digests):
        raise ValueError(f"{label} evidence belongs to another native scan")

    manifest_hash = manifest.get("target_manifest_hash")
    for field in ("source_target_manifest_hash", "target_manifest_hash"):
        value = payload.get(field)
        if value is not None and value != manifest_hash:
            raise ValueError(f"{label} evidence belongs to another target manifest")
    scenario_hash = manifest.get("scenario_hash")
    for field in ("source_scenario_hash", "scenario_hash"):
        value = payload.get(field)
        if value is not None and value != scenario_hash:
            raise ValueError(f"{label} evidence belongs to another scenario")
    seed = manifest.get("seed")
    for field in ("source_seed", "seed"):
        value = payload.get(field)
        if value is not None and value != seed:
            raise ValueError(f"{label} evidence belongs to another target seed")

    evidence_n0 = payload.get("n0_ids")
    if not isinstance(evidence_n0, list) or evidence_n0 != expected_n0_ids:
        raise ValueError(f"{label} evidence N0 IDs do not match the native manifest")
    if expected_n1_ids is not None:
        evidence_n1 = payload.get("n1_ids")
        if evidence_n1 is not None and evidence_n1 != expected_n1_ids:
            raise ValueError(f"{label} evidence N1 IDs do not match diagnostic N1")


def _bind_job_to_private_manifest(
    template_job: Mapping[str, Any], manifest: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Make a diagnostic job describe the N0 artifact it actually loads."""

    condition = template_job.get("condition")
    generation = manifest.get("generation")
    if not isinstance(condition, Mapping) or not isinstance(generation, Mapping):
        raise ValueError("diagnostic template and native manifest need generation conditions")
    manifest_values = dict(generation)
    manifest_values["target_count"] = manifest.get("target_count")
    resolved_condition = dict(condition)
    differences: dict[str, dict[str, Any]] = {}
    for condition_field, manifest_field in _MANIFEST_CONDITION_FIELDS.items():
        value = manifest_values.get(manifest_field)
        if value is None:
            raise ValueError(
                f"native manifest lacks diagnostic condition field: {manifest_field}"
            )
        previous = resolved_condition.get(condition_field)
        if previous != value:
            differences[condition_field] = {
                "template": previous,
                "native_manifest": value,
            }
        resolved_condition[condition_field] = value

    resolved = dict(template_job)
    resolved["condition"] = resolved_condition
    manifest_seed = manifest.get("seed")
    if not isinstance(manifest_seed, int) or isinstance(manifest_seed, bool):
        raise ValueError("native manifest lacks a valid diagnostic scenario seed")
    if resolved.get("scenario_seed") != manifest_seed:
        differences["scenario_seed"] = {
            "template": resolved.get("scenario_seed"),
            "native_manifest": manifest_seed,
        }
    resolved["scenario_seed"] = manifest_seed
    return resolved, differences


def build_diagnostic_native_slice(
    *,
    template_job: Mapping[str, Any],
    freeze_sha256: str,
    scene_adapter_path: Path,
    robot_asset_path: Path,
    geometry_scan_path: Path,
    target_manifest_path: Path,
    destination: Path,
    map_prior_mode: MapPriorMode = "coarse-prior",
    n1_evidence_path: Path | None = None,
    n2_evidence_path: Path | None = None,
    online_update_after_receipt: bool = False,
) -> dict[str, Any]:
    """Create one non-formal queue, source manifest and artifact assignment."""
    if destination.exists():
        raise ValueError("diagnostic slice destination already exists")
    if len(freeze_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in freeze_sha256
    ):
        raise ValueError("diagnostic slice requires a frozen SHA-256 identity")
    if not isinstance(online_update_after_receipt, bool):
        raise ValueError("diagnostic online-update flag must be boolean")

    adapter = load_json(scene_adapter_path)
    if robot_asset_path.suffix.lower() != ".usd" or not robot_asset_path.is_file():
        raise ValueError("diagnostic slice requires one local CF2X USD artifact")
    robot_dependency_sha256 = _robot_asset_dependency_hashes(robot_asset_path)
    scan_payload = load_json(geometry_scan_path)
    manifest_payload = load_json(target_manifest_path)
    scan = NativeGeometryScan.from_payload(scan_payload)
    targets = parse_native_manifest(scan, manifest_payload)
    if adapter.get("scene_id") != scan.scene_id:
        raise ValueError("scene adapter and native scan scene IDs differ")

    base_job, condition_differences = _bind_job_to_private_manifest(
        template_job, manifest_payload
    )
    source_template_job_id = str(base_job.pop("job_id", ""))
    base_job.update(
        {
            "analysis_blocks": ["diagnostic-native-static-reset"],
            "split": "train",
            "episode_index": 1,
            "load_checkpoint": False,
            "checkpoint_source": "fresh",
            "online_update_after_receipt": online_update_after_receipt,
            "depends_on_job_ids": [],
            "admission_requirements": [],
            "diagnostic_only": True,
            "source_template_job_id": source_template_job_id,
            "diagnostic_manifest_condition_differences": condition_differences,
        }
    )
    base_job.pop("execution_artifacts", None)
    base_job.pop("artifact_assignment_sha256", None)
    base_job["job_id"] = "diagnostic-" + canonical_sha256(base_job)[:20]

    start_poses = _safe_start_poses(scan, int(base_job["condition"]["fleet_size"]))
    catalogue_base = {
        "schema": PUBLIC_CATALOGUE_ARTIFACT_SCHEMA,
        "scene_id": scan.scene_id,
        "scene_content_sha256": scan.scene_content_sha256,
        "scan_sha256": scan.scan_sha256,
        "map_prior_mode": map_prior_mode,
        "flight_bounds_w_m": {
            "minimum": list(scan.bounds.minimum),
            "maximum": list(scan.bounds.maximum),
        },
        "start_poses": start_poses,
        "prior_structures": _prior_rows(scan, map_prior_mode),
        "target_information_included": False,
    }
    catalogue = {
        **catalogue_base,
        "catalogue_sha256": canonical_sha256(catalogue_base),
    }
    episode = _public_episode(base_job, catalogue["catalogue_sha256"], start_poses)
    method, policy, candidate = _method_payloads(base_job, episode)

    n0_ids = sorted(target.target_id for target in targets)
    n1_ids, n1_source_sha, n1_source = _diagnostic_ids(
        n1_evidence_path,
        candidates=("n1.n1_ids", "rendered_n1_ids_at_fine", "n1_ids"),
    )
    if n1_evidence_path is not None:
        _validate_diagnostic_evidence_binding(
            n1_source,
            label="diagnostic N1",
            scan=scan,
            manifest=manifest_payload,
            expected_n0_ids=n0_ids,
        )
    if not set(n1_ids).issubset(n0_ids):
        raise ValueError("diagnostic N1 evidence contains IDs outside the native manifest")
    n1_base = {
        "schema": NATIVE_N1_ADMISSION_SCHEMA,
        "admission_kind": "n1",
        "admission_key": "diagnostic:n1",
        "formal": False,
        "admitted": False,
        "scan_sha256": scan.scan_sha256,
        "target_manifest_hash": str(manifest_payload["target_manifest_hash"]),
        "episode_public_hash": episode.public_hash,
        "source_evidence_sha256": n1_source_sha,
        "source_evidence": n1_source,
        "n0_ids": n0_ids,
        "n1_ids": sorted(n1_ids),
    }
    n1 = {**n1_base, "admission_sha256": canonical_sha256(n1_base)}

    n2_ids, n2_source_sha, n2_source = _diagnostic_ids(
        n2_evidence_path,
        candidates=("reachable_ids", "n2_ids"),
    )
    if n2_evidence_path is not None:
        _validate_diagnostic_evidence_binding(
            n2_source,
            label="diagnostic N2",
            scan=scan,
            manifest=manifest_payload,
            expected_n0_ids=n0_ids,
            expected_n1_ids=sorted(n1_ids),
        )
    if not set(n2_ids).issubset(n1_ids):
        raise ValueError("diagnostic N2 evidence contains IDs outside diagnostic N1")
    n2_base = {
        "schema": NATIVE_N2_ADMISSION_SCHEMA,
        "admission_kind": "n2",
        "admission_key": "diagnostic:n2",
        "formal": False,
        "admitted": False,
        "scan_sha256": scan.scan_sha256,
        "target_manifest_hash": str(manifest_payload["target_manifest_hash"]),
        "episode_public_hash": episode.public_hash,
        "source_evidence_sha256": n2_source_sha,
        "source_evidence": n2_source,
        "n1_admission_sha256": n1["admission_sha256"],
        "n0_ids": n0_ids,
        "n1_ids": sorted(n1_ids),
        "reachable_ids": sorted(n2_ids),
        "unresolved_ids": sorted(set(n1_ids) - set(n2_ids)),
    }
    n2 = {**n2_base, "admission_sha256": canonical_sha256(n2_base)}

    rows: dict[str, tuple[str, dict[str, Any] | None, Path | None]] = {
        "scene_adapter": (str(adapter["schema"]), None, scene_adapter_path),
        "robot_asset": ("model/vnd.usd", None, robot_asset_path),
        "geometry_scan": (str(scan_payload["schema"]), None, geometry_scan_path),
        "private_target_manifest": (
            str(manifest_payload["schema"]),
            None,
            target_manifest_path,
        ),
        "public_catalogue": (str(catalogue["schema"]), catalogue, None),
        "episode_spec": (
            PUBLIC_EPISODE_ARTIFACT_SCHEMA,
            {
                "schema": PUBLIC_EPISODE_ARTIFACT_SCHEMA,
                "episode": asdict(episode),
                "episode_public_hash": episode.public_hash,
            },
            None,
        ),
        "method_spec": (PUBLIC_METHOD_ARTIFACT_SCHEMA, method, None),
        "policy_abi": (str(policy["schema"]), policy, None),
        "candidate_config": (CANDIDATE_CONFIG_ARTIFACT_SCHEMA, candidate, None),
        "n1_admission": (NATIVE_N1_ADMISSION_SCHEMA, n1, None),
        "n2_admission": (NATIVE_N2_ADMISSION_SCHEMA, n2, None),
    }

    source_root = destination / "sources" / str(base_job["job_id"])
    source_rows: list[dict[str, Any]] = []
    for kind, (schema, payload, source) in rows.items():
        output = source_root / (
            "robot_asset.usd" if kind == "robot_asset" else f"{kind}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        if source is not None:
            shutil.copy2(source, output)
            if kind == "robot_asset":
                for relative, expected_sha256 in robot_dependency_sha256.items():
                    dependency_source = source.parent / relative
                    dependency_output = source_root / relative
                    dependency_output.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dependency_source, dependency_output)
                    if _file_sha256(dependency_output) != expected_sha256:
                        raise ValueError("copied CF2X USD dependency digest mismatch")
        else:
            assert payload is not None
            write_json_atomic(output, payload)
        source_rows.append(
            {
                "artifact_kind": kind,
                "public_filename": output.name,
                "sha256": _file_sha256(output),
                "schema": schema,
                "visibility": (
                    "evaluator-private"
                    if kind in EVALUATOR_PRIVATE_ARTIFACT_KINDS
                    else "method-public"
                ),
                "parent_checkpoint_sha256": None,
                "data_manifest_sha256": None,
                "dependency_sha256": (
                    robot_dependency_sha256 if kind == "robot_asset" else None
                ),
                "source_path": str(output.resolve()),
            }
        )

    jobs = [base_job]
    queue_sha256 = canonical_sha256(jobs)
    queue = {
        "schema": "md-qd-swarm.experiment-queue",
        "freeze_sha256": freeze_sha256,
        "queue_sha256": queue_sha256,
        "job_count": 1,
        "split_counts": {"train": 1},
        "jobs": jobs,
    }
    sources = {
        "schema": SOURCE_MANIFEST_SCHEMA,
        "freeze_sha256": freeze_sha256,
        "queue_sha256": queue_sha256,
        "jobs": {str(base_job["job_id"]): source_rows},
    }
    assignment_base = {
        "schema": ARTIFACT_ASSIGNMENT_SCHEMA,
        "freeze_sha256": freeze_sha256,
        "queue_sha256": queue_sha256,
        "jobs": {str(base_job["job_id"]): source_rows},
    }
    assignment = {
        **assignment_base,
        "assignment_sha256": canonical_sha256(assignment_base),
    }
    NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=freeze_sha256,
        queue_sha256=queue_sha256,
    )
    write_json_atomic(destination / "queue.json", queue)
    write_json_atomic(destination / "sources.json", sources)
    write_json_atomic(destination / "assignment.json", assignment)
    write_json_atomic(
        destination / "admissions.json",
        {"schema": "md-qd-swarm.admissions", "admissions": {}},
    )
    return {
        "job_id": base_job["job_id"],
        "queue_sha256": queue_sha256,
        "assignment_sha256": assignment["assignment_sha256"],
        "target_count": len(targets),
        "n1_count": len(n1_ids),
        "n2_count": len(n2_ids),
        "formal": False,
        "manifest_condition_differences": condition_differences,
        "destination": str(destination),
    }
