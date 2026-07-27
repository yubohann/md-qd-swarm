from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from md_qd_swarm.contracts import MethodSpec, PublicEpisodeSpec
from md_qd_swarm.experiment_runtime import canonical_sha256
from md_qd_swarm.method.policy_contract import (
    bind_rb_sf_sac_policy_abi,
    default_rb_sf_sac_config,
    policy_abi_payload_sha256,
    rb_sf_sac_policy_abi_payload,
)
from md_qd_swarm.native_artifacts import (
    BASELINE_POLICY_ABI_SCHEMA,
    CANDIDATE_CONFIG_ARTIFACT_SCHEMA,
    EVALUATOR_PRIVATE_ARTIFACT_KINDS,
    NATIVE_N1_ADMISSION_SCHEMA,
    NATIVE_N2_ADMISSION_SCHEMA,
    PUBLIC_CATALOGUE_ARTIFACT_SCHEMA,
    PUBLIC_EPISODE_ARTIFACT_SCHEMA,
    PUBLIC_METHOD_ARTIFACT_SCHEMA,
    REQUIRED_NATIVE_ARTIFACT_KINDS,
    native_input_directory,
)
from md_qd_swarm.runtime.local_belief import OnlineCandidateConfig

_SCENARIO_FIELDS = {
    "target_count",
    "spatial_pattern",
    "vertical_profile",
    "occlusion",
    "cluster_count",
    "cluster_radius_m",
    "cluster_fraction",
    "min_target_separation_m",
    "minimum_obstacle_clearance_m",
    "max_structure_clearance_m",
    "minimum_local_occupancy",
}


def _episode(job: dict) -> PublicEpisodeSpec:
    condition = job.get("condition", {})
    fleet_size = int(condition.get("fleet_size", 2))
    communication = str(condition.get("communication", "delayed"))
    communication_defaults = {
        "full": (2048.0, 0.0, 0.0, 60.0),
        "delayed": (512.0, 250.0, 0.05, 40.0),
        "limited": (64.0, 1000.0, 0.25, 20.0),
    }[communication]
    return PublicEpisodeSpec(
        scenario_public_hash="2" * 64,
        fleet_size=fleet_size,
        agent_start_pose_ids=tuple(f"start-{index}" for index in range(fleet_size)),
        recognition_range_m=float(condition.get("recognition_range_m", 10.0)),
        camera_pitch_deg=float(condition.get("camera_pitch_deg", 15.0)),
        time_budget_s=float(condition.get("time_budget_s", 300.0)),
        communication=communication,
        confirmation_frames=int(condition.get("confirmation_frames", 3)),
        camera_horizontal_fov_deg=float(condition.get("camera_horizontal_fov_deg", 60.0)),
        camera_vertical_fov_deg=float(condition.get("camera_vertical_fov_deg", 45.0)),
        fleet_profile="homogeneous-cf2x",
        communication_bandwidth_kbps=communication_defaults[0],
        communication_latency_ms=communication_defaults[1],
        communication_packet_loss_rate=communication_defaults[2],
        communication_range_m=communication_defaults[3],
        controller_version="controller-1",
        guard_version="guard-1",
        energy_budget_j=fleet_size * float(condition.get("time_budget_s", 300.0)) * 25.0,
        visibility_profile=str(condition.get("visibility_profile", "smoke")),
        minimum_rgb_contrast=0.1,
    )


def _payloads(job: dict) -> dict[str, tuple[str, bytes]]:
    episode = _episode(job)
    factor_arm = job.get("factor_arm")
    if factor_arm is None:
        policy = {
            "schema": BASELINE_POLICY_ABI_SCHEMA,
            "algorithm_id": str(job["method_id"]),
            "method": {"method_id": str(job["method_id"]), "factor_arm": None},
            "configuration": {"deterministic_test_fixture": True},
        }
        policy_digest = policy_abi_payload_sha256(policy)
        method_row = {
            "episode_public_hash": episode.public_hash,
            "method_id": str(job["method_id"]),
            "factor_arm": None,
            "method_version": "baseline-test-v1",
            "candidate_budget": 32,
            "policy_abi_sha256": policy_digest,
        }
        method_hash = canonical_sha256(method_row)
    else:
        unbound = MethodSpec(
            episode.public_hash,
            str(job["method_id"]),
            str(factor_arm),
        )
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
    catalogue_base = {
        "schema": PUBLIC_CATALOGUE_ARTIFACT_SCHEMA,
        "scene_id": "test-citylite",
        "scene_content_sha256": "a" * 64,
        "map_prior_mode": "oracle-map",
        "start_pose_ids": list(episode.agent_start_pose_ids),
    }
    catalogue = {
        **catalogue_base,
        "catalogue_sha256": canonical_sha256(catalogue_base),
    }
    online_candidate_config = OnlineCandidateConfig(
        candidate_count=int(method_row["candidate_budget"]),
        waypoints_per_agent=1,
    )
    candidate_base = {
        "schema": CANDIDATE_CONFIG_ARTIFACT_SCHEMA,
        "method_artifact_sha256": method_artifact["artifact_sha256"],
        "policy_abi_sha256": policy_digest,
        "candidate_budget": int(method_row["candidate_budget"]),
        "generator_id": "test-joint-route-generator",
        "representation_version": "route-candidate-v2",
        "online_candidate_config": asdict(online_candidate_config),
    }
    candidate = {**candidate_base, "config_sha256": canonical_sha256(candidate_base)}

    target_ids = ["target-0000"]
    manifest = {
        "schema": "md-qd-swarm.native-private-target-manifest.v1",
        "scene_id": "test-citylite",
        "scene_content_sha256": "a" * 64,
        "scan_sha256": "b" * 64,
        "target_manifest_hash": "c" * 64,
        "private": True,
        "formal": False,
        "targets": [{"target_id": target_ids[0]}],
    }

    requirements = job.get("admission_requirements", [])
    n1_required = next((value for value in requirements if value.startswith("n1:")), None)
    n1_base = {
        "schema": NATIVE_N1_ADMISSION_SCHEMA,
        "admission_kind": "n1",
        "admission_key": n1_required or "diagnostic:n1",
        "formal": n1_required is not None,
        "admitted": n1_required is not None,
        "scan_sha256": "b" * 64,
        "target_manifest_hash": "c" * 64,
        "episode_public_hash": episode.public_hash,
        "source_evidence_sha256": "d" * 64,
        "n0_ids": target_ids,
        "n1_ids": target_ids,
    }
    n1 = {**n1_base, "admission_sha256": canonical_sha256(n1_base)}
    n2_required = next((value for value in requirements if value.startswith("n2:")), None)
    n2_base = {
        "schema": NATIVE_N2_ADMISSION_SCHEMA,
        "admission_kind": "n2",
        "admission_key": n2_required or "diagnostic:n2",
        "formal": n2_required is not None,
        "admitted": n2_required is not None,
        "scan_sha256": "b" * 64,
        "target_manifest_hash": "c" * 64,
        "episode_public_hash": episode.public_hash,
        "source_evidence_sha256": "e" * 64,
        "n1_admission_sha256": n1["admission_sha256"],
        "n0_ids": target_ids,
        "n1_ids": target_ids,
        "reachable_ids": target_ids,
        "unresolved_ids": [],
    }
    n2 = {**n2_base, "admission_sha256": canonical_sha256(n2_base)}

    objects = {
        "scene_adapter": {
            "schema": "md-qd-swarm.project-citylite-adapter.v1",
            "scene_id": "test-citylite",
        },
        "geometry_scan": {
            "schema": "md-qd-swarm.native-geometry-scan.v1",
            "scene_id": "test-citylite",
            "scene_content_sha256": "a" * 64,
            "scan_sha256": "b" * 64,
        },
        "private_target_manifest": manifest,
        "public_catalogue": catalogue,
        "episode_spec": {
            "schema": PUBLIC_EPISODE_ARTIFACT_SCHEMA,
            "episode": asdict(episode),
            "episode_public_hash": episode.public_hash,
        },
        "method_spec": method_artifact,
        "policy_abi": policy,
        "candidate_config": candidate,
        "n1_admission": n1,
        "n2_admission": n2,
    }
    rows: dict[str, tuple[str, bytes]] = {}
    for kind, body in objects.items():
        schema = str(body["schema"])
        rows[kind] = (
            schema,
            (json.dumps(body, sort_keys=True, separators=(",", ":")) + "\n").encode(),
        )
    rows["checkpoint"] = (
        "application/x-pytorch",
        f"test-checkpoint:{job['job_id']}\n".encode(),
    )
    rows["robot_asset"] = (
        "model/vnd.usd",
        f"test-cf2x-usd:{job['job_id']}\n".encode(),
    )
    return rows


def _payload(job: dict, kind: str) -> tuple[str, bytes]:
    return _payloads(job)[kind]


def _robot_asset_dependencies(job: dict) -> dict[str, bytes]:
    return {
        "configuration/cf2x_robot_schema.usd": (
            f"test-cf2x-schema:{job['job_id']}\n".encode()
        )
    }


def attach_execution_artifacts(job: dict) -> dict:
    resolved = dict(job)
    kinds = sorted(REQUIRED_NATIVE_ARTIFACT_KINDS)
    if bool(job.get("load_checkpoint")):
        kinds.append("checkpoint")
    rows = []
    for kind in kinds:
        schema, payload = _payload(job, kind)
        rows.append(
            {
                "artifact_kind": kind,
                "public_filename": (
                    "checkpoint.pt"
                    if kind == "checkpoint"
                    else "robot_asset.usd"
                    if kind == "robot_asset"
                    else f"{kind}.json"
                ),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "schema": schema,
                "visibility": (
                    "evaluator-private"
                    if kind in EVALUATOR_PRIVATE_ARTIFACT_KINDS
                    else "method-public"
                ),
                "parent_checkpoint_sha256": None,
                "data_manifest_sha256": "d" * 64 if kind == "checkpoint" else None,
                "dependency_sha256": (
                    {
                        relative: hashlib.sha256(payload).hexdigest()
                        for relative, payload in _robot_asset_dependencies(job).items()
                    }
                    if kind == "robot_asset"
                    else None
                ),
            }
        )
    resolved["execution_artifacts"] = rows
    return resolved


def materialize_execution_artifacts(request_path: Path, job: dict) -> None:
    root = native_input_directory(request_path, str(job["job_id"]))
    root.mkdir(parents=True, exist_ok=True)
    for row in job["execution_artifacts"]:
        _schema, payload = _payload(job, row["artifact_kind"])
        destination = root / row["public_filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        if row["artifact_kind"] == "robot_asset":
            for relative, dependency in _robot_asset_dependencies(job).items():
                dependency_path = root / relative
                dependency_path.parent.mkdir(parents=True, exist_ok=True)
                dependency_path.write_bytes(dependency)
