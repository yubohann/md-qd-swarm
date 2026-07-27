"""Persistent project-owned Isaac session with fail-closed execution admission.

This module owns the Kit lifetime and native scene reset.  It deliberately does
not convert a successful static reset into a successful search episode: native
CF2X control, camera frames, contact evidence, and N4/N5 confirmation must all
be implemented and validated before :meth:`execute` may return success.
"""

from __future__ import annotations

import hashlib
import math
import random
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

from .native_artifacts import REQUIRED_NATIVE_ARTIFACT_KINDS
from .native_backend import NativeExecutionUnavailable


class _NativeRuntime(Protocol):
    def reset(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]: ...

    def execute(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]: ...

    def close(self) -> None: ...


def _artifact_hashes(
    request: Mapping[str, Any], artifacts: Mapping[str, Path]
) -> dict[str, str]:
    job = request.get("job")
    if not isinstance(job, Mapping):
        raise ValueError("native request lacks job artifact references")
    rows = job.get("execution_artifacts")
    if not isinstance(rows, list):
        raise ValueError("native request lacks execution artifacts")
    expected = {
        str(row["artifact_kind"]): str(row["sha256"])
        for row in rows
        if isinstance(row, Mapping)
        and isinstance(row.get("artifact_kind"), str)
        and isinstance(row.get("sha256"), str)
    }
    if set(expected) != set(artifacts):
        raise ValueError("verified native artifact set changed before session use")
    observed: dict[str, str] = {}
    for kind, path in artifacts.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected[kind]:
            raise ValueError(f"native artifact changed after verification: {kind}")
        observed[kind] = digest
    return dict(sorted(observed.items()))


def _require_complete_communication_window(
    execution_evidence: Mapping[str, Any],
) -> tuple[int, int, tuple[tuple[tuple[float, ...], ...], ...]]:
    """Return the measured post-route transfer window or fail with native evidence."""

    route_completed_step = execution_evidence.get("route_completed_step")
    communication_hold_steps = execution_evidence.get("communication_hold_steps")
    if (
        not isinstance(route_completed_step, int)
        or isinstance(route_completed_step, bool)
        or route_completed_step < 0
        or not bool(execution_evidence.get("route_completed"))
    ):
        raise NativeExecutionUnavailable(
            "native route did not complete before the communication transfer window",
            execution_evidence=execution_evidence,
        )
    if (
        not isinstance(communication_hold_steps, int)
        or isinstance(communication_hold_steps, bool)
        or communication_hold_steps < 1
    ):
        raise NativeExecutionUnavailable(
            "native execution did not allocate a positive communication transfer window",
            execution_evidence=execution_evidence,
        )
    if not bool(execution_evidence.get("communication_hold_completed")):
        raise NativeExecutionUnavailable(
            "native communication transfer hold did not complete within the action budget",
            execution_evidence=execution_evidence,
        )
    applied_positions = execution_evidence.get("applied_agent_positions_w_m")
    if not isinstance(applied_positions, list) or not applied_positions:
        raise NativeExecutionUnavailable(
            "native communication transfer window lacks applied position evidence",
            execution_evidence=execution_evidence,
        )
    window = tuple(
        tuple(
            tuple(float(value) for value in position)
            for position in route[
                route_completed_step : route_completed_step + communication_hold_steps
            ]
        )
        for route in applied_positions
        if isinstance(route, list)
    )
    if len(window) != len(applied_positions) or any(
        len(route) != communication_hold_steps for route in window
    ):
        raise NativeExecutionUnavailable(
            "native communication transfer window is missing applied position samples",
            execution_evidence=execution_evidence,
        )
    return route_completed_step, communication_hold_steps, window


def _public_route_feature_evidence(
    candidates: Sequence[Any], features: Sequence[Any]
) -> dict[str, Any]:
    """Bind target-free policy sidecars to the exact ordered candidate pool."""

    candidate_digests = tuple(candidate.digest() for candidate in candidates)
    feature_digests = tuple(str(feature.candidate_sha256) for feature in features)
    if not candidate_digests or candidate_digests != feature_digests:
        raise ValueError("public route feature evidence is not aligned with candidates")
    rows = [asdict(feature) for feature in features]
    return {
        "schema": "md-qd-swarm.public-route-feature-evidence.v1",
        "private_target_information_used": False,
        "feature_count": len(rows),
        "all_geometry_available": all(
            bool(feature.geometry_available) for feature in features
        ),
        "candidate_digest_alignment_verified": True,
        "features": rows,
    }


class _PersistentIsaacRuntime:
    """One Kit process with a fresh simulation context for every job."""

    def __init__(self) -> None:
        from .citylite_adapter import activate_local_isaaclab_source

        activate_local_isaaclab_source()
        from isaaclab.app import AppLauncher

        self._app = AppLauncher({"headless": True, "enable_cameras": True}).app
        self._sim: Any | None = None
        self._swarm: Any | None = None
        self._targets: tuple[Any, ...] = ()
        self._episode: dict[str, Any] | None = None
        self._catalogue: dict[str, Any] | None = None
        self._active_job_id: str | None = None
        self._reset_generation = 0

    def _clear_simulation(self) -> None:
        self._active_job_id = None
        self._swarm = None
        self._targets = ()
        self._episode = None
        self._catalogue = None
        if self._sim is None:
            return
        self._sim.clear_all_callbacks()
        self._sim.clear_instance()
        self._sim = None

    def reset(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        import isaaclab.sim as sim_utils
        import omni.usd

        from .citylite_adapter import (
            compose_project_citylite_stage,
            resolve_project_citylite_authority,
            spawn_search_targets,
            target_semantic_mapping_evidence,
            validate_project_native_scan_binding,
        )
        from .native_cf2x import NativeCF2XSwarm
        from .native_evidence import NativeGeometryScan, load_json, parse_native_manifest

        self._clear_simulation()
        physics_seed = request["job"].get("physics_seed")
        if isinstance(physics_seed, bool) or not isinstance(physics_seed, int):
            raise ValueError("native job physics_seed must be an integer")
        random.seed(physics_seed)

        authority = resolve_project_citylite_authority(artifacts["scene_adapter"])
        scan_payload = load_json(artifacts["geometry_scan"])
        validate_project_native_scan_binding(scan_payload, authority)
        scan = NativeGeometryScan.from_payload(scan_payload)
        manifest_payload = load_json(artifacts["private_target_manifest"])
        targets = parse_native_manifest(scan, manifest_payload)

        omni.usd.get_context().new_stage()
        stage, static_evidence = compose_project_citylite_stage(authority)
        self._sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=1.0 / 60.0,
                device="cuda:0",
                enable_scene_query_support=True,
            )
        )
        target_rows = [
            {**target.as_dict(), "radius_m": 0.30}
            for target in targets
        ]
        target_paths = spawn_search_targets(sim_utils, target_rows)
        catalogue_payload = load_json(artifacts["public_catalogue"])
        episode_payload = load_json(artifacts["episode_spec"])
        episode = episode_payload.get("episode")
        if not isinstance(episode, Mapping):
            raise ValueError("verified public episode artifact lacks episode data")
        self._swarm = NativeCF2XSwarm.spawn(
            sim=self._sim,
            robot_asset=artifacts["robot_asset"],
            catalogue=catalogue_payload,
            episode=episode,
        )
        self._targets = tuple(targets)
        self._episode = dict(episode)
        self._catalogue = dict(catalogue_payload)
        swarm_reset = self._swarm.reset_evidence()
        semantic_mapping = target_semantic_mapping_evidence(
            self._swarm.camera,
            [target.target_id for target in targets],
        )

        live_target_paths = tuple(
            path for path in target_paths if stage.GetPrimAtPath(path).IsValid()
        )
        if len(live_target_paths) != len(targets):
            raise RuntimeError("native target layer did not reset to the frozen manifest")
        reset_verified = bool(
            semantic_mapping["frame_instance_mapping_verified"]
            and all(
                swarm_reset[name] is True
                for name in (
                    "dynamics_reset_verified",
                    "sensor_reset_verified",
                    "contact_reset_verified",
                    "renderer_reset_verified",
                )
            )
        )
        self._active_job_id = str(request["job_id"])
        self._reset_generation += 1
        return {
            "job_id": self._active_job_id,
            "reset_generation": self._reset_generation,
            "physics_seed": physics_seed,
            "scene_content_sha256": authority.scene_content_sha256,
            "geometry_scan_sha256": scan.scan_sha256,
            "target_manifest_sha256": str(manifest_payload["target_manifest_hash"]),
            "target_count": len(targets),
            "target_prim_count": len(live_target_paths),
            "static_scene_prim_count": static_evidence["active_static_prim_count"],
            "static_reset_verified": True,
            "target_layer_reset_verified": True,
            "target_semantic_mapping": semantic_mapping,
            **swarm_reset,
            "reset_verified": reset_verified,
            "formal": False,
        }

    def execute(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        if self._active_job_id != request.get("job_id"):
            raise RuntimeError("native execute called without the matching reset")
        if (
            self._sim is None
            or self._swarm is None
            or self._episode is None
            or self._catalogue is None
        ):
            raise RuntimeError("native execute has no active CF2X simulation")
        from .contracts import MethodSpec, PublicEpisodeSpec
        from .method.process_boundary import (
            build_public_archive_preview_request,
            build_public_method_request,
            build_public_rl_probe,
            build_public_update_request,
            run_public_archive_preview_process,
            run_public_method_process,
            run_public_update_process,
            validate_proposal_against_admitted_candidates,
        )
        from .method.qdr import PublicContext
        from .native_evidence import load_json
        from .native_execution_receipt import (
            assess_native_action_receipt,
            descriptor_cell,
            extract_applied_waypoint_positions,
            realized_communication_evidence,
            realized_path_coverage_evidence,
        )
        from .native_local_belief import (
            CF2X_DYNAMIC_DEPTH_EXCLUSION_RADIUS_M,
            public_depth_batches_from_camera,
        )
        from .native_perception import (
            aggregate_native_perception_sequence,
            evaluate_native_camera_snapshot,
        )
        from .runtime.episode_progress import EpisodeProgressLedger
        from .runtime.local_belief import (
            LocalVoxelMapConfig,
            OnlineCandidateConfig,
            OnlineCandidatePoolUnavailable,
            PublicAgentState,
            audit_public_cell_evidence,
            build_public_local_map_state,
            communication_transfer_duration_s,
            generate_online_candidate_bundle,
        )
        from .runtime.online_admission import (
            admit_online_candidate_bundle,
            build_public_route_features,
            online_admission_evidence,
        )
        from .runtime.perception import ConfirmationSnapshot
        from .runtime.receipts import (
            LIFECYCLE,
            ActionToken,
            ReceiptBuilder,
            project_outcome,
            realized_descriptor_evidence_hash,
        )
        from .runtime.richness import audit_online_candidate_diversity
        from .runtime.rolling_horizon import (
            aggregate_episode_receipts,
            decide_rolling_horizon,
        )

        public_episode = PublicEpisodeSpec(**self._episode)
        bounds = self._catalogue.get("flight_bounds_w_m")
        if not isinstance(bounds, Mapping):
            raise ValueError("public catalogue lacks flight bounds for local mapping")
        candidate_payload = load_json(artifacts["candidate_config"])
        candidate_budget = candidate_payload.get("candidate_budget")
        if (
            not isinstance(candidate_budget, int)
            or isinstance(candidate_budget, bool)
            or candidate_budget < 2
        ):
            raise ValueError("verified candidate artifact has an invalid budget")
        positions = self._swarm.robot.data.root_pos_w.detach().cpu().tolist()
        depth_batches = public_depth_batches_from_camera(
            self._swarm.camera,
            timestamp_ns=0,
            far_clip_m=self._swarm.far_clip_m,
            dynamic_exclusion_centres_w_m=positions,
        )
        public_depth_batches = {batch.digest: batch for batch in depth_batches}
        map_config = LocalVoxelMapConfig(
            bounds_min_w_m=tuple(bounds["minimum"]),
            bounds_max_w_m=tuple(bounds["maximum"]),
            voxel_size_m=1.0,
            maximum_ray_range_m=float(self._episode["recognition_range_m"]),
            minimum_viewpoint_clearance_m=1.0,
            maximum_viewpoints=512,
        )
        local_map = build_public_local_map_state(
            depth_batches,
            config=map_config,
        )
        agents = tuple(
            PublicAgentState(
                agent_index=index,
                start_pose_id=str(pose_id),
                position_w_m=tuple(positions[index]),
            )
            for index, pose_id in enumerate(public_episode.agent_start_pose_ids)
        )
        online_config_payload = candidate_payload.get("online_candidate_config")
        if not isinstance(online_config_payload, Mapping):
            raise ValueError("verified candidate artifact lacks its motion timing contract")
        try:
            online_config = OnlineCandidateConfig(**online_config_payload)
        except TypeError as error:
            raise ValueError("verified online candidate configuration is invalid") from error
        if online_config.candidate_count != candidate_budget:
            raise ValueError("candidate budget contradicts the online configuration")
        candidate_bundle = generate_online_candidate_bundle(
            episode=public_episode,
            state=local_map,
            agents=agents,
            map_config=map_config,
            config=online_config,
        )
        method_payload = load_json(artifacts["method_spec"])
        method_row = method_payload.get("method")
        if not isinstance(method_row, Mapping):
            raise ValueError("verified public method artifact lacks method data")
        method = MethodSpec(**method_row)
        if method.method_hash != method_payload.get("method_hash"):
            raise ValueError("verified public method artifact hash is inconsistent")
        if method.candidate_budget != len(candidate_bundle.candidates):
            raise ValueError("online candidate pool contradicts MethodSpec budget")
        online_admission = admit_online_candidate_bundle(
            episode=public_episode,
            state=local_map,
            agents=agents,
            bundle=candidate_bundle,
            map_config=map_config,
            candidate_config=online_config,
            cooperation_required=method.cooperation_requirement == "required",
        )
        if not any(online_admission.legal_mask):
            raise NativeExecutionUnavailable(
                "online N3 admission rejected every target-free route candidate",
                execution_evidence={
                    "formal": False,
                    "private_target_information_used": False,
                    "map_state_sha256": local_map.digest,
                    "map_evidence_sha256": local_map.evidence_sha256,
                    "candidate_bundle_sha256": candidate_bundle.digest,
                    "candidate_count": len(candidate_bundle.candidates),
                    "candidate_routes": [
                        [list(route) for route in candidate.agent_route_pose_ids]
                        for candidate in candidate_bundle.candidates
                    ],
                    "temporary_viewposes": [
                        asdict(row) for row in candidate_bundle.pose_table
                    ],
                    "online_n3_admission_sha256": online_admission.admission_sha256,
                    "online_n3_admission": online_admission_evidence(
                        online_admission
                    ),
                },
            )
        candidate_public_features = build_public_route_features(
            episode=public_episode,
            state=local_map,
            bundle=candidate_bundle,
            admission=online_admission,
            map_config=map_config,
        )
        if not all(features.geometry_available for features in candidate_public_features):
            raise ValueError("native policy candidate is missing public route geometry")
        initial_candidate_diversity = audit_online_candidate_diversity(
            candidate_bundle,
            online_admission.legal_mask,
            descriptor_bins=method.descriptor_bins,
        )
        context = PublicContext.from_episode(
            public_episode,
            remaining_budget_s=public_episode.time_budget_s,
            belief_entropy=local_map.belief_entropy,
            safety_margin=1.0,
            map_staleness_s=0.0,
        )
        policy_abi = load_json(artifacts["policy_abi"])
        # The deployment seed is derived only from public method/episode identity.
        # A private scenario or target seed must never influence route selection.
        policy_seed = int(
            hashlib.sha256(
                f"{public_episode.public_hash}:{method.method_hash}".encode("ascii")
            ).hexdigest()[:16],
            16,
        )
        method_request = build_public_method_request(
            episode=public_episode,
            method=method,
            context=context,
            candidates=candidate_bundle.candidates,
            candidate_public_features=candidate_public_features,
            legal_mask=online_admission.legal_mask,
            policy_seed=policy_seed,
            admission_sha256=online_admission.admission_sha256,
            deterministic=True,
            policy_abi=policy_abi,
        )
        with tempfile.TemporaryDirectory(prefix="md-qd-swarm-public-method-") as workspace:
            method_result = run_public_method_process(
                method_request,
                workspace=workspace,
                private_canaries=tuple(target.target_id for target in self._targets),
            )
        selected_candidate_index = validate_proposal_against_admitted_candidates(
            method_request,
            method_result.proposal,
        )
        selected_candidate = candidate_bundle.candidates[selected_candidate_index]
        native_episode_sha256 = request.get("semantic_identity", {}).get(
            "episode_sha256"
        )
        if (
            not isinstance(native_episode_sha256, str)
            or len(native_episode_sha256) != 64
            or any(char not in "0123456789abcdef" for char in native_episode_sha256)
        ):
            raise ValueError("native request lacks a semantic episode SHA-256")
        proposal = method_result.proposal
        token = ActionToken(
            action_id=proposal.action_id,
            episode_hash=native_episode_sha256,
            episode_public_hash=proposal.episode_public_hash,
            method_hash=proposal.method_hash,
            context_hash=proposal.context_hash,
            action_budget_s=proposal.action_budget_s,
            descriptor=proposal.descriptor,
            agent_route_pose_ids=proposal.agent_route_pose_ids,
            agent_route_headings_deg=proposal.agent_route_headings_deg,
            agent_region_subtask_ids=proposal.agent_region_subtask_ids,
            agent_communication_pose_ids=proposal.agent_communication_pose_ids,
        )
        local_belief_evidence = {
            "formal": False,
            "private_target_information_used": False,
            "source_modality": "native-rendered-depth",
            "map_state_sha256": local_map.digest,
            "map_evidence_sha256": local_map.evidence_sha256,
            "source_depth_batch_sha256": list(local_map.source_batch_sha256),
            "free_cell_count": len(local_map.free_cells),
            "occupied_cell_count": len(local_map.occupied_cells),
            "frontier_cell_count": len(local_map.frontier_cells),
            "safe_viewpoint_count": len(local_map.viewpoints),
            "belief_entropy": local_map.belief_entropy,
            "candidate_bundle_sha256": candidate_bundle.digest,
            "candidate_count": len(candidate_bundle.candidates),
            "temporary_viewposes": [asdict(row) for row in candidate_bundle.pose_table],
            "candidate_digests": [row.digest() for row in candidate_bundle.candidates],
            "candidate_routes": [
                [list(route) for route in row.agent_route_pose_ids]
                for row in candidate_bundle.candidates
            ],
            "candidate_diversity_audit": initial_candidate_diversity.as_dict(),
            "online_n3_admission": online_admission_evidence(online_admission),
            "candidate_public_route_feature_evidence": (
                _public_route_feature_evidence(
                    candidate_bundle.candidates,
                    candidate_public_features,
                )
            ),
            "public_method_selection": {
                "formal": False,
                "private_target_information_used": False,
                "request_sha256": method_result.request_sha256,
                "result_sha256": method_result.result_sha256,
                "proposal_sha256": proposal.digest(),
                "process_id": method_result.process_id,
                "stdout_sha256": method_result.stdout_sha256,
                "stderr_sha256": method_result.stderr_sha256,
                "policy_abi_sha256": method_result.policy_abi_sha256,
                "policy_seed_source": "public-episode-and-method-hash",
                "policy_seed": policy_seed,
                "admission_sha256": online_admission.admission_sha256,
                "selected_candidate_index": selected_candidate_index,
                "selected_candidate_sha256": selected_candidate.digest(),
                "selected_candidate_admitted": online_admission.legal_mask[
                    selected_candidate_index
                ],
                "action_token_sha256": token.digest(),
                "native_episode_sha256": native_episode_sha256,
                "action_token": asdict(token),
            },
        }

        def capture(timestamp_ns: int) -> Mapping[str, Any]:
            dynamic_centres = (
                self._swarm.robot.data.root_pos_w.detach().cpu().tolist()
            )
            for batch in public_depth_batches_from_camera(
                self._swarm.camera,
                timestamp_ns=timestamp_ns,
                far_clip_m=self._swarm.far_clip_m,
                dynamic_exclusion_centres_w_m=dynamic_centres,
            ):
                public_depth_batches.setdefault(batch.digest, batch)
            return evaluate_native_camera_snapshot(
                camera=self._swarm.camera,
                target_positions_w_m={
                    target.target_id: target.position for target in self._targets
                },
                recognition_range_m=float(self._episode["recognition_range_m"]),
                declared_visibility_profile=str(self._episode["visibility_profile"]),
                minimum_rgb_contrast=float(self._episode["minimum_rgb_contrast"]),
                required_confirmation_frames=int(self._episode["confirmation_frames"]),
                timestamp_ns=timestamp_ns,
                action_token_sha256=token.digest(),
            )

        communication_hold_s = communication_transfer_duration_s(
            public_episode,
            max(len(events) for events in token.agent_communication_pose_ids),
        )
        execution_evidence = self._swarm.run_action_token_diagnostic(
            self._sim,
            token=token,
            pose_table=candidate_bundle.pose_table,
            waypoint_settle_time_s=online_config.waypoint_settle_time_s,
            dwell_time_s=online_config.dwell_time_s,
            waypoint_arrival_tolerance_m=(
                online_config.waypoint_arrival_tolerance_m
            ),
            flight_bounds_min_w_m=tuple(bounds["minimum"]),
            flight_bounds_max_w_m=tuple(bounds["maximum"]),
            communication_hold_s=communication_hold_s,
            evaluator_capture=capture,
        )
        execution_evidence["public_local_belief"] = local_belief_evidence
        execution_evidence["public_local_belief"]["dynamic_depth_exclusion"] = {
            "object_class": "known-cf2x-agent-body",
            "radius_m": CF2X_DYNAMIC_DEPTH_EXCLUSION_RADIUS_M,
            "target_information_used": False,
        }
        return_failed = bool(
            not execution_evidence["route_completed"]
            or any(
                float(error) > online_config.waypoint_arrival_tolerance_m
                for error in execution_evidence["final_return_error_m_by_agent"]
            )
        )
        execution_evidence["native_perception_sequence"] = (
            aggregate_native_perception_sequence(
                execution_evidence["evaluator_capture_evidence"],
                required_confirmation_frames=int(self._episode["confirmation_frames"]),
                authorized_action_token_sha256=token.digest(),
                route_completed=bool(execution_evidence["route_completed"]),
                timed_out=bool(execution_evidence["timed_out"]),
                guard_intervention_count=int(
                    execution_evidence["guard_intervention_count"]
                ),
                return_failed=return_failed,
            )
        )
        execution_evidence["return_failed"] = return_failed

        route_completed_step, communication_hold_steps, communication_window = (
            _require_complete_communication_window(execution_evidence)
        )
        waypoint_positions = extract_applied_waypoint_positions(
            token, execution_evidence["waypoint_arrivals"]
        )
        final_positions = tuple(
            tuple(float(value) for value in row)
            for row in execution_evidence["final_position_w_m"]
        )
        communication_window_starts = tuple(route[0] for route in communication_window)
        execution_evidence["communication_rendezvous_drift_m_by_agent"] = [
            math.dist(route[-1], final)
            for route, final in zip(
                waypoint_positions,
                final_positions,
                strict=True,
            )
        ]
        execution_evidence["communication_window_start_drift_m_by_agent"] = [
            math.dist(route[-1], window_start)
            for route, window_start in zip(
                waypoint_positions,
                communication_window_starts,
                strict=True,
            )
        ]
        try:
            communication_evidence = realized_communication_evidence(
                token,
                waypoint_arrivals=execution_evidence["waypoint_arrivals"],
                final_agent_positions_w_m=execution_evidence["final_position_w_m"],
                communication_window_agent_positions_w_m=communication_window,
                communication_window_start_step=route_completed_step + 1,
                communication_window_duration_s=communication_hold_s,
                bandwidth_kbps=public_episode.communication_bandwidth_kbps,
                latency_ms=public_episode.communication_latency_ms,
                packet_loss_rate=public_episode.communication_packet_loss_rate,
                communication_range_m=public_episode.communication_range_m,
                communication_seed=int(request["job"]["physics_seed"]),
            )
        except Exception as error:
            execution_evidence["native_communication_failure"] = {
                "error_type": type(error).__name__,
                "message": str(error),
                "formal": False,
            }
            raise NativeExecutionUnavailable(
                "native communication receipt rejected the applied rendezvous",
                execution_evidence=execution_evidence,
            ) from error
        execution_evidence["native_communication_receipt"] = communication_evidence
        realized_descriptor, realized_descriptor_sha256 = (
            realized_descriptor_evidence_hash(
                execution_evidence["applied_agent_positions_w_m"],
                bounds_min=tuple(bounds["minimum"]),
                bounds_max=tuple(bounds["maximum"]),
                successful_communication_events=int(
                    communication_evidence["successful_events"]
                ),
                commanded_communication_events=int(
                    communication_evidence["commanded_events"]
                ),
                descriptor_agent_positions=waypoint_positions,
            )
        )
        coverage_evidence = realized_path_coverage_evidence(
            execution_evidence["applied_agent_positions_w_m"],
            bounds_min_w_m=tuple(bounds["minimum"]),
            bounds_max_w_m=tuple(bounds["maximum"]),
            voxel_size_m=map_config.voxel_size_m,
            reference_free_cells=local_map.free_cells,
        )
        execution_evidence["native_realized_coverage"] = coverage_evidence
        planned_cell = descriptor_cell(token.descriptor, bins=method.descriptor_bins)
        realized_cell = descriptor_cell(realized_descriptor, bins=method.descriptor_bins)
        execution_evidence["native_realized_descriptor"] = {
            "source": "native-applied-pose-v1",
            "action_token_sha256": token.digest(),
            "planned_descriptor": list(token.descriptor),
            "realized_descriptor": list(realized_descriptor),
            "planned_cell": list(planned_cell),
            "realized_cell": list(realized_cell),
            "cell_changed_after_execution": planned_cell != realized_cell,
            "absolute_deviation": [
                abs(planned - realized)
                for planned, realized in zip(
                    token.descriptor, realized_descriptor, strict=True
                )
            ],
            "full_applied_pose_sample_count": int(
                execution_evidence["applied_pose_sample_count"]
            ),
            "descriptor_waypoint_sample_count": sum(
                len(route) for route in waypoint_positions
            ),
            "realized_descriptor_evidence_sha256": realized_descriptor_sha256,
            "coverage_evidence_sha256": coverage_evidence[
                "coverage_evidence_sha256"
            ],
        }

        perception = execution_evidence["native_perception_sequence"]
        confirmation_snapshot = ConfirmationSnapshot(
            timestamp_ns=int(
                execution_evidence["evaluator_capture_evidence"][-1]["timestamp_ns"]
            ),
            inside_frustum_ids=frozenset(perception["inside_frustum_ids"]),
            semantic_depth_ids=frozenset(perception["degraded_semantic_depth_ids"]),
            confirmed_ids=frozenset(perception["sensor_confirmed_ids"]),
            visibility_profile=str(self._episode["visibility_profile"]),
            perception_frame_count=int(perception["perception_frame_count"]),
            rgb_frame_count=int(perception["rgb_frame_count"]),
            perception_evidence_sha256=str(perception["perception_evidence_sha256"]),
            action_token_sha256=token.digest(),
        )
        receipt_builder = ReceiptBuilder(token)
        for stage in LIFECYCLE:
            receipt_builder.advance(stage)
        receipt = receipt_builder.observe_perception(
            confirmation_snapshot,
            float(execution_evidence["duration_s"]),
            communication_bytes=int(communication_evidence["transmitted_bytes"]),
            communication_latency_ms=float(
                communication_evidence["transfer_latency_ms"]
            ),
            communication_packet_loss_rate=float(
                communication_evidence["realized_packet_loss_rate"]
            ),
            map_staleness_s=float(execution_evidence["duration_s"]),
            connectivity_edges=tuple(
                tuple(edge) for edge in communication_evidence["connectivity_edges"]
            ),
            energy_j=float(execution_evidence["energy_proxy_j"]),
            collision_count=int(
                float(execution_evidence["maximum_contact_force_n"])
                > float(execution_evidence["contact_hard_fail_n"])
            ),
            guard_intervention_count=int(
                execution_evidence["guard_intervention_count"]
            ),
            false_positive_count=0,
            duplicate_coverage_fraction=float(
                coverage_evidence["duplicate_coverage_fraction"]
            ),
            timed_out=bool(execution_evidence["timed_out"]),
            return_failed=return_failed,
            realized_spatial_coverage_fraction=float(
                coverage_evidence["spatial_coverage_fraction"]
            ),
            realized_vertical_coverage_fraction=float(
                coverage_evidence["vertical_coverage_fraction"]
            ),
            realized_descriptor_evidence_hash=realized_descriptor_sha256,
            realized_descriptor_sample_count=int(
                execution_evidence["applied_pose_sample_count"]
            ),
            realized_descriptor_source="native-applied-pose-v1",
            realized_descriptor=realized_descriptor,
        ).build()
        receipt_payload = asdict(receipt)
        receipt_payload["inside_frustum_ids"] = sorted(receipt.inside_frustum_ids)
        receipt_payload["semantic_depth_confirmed_ids"] = sorted(
            receipt.semantic_depth_confirmed_ids
        )
        receipt_payload["receipt_sha256"] = receipt.digest()
        receipt_payload["formal"] = False
        execution_evidence["native_action_receipt"] = receipt_payload
        progress_ledger = EpisodeProgressLedger(
            episode_budget_s=public_episode.time_budget_s,
            total_fleet_size=public_episode.fleet_size,
        )
        estimated_horizon_count = max(
            2,
            math.ceil(
                public_episode.time_budget_s / max(float(token.action_budget_s), 1.0)
            ),
        )
        first_progress_update = progress_ledger.record_horizon(
            confirmed_track_ids=receipt.semantic_depth_confirmed_ids,
            coverage_evidence=coverage_evidence,
            elapsed_s=receipt.elapsed_s,
            active_agent_count=public_episode.fleet_size,
            planned_horizon_count=estimated_horizon_count,
        )
        execution_evidence["episode_progress_after_horizon"] = asdict(
            first_progress_update.public_progress
        )
        execution_evidence["incremental_confirmed_track_count"] = (
            first_progress_update.new_confirmed_track_count
        )
        execution_evidence["visual_limitation_contract"] = {
            "claim": "rgb-target-confirmation-limited-with-exact-depth-navigation",
            "visibility_profile": public_episode.visibility_profile,
            "rgb_atmospheric_degradation_applied": (
                public_episode.visibility_profile != "clear"
            ),
            "camera_horizontal_fov_deg": (
                public_episode.camera_horizontal_fov_deg
            ),
            "camera_vertical_fov_deg": public_episode.camera_vertical_fov_deg,
            "camera_pitch_deg": public_episode.camera_pitch_deg,
            "fov_modified_by_atmosphere": False,
            "navigation_depth_source": "isaac-distance-to-image-plane-exact",
            "navigation_depth_degraded_by_atmosphere": False,
            "target_confirmation_uses_degraded_rgb_contrast": True,
            "deployable_target_detector_evaluated": False,
            "formal": False,
        }
        n2_payload = load_json(artifacts["n2_admission"])
        formal_n2_available = bool(
            n2_payload.get("formal") is True and n2_payload.get("admitted") is True
        )
        formal_n2_count = (
            len(n2_payload["reachable_ids"]) if formal_n2_available else None
        )

        def execute_followup_action(
            followup_token: ActionToken,
            *,
            pose_table: tuple[Any, ...],
            action_local_map: Any,
            horizon_index: int,
            elapsed_before_s: float,
        ) -> tuple[dict[str, Any], Any, dict[str, Any]]:
            timestamp_offset_ns = int(round(elapsed_before_s * 1_000_000_000))

            def followup_capture(timestamp_ns: int) -> Mapping[str, Any]:
                global_timestamp_ns = timestamp_offset_ns + timestamp_ns
                dynamic_centres = (
                    self._swarm.robot.data.root_pos_w.detach().cpu().tolist()
                )
                for batch in public_depth_batches_from_camera(
                    self._swarm.camera,
                    timestamp_ns=global_timestamp_ns,
                    far_clip_m=self._swarm.far_clip_m,
                    dynamic_exclusion_centres_w_m=dynamic_centres,
                ):
                    public_depth_batches.setdefault(batch.digest, batch)
                return evaluate_native_camera_snapshot(
                    camera=self._swarm.camera,
                    target_positions_w_m={
                        target.target_id: target.position for target in self._targets
                    },
                    recognition_range_m=float(self._episode["recognition_range_m"]),
                    declared_visibility_profile=str(self._episode["visibility_profile"]),
                    minimum_rgb_contrast=float(self._episode["minimum_rgb_contrast"]),
                    required_confirmation_frames=int(self._episode["confirmation_frames"]),
                    timestamp_ns=global_timestamp_ns,
                    action_token_sha256=followup_token.digest(),
                )

            followup_hold_s = communication_transfer_duration_s(
                public_episode,
                max(
                    len(events)
                    for events in followup_token.agent_communication_pose_ids
                ),
            )
            evidence = self._swarm.run_action_token_diagnostic(
                self._sim,
                token=followup_token,
                pose_table=pose_table,
                waypoint_settle_time_s=online_config.waypoint_settle_time_s,
                dwell_time_s=online_config.dwell_time_s,
                waypoint_arrival_tolerance_m=(
                    online_config.waypoint_arrival_tolerance_m
                ),
                flight_bounds_min_w_m=tuple(bounds["minimum"]),
                flight_bounds_max_w_m=tuple(bounds["maximum"]),
                communication_hold_s=followup_hold_s,
                evaluator_capture=followup_capture,
            )
            followup_return_failed = bool(
                not evidence["route_completed"]
                or any(
                    float(error) > online_config.waypoint_arrival_tolerance_m
                    for error in evidence["final_return_error_m_by_agent"]
                )
            )
            followup_perception = aggregate_native_perception_sequence(
                evidence["evaluator_capture_evidence"],
                required_confirmation_frames=int(self._episode["confirmation_frames"]),
                authorized_action_token_sha256=followup_token.digest(),
                route_completed=bool(evidence["route_completed"]),
                timed_out=bool(evidence["timed_out"]),
                guard_intervention_count=int(evidence["guard_intervention_count"]),
                return_failed=followup_return_failed,
            )
            evidence["native_perception_sequence"] = followup_perception
            evidence["return_failed"] = followup_return_failed
            completed_step, hold_steps, followup_window = (
                _require_complete_communication_window(evidence)
            )
            followup_waypoints = extract_applied_waypoint_positions(
                followup_token, evidence["waypoint_arrivals"]
            )
            followup_final_positions = tuple(
                tuple(float(value) for value in row)
                for row in evidence["final_position_w_m"]
            )
            window_starts = tuple(route[0] for route in followup_window)
            evidence["communication_rendezvous_drift_m_by_agent"] = [
                math.dist(route[-1], final)
                for route, final in zip(
                    followup_waypoints,
                    followup_final_positions,
                    strict=True,
                )
            ]
            evidence["communication_window_start_drift_m_by_agent"] = [
                math.dist(route[-1], window_start)
                for route, window_start in zip(
                    followup_waypoints,
                    window_starts,
                    strict=True,
                )
            ]
            try:
                followup_communication = realized_communication_evidence(
                    followup_token,
                    waypoint_arrivals=evidence["waypoint_arrivals"],
                    final_agent_positions_w_m=evidence["final_position_w_m"],
                    communication_window_agent_positions_w_m=followup_window,
                    communication_window_start_step=completed_step + 1,
                    communication_window_duration_s=followup_hold_s,
                    bandwidth_kbps=public_episode.communication_bandwidth_kbps,
                    latency_ms=public_episode.communication_latency_ms,
                    packet_loss_rate=public_episode.communication_packet_loss_rate,
                    communication_range_m=public_episode.communication_range_m,
                    communication_seed=(
                        int(request["job"]["physics_seed"]) + horizon_index - 1
                    ),
                )
            except Exception as error:
                evidence["native_communication_failure"] = {
                    "error_type": type(error).__name__,
                    "message": str(error),
                    "formal": False,
                }
                raise NativeExecutionUnavailable(
                    "native follow-up communication receipt rejected the applied rendezvous",
                    execution_evidence=evidence,
                ) from error
            evidence["native_communication_receipt"] = followup_communication
            followup_descriptor, followup_descriptor_sha256 = (
                realized_descriptor_evidence_hash(
                    evidence["applied_agent_positions_w_m"],
                    bounds_min=tuple(bounds["minimum"]),
                    bounds_max=tuple(bounds["maximum"]),
                    successful_communication_events=int(
                        followup_communication["successful_events"]
                    ),
                    commanded_communication_events=int(
                        followup_communication["commanded_events"]
                    ),
                    descriptor_agent_positions=followup_waypoints,
                )
            )
            followup_coverage = realized_path_coverage_evidence(
                evidence["applied_agent_positions_w_m"],
                bounds_min_w_m=tuple(bounds["minimum"]),
                bounds_max_w_m=tuple(bounds["maximum"]),
                voxel_size_m=map_config.voxel_size_m,
                reference_free_cells=action_local_map.free_cells,
            )
            evidence["native_realized_coverage"] = followup_coverage
            followup_planned_cell = descriptor_cell(
                followup_token.descriptor, bins=method.descriptor_bins
            )
            followup_realized_cell = descriptor_cell(
                followup_descriptor, bins=method.descriptor_bins
            )
            evidence["native_realized_descriptor"] = {
                "source": "native-applied-pose-v1",
                "action_token_sha256": followup_token.digest(),
                "planned_descriptor": list(followup_token.descriptor),
                "realized_descriptor": list(followup_descriptor),
                "planned_cell": list(followup_planned_cell),
                "realized_cell": list(followup_realized_cell),
                "cell_changed_after_execution": (
                    followup_planned_cell != followup_realized_cell
                ),
                "absolute_deviation": [
                    abs(planned - realized)
                    for planned, realized in zip(
                        followup_token.descriptor,
                        followup_descriptor,
                        strict=True,
                    )
                ],
                "full_applied_pose_sample_count": int(
                    evidence["applied_pose_sample_count"]
                ),
                "descriptor_waypoint_sample_count": sum(
                    len(route) for route in followup_waypoints
                ),
                "realized_descriptor_evidence_sha256": (
                    followup_descriptor_sha256
                ),
                "coverage_evidence_sha256": followup_coverage[
                    "coverage_evidence_sha256"
                ],
            }
            followup_snapshot = ConfirmationSnapshot(
                timestamp_ns=int(
                    evidence["evaluator_capture_evidence"][-1]["timestamp_ns"]
                ),
                inside_frustum_ids=frozenset(followup_perception["inside_frustum_ids"]),
                semantic_depth_ids=frozenset(
                    followup_perception["degraded_semantic_depth_ids"]
                ),
                confirmed_ids=frozenset(
                    followup_perception["sensor_confirmed_ids"]
                ),
                visibility_profile=str(self._episode["visibility_profile"]),
                perception_frame_count=int(
                    followup_perception["perception_frame_count"]
                ),
                rgb_frame_count=int(followup_perception["rgb_frame_count"]),
                perception_evidence_sha256=str(
                    followup_perception["perception_evidence_sha256"]
                ),
                action_token_sha256=followup_token.digest(),
            )
            followup_builder = ReceiptBuilder(followup_token)
            for stage in LIFECYCLE:
                followup_builder.advance(stage)
            followup_receipt = followup_builder.observe_perception(
                followup_snapshot,
                float(evidence["duration_s"]),
                communication_bytes=int(followup_communication["transmitted_bytes"]),
                communication_latency_ms=float(
                    followup_communication["transfer_latency_ms"]
                ),
                communication_packet_loss_rate=float(
                    followup_communication["realized_packet_loss_rate"]
                ),
                map_staleness_s=float(evidence["duration_s"]),
                connectivity_edges=tuple(
                    tuple(edge)
                    for edge in followup_communication["connectivity_edges"]
                ),
                energy_j=float(evidence["energy_proxy_j"]),
                collision_count=int(
                    float(evidence["maximum_contact_force_n"])
                    > float(evidence["contact_hard_fail_n"])
                ),
                guard_intervention_count=int(evidence["guard_intervention_count"]),
                false_positive_count=0,
                duplicate_coverage_fraction=float(
                    followup_coverage["duplicate_coverage_fraction"]
                ),
                timed_out=bool(evidence["timed_out"]),
                return_failed=followup_return_failed,
                realized_spatial_coverage_fraction=float(
                    followup_coverage["spatial_coverage_fraction"]
                ),
                realized_vertical_coverage_fraction=float(
                    followup_coverage["vertical_coverage_fraction"]
                ),
                realized_descriptor_evidence_hash=followup_descriptor_sha256,
                realized_descriptor_sample_count=int(
                    evidence["applied_pose_sample_count"]
                ),
                realized_descriptor_source="native-applied-pose-v1",
                realized_descriptor=followup_descriptor,
            ).build()
            followup_payload = asdict(followup_receipt)
            followup_payload["inside_frustum_ids"] = sorted(
                followup_receipt.inside_frustum_ids
            )
            followup_payload["semantic_depth_confirmed_ids"] = sorted(
                followup_receipt.semantic_depth_confirmed_ids
            )
            followup_payload["receipt_sha256"] = followup_receipt.digest()
            followup_payload["formal"] = False
            evidence["native_action_receipt"] = followup_payload
            evidence["horizon_index"] = horizon_index
            evidence["episode_elapsed_before_s"] = elapsed_before_s
            evidence["episode_elapsed_after_s"] = (
                elapsed_before_s + float(evidence["duration_s"])
            )
            return evidence, followup_receipt, followup_communication

        online_update_requested = request["job"].get("online_update_after_receipt")
        if not isinstance(online_update_requested, bool):
            raise ValueError("native job online-update flag must be boolean")
        online_update_evidence: dict[str, Any] = {
            "formal": False,
            "requested": online_update_requested,
            "performed": False,
            "private_target_information_used": False,
            "episode_1_action_token_sha256": token.digest(),
            "episode_1_receipt_sha256": receipt.digest(),
        }
        if online_update_requested:
            if not method.factor_arm.endswith("R1"):
                online_update_evidence["failure"] = (
                    "online update was requested for an R0 factor arm"
                )
            else:
                try:
                    detected_ids = frozenset(
                        str(target_id)
                        for snapshot in execution_evidence[
                            "evaluator_capture_evidence"
                        ]
                        for target_id in snapshot["degraded_semantic_depth_ids"]
                    )
                    outcome = project_outcome(
                        proposal,
                        token,
                        receipt,
                        admissible_inside_ids=receipt.inside_frustum_ids,
                        detector_track_count=max(
                            len(detected_ids),
                            len(receipt.semantic_depth_confirmed_ids),
                        ),
                        detector_confirmed_track_count=len(
                            receipt.semantic_depth_confirmed_ids
                        ),
                        detector_new_confirmed_track_count=len(
                            receipt.semantic_depth_confirmed_ids
                        ),
                        detector_evidence_sha256=str(
                            perception["perception_evidence_sha256"]
                        ),
                    )
                    preview_request = build_public_archive_preview_request(
                        selection_request=method_request,
                        proposal=proposal,
                        outcome=outcome,
                    )
                    with tempfile.TemporaryDirectory(
                        prefix="md-qd-swarm-archive-preview-"
                    ) as preview_workspace:
                        preview_result = run_public_archive_preview_process(
                            preview_request,
                            workspace=preview_workspace,
                            private_canaries=tuple(
                                target.target_id for target in self._targets
                            ),
                        )
                    archive_feedback = preview_result.archive_feedback
                    next_local_map = build_public_local_map_state(
                        tuple(public_depth_batches.values()),
                        config=map_config,
                    )
                    next_positions = tuple(
                        tuple(float(value) for value in row)
                        for row in execution_evidence["final_position_w_m"]
                    )
                    next_agents = tuple(
                        PublicAgentState(
                            agent_index=index,
                            start_pose_id=str(pose_id),
                            position_w_m=next_positions[index],
                        )
                        for index, pose_id in enumerate(
                            public_episode.agent_start_pose_ids
                        )
                    )
                    online_update_evidence.update(
                        {
                            "source_public_depth_batch_count": len(
                                public_depth_batches
                            ),
                            "episode_1_archive_preview_request_sha256": (
                                preview_result.request_sha256
                            ),
                            "episode_1_archive_preview_result_sha256": (
                                preview_result.result_sha256
                            ),
                            "episode_1_archive_feedback_sha256": (
                                preview_result.archive_feedback_sha256
                            ),
                            "episode_1_archive_feedback": [
                                asdict(row) for row in archive_feedback
                            ],
                            "episode_2_map_state_sha256": next_local_map.digest,
                            "episode_2_public_local_map": asdict(next_local_map),
                            "episode_2_agent_states": [
                                asdict(agent) for agent in next_agents
                            ],
                            "episode_2_agent_cell_evidence": list(
                                audit_public_cell_evidence(
                                    tuple(public_depth_batches.values()),
                                    config=map_config,
                                    query_points_w_m=next_positions,
                                )
                            ),
                        }
                    )
                    next_bundle = generate_online_candidate_bundle(
                        episode=public_episode,
                        state=next_local_map,
                        agents=next_agents,
                        map_config=map_config,
                        config=online_config,
                        archive_feedback=archive_feedback,
                    )
                    unconditioned_next_bundle = generate_online_candidate_bundle(
                        episode=public_episode,
                        state=next_local_map,
                        agents=next_agents,
                        map_config=map_config,
                        config=online_config,
                    )
                    next_admission = admit_online_candidate_bundle(
                        episode=public_episode,
                        state=next_local_map,
                        agents=next_agents,
                        bundle=next_bundle,
                        map_config=map_config,
                        candidate_config=online_config,
                        cooperation_required=(
                            method.cooperation_requirement == "required"
                        ),
                    )
                    unconditioned_next_admission = admit_online_candidate_bundle(
                        episode=public_episode,
                        state=next_local_map,
                        agents=next_agents,
                        bundle=unconditioned_next_bundle,
                        map_config=map_config,
                        candidate_config=online_config,
                        cooperation_required=(
                            method.cooperation_requirement == "required"
                        ),
                    )
                    next_candidate_public_features = build_public_route_features(
                        episode=public_episode,
                        state=next_local_map,
                        bundle=next_bundle,
                        admission=next_admission,
                        map_config=map_config,
                        search_progress=first_progress_update.public_progress,
                    )
                    if not all(
                        features.geometry_available
                        for features in next_candidate_public_features
                    ):
                        raise ValueError(
                            "native follow-up policy candidate is missing public route geometry"
                        )
                    remaining_budget_s = max(
                        0.0, public_episode.time_budget_s - receipt.elapsed_s
                    )
                    next_context = PublicContext.from_episode(
                        public_episode,
                        remaining_budget_s=remaining_budget_s,
                        belief_entropy=next_local_map.belief_entropy,
                        safety_margin=float(
                            receipt.collision_count == 0
                            and receipt.guard_intervention_count == 0
                        ),
                        map_staleness_s=0.0,
                        search_progress=first_progress_update.public_progress,
                    )
                    next_legal_mask = tuple(
                        legal and candidate.expected_cost_s <= remaining_budget_s
                        for legal, candidate in zip(
                            next_admission.legal_mask,
                            next_bundle.candidates,
                            strict=True,
                        )
                    )
                    online_update_evidence.update(
                        {
                            "episode_2_candidate_bundle_sha256": next_bundle.digest,
                            "episode_2_unconditioned_candidate_bundle_sha256": (
                                unconditioned_next_bundle.digest
                            ),
                            "episode_2_archive_feedback_changed_candidate_pool": (
                                next_bundle.digest != unconditioned_next_bundle.digest
                            ),
                            "episode_2_archive_feedback_changed_family_schedule": (
                                next_bundle.family_schedule
                                != unconditioned_next_bundle.family_schedule
                            ),
                            "episode_2_conditioned_family_schedule": list(
                                next_bundle.family_schedule
                            ),
                            "episode_2_unconditioned_family_schedule": list(
                                unconditioned_next_bundle.family_schedule
                            ),
                            "episode_2_temporary_viewposes": [
                                asdict(row) for row in next_bundle.pose_table
                            ],
                            "episode_2_admission_sha256": (
                                next_admission.admission_sha256
                            ),
                            "episode_2_legal_mask": list(next_legal_mask),
                            "episode_2_online_n3_admission": (
                                online_admission_evidence(
                                    next_admission,
                                    effective_legal_mask=next_legal_mask,
                                )
                            ),
                            "episode_2_unconditioned_online_n3_admission": (
                                online_admission_evidence(unconditioned_next_admission)
                            ),
                            "episode_2_public_route_feature_evidence": (
                                _public_route_feature_evidence(
                                    next_bundle.candidates,
                                    next_candidate_public_features,
                                )
                            ),
                            "episode_2_candidates": [
                                asdict(candidate)
                                for candidate in next_bundle.candidates
                            ],
                            "episode_2_remaining_budget_s": remaining_budget_s,
                        }
                    )
                    if not any(next_legal_mask):
                        raise ValueError(
                            "receipt-grounded next state has no legal in-budget action"
                        )
                    next_candidate_diversity = audit_online_candidate_diversity(
                        next_bundle,
                        next_legal_mask,
                        descriptor_bins=method.descriptor_bins,
                    )
                    counterfactual_request = build_public_method_request(
                        episode=public_episode,
                        method=method,
                        context=next_context,
                        candidates=next_bundle.candidates,
                        candidate_public_features=next_candidate_public_features,
                        legal_mask=next_legal_mask,
                        policy_seed=policy_seed,
                        admission_sha256=next_admission.admission_sha256,
                        deterministic=True,
                        policy_abi=policy_abi,
                    )
                    update_request = build_public_update_request(
                        selection_request=method_request,
                        proposal=proposal,
                        outcome=outcome,
                        child_checkpoint_filename="episode-1-child.pt",
                        terminal=False,
                        next_context=next_context,
                        next_candidates=next_bundle.candidates,
                        next_candidate_public_features=(
                            next_candidate_public_features
                        ),
                        next_legal_mask=next_legal_mask,
                    )
                    public_rl_probe = build_public_rl_probe(update_request)
                    with tempfile.TemporaryDirectory(
                        prefix="md-qd-swarm-online-update-"
                    ) as online_workspace:
                        online_root = Path(online_workspace)
                        checkpoint_path = online_root / "checkpoints" / "episode-1.pt"
                        update_result = run_public_update_process(
                            update_request,
                            workspace=online_root / "update-ipc",
                            child_checkpoint_destination=checkpoint_path,
                            private_canaries=tuple(
                                target.target_id for target in self._targets
                            ),
                        )
                        if (
                            update_result.archive_feedback != archive_feedback
                            or update_result.archive_feedback_sha256
                            != preview_result.archive_feedback_sha256
                        ):
                            raise ValueError(
                                "receipt preview does not match committed Q1 archive feedback"
                            )
                        updated_request = build_public_method_request(
                            episode=public_episode,
                            method=method,
                            context=next_context,
                            candidates=next_bundle.candidates,
                            candidate_public_features=(
                                next_candidate_public_features
                            ),
                            legal_mask=next_legal_mask,
                            policy_seed=policy_seed,
                            admission_sha256=next_admission.admission_sha256,
                            deterministic=True,
                            checkpoint=update_result.child_checkpoint,
                            policy_abi=policy_abi,
                        )
                        counterfactual_result = run_public_method_process(
                            counterfactual_request,
                            workspace=online_root / "counterfactual-select-ipc",
                            private_canaries=tuple(
                                target.target_id for target in self._targets
                            ),
                        )
                        updated_result = run_public_method_process(
                            updated_request,
                            workspace=online_root / "updated-select-ipc",
                            checkpoint_source=checkpoint_path,
                            private_canaries=tuple(
                                target.target_id for target in self._targets
                            ),
                        )
                        updated_checkpoint_bytes = checkpoint_path.read_bytes()
                    counterfactual_index = (
                        validate_proposal_against_admitted_candidates(
                            counterfactual_request,
                            counterfactual_result.proposal,
                        )
                    )
                    updated_index = validate_proposal_against_admitted_candidates(
                        updated_request,
                        updated_result.proposal,
                    )

                    def next_action_token(next_proposal: Any) -> Any:
                        return ActionToken(
                            action_id=next_proposal.action_id,
                            episode_hash=native_episode_sha256,
                            episode_public_hash=next_proposal.episode_public_hash,
                            method_hash=next_proposal.method_hash,
                            context_hash=next_proposal.context_hash,
                            action_budget_s=next_proposal.action_budget_s,
                            descriptor=next_proposal.descriptor,
                            agent_route_pose_ids=next_proposal.agent_route_pose_ids,
                            agent_route_headings_deg=(
                                next_proposal.agent_route_headings_deg
                            ),
                            agent_region_subtask_ids=(
                                next_proposal.agent_region_subtask_ids
                            ),
                            agent_communication_pose_ids=(
                                next_proposal.agent_communication_pose_ids
                            ),
                        )

                    counterfactual_token = next_action_token(
                        counterfactual_result.proposal
                    )
                    updated_token = next_action_token(updated_result.proposal)
                    counterfactual_token_sha256 = counterfactual_token.digest()
                    updated_token_sha256 = updated_token.digest()
                    policy_total_variation = 0.5 * sum(
                        abs(first - second)
                        for first, second in zip(
                            counterfactual_result.action_probabilities,
                            updated_result.action_probabilities,
                            strict=True,
                        )
                    )
                    proposal_behavior_changed = (
                        counterfactual_result.proposal.behavior_digest()
                        != updated_result.proposal.behavior_digest()
                    )
                    token_behavior_changed = (
                        counterfactual_token.behavior_digest()
                        != updated_token.behavior_digest()
                    )
                    online_update_evidence.update(
                        {
                            "performed": True,
                            "episode_2_candidate_diversity_audit": (
                                next_candidate_diversity.as_dict()
                            ),
                            "update_request_sha256": update_result.request_sha256,
                            "public_rl_probe": public_rl_probe,
                            "update_result_sha256": update_result.result_sha256,
                            "child_checkpoint": asdict(
                                update_result.child_checkpoint
                            ),
                            "update_diagnostics": update_result.diagnostics,
                            "counterfactual_selected_candidate_index": (
                                counterfactual_index
                            ),
                            "updated_selected_candidate_index": updated_index,
                            "counterfactual_action_probabilities": list(
                                counterfactual_result.action_probabilities
                            ),
                            "updated_action_probabilities": list(
                                updated_result.action_probabilities
                            ),
                            "policy_total_variation_distance": (
                                policy_total_variation
                            ),
                            "policy_distribution_changed_due_to_receipt": (
                                policy_total_variation > 1e-9
                            ),
                            "counterfactual_proposal_sha256": (
                                counterfactual_result.proposal.digest()
                            ),
                            "updated_proposal_sha256": (
                                updated_result.proposal.digest()
                            ),
                            "counterfactual_action_token_sha256": (
                                counterfactual_token_sha256
                            ),
                            "updated_action_token_sha256": updated_token_sha256,
                            "counterfactual_proposal_behavior_sha256": (
                                counterfactual_result.proposal.behavior_digest()
                            ),
                            "updated_proposal_behavior_sha256": (
                                updated_result.proposal.behavior_digest()
                            ),
                            "counterfactual_action_token_behavior_sha256": (
                                counterfactual_token.behavior_digest()
                            ),
                            "updated_action_token_behavior_sha256": (
                                updated_token.behavior_digest()
                            ),
                            "proposal_identity_changed_after_update": (
                                counterfactual_result.proposal.digest()
                                != updated_result.proposal.digest()
                            ),
                            "proposal_changed_due_to_receipt": (
                                proposal_behavior_changed
                            ),
                            "route_changed_due_to_receipt": (
                                counterfactual_result.proposal.agent_route_pose_ids
                                != updated_result.proposal.agent_route_pose_ids
                            ),
                            "action_token_changed_due_to_receipt": (
                                token_behavior_changed
                            ),
                            "receipt_binding_verified": (
                                update_request["data_manifest"]["receipt_sha256"]
                                == receipt.digest()
                            ),
                            "same_next_candidate_pool_verified": (
                                counterfactual_request[
                                    "candidate_bundle_sha256"
                                ]
                                == updated_request["candidate_bundle_sha256"]
                            ),
                            "updated_checkpoint_loaded_verified": (
                                updated_result.loaded_checkpoint_sha256
                                == update_result.child_checkpoint.checkpoint_sha256
                            ),
                        }
                    )
                    episode_2_belief_evidence = {
                        "formal": False,
                        "private_target_information_used": False,
                        "source_modality": "native-rendered-depth",
                        "map_state_sha256": next_local_map.digest,
                        "map_evidence_sha256": next_local_map.evidence_sha256,
                        "source_depth_batch_sha256": list(
                            next_local_map.source_batch_sha256
                        ),
                        "free_cell_count": len(next_local_map.free_cells),
                        "occupied_cell_count": len(next_local_map.occupied_cells),
                        "frontier_cell_count": len(next_local_map.frontier_cells),
                        "safe_viewpoint_count": len(next_local_map.viewpoints),
                        "belief_entropy": next_local_map.belief_entropy,
                        "candidate_bundle_sha256": next_bundle.digest,
                        "candidate_count": len(next_bundle.candidates),
                        "temporary_viewposes": [
                            asdict(row) for row in next_bundle.pose_table
                        ],
                        "candidate_digests": [
                            row.digest() for row in next_bundle.candidates
                        ],
                        "candidate_routes": [
                            [list(route) for route in row.agent_route_pose_ids]
                            for row in next_bundle.candidates
                        ],
                        "candidate_diversity_audit": (
                            next_candidate_diversity.as_dict()
                        ),
                        "online_n3_admission": online_admission_evidence(
                            next_admission,
                            effective_legal_mask=next_legal_mask,
                        ),
                        "candidate_public_route_feature_evidence": (
                            _public_route_feature_evidence(
                                next_bundle.candidates,
                                next_candidate_public_features,
                            )
                        ),
                        "public_method_selection": {
                            "formal": False,
                            "private_target_information_used": False,
                            "request_sha256": updated_result.request_sha256,
                            "result_sha256": updated_result.result_sha256,
                            "proposal_sha256": updated_result.proposal.digest(),
                            "process_id": updated_result.process_id,
                            "stdout_sha256": updated_result.stdout_sha256,
                            "stderr_sha256": updated_result.stderr_sha256,
                            "policy_abi_sha256": updated_result.policy_abi_sha256,
                            "policy_seed_source": "public-episode-and-method-hash",
                            "policy_seed": policy_seed,
                            "admission_sha256": next_admission.admission_sha256,
                            "selected_candidate_index": updated_index,
                            "selected_candidate_sha256": (
                                next_bundle.candidates[updated_index].digest()
                            ),
                            "selected_candidate_admitted": next_legal_mask[
                                updated_index
                            ],
                            "action_token_sha256": updated_token.digest(),
                            "native_episode_sha256": native_episode_sha256,
                            "action_token": asdict(updated_token),
                            "loaded_checkpoint_sha256": (
                                updated_result.loaded_checkpoint_sha256
                            ),
                        },
                    }
                    second_execution, second_receipt, _ = execute_followup_action(
                        updated_token,
                        pose_table=next_bundle.pose_table,
                        action_local_map=next_local_map,
                        horizon_index=2,
                        elapsed_before_s=float(execution_evidence["duration_s"]),
                    )
                    second_execution["public_local_belief"] = episode_2_belief_evidence
                    second_progress_update = progress_ledger.record_horizon(
                        confirmed_track_ids=(
                            second_receipt.semantic_depth_confirmed_ids
                        ),
                        coverage_evidence=second_execution[
                            "native_realized_coverage"
                        ],
                        elapsed_s=second_receipt.elapsed_s,
                        active_agent_count=public_episode.fleet_size,
                        planned_horizon_count=estimated_horizon_count,
                    )
                    second_execution["episode_progress_after_horizon"] = asdict(
                        second_progress_update.public_progress
                    )
                    second_execution["incremental_confirmed_track_count"] = (
                        second_progress_update.new_confirmed_track_count
                    )
                    rolling_executions = [execution_evidence, second_execution]
                    rolling_receipts = [receipt, second_receipt]
                    rolling_tokens = [token, updated_token]
                    rolling_progress = [first_progress_update, second_progress_update]
                    current_execution = second_execution
                    current_receipt = second_receipt
                    current_proposal = updated_result.proposal
                    current_token = updated_token
                    current_selection_request = updated_request
                    current_checkpoint_bytes = updated_checkpoint_bytes
                    current_progress_update = second_progress_update
                    cumulative_elapsed_s = sum(
                        float(row["duration_s"]) for row in rolling_executions
                    )
                    cumulative_inside_set = set().union(
                        *(row.inside_frustum_ids for row in rolling_receipts)
                    )
                    cumulative_confirmed_set = set().union(
                        *(row.semantic_depth_confirmed_ids for row in rolling_receipts)
                    )
                    rolling_update_rows: list[dict[str, Any]] = []
                    rolling_candidate_generation_failures: list[dict[str, Any]] = []
                    final_decision = None

                    while True:
                        current_perception = current_execution[
                            "native_perception_sequence"
                        ]
                        current_detected_ids = frozenset(
                            str(target_id)
                            for snapshot in current_execution[
                                "evaluator_capture_evidence"
                            ]
                            for target_id in snapshot[
                                "degraded_semantic_depth_ids"
                            ]
                        )
                        current_outcome = project_outcome(
                            current_proposal,
                            current_token,
                            current_receipt,
                            admissible_inside_ids=(
                                current_receipt.inside_frustum_ids
                            ),
                            detector_track_count=max(
                                len(current_detected_ids),
                                len(
                                    current_receipt.semantic_depth_confirmed_ids
                                ),
                            ),
                            detector_confirmed_track_count=len(
                                current_receipt.semantic_depth_confirmed_ids
                            ),
                            detector_new_confirmed_track_count=(
                                current_progress_update.new_confirmed_track_count
                            ),
                            detector_evidence_sha256=str(
                                current_perception["perception_evidence_sha256"]
                            ),
                        )
                        rolling_preview_request = build_public_archive_preview_request(
                            selection_request=current_selection_request,
                            proposal=current_proposal,
                            outcome=current_outcome,
                        )
                        with tempfile.TemporaryDirectory(
                            prefix="md-qd-swarm-rolling-archive-preview-"
                        ) as rolling_preview_workspace:
                            preview_root = Path(rolling_preview_workspace)
                            preview_parent = preview_root / "parent.pt"
                            preview_parent.write_bytes(current_checkpoint_bytes)
                            rolling_preview_result = run_public_archive_preview_process(
                                rolling_preview_request,
                                workspace=preview_root / "preview-ipc",
                                checkpoint_source=preview_parent,
                                private_canaries=tuple(
                                    target.target_id for target in self._targets
                                ),
                            )
                        rolling_archive_feedback = (
                            rolling_preview_result.archive_feedback
                        )
                        rolling_local_map = build_public_local_map_state(
                            tuple(public_depth_batches.values()),
                            config=map_config,
                        )
                        rolling_positions = tuple(
                            tuple(float(value) for value in row)
                            for row in current_execution["final_position_w_m"]
                        )
                        rolling_agents = tuple(
                            PublicAgentState(
                                agent_index=index,
                                start_pose_id=str(pose_id),
                                position_w_m=rolling_positions[index],
                            )
                            for index, pose_id in enumerate(
                                public_episode.agent_start_pose_ids
                            )
                        )
                        try:
                            rolling_bundle = generate_online_candidate_bundle(
                                episode=public_episode,
                                state=rolling_local_map,
                                agents=rolling_agents,
                                map_config=map_config,
                                config=online_config,
                                archive_feedback=rolling_archive_feedback,
                            )
                        except OnlineCandidatePoolUnavailable as error:
                            final_decision = decide_rolling_horizon(
                                time_budget_s=public_episode.time_budget_s,
                                cumulative_elapsed_s=cumulative_elapsed_s,
                                cumulative_confirmed_count=len(
                                    cumulative_confirmed_set
                                ),
                                formal_n2_count=formal_n2_count,
                                hard_safety_failed=bool(
                                    current_receipt.collision_count > 0
                                    or current_receipt.return_failed
                                ),
                                legal_next_action_available=False,
                                executed_horizon_count=len(rolling_receipts),
                            )
                            terminal_request = build_public_update_request(
                                selection_request=current_selection_request,
                                proposal=current_proposal,
                                outcome=current_outcome,
                                child_checkpoint_filename=(
                                    f"horizon-{len(rolling_receipts)}-terminal.pt"
                                ),
                                terminal=True,
                            )
                            with tempfile.TemporaryDirectory(
                                prefix="md-qd-swarm-terminal-update-"
                            ) as terminal_workspace:
                                terminal_root = Path(terminal_workspace)
                                terminal_parent = terminal_root / "parent.pt"
                                terminal_parent.write_bytes(current_checkpoint_bytes)
                                terminal_child = (
                                    terminal_root
                                    / "checkpoints"
                                    / terminal_request["child_checkpoint_filename"]
                                )
                                terminal_result = run_public_update_process(
                                    terminal_request,
                                    workspace=terminal_root / "update-ipc",
                                    child_checkpoint_destination=terminal_child,
                                    checkpoint_source=terminal_parent,
                                    private_canaries=tuple(
                                        target.target_id for target in self._targets
                                    ),
                                )
                                if (
                                    terminal_result.archive_feedback
                                    != rolling_archive_feedback
                                    or terminal_result.archive_feedback_sha256
                                    != rolling_preview_result.archive_feedback_sha256
                                ):
                                    raise ValueError(
                                        "terminal receipt preview does not match committed "
                                        "Q1 archive feedback"
                                    ) from error
                                current_checkpoint_bytes = terminal_child.read_bytes()
                            failure_evidence = {
                                "horizon_index": len(rolling_receipts) + 1,
                                "reason": error.reason,
                                "diagnostics": error.diagnostics,
                                "terminal_reason": final_decision.terminal_reason,
                            }
                            rolling_candidate_generation_failures.append(
                                failure_evidence
                            )
                            rolling_update_rows.append(
                                {
                                    "horizon_index": len(rolling_receipts),
                                    "terminal_update": True,
                                    "request_sha256": terminal_result.request_sha256,
                                    "result_sha256": terminal_result.result_sha256,
                                    "checkpoint": asdict(
                                        terminal_result.child_checkpoint
                                    ),
                                    "diagnostics": terminal_result.diagnostics,
                                    "archive_preview_request_sha256": (
                                        rolling_preview_result.request_sha256
                                    ),
                                    "archive_preview_result_sha256": (
                                        rolling_preview_result.result_sha256
                                    ),
                                    "archive_feedback_sha256": (
                                        terminal_result.archive_feedback_sha256
                                    ),
                                    "archive_feedback": [
                                        asdict(row)
                                        for row in terminal_result.archive_feedback
                                    ],
                                    "new_confirmed_track_count": (
                                        current_progress_update.new_confirmed_track_count
                                    ),
                                    "candidate_generation_failure": failure_evidence,
                                }
                            )
                            break
                        rolling_admission = admit_online_candidate_bundle(
                            episode=public_episode,
                            state=rolling_local_map,
                            agents=rolling_agents,
                            bundle=rolling_bundle,
                            map_config=map_config,
                            candidate_config=online_config,
                            cooperation_required=(
                                method.cooperation_requirement == "required"
                            ),
                        )
                        rolling_features = build_public_route_features(
                            episode=public_episode,
                            state=rolling_local_map,
                            bundle=rolling_bundle,
                            admission=rolling_admission,
                            map_config=map_config,
                            search_progress=(
                                current_progress_update.public_progress
                            ),
                        )
                        remaining_budget_s = max(
                            0.0,
                            public_episode.time_budget_s - cumulative_elapsed_s,
                        )
                        rolling_context = PublicContext.from_episode(
                            public_episode,
                            remaining_budget_s=remaining_budget_s,
                            belief_entropy=rolling_local_map.belief_entropy,
                            safety_margin=float(
                                current_receipt.collision_count == 0
                                and current_receipt.guard_intervention_count == 0
                            ),
                            map_staleness_s=0.0,
                            search_progress=(
                                current_progress_update.public_progress
                            ),
                        )
                        rolling_legal_mask = tuple(
                            legal
                            and candidate.expected_cost_s <= remaining_budget_s
                            for legal, candidate in zip(
                                rolling_admission.legal_mask,
                                rolling_bundle.candidates,
                                strict=True,
                            )
                        )
                        hard_safety_failed = bool(
                            current_receipt.collision_count > 0
                            or current_receipt.return_failed
                        )
                        final_decision = decide_rolling_horizon(
                            time_budget_s=public_episode.time_budget_s,
                            cumulative_elapsed_s=cumulative_elapsed_s,
                            cumulative_confirmed_count=len(
                                cumulative_confirmed_set
                            ),
                            formal_n2_count=formal_n2_count,
                            hard_safety_failed=hard_safety_failed,
                            legal_next_action_available=any(
                                rolling_legal_mask
                            ),
                            executed_horizon_count=len(rolling_receipts),
                        )
                        terminal_update = not final_decision.should_continue
                        if terminal_update:
                            rolling_update_request = build_public_update_request(
                                selection_request=current_selection_request,
                                proposal=current_proposal,
                                outcome=current_outcome,
                                child_checkpoint_filename=(
                                    f"horizon-{len(rolling_receipts)}-terminal.pt"
                                ),
                                terminal=True,
                            )
                        else:
                            rolling_update_request = build_public_update_request(
                                selection_request=current_selection_request,
                                proposal=current_proposal,
                                outcome=current_outcome,
                                child_checkpoint_filename=(
                                    f"horizon-{len(rolling_receipts)}-child.pt"
                                ),
                                terminal=False,
                                next_context=rolling_context,
                                next_candidates=rolling_bundle.candidates,
                                next_candidate_public_features=rolling_features,
                                next_legal_mask=rolling_legal_mask,
                            )

                        with tempfile.TemporaryDirectory(
                            prefix="md-qd-swarm-rolling-update-"
                        ) as rolling_workspace:
                            rolling_root = Path(rolling_workspace)
                            parent_path = rolling_root / "parent.pt"
                            parent_path.write_bytes(current_checkpoint_bytes)
                            child_path = (
                                rolling_root
                                / "checkpoints"
                                / rolling_update_request[
                                    "child_checkpoint_filename"
                                ]
                            )
                            rolling_update_result = run_public_update_process(
                                rolling_update_request,
                                workspace=rolling_root / "update-ipc",
                                child_checkpoint_destination=child_path,
                                checkpoint_source=parent_path,
                                private_canaries=tuple(
                                    target.target_id for target in self._targets
                                ),
                            )
                            if (
                                rolling_update_result.archive_feedback
                                != rolling_archive_feedback
                                or rolling_update_result.archive_feedback_sha256
                                != rolling_preview_result.archive_feedback_sha256
                            ):
                                raise ValueError(
                                    "rolling receipt preview does not match committed "
                                    "Q1 archive feedback"
                                )
                            next_checkpoint_bytes = child_path.read_bytes()
                            if terminal_update:
                                rolling_selection_request = None
                                rolling_selection_result = None
                            else:
                                rolling_selection_request = (
                                    build_public_method_request(
                                        episode=public_episode,
                                        method=method,
                                        context=rolling_context,
                                        candidates=rolling_bundle.candidates,
                                        candidate_public_features=rolling_features,
                                        legal_mask=rolling_legal_mask,
                                        policy_seed=policy_seed,
                                        admission_sha256=(
                                            rolling_admission.admission_sha256
                                        ),
                                        deterministic=True,
                                        checkpoint=(
                                            rolling_update_result.child_checkpoint
                                        ),
                                        policy_abi=policy_abi,
                                    )
                                )
                                rolling_selection_result = (
                                    run_public_method_process(
                                        rolling_selection_request,
                                        workspace=(
                                            rolling_root / "select-ipc"
                                        ),
                                        checkpoint_source=child_path,
                                        private_canaries=tuple(
                                            target.target_id
                                            for target in self._targets
                                        ),
                                    )
                                )

                        rolling_update_rows.append(
                            {
                                "horizon_index": len(rolling_receipts),
                                "terminal_update": terminal_update,
                                "request_sha256": (
                                    rolling_update_result.request_sha256
                                ),
                                "result_sha256": (
                                    rolling_update_result.result_sha256
                                ),
                                "checkpoint": asdict(
                                    rolling_update_result.child_checkpoint
                                ),
                                "diagnostics": (
                                    rolling_update_result.diagnostics
                                ),
                                "archive_preview_request_sha256": (
                                    rolling_preview_result.request_sha256
                                ),
                                "archive_preview_result_sha256": (
                                    rolling_preview_result.result_sha256
                                ),
                                "archive_feedback_sha256": (
                                    rolling_update_result.archive_feedback_sha256
                                ),
                                "archive_feedback": [
                                    asdict(row)
                                    for row in rolling_update_result.archive_feedback
                                ],
                                "new_confirmed_track_count": (
                                    current_progress_update.new_confirmed_track_count
                                ),
                            }
                        )
                        current_checkpoint_bytes = next_checkpoint_bytes
                        if terminal_update:
                            break

                        assert rolling_selection_request is not None
                        assert rolling_selection_result is not None
                        rolling_selected_index = (
                            validate_proposal_against_admitted_candidates(
                                rolling_selection_request,
                                rolling_selection_result.proposal,
                            )
                        )
                        next_token = next_action_token(
                            rolling_selection_result.proposal
                        )
                        next_execution, next_receipt, _ = (
                            execute_followup_action(
                                next_token,
                                pose_table=rolling_bundle.pose_table,
                                action_local_map=rolling_local_map,
                                horizon_index=len(rolling_receipts) + 1,
                                elapsed_before_s=cumulative_elapsed_s,
                            )
                        )
                        next_progress = progress_ledger.record_horizon(
                            confirmed_track_ids=(
                                next_receipt.semantic_depth_confirmed_ids
                            ),
                            coverage_evidence=next_execution[
                                "native_realized_coverage"
                            ],
                            elapsed_s=next_receipt.elapsed_s,
                            active_agent_count=public_episode.fleet_size,
                            planned_horizon_count=estimated_horizon_count,
                        )
                        next_execution["episode_progress_after_horizon"] = (
                            asdict(next_progress.public_progress)
                        )
                        next_execution["incremental_confirmed_track_count"] = (
                            next_progress.new_confirmed_track_count
                        )
                        next_execution["public_method_selection"] = {
                            "request_sha256": (
                                rolling_selection_result.request_sha256
                            ),
                            "result_sha256": (
                                rolling_selection_result.result_sha256
                            ),
                            "selected_candidate_index": rolling_selected_index,
                            "selected_candidate_sha256": (
                                rolling_bundle.candidates[
                                    rolling_selected_index
                                ].digest()
                            ),
                            "action_token_sha256": next_token.digest(),
                            "loaded_checkpoint_sha256": (
                                rolling_selection_result.loaded_checkpoint_sha256
                            ),
                        }
                        rolling_executions.append(next_execution)
                        rolling_receipts.append(next_receipt)
                        rolling_tokens.append(next_token)
                        rolling_progress.append(next_progress)
                        cumulative_elapsed_s += float(
                            next_execution["duration_s"]
                        )
                        cumulative_inside_set.update(
                            next_receipt.inside_frustum_ids
                        )
                        cumulative_confirmed_set.update(
                            next_receipt.semantic_depth_confirmed_ids
                        )
                        current_execution = next_execution
                        current_receipt = next_receipt
                        current_proposal = rolling_selection_result.proposal
                        current_token = next_token
                        current_selection_request = rolling_selection_request
                        current_progress_update = next_progress

                    cumulative_inside = sorted(cumulative_inside_set)
                    cumulative_confirmed = sorted(cumulative_confirmed_set)
                    planned_cells = {
                        tuple(row["native_realized_descriptor"]["planned_cell"])
                        for row in rolling_executions
                    }
                    realized_cells = {
                        tuple(row["native_realized_descriptor"]["realized_cell"])
                        for row in rolling_executions
                    }
                    assert final_decision is not None
                    episode_receipt = aggregate_episode_receipts(
                        tuple(rolling_receipts), final_decision
                    )
                    online_update_evidence.update(
                        {
                            "episode_2_execution_performed": True,
                            "episode_2_native_execution": second_execution,
                            "episode_2_receipt_sha256": second_receipt.digest(),
                            "cumulative_elapsed_s": (
                                cumulative_elapsed_s
                            ),
                            "cumulative_inside_frustum_ids": cumulative_inside,
                            "cumulative_semantic_depth_confirmed_ids": (
                                cumulative_confirmed
                            ),
                            "cumulative_n4_count": len(cumulative_inside),
                            "cumulative_n5_count": len(cumulative_confirmed),
                            "episode_1_incremental_confirmed_track_count": (
                                first_progress_update.new_confirmed_track_count
                            ),
                            "episode_2_incremental_confirmed_track_count": (
                                second_progress_update.new_confirmed_track_count
                            ),
                            "episode_2_duplicate_confirmed_track_count": (
                                second_progress_update.duplicate_confirmed_track_count
                            ),
                            "public_search_progress": asdict(
                                current_progress_update.public_progress
                            ),
                            "rolling_horizon_decision": asdict(
                                final_decision
                            ),
                            "rolling_horizon_updates": rolling_update_rows,
                            "rolling_candidate_generation_failures": (
                                rolling_candidate_generation_failures
                            ),
                            "rolling_horizon_executions": rolling_executions[2:],
                            "executed_horizon_count": len(rolling_receipts),
                            "terminal": final_decision.terminal,
                            "task_completed": final_decision.task_completed,
                            "terminal_reason": final_decision.terminal_reason,
                            "remaining_budget_s": (
                                final_decision.remaining_budget_s
                            ),
                            "performance_claim_admitted": False,
                            "native_episode_execution_receipt": {
                                **asdict(episode_receipt),
                                "cumulative_inside_frustum_ids": sorted(
                                    episode_receipt.cumulative_inside_frustum_ids
                                ),
                                "cumulative_confirmed_ids": sorted(
                                    episode_receipt.cumulative_confirmed_ids
                                ),
                                "episode_receipt_sha256": episode_receipt.digest,
                            },
                            "native_rolling_realized_qd": {
                                "formal": False,
                                "executed_horizon_count": len(rolling_receipts),
                                "distinct_action_token_behavior_count": len(
                                    {
                                        row.behavior_digest()
                                        for row in rolling_tokens
                                    }
                                ),
                                "planned_cell_count": len(planned_cells),
                                "realized_cell_count": len(realized_cells),
                                "planned_to_realized_cell_retention": (
                                    len(planned_cells & realized_cells)
                                    / len(planned_cells)
                                ),
                                "realized_to_planned_cell_count_ratio": (
                                    len(realized_cells) / len(planned_cells)
                                ),
                                "realized_descriptor_l2_distance": math.dist(
                                    rolling_receipts[0].realized_descriptor,
                                    rolling_receipts[-1].realized_descriptor,
                                ),
                            },
                        }
                    )
                except NativeExecutionUnavailable as error:
                    online_update_evidence["episode_2_native_execution_failure"] = dict(
                        error.execution_evidence
                    )
                    online_update_evidence["failure"] = (
                        f"{type(error).__name__}: {error}"
                    )
                except Exception as error:
                    online_update_evidence["failure"] = (
                        f"{type(error).__name__}: {error}"
                    )
        execution_evidence["native_online_update_diagnostic"] = (
            online_update_evidence
        )

        receipt_blockers: list[str] = []
        if not perception["episode_n5_admitted"]:
            receipt_blockers.extend(perception["episode_n5_blockers"])
        if not execution_evidence["communication_hold_completed"]:
            receipt_blockers.append("communication transfer hold did not complete")
        if method.cooperation_requirement == "required":
            vertices = {f"agent-{index}" for index in range(public_episode.fleet_size)}
            reached = {"agent-0"}
            changed = True
            edges = {tuple(edge) for edge in communication_evidence["connectivity_edges"]}
            while changed:
                changed = False
                for left, right in edges:
                    if left in reached and right not in reached:
                        reached.add(right)
                        changed = True
                    if right in reached and left not in reached:
                        reached.add(left)
                        changed = True
            if reached != vertices:
                receipt_blockers.append("realized communication graph is disconnected")
        if receipt.energy_j > public_episode.energy_budget_j:
            receipt_blockers.append("native actuator energy proxy exceeds episode budget")
        execution_evidence["native_receipt_assessment"] = assess_native_action_receipt(
            receipt_blockers=receipt_blockers,
            n0_count=len(self._targets),
            n4_count=len(receipt.inside_frustum_ids),
            n5_count=len(receipt.semantic_depth_confirmed_ids),
            formal_n2_available=formal_n2_available,
            formal_n2_count=formal_n2_count,
            action_token_sha256=token.digest(),
            receipt_sha256=receipt.digest(),
        )
        raise NativeExecutionUnavailable(
            "a complete non-formal native ActionReceipt was produced; formal N1/N2, "
            "native task richness and multi-candidate realised-QD gates remain blocked",
            execution_evidence=execution_evidence,
        )

    def close(self) -> None:
        try:
            self._clear_simulation()
        finally:
            self._app.close()


class ProjectIsaacSession:
    """Persistent evaluator-side session that consumes only verified artifacts."""

    def __init__(self, *, runtime: _NativeRuntime | None = None) -> None:
        self._runtime = _PersistentIsaacRuntime() if runtime is None else runtime
        self._active_job_id: str | None = None
        self._active_artifact_hashes: dict[str, str] | None = None

    def reset(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        missing = REQUIRED_NATIVE_ARTIFACT_KINDS - set(artifacts)
        if missing:
            raise ValueError(
                "native session lacks verified artifacts: " + ",".join(sorted(missing))
            )
        before = _artifact_hashes(request, artifacts)
        evidence = dict(self._runtime.reset(request, artifacts))
        after = _artifact_hashes(request, artifacts)
        if before != after:
            raise ValueError("native artifacts changed during reset")
        self._active_job_id = str(request["job_id"])
        self._active_artifact_hashes = after
        return {
            **evidence,
            "verified_artifact_sha256": after,
        }

    def execute(
        self,
        request: Mapping[str, Any],
        artifacts: Mapping[str, Path],
    ) -> Mapping[str, Any]:
        if self._active_job_id != request.get("job_id"):
            raise RuntimeError("native execute called without matching reset evidence")
        current = _artifact_hashes(request, artifacts)
        if current != self._active_artifact_hashes:
            raise ValueError("native artifacts changed between reset and execute")
        return self._runtime.execute(request, artifacts)

    def close(self) -> None:
        self._runtime.close()
