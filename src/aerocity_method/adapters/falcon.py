"""Fail-closed FALCON development contract and runtime evidence parsers."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import (
    read_json_object,
    require_identifier,
    require_sha256,
)

FALCON_RUNTIME_SCHEMA_VERSION = "falcon-runtime-qualification-v1"
FALCON_DEVELOPMENT_SCHEMA_VERSION = "falcon-development-contract-v1"
FALCON_RENDERERS = frozenset({"cuda-pointcloud", "open3d-filament-mesh"})
FALCON_REQUIRED_NODES = frozenset(
    {"/exploration_node", "/map_render_node", "/poscmd_2_odom", "/traj_server"}
)
FALCON_REQUIRED_TOPICS = frozenset(
    {"/planning/pos_cmd", "/uav_simulator/depth_image", "/uav_simulator/odometry"}
)

_COVERAGE_RE = re.compile(r"Coverage:\s*([0-9]+(?:\.[0-9]+)?)")
_PATH_LENGTH_RE = re.compile(r"path length:\s*([0-9]+(?:\.[0-9]+)?)")
_GPU_RE = re.compile(r"GPU Name:\s*(.+)")
_COVERAGE_SAMPLE_RE = re.compile(
    r"Duration:\s*([0-9]+(?:\.[0-9]+)?),\s*Coverage:\s*([0-9]+(?:\.[0-9]+)?)"
)
_FLIGHT_SAMPLE_RE = re.compile(
    r"Flight time:\s*(-?[0-9]+(?:\.[0-9]+)?),\s*path length:\s*([0-9]+(?:\.[0-9]+)?)"
)
_COLLISION_REPLAN_MARKERS = (
    "[TrajServer] Replan type 1: collision detected",
    "[FSM] Replan: collision detected",
    "[FSM] Replan: collision also detected",
)


def _relative_path(value: object, name: str) -> str:
    text = require_identifier(str(value), name)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{name} must be a checkout-relative path")
    return path.as_posix()


@dataclass(frozen=True, slots=True)
class FalconScene:
    scene_id: str
    map_config_path: str
    map_asset_path: str
    map_config_sha256: str
    map_asset_sha256: str
    renderer: str
    qualification_case_id: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FalconScene:
        expected = {
            "scene_id",
            "map_config_path",
            "map_asset_path",
            "map_config_sha256",
            "map_asset_sha256",
            "renderer",
            "qualification_case_id",
        }
        if set(payload) != expected:
            raise ValueError("FALCON scene registry fields mismatch")
        scene = cls(
            scene_id=require_identifier(str(payload["scene_id"]), "scene_id"),
            map_config_path=_relative_path(payload["map_config_path"], "map_config_path"),
            map_asset_path=_relative_path(payload["map_asset_path"], "map_asset_path"),
            map_config_sha256=require_sha256(
                str(payload["map_config_sha256"]), "map_config_sha256"
            ),
            map_asset_sha256=require_sha256(
                str(payload["map_asset_sha256"]), "map_asset_sha256"
            ),
            renderer=str(payload["renderer"]),
            qualification_case_id=require_identifier(
                str(payload["qualification_case_id"]), "qualification_case_id"
            ),
        )
        if scene.renderer not in FALCON_RENDERERS:
            raise ValueError(f"unsupported FALCON renderer {scene.renderer!r}")
        return scene


@dataclass(frozen=True, slots=True)
class FalconProtocol:
    upstream_commit: str
    development_scene_ids: tuple[str, ...]
    validation_scene_ids: tuple[str, ...]
    frozen_test_scene_ids: tuple[str, ...]
    scenes: tuple[FalconScene, ...]
    agent_count: int
    primary_metric: str
    license_status: str
    formal_comparison_allowed: bool
    claim_limit: str
    schema_version: str = FALCON_DEVELOPMENT_SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> FalconProtocol:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "benchmark_id",
            "upstream_commit",
            "mode",
            "splits",
            "scene_registry",
            "agent_count",
            "primary_metric",
            "license_status",
            "formal_comparison_allowed",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("FALCON protocol fields mismatch")
        if payload["schema_version"] != FALCON_DEVELOPMENT_SCHEMA_VERSION:
            raise ValueError("FALCON protocol schema version mismatch")
        if payload["benchmark_id"] != "FALCON":
            raise ValueError("FALCON protocol benchmark_id mismatch")
        if payload["mode"] != "single_uav_3d_development_only":
            raise ValueError("FALCON protocol must remain development-only")
        splits = payload["splits"]
        if not isinstance(splits, dict) or set(splits) != {
            "development",
            "validation",
            "frozen_test",
        }:
            raise ValueError("FALCON split fields mismatch")
        protocol = cls(
            upstream_commit=str(payload["upstream_commit"]),
            development_scene_ids=tuple(str(value) for value in splits["development"]),
            validation_scene_ids=tuple(str(value) for value in splits["validation"]),
            frozen_test_scene_ids=tuple(str(value) for value in splits["frozen_test"]),
            scenes=tuple(FalconScene.from_dict(row) for row in payload["scene_registry"]),
            agent_count=int(payload["agent_count"]),
            primary_metric=str(payload["primary_metric"]),
            license_status=str(payload["license_status"]),
            formal_comparison_allowed=payload["formal_comparison_allowed"],
            claim_limit=str(payload["claim_limit"]),
        )
        protocol._validate()
        return protocol

    def _validate(self) -> None:
        if len(self.upstream_commit) != 40 or any(
            character not in "0123456789abcdef" for character in self.upstream_commit
        ):
            raise ValueError("FALCON protocol requires a full lowercase upstream commit")
        if self.agent_count != 1:
            raise ValueError("the official FALCON development contract is single-UAV only")
        if self.primary_metric != "coverage_gain_auc_time_m3":
            raise ValueError("FALCON primary metric changed without a schema revision")
        if self.license_status != "unresolved":
            raise ValueError("FALCON root source licensing has not been resolved")
        if not isinstance(self.formal_comparison_allowed, bool):
            raise ValueError("formal_comparison_allowed must be boolean")
        if self.formal_comparison_allowed:
            raise ValueError("FALCON cannot be admitted for formal comparison yet")
        if not self.claim_limit.strip():
            raise ValueError("FALCON claim_limit must be explicit")

        scene_ids = tuple(scene.scene_id for scene in self.scenes)
        if not scene_ids or len(scene_ids) != len(set(scene_ids)):
            raise ValueError("FALCON scene registry must be non-empty and unique")
        split_ids = (
            self.development_scene_ids
            + self.validation_scene_ids
            + self.frozen_test_scene_ids
        )
        if len(split_ids) != len(set(split_ids)) or set(split_ids) != set(scene_ids):
            raise ValueError("FALCON splits must be disjoint and cover the scene registry")
        if self.validation_scene_ids or self.frozen_test_scene_ids:
            raise ValueError(
                "the two inspected upstream 3D scenes cannot be relabeled as unseen holdout"
            )
        if not self.development_scene_ids:
            raise ValueError("FALCON requires at least one development scene")

    def scene(self, scene_id: str) -> FalconScene:
        for scene in self.scenes:
            if scene.scene_id == scene_id:
                return scene
        raise KeyError(scene_id)

    def audit_checkout(self, checkout: Path) -> dict[str, object]:
        if not checkout.is_dir():
            return {
                "schema_version": "falcon-development-audit-v1",
                "status": "NOT_DEPLOYED",
                "development_ready": False,
                "confirmatory_ready": False,
                "anti_leakage_status": "not_run",
                "license_status": self.license_status,
                "agent_count": self.agent_count,
                "splits": {
                    "development": list(self.development_scene_ids),
                    "validation": list(self.validation_scene_ids),
                    "frozen_test": list(self.frozen_test_scene_ids),
                },
                "scenes": [],
                "errors": ["CHECKOUT_MISSING"],
                "claim_limit": self.claim_limit,
            }
        errors: list[str] = []
        rows: list[dict[str, object]] = []
        for scene in self.scenes:
            artifacts = []
            for label, relative, expected_hash in (
                ("map_config", scene.map_config_path, scene.map_config_sha256),
                ("map_asset", scene.map_asset_path, scene.map_asset_sha256),
            ):
                path = checkout / relative
                observed_hash = (
                    hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                )
                matches = observed_hash == expected_hash
                artifacts.append(
                    {
                        "kind": label,
                        "path": relative,
                        "exists": path.is_file(),
                        "sha256": observed_hash,
                        "matches_locked_hash": matches,
                    }
                )
                if not matches:
                    errors.append(f"{scene.scene_id.upper()}_{label.upper()}_MISMATCH")
            rows.append(
                {
                    "scene_id": scene.scene_id,
                    "renderer": scene.renderer,
                    "usage": "development",
                    "qualification_case_id": scene.qualification_case_id,
                    "artifacts": artifacts,
                }
            )
        return {
            "schema_version": "falcon-development-audit-v1",
            "status": "PASS_WITH_LIMITS" if not errors else "FAIL",
            "development_ready": not errors,
            "confirmatory_ready": False,
            "anti_leakage_status": "not_run",
            "license_status": self.license_status,
            "agent_count": self.agent_count,
            "splits": {
                "development": list(self.development_scene_ids),
                "validation": list(self.validation_scene_ids),
                "frozen_test": list(self.frozen_test_scene_ids),
            },
            "scenes": rows,
            "errors": sorted(set(errors)),
            "claim_limit": self.claim_limit,
        }


@dataclass(frozen=True, slots=True)
class FalconEpisodeMetrics:
    episode_duration_s: float
    coverage_initial_m3: float
    coverage_final_m3: float
    coverage_gain_m3: float
    coverage_gain_auc_time_m3: float
    coverage_gain_rate_m3_per_s: float
    path_length_m: float
    coverage_gain_per_path_m2: float
    coverage_sample_count: int
    flight_sample_count: int
    fsm_deadline_overrun_count: int
    trajectory_lower_bound_warning_count: int
    collision_replan_warning_count: int
    exploration_finished: bool

    @classmethod
    def from_log(cls, launch_log: str) -> FalconEpisodeMetrics:
        if "process has died" in launch_log:
            raise ValueError("FALCON episode log contains a dead ROS process")
        coverage_samples = tuple(
            (float(duration), float(coverage))
            for duration, coverage in _COVERAGE_SAMPLE_RE.findall(launch_log)
        )
        if len(coverage_samples) < 2:
            raise ValueError("FALCON episode requires at least two timed coverage samples")
        durations = tuple(row[0] for row in coverage_samples)
        coverages = tuple(row[1] for row in coverage_samples)
        if any(right < left for left, right in zip(durations[:-1], durations[1:], strict=True)):
            raise ValueError("FALCON coverage timestamps must be non-decreasing")
        if any(
            right + 1e-9 < left
            for left, right in zip(coverages[:-1], coverages[1:], strict=True)
        ):
            raise ValueError("FALCON cumulative coverage must be non-decreasing")
        episode_duration = durations[-1] - durations[0]
        if episode_duration <= 0.0:
            raise ValueError("FALCON episode duration must be positive")

        initial_coverage = coverages[0]
        final_coverage = coverages[-1]
        gain = final_coverage - initial_coverage
        if gain <= 0.0:
            raise ValueError("FALCON episode coverage must increase")
        gain_area = sum(
            (right_t - left_t)
            * ((left_c - initial_coverage) + (right_c - initial_coverage))
            / 2.0
            for left_t, right_t, left_c, right_c in zip(
                durations[:-1], durations[1:], coverages[:-1], coverages[1:], strict=True
            )
        )

        flight_samples = tuple(
            (float(duration), float(length))
            for duration, length in _FLIGHT_SAMPLE_RE.findall(launch_log)
            if float(duration) >= 0.0
        )
        if not flight_samples:
            raise ValueError("FALCON episode requires non-negative flight samples")
        flight_times = tuple(row[0] for row in flight_samples)
        path_lengths = tuple(row[1] for row in flight_samples)
        if any(
            right < left
            for left, right in zip(flight_times[:-1], flight_times[1:], strict=True)
        ):
            raise ValueError("FALCON flight timestamps must be non-decreasing")
        if any(
            right + 1e-9 < left
            for left, right in zip(path_lengths[:-1], path_lengths[1:], strict=True)
        ):
            raise ValueError("FALCON cumulative path length must be non-decreasing")
        path_length = path_lengths[-1]
        if path_length <= 0.0:
            raise ValueError("FALCON episode path length must be positive")

        metrics = cls(
            episode_duration_s=episode_duration,
            coverage_initial_m3=initial_coverage,
            coverage_final_m3=final_coverage,
            coverage_gain_m3=gain,
            coverage_gain_auc_time_m3=gain_area / episode_duration,
            coverage_gain_rate_m3_per_s=gain / episode_duration,
            path_length_m=path_length,
            coverage_gain_per_path_m2=gain / path_length,
            coverage_sample_count=len(coverage_samples),
            flight_sample_count=len(flight_samples),
            fsm_deadline_overrun_count=launch_log.count("[FSM] Total time too long!"),
            trajectory_lower_bound_warning_count=launch_log.count(
                "Time lower bound not satified"
            ),
            collision_replan_warning_count=sum(
                launch_log.count(marker) for marker in _COLLISION_REPLAN_MARKERS
            ),
            exploration_finished="Exploration finished" in launch_log,
        )
        if any(
            not math.isfinite(value)
            for value in (
                metrics.episode_duration_s,
                metrics.coverage_initial_m3,
                metrics.coverage_final_m3,
                metrics.coverage_gain_auc_time_m3,
                metrics.coverage_gain_rate_m3_per_s,
                metrics.path_length_m,
                metrics.coverage_gain_per_path_m2,
            )
        ):
            raise ValueError("FALCON episode metrics must be finite")
        return metrics

    def to_dict(self) -> dict[str, object]:
        return {
            "episode_duration_s": self.episode_duration_s,
            "coverage_initial_m3": self.coverage_initial_m3,
            "coverage_final_m3": self.coverage_final_m3,
            "coverage_gain_m3": self.coverage_gain_m3,
            "coverage_gain_auc_time_m3": self.coverage_gain_auc_time_m3,
            "coverage_gain_rate_m3_per_s": self.coverage_gain_rate_m3_per_s,
            "path_length_m": self.path_length_m,
            "coverage_gain_per_path_m2": self.coverage_gain_per_path_m2,
            "coverage_sample_count": self.coverage_sample_count,
            "flight_sample_count": self.flight_sample_count,
            "fsm_deadline_overrun_count": self.fsm_deadline_overrun_count,
            "trajectory_lower_bound_warning_count": (
                self.trajectory_lower_bound_warning_count
            ),
            "collision_replan_warning_count": self.collision_replan_warning_count,
            "exploration_finished": self.exploration_finished,
        }


def _text(path: Path) -> str:
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def _lines(path: Path) -> set[str]:
    return {line.strip() for line in _text(path).splitlines() if line.strip()}


def _artifact(path: Path, root: Path) -> dict[str, object]:
    if not path.is_file():
        return {
            "path": str(path.relative_to(root)).replace("\\", "/"),
            "exists": False,
            "bytes": 0,
            "sha256": None,
        }
    payload = path.read_bytes()
    return {
        "path": str(path.relative_to(root)).replace("\\", "/"),
        "exists": True,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def summarize_falcon_runtime(
    evidence_dir: Path,
    *,
    root: Path,
    case_id: str,
    map_name: str,
    renderer: str,
    container_inspect: list[dict[str, Any]],
    source_commit: str,
    runtime_adaptations: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Summarize a completed runtime smoke without overstating benchmark scope."""

    if renderer not in FALCON_RENDERERS:
        raise ValueError(f"unsupported FALCON renderer {renderer!r}")
    if len(container_inspect) != 1:
        raise ValueError("expected exactly one FALCON runtime container")

    inspect_row = container_inspect[0]
    state = inspect_row["State"]
    launch_log = _text(evidence_dir / "roslaunch.log")
    final_nodes = _lines(evidence_dir / "nodes-final.txt")
    final_topics = _lines(evidence_dir / "topics-final.txt")
    samples = {
        "depth": bool(_text(evidence_dir / "depth-sample.txt").strip()),
        "odometry": bool(_text(evidence_dir / "odometry-sample.txt").strip()),
        "position_command": bool(
            _text(evidence_dir / "position-command-sample.txt").strip()
        ),
    }
    coverages = [float(value) for value in _COVERAGE_RE.findall(launch_log)]
    path_lengths = [float(value) for value in _PATH_LENGTH_RE.findall(launch_log)]
    gpu_match = _GPU_RE.search(launch_log)

    required_nodes_alive = FALCON_REQUIRED_NODES.issubset(final_nodes)
    required_topics_present = FALCON_REQUIRED_TOPICS.issubset(final_topics)
    samples_present = all(samples.values())
    process_died = "process has died" in launch_log
    map_referenced = map_name in launch_log
    coverage_initial = coverages[0] if coverages else None
    coverage_max = max(coverages) if coverages else None
    coverage_delta = (
        coverage_max - coverage_initial
        if coverage_initial is not None and coverage_max is not None
        else None
    )
    path_length_max = max(path_lengths) if path_lengths else None

    checks = {
        "container_exit_zero": int(state["ExitCode"]) == 0,
        "not_oom_killed": not bool(state["OOMKilled"]),
        "required_nodes_alive": required_nodes_alive,
        "required_topics_present": required_topics_present,
        "required_samples_present": samples_present,
        "no_process_died": not process_died,
        "map_referenced": map_referenced,
        "coverage_increased": coverage_delta is not None and coverage_delta > 0.0,
        "path_length_increased": path_length_max is not None and path_length_max > 0.0,
    }
    failures = sorted(name for name, passed in checks.items() if not passed)

    artifact_names = (
        "roslaunch.log",
        "nodes.txt",
        "nodes-final.txt",
        "topics.txt",
        "topics-final.txt",
        "depth-sample.txt",
        "odometry-sample.txt",
        "position-command-sample.txt",
        "container-inspect.json",
    )
    artifacts = [_artifact(evidence_dir / name, root) for name in artifact_names]

    return {
        "schema_version": FALCON_RUNTIME_SCHEMA_VERSION,
        "case_id": case_id,
        "map_name": map_name,
        "spatial_dimension": 3,
        "renderer": renderer,
        "container": inspect_row["Name"].lstrip("/"),
        "container_id": inspect_row["Id"],
        "image": inspect_row["Config"]["Image"],
        "image_id": inspect_row["Image"],
        "exit_code": int(state["ExitCode"]),
        "oom_killed": bool(state["OOMKilled"]),
        "source_commit": source_commit,
        "runtime_adaptations": list(runtime_adaptations),
        "gpu_name": gpu_match.group(1).strip() if gpu_match else None,
        "required_nodes": sorted(FALCON_REQUIRED_NODES),
        "final_nodes": sorted(final_nodes),
        "required_topics": sorted(FALCON_REQUIRED_TOPICS),
        "samples": samples,
        "coverage_initial": coverage_initial,
        "coverage_max": coverage_max,
        "coverage_delta": coverage_delta,
        "path_length_max_m": path_length_max,
        "fsm_deadline_overrun_count": launch_log.count("[FSM] Total time too long!"),
        "trajectory_lower_bound_warning_count": launch_log.count(
            "Time lower bound not satified"
        ),
        "shutdown_lock_warning": "boost: mutex lock failed" in launch_log,
        "checks": checks,
        "failures": failures,
        "artifacts": artifacts,
        "status": "PASS" if not failures else "FAIL",
        "claim_limit": (
            "Single-UAV 3D FALCON runtime evidence only; it does not establish "
            "multi-UAV, fault, QD, RL, target-search, or licensing readiness."
        ),
    }
