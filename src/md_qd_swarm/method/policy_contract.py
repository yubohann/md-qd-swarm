"""Episode-independent identity for the executable RB-SF-SAC policy."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from typing import Any

from ..contracts import MethodSpec
from .rb_sf_sac import RBSFSACConfig

POLICY_ABI_SCHEMA = "md-qd-swarm.rb-sf-sac-policy-abi"
FEATURE_NORMALIZER_ID = "fixed-public-relative-feature-scaling"
CONTEXT_ENCODER_ID = "public-context-with-cumulative-search-progress-v2"
CANDIDATE_ENCODER_ID = "joint-route-candidate-with-contextual-lcb-realized-archive-v5"
PUBLIC_ROUTE_FEATURE_ENCODER_ID = "public-route-geometry-n3-novelty-and-hold-v3"
CANDIDATE_SET_NETWORK_ID = "masked-legal-deepsets-v1"

CONTEXT_FEATURE_DIM = 93
BASE_CANDIDATE_FEATURE_DIM = 10
PUBLIC_ROUTE_FEATURE_DIM = 83
QD_ARCHIVE_FEATURE_DIM = 2
CANDIDATE_FEATURE_DIM = (
    BASE_CANDIDATE_FEATURE_DIM + PUBLIC_ROUTE_FEATURE_DIM + QD_ARCHIVE_FEATURE_DIM
)
REALIZED_BEHAVIOR_DIM = 4
SAFETY_COST_DIM = 5

DEFAULT_REPLAY_CAPACITY = 4096
DEFAULT_BATCH_SIZE = 64


@dataclass(frozen=True, slots=True)
class PublicRouteFeatures:
    """Target-free route geometry and N3 facts supplied to the policy."""

    candidate_sha256: str
    geometry_available: bool
    minimum_obstacle_clearance_fraction: float
    minimum_inter_agent_clearance_fraction: float
    communication_graph_connected: bool
    recomputed_cost_fraction: float
    route_coordinate_mean: tuple[float, float, float]
    route_coordinate_std: tuple[float, float, float]
    route_spatial_histogram: tuple[float, ...]
    route_altitude_histogram: tuple[float, ...]
    frontier_information_fraction: float
    hold_agent_fraction: float = 0.0
    spatial_novelty_fraction: float = 1.0
    altitude_novelty_fraction: float = 1.0
    revisit_fraction: float = 0.0

    def __post_init__(self) -> None:
        if len(self.candidate_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.candidate_sha256
        ):
            raise ValueError("public route features require a candidate SHA-256 digest")
        if not isinstance(self.geometry_available, bool) or not isinstance(
            self.communication_graph_connected, bool
        ):
            raise ValueError("public route feature flags must be boolean")
        tuple_fields = {
            "route_coordinate_mean": (self.route_coordinate_mean, 3),
            "route_coordinate_std": (self.route_coordinate_std, 3),
            "route_spatial_histogram": (self.route_spatial_histogram, 64),
            "route_altitude_histogram": (self.route_altitude_histogram, 4),
        }
        for name, (raw, expected) in tuple_fields.items():
            values = tuple(float(value) for value in raw)
            if len(values) != expected or any(
                not math.isfinite(value) or not 0.0 <= value <= 1.0
                for value in values
            ):
                raise ValueError(f"{name} must contain {expected} finite fractions")
            object.__setattr__(self, name, values)
        for name in (
            "minimum_obstacle_clearance_fraction",
            "minimum_inter_agent_clearance_fraction",
            "recomputed_cost_fraction",
            "frontier_information_fraction",
            "hold_agent_fraction",
            "spatial_novelty_fraction",
            "altitude_novelty_fraction",
            "revisit_fraction",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be a finite fraction")
            object.__setattr__(self, name, value)
        if self.geometry_available:
            if not math.isclose(
                sum(self.route_spatial_histogram), 1.0, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError("available route spatial histogram must sum to one")
            if not math.isclose(
                sum(self.route_altitude_histogram), 1.0, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError("available route altitude histogram must sum to one")

    def vector(self) -> tuple[float, ...]:
        values = (
            float(self.geometry_available),
            self.minimum_obstacle_clearance_fraction,
            self.minimum_inter_agent_clearance_fraction,
            float(self.communication_graph_connected),
            self.recomputed_cost_fraction,
            *self.route_coordinate_mean,
            *self.route_coordinate_std,
            *self.route_spatial_histogram,
            *self.route_altitude_histogram,
            self.frontier_information_fraction,
            self.spatial_novelty_fraction,
            self.altitude_novelty_fraction,
            self.revisit_fraction,
        )
        if len(values) != PUBLIC_ROUTE_FEATURE_DIM:
            raise AssertionError("public route feature vector contradicts the policy ABI")
        return values


def unavailable_public_route_features(candidate_sha256: str) -> PublicRouteFeatures:
    """Create an explicit unavailable sidecar for isolated non-native unit fixtures."""

    return PublicRouteFeatures(
        candidate_sha256=candidate_sha256,
        geometry_available=False,
        minimum_obstacle_clearance_fraction=0.0,
        minimum_inter_agent_clearance_fraction=0.0,
        communication_graph_connected=False,
        recomputed_cost_fraction=0.0,
        route_coordinate_mean=(0.0, 0.0, 0.0),
        route_coordinate_std=(0.0, 0.0, 0.0),
        route_spatial_histogram=(0.0,) * 64,
        route_altitude_histogram=(0.0,) * 4,
        frontier_information_fraction=0.0,
        hold_agent_fraction=0.0,
        spatial_novelty_fraction=0.0,
        altitude_novelty_fraction=0.0,
        revisit_fraction=0.0,
    )


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def policy_abi_payload_sha256(payload: Any) -> str:
    """Hash a policy ABI using the ABI's stable, newline-free canonical form."""
    return _canonical_sha256(payload)


def default_rb_sf_sac_config(*, device: str = "cpu") -> RBSFSACConfig:
    return RBSFSACConfig(
        context_dim=CONTEXT_FEATURE_DIM,
        candidate_dim=CANDIDATE_FEATURE_DIM,
        behavior_dim=REALIZED_BEHAVIOR_DIM,
        cost_dim=SAFETY_COST_DIM,
        hidden_dim=128,
        gamma=0.97,
        duration_unit_s=30.0,
        behavior_preferences=(0.15, 0.15, -0.05, 0.10),
        cost_budgets=(0.0, 0.10, 0.80, 0.80, 0.0),
        device=device,
    )


def rb_sf_sac_policy_abi_payload(
    method: MethodSpec,
    config: RBSFSACConfig,
    *,
    replay_capacity: int = DEFAULT_REPLAY_CAPACITY,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Any]:
    """Describe every policy-affecting contract without binding one episode."""
    if replay_capacity < 1 or batch_size < 1:
        raise ValueError("replay capacity and batch size must be positive")
    return {
        "schema": POLICY_ABI_SCHEMA,
        "algorithm_id": "rb-sf-sac",
        "method": {
            "method_id": method.method_id,
            "method_version": method.method_version,
            "factor_arm": method.factor_arm,
            "descriptor_bins": method.descriptor_bins,
            "context_bins": method.context_bins,
            "cooperation_requirement": method.cooperation_requirement,
            "candidate_budget": method.candidate_budget,
            "archive_parent_fraction": method.archive_parent_fraction,
        },
        "rb_sf_sac_config": asdict(config),
        "feature_contract": {
            "context_encoder": CONTEXT_ENCODER_ID,
            "candidate_encoder": CANDIDATE_ENCODER_ID,
            "public_route_feature_encoder": PUBLIC_ROUTE_FEATURE_ENCODER_ID,
            "candidate_set_network": CANDIDATE_SET_NETWORK_ID,
            "normalizer": FEATURE_NORMALIZER_ID,
            "context_dim": CONTEXT_FEATURE_DIM,
            "candidate_dim": CANDIDATE_FEATURE_DIM,
            "base_candidate_dim": BASE_CANDIDATE_FEATURE_DIM,
            "public_route_feature_dim": PUBLIC_ROUTE_FEATURE_DIM,
            "qd_archive_feature_dim": QD_ARCHIVE_FEATURE_DIM,
            "realized_behavior_dim": REALIZED_BEHAVIOR_DIM,
            "safety_cost_dim": SAFETY_COST_DIM,
        },
        "training_contract": {
            "replay_capacity": replay_capacity,
            "batch_size": batch_size,
        },
        # These fields belong to the retained R-light selector, not RB-SF-SAC.
        # Recording that boundary prevents their historical values from being
        # mistaken for the neural optimizer configuration.
        "legacy_r_light_parameters": {
            "used_by_rb_sf_sac": False,
            "rl_discount": method.rl_discount,
            "rl_learning_rate": method.rl_learning_rate,
        },
    }


def rb_sf_sac_policy_abi_sha256(
    method: MethodSpec,
    config: RBSFSACConfig,
    *,
    replay_capacity: int = DEFAULT_REPLAY_CAPACITY,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> str:
    return _canonical_sha256(
        rb_sf_sac_policy_abi_payload(
            method,
            config,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
        )
    )


def bind_rb_sf_sac_policy_abi(
    method: MethodSpec,
    *,
    config: RBSFSACConfig | None = None,
    replay_capacity: int = DEFAULT_REPLAY_CAPACITY,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> MethodSpec:
    """Return a MethodSpec whose hash commits to the executable neural policy."""
    if method.policy_abi_sha256 is not None:
        raise ValueError("method already has a policy ABI binding")
    resolved = config or default_rb_sf_sac_config()
    digest = rb_sf_sac_policy_abi_sha256(
        method,
        resolved,
        replay_capacity=replay_capacity,
        batch_size=batch_size,
    )
    return replace(method, policy_abi_sha256=digest)


def validate_rb_sf_sac_policy_abi(
    method: MethodSpec,
    config: RBSFSACConfig,
    *,
    replay_capacity: int,
    batch_size: int,
) -> str:
    expected = rb_sf_sac_policy_abi_sha256(
        method,
        config,
        replay_capacity=replay_capacity,
        batch_size=batch_size,
    )
    if method.policy_abi_sha256 != expected:
        raise ValueError("MethodSpec policy ABI does not match the executable RB-SF-SAC policy")
    return expected
