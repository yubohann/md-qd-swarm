from __future__ import annotations

import pytest

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    build_public_candidate_pool,
    fixed_altitude_frontiers,
    identity_path_guard,
)
from aerocity_method.adapters.mapex_bev import (
    BEVCandidateEvidence,
    select_mapex_style_bev_candidate,
)
from aerocity_method.contracts.models import PublicMethodContext


def _pool():
    context = PublicMethodContext(
        context_id="bev-context",
        episode_id="episode0",
        decision_id="decision0",
        agent_features=(("uav0", (0.0,)), ("uav1", (0.0,))),
        public_features=(("coverage", 0.2),),
        budget=(("time_remaining_s", 20.0),),
    )
    frontiers = fixed_altitude_frontiers(
        (
            PublicFrontier("frontier0", (1.0, 1.0, 0.5), 0.8, 0.1),
            PublicFrontier("frontier1", (4.0, 1.0, 4.0), 0.9, 0.2),
            PublicFrontier("frontier2", (2.0, -2.0, 2.0), 0.4, 0.1),
        ),
        altitude_m=1.25,
    )
    state = PublicSearchState(
        context=context,
        agents=(
            PublicAgentPose("uav0", (0.0, 0.0, 1.25), 0.9, 1),
            PublicAgentPose("uav1", (3.0, 0.0, 1.25), 0.7, 1),
        ),
        frontiers=frontiers,
        decision_start_s=0.0,
        decision_duration_s=10.0,
        transit_timing_model=ConservativeTransitTimingModel("unit-test", 2.0, 0.0),
        observe_dwell_s=0.5,
    )
    return build_public_candidate_pool(state, identity_path_guard, candidate_limit=3)


def _evidence(pool):
    return tuple(
        BEVCandidateEvidence(
            candidate_id=row.candidate_id,
            context_hash=row.context_hash,
            planar_path_length_m=float(index + 1),
            predicted_path_occupancy_variance=float(10 - index),
        )
        for index, row in enumerate(pool)
    )


def test_mapex_style_controls_select_only_from_the_common_fixed_altitude_pool():
    pool = _pool()
    evidence = _evidence(pool)
    nearest, nearest_record = select_mapex_style_bev_candidate("nearest", pool, evidence)
    upen, upen_record = select_mapex_style_bev_candidate("upen", pool, evidence)
    assert nearest.candidate_id == pool[0].candidate_id
    assert upen.candidate_id == pool[0].candidate_id
    assert {candidate_id for candidate_id, _ in nearest_record.scores} == {
        row.candidate_id for row in pool
    }
    assert nearest_record.selected_manifest_hash == nearest.manifest_hash
    assert upen_record.selected_manifest_hash == upen.manifest_hash


def test_bev_selector_rejects_a_changed_denominator_or_context():
    pool = _pool()
    with pytest.raises(ValueError, match="common candidate denominator"):
        select_mapex_style_bev_candidate("nearest", pool, _evidence(pool)[:-1])
    broken = list(_evidence(pool))
    broken[0] = BEVCandidateEvidence(
        candidate_id=broken[0].candidate_id,
        context_hash="0" * 64,
        planar_path_length_m=broken[0].planar_path_length_m,
        predicted_path_occupancy_variance=broken[0].predicted_path_occupancy_variance,
    )
    with pytest.raises(ValueError, match="context"):
        select_mapex_style_bev_candidate("upen", pool, broken)


def test_bev_selector_requires_public_prediction_ensemble_provenance():
    pool = _pool()
    with pytest.raises(ValueError, match="public prediction ensemble"):
        BEVCandidateEvidence(
            candidate_id=pool[0].candidate_id,
            context_hash=pool[0].context_hash,
            planar_path_length_m=1.0,
            predicted_path_occupancy_variance=1.0,
            evidence_source="evaluator_truth_map",
        )
