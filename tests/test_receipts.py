import math
from dataclasses import replace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ActionProposal,
    ActionReceipt,
    ActionToken,
    ReceiptBuilder,
    authorize_action,
    realized_descriptor_evidence_hash,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def make_token() -> ActionToken:
    return ActionToken(
        action_id="action-1",
        episode_hash=HASH_A,
        episode_public_hash=HASH_B,
        method_hash=HASH_A,
        context_hash=HASH_B,
        action_budget_s=120.0,
        descriptor=(0.1, 0.2, 0.3),
        agent_route_pose_ids=(("p0",), ("p1",)),
        agent_route_headings_deg=((0.0,), (180.0,)),
    )


def test_token_requires_complete_per_agent_heading_commands() -> None:
    with pytest.raises(ValueError, match="heading chain"):
        ActionToken(
            "a",
            HASH_A,
            HASH_B,
            HASH_A,
            HASH_B,
            120.0,
            (0.1, 0.2, 0.3),
            (("p0",),),
            (),
        )
    with pytest.raises(ValueError, match="one heading"):
        ActionToken(
            "a",
            HASH_A,
            HASH_B,
            HASH_A,
            HASH_B,
            120.0,
            (0.1, 0.2, 0.3),
            (("p0", "p1"),),
            ((0.0,),),
        )


def test_behavior_digest_ignores_only_sequence_action_id() -> None:
    token = make_token()
    renamed = replace(token, action_id="action-2")
    rerouted = replace(token, agent_route_pose_ids=(("other",), ("p1",)))

    assert token.digest() != renamed.digest()
    assert token.behavior_digest() == renamed.behavior_digest()
    assert token.behavior_digest() != rerouted.behavior_digest()


def test_receipt_requires_ordered_lifecycle_and_episode_binding() -> None:
    token = make_token()
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    with pytest.raises(ValueError):
        builder.advance("applied")
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(
        {"t0"},
        {"t0"},
        2.0,
        communication_bytes=1024,
        communication_latency_ms=35.0,
        communication_packet_loss_rate=0.1,
        map_staleness_s=0.5,
        connectivity_edges=(("uav-0", "uav-1"),),
    ).build()
    assert receipt.is_complete()
    assert receipt.episode_hash == token.episode_hash
    assert receipt.token_digest == token.digest()
    assert len(receipt.digest()) == 64


def test_receipt_builder_rejects_unmarked_direct_target_id_injection() -> None:
    builder = ReceiptBuilder(make_token())
    for stage in LIFECYCLE:
        builder.advance(stage)
    with pytest.raises(ValueError, match="test-only"):
        builder.observe({"t0"}, {"t0"}, 1.0)


def test_realized_descriptor_is_bound_to_applied_geometry() -> None:
    descriptor, digest = realized_descriptor_evidence_hash(
        [[(0.0, 0.0, 1.0), (2.0, 0.0, 3.0)]],
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(4.0, 4.0, 4.0),
        successful_communication_events=1,
        commanded_communication_events=2,
    )
    assert descriptor == pytest.approx((0.25, 0.0, 0.5), abs=1e-5)
    assert len(digest) == 64


def test_realized_descriptor_uses_arrivals_but_hashes_the_full_trajectory() -> None:
    arrivals = [[(0.0, 0.0, 1.0), (2.0, 0.0, 3.0)]]
    first, first_hash = realized_descriptor_evidence_hash(
        [[(0.0, 0.0, 1.0), (1.0, 0.0, 2.0), (2.0, 0.0, 3.0)]],
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(4.0, 4.0, 4.0),
        descriptor_agent_positions=arrivals,
    )
    second, second_hash = realized_descriptor_evidence_hash(
        [[(0.0, 0.0, 1.0), (1.0, 1.0, 2.0), (2.0, 0.0, 3.0)]],
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(4.0, 4.0, 4.0),
        descriptor_agent_positions=arrivals,
    )

    assert first == second
    assert first_hash != second_hash


def test_communication_outcomes_bind_but_do_not_define_spatial_qd_coordinates() -> None:
    positions = [[(0.0, 0.0, 1.0), (2.0, 0.0, 3.0)]]
    sparse, sparse_hash = realized_descriptor_evidence_hash(
        positions,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(4.0, 4.0, 4.0),
        successful_communication_events=1,
        commanded_communication_events=4,
    )
    dense, dense_hash = realized_descriptor_evidence_hash(
        positions,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(4.0, 4.0, 4.0),
        successful_communication_events=2,
        commanded_communication_events=4,
    )

    assert sparse == dense
    assert sparse_hash != dense_hash


@pytest.mark.parametrize(
    "bad_positions",
    [
        [[(0.0, 1.0)]],
        [[(0.0, 1.0, 2.0, 3.0)]],
        [[(0.0, math.nan, 2.0)]],
    ],
)
def test_realized_descriptor_rejects_nonfinite_or_non3d_applied_poses(bad_positions) -> None:
    with pytest.raises(ValueError, match="applied pose"):
        realized_descriptor_evidence_hash(
            bad_positions,
            bounds_min=(0.0, 0.0, 0.0),
            bounds_max=(4.0, 4.0, 4.0),
        )


def test_realized_descriptor_rejects_fractional_communication_counts() -> None:
    with pytest.raises(ValueError, match="commanded_communication_events"):
        realized_descriptor_evidence_hash(
            [[(0.0, 0.0, 0.0)]],
            bounds_min=(0.0, 0.0, 0.0),
            bounds_max=(4.0, 4.0, 4.0),
            commanded_communication_events=1.5,
        )


def test_project_outcome_rejects_receipt_without_realized_descriptor_evidence() -> None:
    token = make_token()
    proposal = ActionProposal(
        "action-1", HASH_B, HASH_A, HASH_B, 120.0, (0.1, 0.2, 0.3),
        (("p0",), ("p1",)), ((0.0,), (180.0,)),
    )
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    # A direct fixture has evidence; clearing it simulates the old native
    # path, which must fail closed instead of collapsing into descriptor zero.
    receipt = builder.observe(set(), set(), 1.0).build()
    object.__setattr__(receipt, "realized_descriptor_source", "missing")
    with pytest.raises(ValueError, match="descriptor evidence"):
        from md_qd_swarm.runtime.receipts import project_outcome

        project_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset(),
            detector_track_count=0,
            detector_confirmed_track_count=0,
            detector_new_confirmed_track_count=0,
            detector_evidence_sha256=HASH_A,
        )


def test_native_descriptor_source_requires_applied_samples_and_digest() -> None:
    builder = ReceiptBuilder(make_token())
    for stage in LIFECYCLE:
        builder.advance(stage)
    with pytest.raises(ValueError, match="native descriptor requires samples"):
        builder._record_observation(
            set(),
            set(),
            1.0,
            realized_descriptor_source="native-applied-pose-v1",
        ).build()


@pytest.mark.parametrize("bad_value", [-1.0, math.inf, math.nan])
def test_direct_receipt_construction_rejects_invalid_telemetry(bad_value: float) -> None:
    token = make_token()
    with pytest.raises(ValueError):
        ActionReceipt(token.episode_hash, token.digest(), LIFECYCLE, elapsed_s=bad_value)


def test_direct_receipt_construction_rejects_incomplete_or_inconsistent_evidence() -> None:
    token = make_token()
    with pytest.raises(ValueError, match="complete lifecycle"):
        ActionReceipt(token.episode_hash, token.digest(), LIFECYCLE[:-1])
    with pytest.raises(ValueError, match="inside the camera frustum"):
        ActionReceipt(
            token.episode_hash,
            token.digest(),
            LIFECYCLE,
            frozenset(),
            frozenset({"forged"}),
        )


def test_receipt_defensively_freezes_mutable_evidence_inputs() -> None:
    token = make_token()
    inside = {"t0"}
    confirmed = {"t0"}
    edges = [["uav-0", "uav-1"]]
    receipt = ActionReceipt(
        token.episode_hash,
        token.digest(),
        list(LIFECYCLE),
        inside,
        confirmed,
        connectivity_edges=edges,
    )
    inside.add("late-mutation")
    confirmed.clear()
    edges[0][0] = "changed"
    assert receipt.stages == LIFECYCLE
    assert receipt.inside_frustum_ids == frozenset({"t0"})
    assert receipt.semantic_depth_confirmed_ids == frozenset({"t0"})
    assert receipt.connectivity_edges == (("uav-0", "uav-1"),)


def test_cooperative_authorization_requires_roles_and_communication_events() -> None:
    scenario = ScenarioSpec(
        "scene", "layout", "overlay", HASH_A, 1, 8, "dispersed", "low",
        "balanced-3d", 0, 0.0, 0.0,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("s0", "s1"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=120.0,
        communication="full",
    )
    method = MethodSpec(episode.public_hash, "method", "Q1R1")
    proposal = ActionProposal(
        "a", episode.public_hash, method.method_hash, HASH_B, 20.0,
        (0.1, 0.2, 0.3), (("p0",), ("p1",)), ((0.0,), (180.0,)),
    )
    with pytest.raises(ValueError, match="region subtask"):
        authorize_action(episode, method, proposal)
