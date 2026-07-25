import math

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ActionProposal,
    ActionReceipt,
    ActionToken,
    ReceiptBuilder,
    authorize_action,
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


def test_receipt_builder_rejects_unmarked_direct_target_id_injection() -> None:
    builder = ReceiptBuilder(make_token())
    for stage in LIFECYCLE:
        builder.advance(stage)
    with pytest.raises(ValueError, match="test-only"):
        builder.observe({"t0"}, {"t0"}, 1.0)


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
