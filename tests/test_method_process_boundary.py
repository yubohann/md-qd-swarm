from __future__ import annotations

import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.experiment_runtime import canonical_sha256
from md_qd_swarm.method.io_contract import validate_finite_diagnostics
from md_qd_swarm.method.neural_selector import ReceiptGroundedNeuralSelector
from md_qd_swarm.method.policy_contract import (
    bind_rb_sf_sac_policy_abi,
    default_rb_sf_sac_config,
    rb_sf_sac_policy_abi_payload,
)
from md_qd_swarm.method.process_boundary import (
    PublicCheckpointReference,
    build_public_archive_preview_request,
    build_public_method_request,
    build_public_rl_probe,
    build_public_update_request,
    run_public_archive_preview_process,
    run_public_method_process,
    run_public_update_process,
    sanitized_method_environment,
    validate_proposal_against_admitted_candidates,
    validate_public_archive_preview_request,
    validate_public_method_request,
    validate_public_rl_probe,
    validate_public_update_request,
)
from md_qd_swarm.method.qdr import PublicContext, RouteCandidate
from md_qd_swarm.runtime.receipts import ActionProposal, PublicActionOutcome


def _public_inputs():
    scenario = ScenarioSpec(
        "citylite",
        "layout",
        "overlay",
        "a" * 64,
        7,
        16,
        "dispersed",
        "medium",
        "balanced-3d",
        0,
        0.0,
        0.0,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-a", "start-b"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    method = bind_rb_sf_sac_policy_abi(
        MethodSpec(episode.public_hash, "rb-sf-sac", "Q1R1")
    )
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidates = tuple(
        RouteCandidate(
            candidate_id=f"route-{index}",
            expected_cost_s=20.0 + index,
            descriptor=(0.2 + 0.1 * index, 0.3, 0.4),
            agent_route_pose_ids=(
                (f"route-{index}-a0", f"route-{index}-a1"),
                (f"route-{index}-b0", f"route-{index}-b1"),
            ),
            agent_route_headings_deg=((0.0, 45.0), (180.0, 135.0)),
            agent_region_subtask_ids=(f"region-{index}-a", f"region-{index}-b"),
            agent_communication_pose_ids=(
                (f"route-{index}-a1",),
                (f"route-{index}-b1",),
            ),
        )
        for index in range(3)
    )
    return episode.public_spec, method, context, candidates


def _request(
    *,
    policy_seed: int = 19,
    checkpoint: PublicCheckpointReference | None = None,
) -> dict:
    episode, method, context, candidates = _public_inputs()
    return build_public_method_request(
        episode=episode,
        method=method,
        context=context,
        candidates=candidates,
        legal_mask=(True, True, True),
        policy_seed=policy_seed,
        admission_sha256="b" * 64,
        checkpoint=checkpoint,
    )


def _outcome(proposal, *, confirmed: int = 1) -> PublicActionOutcome:
    return PublicActionOutcome(
        episode_public_hash=proposal.episode_public_hash,
        method_hash=proposal.method_hash,
        proposal_digest=proposal.digest(),
        action_token_sha256="a" * 64,
        receipt_sha256="b" * 64,
        detector_track_count=confirmed,
        detector_confirmed_track_count=confirmed,
        detector_new_confirmed_track_count=confirmed,
        detector_evidence_sha256="c" * 64,
        false_positive_penalty=0.0,
        elapsed_s=20.0,
        communication_bytes=100,
        communication_latency_ms=20.0,
        communication_packet_loss_rate=0.0,
        map_staleness_s=0.1,
        realized_spatial_coverage_fraction=0.6,
        realized_vertical_coverage_fraction=0.7,
        realized_descriptor_evidence_hash="d" * 64,
        realized_descriptor_sample_count=20,
        realized_descriptor_source="test-fixture",
        realized_descriptor=(0.6, 0.7, 0.8),
    )


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_public_update_boundary_rejects_nonfinite_diagnostics(value: float) -> None:
    with pytest.raises(ValueError, match=r"diagnostics\.critic_loss must be finite"):
        validate_finite_diagnostics({"critic_loss": value})


def test_method_runs_in_a_distinct_public_only_process(tmp_path: Path) -> None:
    canaries = (
        "private-target-id-CANARY-6f4d",
        "private-coordinate-CANARY-91.3,-4.2,17.8",
        "private-n2-route-CANARY-cc28",
    )
    result = run_public_method_process(
        _request(),
        workspace=tmp_path / "public-ipc",
        private_canaries=canaries,
    )
    assert result.process_id != os.getpid()
    assert result.proposal.episode_public_hash == _public_inputs()[0].public_hash
    assert sum(result.action_probabilities) == pytest.approx(1.0)
    selected_index = validate_proposal_against_admitted_candidates(
        _request(), result.proposal
    )
    assert result.action_probabilities[selected_index] == max(
        result.action_probabilities
    )
    serialized = json.dumps(asdict(result.proposal), sort_keys=True)
    assert not any(canary in serialized for canary in canaries)
    public_files = "".join(
        path.read_text(encoding="utf-8")
        for path in (tmp_path / "public-ipc").glob("*.json")
    )
    assert not any(canary in public_files for canary in canaries)


def test_evaluator_rejects_a_proposal_outside_the_legal_candidate_mask() -> None:
    request = _request()
    episode, method, context, candidates = _public_inputs()
    illegal = candidates[1]
    request["legal_mask"] = [True, False, True]
    base = dict(request)
    base.pop("request_sha256")
    request["request_sha256"] = canonical_sha256(base)
    proposal = ActionProposal(
        action_id=f"rb-000001-{illegal.candidate_id}",
        episode_public_hash=episode.public_hash,
        method_hash=method.method_hash,
        context_hash=context.digest(),
        action_budget_s=illegal.expected_cost_s,
        descriptor=illegal.descriptor,
        agent_route_pose_ids=illegal.agent_route_pose_ids,
        agent_route_headings_deg=illegal.agent_route_headings_deg,
        agent_region_subtask_ids=illegal.agent_region_subtask_ids,
        agent_communication_pose_ids=illegal.agent_communication_pose_ids,
    )

    with pytest.raises(ValueError, match="admitted candidate"):
        validate_proposal_against_admitted_candidates(request, proposal)


@pytest.mark.parametrize(
    "field",
    (
        "target_count",
        "target_ids",
        "target_coordinates",
        "private_manifest",
        "n2_route",
        "witness_map",
        "oracle_route",
        "scenario_hash",
        "episode_hash",
    ),
)
def test_private_or_oracle_fields_are_rejected_before_method_launch(field: str) -> None:
    request = _request()
    request[field] = "private-canary"
    with pytest.raises(ValueError, match="forbidden field"):
        validate_public_method_request(request)


def test_method_environment_drops_evaluator_private_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MDQD_PRIVATE_MANIFEST", "private-manifest-canary")
    monkeypatch.setenv("MDQD_N2_WITNESS", "private-witness-canary")
    environment = sanitized_method_environment()
    assert "MDQD_PRIVATE_MANIFEST" not in environment
    assert "MDQD_N2_WITNESS" not in environment
    assert "private-manifest-canary" not in environment.values()
    assert "private-witness-canary" not in environment.values()


def test_public_request_hash_rejects_candidate_or_context_replacement() -> None:
    for field in ("context", "candidates", "legal_mask", "method", "episode"):
        request = _request()
        if isinstance(request[field], dict):
            request[field][next(iter(request[field]))] = "tampered"
        else:
            request[field][0] = False
        with pytest.raises(ValueError, match="content hash"):
            validate_public_method_request(request)


def test_public_request_rejects_route_features_rebound_to_another_candidate() -> None:
    request = _request()
    request["candidate_public_features"][0]["candidate_sha256"] = "f" * 64
    request["candidate_public_features_sha256"] = canonical_sha256(
        request["candidate_public_features"]
    )
    base = dict(request)
    base.pop("request_sha256")
    request["request_sha256"] = canonical_sha256(base)

    with pytest.raises(ValueError, match="another candidate"):
        validate_public_method_request(request)


def test_checkpoint_broker_changes_worker_action_without_exposing_source_path(
    tmp_path: Path,
) -> None:
    episode, method, context, candidates = _public_inputs()
    fresh = ReceiptGroundedNeuralSelector(episode, method, seed=19)
    fresh_action = fresh.propose(
        context,
        candidates,
        deterministic=True,
        training=True,
    ).agent_route_pose_ids

    checkpoint_seed = None
    checkpoint_action = None
    for seed in range(1, 128):
        candidate_selector = ReceiptGroundedNeuralSelector(episode, method, seed=seed)
        candidate_action = candidate_selector.propose(
            context,
            candidates,
            deterministic=True,
            training=True,
        ).agent_route_pose_ids
        if candidate_action != fresh_action:
            checkpoint_seed = seed
            checkpoint_action = candidate_action
            break
    assert checkpoint_seed is not None

    source_selector = ReceiptGroundedNeuralSelector(episode, method, seed=checkpoint_seed)
    source_path = tmp_path / "evaluator-private-path" / "trained-selector.pt"
    checkpoint_sha256 = source_selector.save_checkpoint(
        source_path,
        parent_checkpoint_sha256="c" * 64,
        data_manifest_sha256="d" * 64,
    )
    reference = PublicCheckpointReference(
        public_filename="policy-checkpoint.pt",
        checkpoint_sha256=checkpoint_sha256,
        parent_checkpoint_sha256="c" * 64,
        data_manifest_sha256="d" * 64,
    )
    workspace = tmp_path / "public-ipc"
    result = run_public_method_process(
        _request(policy_seed=19, checkpoint=reference),
        workspace=workspace,
        checkpoint_source=source_path,
    )
    assert result.loaded_checkpoint_sha256 == checkpoint_sha256
    assert result.proposal.agent_route_pose_ids == checkpoint_action
    assert result.proposal.agent_route_pose_ids != fresh_action
    assert str(source_path) not in (workspace / "method-request.json").read_text(encoding="utf-8")


def test_checkpoint_broker_rejects_replaced_source(tmp_path: Path) -> None:
    episode, method, _context, _candidates = _public_inputs()
    selector = ReceiptGroundedNeuralSelector(episode, method, seed=3)
    source_path = tmp_path / "selector.pt"
    checkpoint_sha256 = selector.save_checkpoint(
        source_path,
        parent_checkpoint_sha256=None,
        data_manifest_sha256="d" * 64,
    )
    source_path.write_bytes(source_path.read_bytes() + b"replacement")
    reference = PublicCheckpointReference(
        public_filename="policy-checkpoint.pt",
        checkpoint_sha256=checkpoint_sha256,
        parent_checkpoint_sha256=None,
        data_manifest_sha256="d" * 64,
    )
    with pytest.raises(ValueError, match="source digest"):
        run_public_method_process(
            _request(checkpoint=reference),
            workspace=tmp_path / "public-ipc",
            checkpoint_source=source_path,
        )


def test_public_receipt_update_emits_loadable_child_checkpoint(tmp_path: Path) -> None:
    selection_request = _request()
    selection = run_public_method_process(
        selection_request,
        workspace=tmp_path / "select-ipc",
    )
    update_request = build_public_update_request(
        selection_request=selection_request,
        proposal=selection.proposal,
        outcome=_outcome(selection.proposal),
        child_checkpoint_filename="child-checkpoint.pt",
    )
    destination = tmp_path / "checkpoint-store" / "child.pt"
    update = run_public_update_process(
        update_request,
        workspace=tmp_path / "update-ipc",
        child_checkpoint_destination=destination,
    )
    assert update.child_checkpoint.parent_checkpoint_sha256 is None
    assert destination.is_file()
    episode, method, _context, _candidates = _public_inputs()
    restored = ReceiptGroundedNeuralSelector(episode, method, seed=999)
    restored.load_checkpoint(
        destination,
        expected_checkpoint_sha256=update.child_checkpoint.checkpoint_sha256,
        expected_parent_checkpoint_sha256=None,
        expected_data_manifest_sha256=update.child_checkpoint.data_manifest_sha256,
    )
    assert restored.core.update_count == 1
    second = run_public_method_process(
        _request(checkpoint=update.child_checkpoint),
        workspace=tmp_path / "episode-2-ipc",
        checkpoint_source=destination,
    )
    assert second.loaded_checkpoint_sha256 == update.child_checkpoint.checkpoint_sha256


def test_receipt_preview_is_public_and_matches_the_committed_q1_archive(tmp_path: Path) -> None:
    selection_request = _request()
    selection = run_public_method_process(
        selection_request,
        workspace=tmp_path / "select-ipc",
    )
    outcome = _outcome(selection.proposal)
    preview_request = build_public_archive_preview_request(
        selection_request=selection_request,
        proposal=selection.proposal,
        outcome=outcome,
    )
    assert validate_public_archive_preview_request(preview_request) == preview_request
    preview = run_public_archive_preview_process(
        preview_request,
        workspace=tmp_path / "preview-ipc",
        private_canaries=("private-target-canary",),
    )
    assert len(preview.archive_feedback) == 1
    assert preview.archive_feedback[0].mode == "explore-complement"
    assert preview.archive_feedback[0].support_count == 1

    update_request = build_public_update_request(
        selection_request=selection_request,
        proposal=selection.proposal,
        outcome=outcome,
        child_checkpoint_filename="child.pt",
    )
    update = run_public_update_process(
        update_request,
        workspace=tmp_path / "update-ipc",
        child_checkpoint_destination=tmp_path / "checkpoints" / "child.pt",
    )
    assert update.archive_feedback == preview.archive_feedback
    assert update.archive_feedback_sha256 == preview.archive_feedback_sha256

    second_request = _request(checkpoint=update.child_checkpoint)
    second_selection = run_public_method_process(
        second_request,
        workspace=tmp_path / "second-select-ipc",
        checkpoint_source=tmp_path / "checkpoints" / "child.pt",
    )
    second_outcome = _outcome(second_selection.proposal)
    second_preview_request = build_public_archive_preview_request(
        selection_request=second_request,
        proposal=second_selection.proposal,
        outcome=second_outcome,
    )
    second_preview = run_public_archive_preview_process(
        second_preview_request,
        workspace=tmp_path / "second-preview-ipc",
        checkpoint_source=tmp_path / "checkpoints" / "child.pt",
    )
    second_update_request = build_public_update_request(
        selection_request=second_request,
        proposal=second_selection.proposal,
        outcome=second_outcome,
        child_checkpoint_filename="second-child.pt",
    )
    second_update = run_public_update_process(
        second_update_request,
        workspace=tmp_path / "second-update-ipc",
        child_checkpoint_destination=tmp_path / "checkpoints" / "second-child.pt",
        checkpoint_source=tmp_path / "checkpoints" / "child.pt",
    )
    assert second_update.archive_feedback == second_preview.archive_feedback
    assert second_update.archive_feedback_sha256 == second_preview.archive_feedback_sha256


def test_public_update_rejects_rebound_receipt() -> None:
    selection_request = _request()
    episode, method, context, candidates = _public_inputs()
    selector = ReceiptGroundedNeuralSelector(episode, method, seed=19)
    proposal = selector.propose(context, candidates, deterministic=True, training=True)
    request = build_public_update_request(
        selection_request=selection_request,
        proposal=proposal,
        outcome=_outcome(proposal),
        child_checkpoint_filename="child.pt",
    )
    request["outcome"]["receipt_sha256"] = "e" * 64
    base = dict(request)
    base.pop("request_sha256")
    request["request_sha256"] = canonical_sha256(base)
    with pytest.raises(ValueError, match="not receipt-grounded"):
        validate_public_update_request(request)


def test_public_rl_probe_is_content_bound_and_replayable() -> None:
    selection_request = _request()
    episode, method, context, candidates = _public_inputs()
    selector = ReceiptGroundedNeuralSelector(episode, method, seed=19)
    proposal = selector.propose(context, candidates, deterministic=True, training=True)
    update_request = build_public_update_request(
        selection_request=selection_request,
        proposal=proposal,
        outcome=_outcome(proposal),
        child_checkpoint_filename="child.pt",
    )
    probe = build_public_rl_probe(update_request)
    assert validate_public_rl_probe(probe) == probe
    tampered = json.loads(json.dumps(probe))
    tampered["update_request"]["outcome"]["elapsed_s"] += 1.0
    with pytest.raises(ValueError, match="content hash"):
        validate_public_rl_probe(tampered)


def test_episode_one_receipt_changes_episode_two_joint_route(tmp_path: Path) -> None:
    episode, default_method, context, candidates = _public_inputs()
    config = replace(
        default_rb_sf_sac_config(),
        learning_rate=0.01,
        policy_projection_weight=5.0,
        gradient_clip_norm=10.0,
    )
    method = bind_rb_sf_sac_policy_abi(
        replace(default_method, policy_abi_sha256=None),
        config=config,
        replay_capacity=32,
        batch_size=1,
    )
    policy_abi = rb_sf_sac_policy_abi_payload(
        method,
        config,
        replay_capacity=32,
        batch_size=1,
    )

    def selection_request(checkpoint=None):
        return build_public_method_request(
            episode=episode,
            method=method,
            context=context,
            candidates=candidates,
            legal_mask=(True, True, True),
            policy_seed=0,
            admission_sha256="b" * 64,
            deterministic=True,
            checkpoint=checkpoint,
            policy_abi=policy_abi,
        )

    first_request = selection_request()
    first = run_public_method_process(
        first_request,
        workspace=tmp_path / "episode-1-select",
    )
    update_request = build_public_update_request(
        selection_request=first_request,
        proposal=first.proposal,
        outcome=_outcome(first.proposal, confirmed=0),
        child_checkpoint_filename="episode-1-child.pt",
    )
    checkpoint_path = tmp_path / "checkpoints" / "episode-1-child.pt"
    update = run_public_update_process(
        update_request,
        workspace=tmp_path / "episode-1-update",
        child_checkpoint_destination=checkpoint_path,
    )
    second = run_public_method_process(
        selection_request(update.child_checkpoint),
        workspace=tmp_path / "episode-2-select",
        checkpoint_source=checkpoint_path,
    )
    assert first.proposal.agent_route_pose_ids != second.proposal.agent_route_pose_ids
    assert second.proposal.action_id.startswith("rb-000002-")
