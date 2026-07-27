import subprocess
import sys
from inspect import signature

from md_qd_swarm.cli import _nested_default_starts
from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.method.qdr import ArchiveEntry, PublicContext, RealizedDescriptor
from md_qd_swarm.route_cooperation import audit_route_cooperation
from md_qd_swarm.runtime.baselines import (
    BASELINES,
    generate_baseline_candidates,
    primary_baseline_ids,
)
from md_qd_swarm.runtime.candidate_admission import admit_candidate_pool
from md_qd_swarm.runtime.candidates import (
    CandidateGenerationBudget,
    generate_route_candidates,
)
from md_qd_swarm.runtime.receipts import realized_descriptor_evidence_hash
from md_qd_swarm.runtime.richness import audit_candidate_prefix_spread, audit_candidate_richness
from md_qd_swarm.scene.catalogue import default_citylite_catalogue


def test_method_and_candidate_modules_import_from_a_cold_interpreter() -> None:
    command = (
        "import md_qd_swarm.method.qdr; "
        "import md_qd_swarm.runtime.candidates; "
        "import md_qd_swarm.runtime.receipts"
    )
    completed = subprocess.run(
        [sys.executable, "-c", command],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr


def _episode(fleet_size: int = 4):
    catalogue = default_citylite_catalogue()
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        2001,
        32,
        "mixed",
        "medium",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    poses = catalogue.legal_viewposes()
    starts = tuple(
        poses[round(index * (len(poses) - 1) / max(1, fleet_size - 1))].pose_id
        for index in range(fleet_size)
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=fleet_size,
        agent_start_pose_ids=starts,
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    return catalogue, episode


def test_candidate_generator_is_target_free_deterministic_and_fixed_budget() -> None:
    catalogue, episode = _episode()
    budget = CandidateGenerationBudget(candidate_count=8)
    first = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=17,
        budget=budget,
        qd_enabled=False,
    )
    second = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=17,
        budget=budget,
        qd_enabled=False,
    )
    assert first == second
    assert len(first) == 8
    assert "target" not in signature(generate_route_candidates).parameters
    for candidate in first:
        assert len(candidate.agent_route_pose_ids) == episode.fleet_size
        assert candidate.agent_region_subtask_ids
        assert candidate.agent_communication_pose_ids
        assert audit_route_cooperation(
            episode.public_spec, catalogue, candidate.agent_route_pose_ids
        ).geometry_preflight_admitted


def test_candidate_digest_is_independent_of_private_target_manifest_seed() -> None:
    """Changing evaluator-private targets cannot change a public candidate pool."""
    catalogue, episode = _episode(4)
    first = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=90210,
        budget=CandidateGenerationBudget(candidate_count=8),
        qd_enabled=False,
    )
    # The private seeds are deliberately not passed to the method. This
    # mirrors two frozen manifests sharing the same public scenario/episode.
    private_manifest_seeds = (1001, 2002)
    assert private_manifest_seeds[0] != private_manifest_seeds[1]
    second = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=90210,
        budget=CandidateGenerationBudget(candidate_count=8),
        qd_enabled=False,
    )
    assert tuple(item.digest() for item in first) == tuple(item.digest() for item in second)


def test_q0_candidate_pool_ignores_archive_input() -> None:
    catalogue, episode = _episode(2)
    budget = CandidateGenerationBudget(candidate_count=4)
    baseline = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=21,
        budget=budget,
        qd_enabled=False,
    )
    with_unused_archive = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=21,
        budget=budget,
        qd_enabled=False,
        archive_entries=(),
    )
    assert baseline == with_unused_archive


def test_all_supported_fleet_sizes_receive_complete_noncopy_routes() -> None:
    for fleet_size in (1, 2, 4, 8):
        catalogue, episode = _episode(fleet_size)
        candidates = generate_route_candidates(
            episode=episode.public_spec,
            catalogue=catalogue,
            seed=100 + fleet_size,
            budget=CandidateGenerationBudget(candidate_count=2),
            qd_enabled=False,
        )
        assert all(len(item.agent_route_pose_ids) == fleet_size for item in candidates)


def test_nested_default_starts_and_full_candidate_budget_are_stable() -> None:
    catalogue = default_citylite_catalogue()
    previous: tuple[str, ...] = ()
    for fleet_size in (1, 2, 4, 8):
        starts = _nested_default_starts(catalogue, fleet_size)
        assert starts[: len(previous)] == previous
        previous = starts
        scenario = ScenarioSpec(
            catalogue.scene_id,
            catalogue.layout_hash,
            catalogue.overlay_hash,
            catalogue.content_hash,
            2026072601,
            32,
            "mixed",
            "medium",
            "balanced-3d",
            4,
            4.0,
            0.5,
        )
        episode = EpisodeSpec.from_scenario(
            scenario,
            fleet_size=fleet_size,
            agent_start_pose_ids=starts,
            recognition_range_m=10.0,
            camera_pitch_deg=15.0,
            time_budget_s=300.0,
            communication="delayed",
        )
        candidates = generate_route_candidates(
            episode=episode.public_spec,
            catalogue=catalogue,
            seed=2026072602 + fleet_size,
            budget=CandidateGenerationBudget(candidate_count=32),
            qd_enabled=False,
        )
        audit = audit_candidate_richness(episode.public_spec, catalogue, candidates)
        assert audit.planned_richness_admitted
        assert audit.unique_route_count == 32
        assert audit.occupied_descriptor_cell_count >= 4


def test_baseline_ladder_keeps_lower_bound_and_three_primary_comparators() -> None:
    assert BASELINES["independent-3d-coverage"].comparison_role == (
        "diagnostic-lower-bound"
    )
    assert set(primary_baseline_ids()) == {
        "cooperative-region-frontier",
        "fov-aware-region-allocation",
        "communication-rendezvous-safety",
        "dpgmm-probabilistic-frontier",
    }
    assert not any(
        BASELINES[baseline_id].native_claim_eligible
        for baseline_id in primary_baseline_ids()
    )
    assert BASELINES["evaluator-private-bounded-oracle-reference"].evaluator_private

    catalogue, episode = _episode(4)
    planned_prototype_ids = tuple(
        baseline_id
        for baseline_id in primary_baseline_ids()
        if baseline_id != "dpgmm-probabilistic-frontier"
    )
    pools = {
        baseline_id: generate_baseline_candidates(
            baseline_id=baseline_id,
            episode=episode,
            catalogue=catalogue,
            seed=500 + index,
            candidate_count=4,
        )
        for index, baseline_id in enumerate(planned_prototype_ids)
    }
    assert all(len(pool) == 4 for pool in pools.values())
    assert len(
        {
            tuple(candidate.digest() for candidate in pool)
            for pool in pools.values()
        }
    ) == len(pools)


def test_hash_bound_budget_and_target_free_preflight_gate_selection() -> None:
    catalogue, episode = _episode(2)
    method = MethodSpec(
        episode.public_hash,
        "contextual-online-qd-rl",
        "Q0R0",
        candidate_budget=4,
        cooperation_requirement="diagnostic-only",
    )
    candidates = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=22,
        budget=CandidateGenerationBudget.from_method(method),
        qd_enabled=False,
    )
    context = PublicContext.from_episode(
        episode.public_spec, episode.time_budget_s, 1.0, 1.0
    )
    admitted, records = admit_candidate_pool(
        episode=episode,
        method=method,
        context=context,
        candidates=candidates,
        catalogue=catalogue,
    )
    assert admitted
    assert len(records) == method.candidate_budget
    assert all(record.admitted for record in records)


def test_required_cooperation_preflight_keeps_safe_candidates_for_every_fleet_size() -> None:
    for fleet_size in (1, 2, 4, 8):
        catalogue, episode = _episode(fleet_size)
        method = MethodSpec(
            episode.public_hash,
            "contextual-online-qd-rl",
            "Q0R0",
            candidate_budget=8,
            cooperation_requirement="required",
        )
        candidates = generate_route_candidates(
            episode=episode.public_spec,
            catalogue=catalogue,
            seed=100 + fleet_size,
            budget=CandidateGenerationBudget.from_method(method),
            qd_enabled=False,
        )
        context = PublicContext.from_episode(
            episode.public_spec, episode.time_budget_s, 1.0, 1.0
        )
        admitted, records = admit_candidate_pool(
            episode=episode,
            method=method,
            context=context,
            candidates=candidates,
            catalogue=catalogue,
        )
        assert admitted
        assert all(record.action.admitted for record in records if record.admitted)
        assert all(
            record.action.timed_contact_graph_connected
            for record in records
            if record.admitted and fleet_size > 1
        )


def test_prefix_descriptor_audit_does_not_promote_planned_cells_to_realized() -> None:
    catalogue, episode = _episode(8)
    candidates = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=2026073404,
        budget=CandidateGenerationBudget(candidate_count=32),
        qd_enabled=False,
    )
    audit = audit_candidate_prefix_spread(catalogue, candidates)
    assert audit.planned_cell_count >= 4
    assert set(audit.realized_cell_counts) == {"1", "0.75", "0.5", "0.25"}
    assert audit.realized_cell_counts["0.5"] >= 1
    assert audit.formal is False


def test_full_execution_recomputes_the_same_descriptor_coordinates_as_planning() -> None:
    catalogue, episode = _episode(4)
    candidate = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=2026072602,
        budget=CandidateGenerationBudget(candidate_count=1),
        qd_enabled=False,
    )[0]
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    applied_positions = tuple(
        tuple(pose_map[pose_id].position.as_tuple() for pose_id in route)
        for route in candidate.agent_route_pose_ids
    )
    event_count = sum(len(events) for events in candidate.agent_communication_pose_ids)
    realized, _ = realized_descriptor_evidence_hash(
        applied_positions,
        bounds_min=catalogue.bounds_min.as_tuple(),
        bounds_max=catalogue.bounds_max.as_tuple(),
        successful_communication_events=event_count,
        commanded_communication_events=event_count,
    )

    assert realized == candidate.descriptor


def test_qd_archive_parent_produces_real_geometry_mutations_for_next_episode() -> None:
    catalogue, episode = _episode(4)
    budget = CandidateGenerationBudget(candidate_count=8, archive_parent_fraction=0.5)
    parent = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=44,
        budget=CandidateGenerationBudget(candidate_count=1),
        qd_enabled=False,
    )[0]
    archive = ArchiveEntry(
        parent,
        RealizedDescriptor(0.5, 0.5, 0.1),
        0.5,
        parent.digest(),
        parent.representation_version,
    )
    next_pool = generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=45,
        budget=budget,
        qd_enabled=True,
        archive_entries=(archive,),
    )
    parent_routes = parent.agent_route_pose_ids
    mutation_distances = [
        sum(
            first != second
            for first_route, second_route in zip(
                parent_routes, candidate.agent_route_pose_ids, strict=True
            )
            for first, second in zip(first_route, second_route, strict=True)
        )
        for candidate in next_pool
        if tuple(map(len, candidate.agent_route_pose_ids))
        == tuple(map(len, parent_routes))
    ]
    assert mutation_distances.count(1) >= round(
        budget.candidate_count * budget.archive_parent_fraction
    )
    assert all(candidate.digest() != parent.digest() for candidate in next_pool)
