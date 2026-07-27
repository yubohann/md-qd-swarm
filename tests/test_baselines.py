from md_qd_swarm.runtime.baselines import (
    BASELINES,
    executable_baseline_ids,
    primary_baseline_ids,
    strong_baseline_ids,
)


def test_baseline_roles_do_not_promote_planning_prototypes_to_strong_evidence() -> None:
    assert "independent-3d-coverage" in executable_baseline_ids()
    assert set(primary_baseline_ids()) == {
        "cooperative-region-frontier",
        "fov-aware-region-allocation",
        "communication-rendezvous-safety",
        "dpgmm-probabilistic-frontier",
    }
    assert strong_baseline_ids() == ()
    assert BASELINES["independent-3d-coverage"].comparison_role == (
        "diagnostic-lower-bound"
    )
    assert not BASELINES[
        "evaluator-private-bounded-oracle-reference"
    ].executable
    assert BASELINES["dpgmm-probabilistic-frontier"].implementation_status == (
        "executable-common-receipt-pending-native"
    )
    assert not BASELINES["dpgmm-probabilistic-frontier"].native_claim_eligible
