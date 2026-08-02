from __future__ import annotations

import numpy as np
import pytest

from aerocity_method.evaluation.hm3d_admission import (
    PublicProbePose,
    confirmed_recall_auc_time,
    farthest_spread_indices,
    make_dwell_witnesses,
    observable_target_ids,
    vertical_opportunity_fraction,
)
from aerocity_method.evaluation.target_search import (
    OpportunityAudit,
    OpportunityWitness,
)


def _audit(*opportunities: OpportunityWitness) -> OpportunityAudit:
    return OpportunityAudit(
        status="PASS",
        evaluator_manifest_hash="a" * 64,
        structurally_legal_targets=2,
        observable_targets=2,
        opportunities=opportunities,
    )


def test_spread_selection_is_deterministic_and_target_independent():
    points = np.asarray([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [5.0, 5.0, 2.0]])
    first = farthest_spread_indices(points, count=3, seed=7)
    second = farthest_spread_indices(points, count=3, seed=7)
    assert np.array_equal(first, second)
    assert len(set(first.tolist())) == 3


def test_dwell_receipts_have_two_distinct_source_ids():
    witnesses = make_dwell_witnesses(
        (PublicProbePose("pose0", 2.0, (1.0, 2.0, 3.0)),),
        episode_id="episode0",
        dwell_seconds=0.4,
    )
    assert [row.source_observation_id for row in witnesses] == ["pose0-start", "pose0-end"]
    assert witnesses[1].timestamp_seconds == pytest.approx(2.4)


def test_recall_auc_uses_first_receipt_and_counts_unconfirmed_targets_as_zero():
    audit = _audit(
        OpportunityWitness("target0", "agent0", 1.0, 2.0, ("a", "b")),
        OpportunityWitness("target0", "agent0", 0.5, 1.0, ("c", "d")),
    )
    assert confirmed_recall_auc_time(
        audit, target_ids=("target0", "target1"), horizon_seconds=4.0
    ) == pytest.approx(0.375)
    assert observable_target_ids(audit) == frozenset({"target0"})


def test_vertical_fraction_is_the_free_only_share():
    assert vertical_opportunity_fraction(
        free_height_visible_ids=("s0", "s1", "s2", "s3"),
        fixed_height_visible_ids=("s1", "s3"),
    ) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="at least one"):
        vertical_opportunity_fraction(free_height_visible_ids=(), fixed_height_visible_ids=())
