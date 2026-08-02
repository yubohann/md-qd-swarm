from __future__ import annotations

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.fragments.value import CandidateValueEstimate


def _estimate(**changes):
    values = dict(
        additive_value=2.0,
        interaction_residual=0.5,
        uncertainty=0.1,
        context_hash=canonical_sha256({"context": 1}),
        source_receipt_hashes=(canonical_sha256({"receipt": 1}),),
    )
    values.update(changes)
    return CandidateValueEstimate(**values)


def test_candidate_value_requires_interaction_residual_for_total():
    incomplete = _estimate(interaction_residual=None)
    assert not incomplete.complete
    with pytest.raises(ValueError, match="interaction residual"):
        incomplete.total()


def test_candidate_value_uncertainty_is_a_fail_closed_reuse_gate():
    estimate = _estimate(uncertainty=0.5)
    assert estimate.total() == pytest.approx(2.5)
    with pytest.raises(ValueError, match="uncertainty"):
        estimate.total(max_uncertainty=0.2)


def test_candidate_value_rejects_non_hash_context():
    with pytest.raises(ValueError):
        _estimate(context_hash="target_truth")
