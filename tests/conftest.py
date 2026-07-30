from __future__ import annotations

from dataclasses import replace

import pytest

from aerocity_method.contracts.models import FragmentReceipt
from aerocity_method.runtime.tokens import authorize_manifest
from aerocity_method.toy import _context, _manifest


@pytest.fixture
def context():
    return _context()


@pytest.fixture
def manifests(context):
    return (
        _manifest(context, "candidate-A", "uav-1", 0.0, (0.2, 0.2), 0.8),
        _manifest(context, "candidate-B", "uav-2", 2.0, (0.8, 0.8), 0.9),
        _manifest(context, "candidate-C", "uav-1", 4.0, (0.2, 0.8), 0.7),
    )


@pytest.fixture
def token(context, manifests):
    return authorize_manifest(
        context,
        manifests,
        (True, False, False),
        0,
        token_id="token-A",
        issued_at=0.0,
        duration=2.0,
    )


@pytest.fixture
def receipts(manifests, token):
    manifest = manifests[0]
    rows = []
    for index, planned in enumerate(manifest.fragments):
        is_observation = planned.type_signature.fragment_type == "observation"
        source_id = "source-observation-A" if is_observation else None
        applied = replace(planned, executed=True, source_observation_id=source_id)
        rows.append(
            FragmentReceipt(
                receipt_id=f"receipt-A-{index}",
                token_hash=token.digest,
                manifest_hash=manifest.manifest_hash,
                episode_id=planned.episode_id,
                decision_id=planned.decision_id,
                agent_id=planned.agent_id,
                planned_fragment_hash=planned.digest,
                executed=True,
                actual_start=planned.planned_start,
                actual_end=planned.planned_end,
                applied_fragment=applied,
                outcome_fields=(("coverage_gain", 0.2 + index),),
                cost_fields=(("energy", 0.1),),
                source_observation_id=source_id,
                source_observation_episode_id=(planned.episode_id if is_observation else None),
                source_observation_agent_id=(planned.agent_id if is_observation else None),
                range_ok=True if is_observation else None,
                fov_ok=True if is_observation else None,
                los_ok=True if is_observation else None,
                orientation_ok=True if is_observation else None,
                dwell_ok=True if is_observation else None,
            )
        )
    return tuple(rows)
