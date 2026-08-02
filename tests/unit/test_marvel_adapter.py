from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.adapters.marvel import (
    MarvelCandidate,
    MarvelEpisodeMetrics,
    MarvelProtocol,
    select_marvel_candidate,
)


def candidates():
    return (
        MarvelCandidate("a", utility=1.0, distance=4.0, heading_change_degrees=10.0),
        MarvelCandidate("b", utility=3.0, distance=8.0, heading_change_degrees=90.0),
        MarvelCandidate("c", utility=2.0, distance=2.0, heading_change_degrees=30.0),
        MarvelCandidate(
            "masked", utility=99.0, distance=0.0, heading_change_degrees=0.0, valid=False
        ),
    )


def test_native_selectors_have_distinct_frozen_semantics():
    rows = candidates()
    assert select_marvel_candidate("frontier", rows, 0).candidate_id == "c"
    assert select_marvel_candidate("greedy", rows, 0).candidate_id == "b"
    assert select_marvel_candidate("sweep", rows, 0).candidate_id == "a"
    assert select_marvel_candidate("random", rows, 11) == select_marvel_candidate(
        "random", rows, 11
    )


def test_selector_rejects_empty_legal_set():
    with pytest.raises(ValueError, match="legal candidate"):
        select_marvel_candidate(
            "greedy",
            (MarvelCandidate("masked", 1, 1, 1, valid=False),),
            0,
        )


def upstream_metrics(**overrides):
    payload = {
        "travel_dist": 3.0,
        "explored_rate": 1.0,
        "success_rate": True,
        "dist_to_0_90": 2.5,
        "length_history": [0.0, 1.0, 3.0],
        "explored_rate_history": [0.2, 0.5, 1.0],
        "overlap_ratio_history": [0.0, 0.1, 0.2],
    }
    payload.update(overrides)
    return payload


def test_metric_adapter_computes_distance_normalized_auc():
    metrics = MarvelEpisodeMetrics.from_upstream(upstream_metrics())
    assert metrics.explored_rate_auc_over_max_team_distance == pytest.approx(0.6166666667)
    assert metrics.mean_overlap_ratio == pytest.approx(0.1)


def test_metric_adapter_rejects_private_or_unknown_fields():
    with pytest.raises(ValueError, match="extra"):
        MarvelEpisodeMetrics.from_upstream(upstream_metrics(hidden_map_truth=1))


def test_metric_adapter_rejects_inconsistent_history():
    with pytest.raises(ValueError, match="inconsistent"):
        MarvelEpisodeMetrics.from_upstream(upstream_metrics(explored_rate=0.8))


def test_protocol_load_and_checkout_audit(tmp_path: Path):
    payload = {
        "schema_version": "marvel-adapter-contract-v2",
        "benchmark_id": "MARVEL",
        "upstream_commit": "a" * 40,
        "splits": {
            "development": {"path": "train", "count": 2, "usage": "tuning"},
            "upstream_test": {
                "path": "test",
                "count": 2,
                "usage": "frozen_test",
                "excluded_smoke_maps": ["0.png"],
            },
        },
        "primary_agents": 4,
        "pilot_agents": [2, 4, 6],
        "fov_degrees": 120,
        "sensor_range_m": 10,
        "max_episode_steps": 128,
        "primary_metric": "explored_rate_auc_over_max_team_distance",
        "claim_limit": "2D only",
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(payload), encoding="utf-8")
    for relative, count in (("train", 2), ("test", 2)):
        directory = tmp_path / relative
        directory.mkdir()
        for index in range(count):
            (directory / f"{index}.png").write_bytes(b"png")
    checkpoint = tmp_path / "load_model" / "MARVEL" / "checkpoint.pth"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"checkpoint")
    protocol = MarvelProtocol.load(protocol_path)
    assert protocol.audit_checkout(tmp_path)["status"] == "PASS"


def test_repository_marvel_protocol_matches_locked_checkout():
    root = Path(__file__).resolve().parents[2]
    protocol = MarvelProtocol.load(root / "configs" / "baselines" / "marvel_protocol.json")
    report = protocol.audit_checkout(root / "external" / "baselines" / "marvel")
    assert report["status"] == "NOT_DEPLOYED", report
    assert report["evaluable_test_map_count"] == 0
    assert report["excluded_test_maps"] == ["1.png"]
