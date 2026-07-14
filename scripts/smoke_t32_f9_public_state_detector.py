"""Pure synthetic smoke for the F9 post-build detector and oracle stratum."""

from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.contracts import (  # noqa: E402
    CandidateAction,
    CandidateSet,
    F9_LEGACY_ARTIFACT_VERSIONS,
    F9_PUBLIC_STATE_DETECTOR_VERSION,
)
from scripts.build_t32_forced_candidate_rollout_job_manifest import (  # noqa: E402
    _f9_annotation_records,
    _select_forced_actions,
)


def _load_detector_without_torch():
    """Load the production detector AST without importing the Torch dataset module."""

    source_path = ROOT / "scripts" / "build_t32_candidate_action_dataset.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8-sig"), filename=str(source_path))
    nodes = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_annotate_f9_public_state_ambiguity_pairs"
    ]
    if len(nodes) != 1:
        raise AssertionError("Production F9 detector function is missing or duplicated")
    namespace = {
        "Any": object,
        "defaultdict": defaultdict,
        "json": json,
        "F9_LEGACY_ARTIFACT_VERSIONS": F9_LEGACY_ARTIFACT_VERSIONS,
        "F9_PUBLIC_STATE_DETECTOR_VERSION": F9_PUBLIC_STATE_DETECTOR_VERSION,
        "_sha256_text": lambda text: hashlib.sha256(str(text).encode("utf-8")).hexdigest(),
    }
    compiled = compile(ast.Module(body=nodes, type_ignores=[]), str(source_path), "exec")
    exec(compiled, namespace)
    return namespace["_annotate_f9_public_state_ambiguity_pairs"]


def _candidate_set(rows: list[dict]) -> CandidateSet:
    return CandidateSet(
        desc_prime=(0.0,) * 8,
        public_state_hash="synthetic_public_state",
        decision_context="runtime_retask",
        candidates=tuple(CandidateAction.from_mapping(row) for row in rows),
        heuristic_default_action_id="hard",
    )


def main() -> int:
    annotate_f9_public_state_ambiguity_pairs = _load_detector_without_torch()
    rows = [
        {
            "action_id": "hard",
            "action_type": "retask",
            "agent_id": 0,
            "public_cell_index": 10,
            "public_cell_list_position": 0,
            "public_cell_xyz": [1.0, 2.0, 3.0],
            "altitude_m": 3.0,
            "candidate_sources": ["myopic_confusable_candidate"],
            "heuristic_score": 0.8,
            "heuristic_default_score": 0.8,
            "hard_negative_candidate": True,
            "hard_negative_pressure": 0.8,
            "candidate_public_cell_observed": True,
            "candidate_unobserved_info_gain_norm": 0.1,
            "candidate_feature": [0.1, 0.2, 0.3],
            "metadata": {"candidate_rank": 0},
        },
        {
            "action_id": "useful",
            "action_type": "search",
            "agent_id": 0,
            "public_cell_index": 11,
            "public_cell_list_position": 1,
            "public_cell_xyz": [4.0, 5.0, 6.0],
            "altitude_m": 6.0,
            "candidate_sources": ["far_tail_sparse"],
            "heuristic_score": 0.75,
            "heuristic_default_score": 0.75,
            "hard_negative_candidate": False,
            "hard_negative_pressure": 0.1,
            "candidate_public_cell_observed": False,
            "candidate_unobserved_info_gain_norm": 0.9,
            "candidate_feature": [0.4, 0.5, 0.6],
            "metadata": {"candidate_rank": 1},
        },
    ]
    baseline_hash = _candidate_set(json.loads(json.dumps(rows))).candidate_set_hash
    membership_before = [row["action_id"] for row in rows]
    features_before = [list(row["candidate_feature"]) for row in rows]

    summary = annotate_f9_public_state_ambiguity_pairs(rows)
    annotated = _candidate_set(rows)
    assert summary["f9_detector_version"] == F9_PUBLIC_STATE_DETECTOR_VERSION
    assert summary["f9_ambiguity_pair_count"] == 1
    assert summary["f9_candidate_membership_changed"] is False
    assert summary["f9_actor_feature_included"] is False
    assert summary["f9_annotation_sha256"]
    assert [row["action_id"] for row in rows] == membership_before
    assert [list(row["candidate_feature"]) for row in rows] == features_before
    assert annotated.candidate_set_hash == baseline_hash
    assert all(candidate.metadata.get("f9_detector_version") for candidate in annotated.candidates)
    proxy_roles = {
        candidate.metadata.get("f9_proxy_risk_pair_role")
        for candidate in annotated.candidates
    }
    assert proxy_roles == {"higher_proxy_risk_member", "lower_proxy_risk_member"}
    assert all(
        candidate.metadata.get("f9_proxy_role_has_return_semantics") is False
        for candidate in annotated.candidates
    )

    forced_ids = _select_forced_actions(
        candidates=[candidate.to_dict() for candidate in annotated.candidates],
        heuristic_default_action_id="hard",
        actor_on_selected_action_id="",
        include_heuristic_default=True,
        include_actor_on_selected=False,
        top_k_per_set=2,
        top_rank_scan_limit=8,
    )
    assert forced_ids == ["hard", "useful"]
    records = _f9_annotation_records([candidate.to_dict() for candidate in annotated.candidates])
    assert len(records) == 2 and all(row["version_supported"] for row in records)

    legacy = CandidateAction.from_mapping(
        {
            **rows[0],
            "metadata": {},
            "f9_detector_version": None,
            "f9_runtime_candidate_logic_version": "f9_ambiguity_cluster_v1",
            "f9_ambiguity_cluster_candidate": True,
            "f9_ambiguity_cluster_id": "legacy-pair",
        }
    )
    assert legacy.metadata["f9_runtime_candidate_logic_version"] == "f9_ambiguity_cluster_v1"
    assert legacy.metadata["f9_ambiguity_cluster_id"] == "legacy-pair"

    print(
        json.dumps(
            {
                "status": "pass",
                "detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
                "candidate_set_hash_unchanged": True,
                "candidate_membership_unchanged": True,
                "actor_features_unchanged": True,
                "complete_pair_prioritized": forced_ids,
                "neutral_proxy_roles": sorted(proxy_roles),
                "legacy_v1_annotation_readable": True,
                "isaac_started": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
