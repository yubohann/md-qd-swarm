"""Audit whether a descriptor intervention isolates selector and proposal paths.

This sidecar can run while a descriptor activation grid is incomplete. It does
not replace the JobManifest-bound smoke auditor and grants no scientific
unlock. It detects a causal-design error early: changing the descriptor may
change the CandidateSet itself, so behavior changes cannot be attributed
specifically to selector conditioning on a fixed slate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_descriptor_pathway_separation_audit_v1"
TOKEN_RE = re.compile(r"(?<=\|)d\d+(?=\|)")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalise_action_id(value: object) -> str:
    return TOKEN_RE.sub("d*", str(value or ""))


def _candidate_identity(candidate: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(candidate.get("action_type") or ""),
        int(candidate.get("agent_id", -1)),
        int(candidate.get("public_cell_index", -1)),
        tuple(float(item) for item in list(candidate.get("public_cell_xyz") or [])),
        float(candidate.get("altitude_m", 0.0)),
    )


def _candidate_payload(candidate: dict[str, Any]) -> dict[str, Any]:
    """Keep every selector input except the intervention token in action_id."""

    return {
        "action_id": _normalise_action_id(candidate.get("action_id")),
        "action_type": str(candidate.get("action_type") or ""),
        "agent_id": int(candidate.get("agent_id", -1)),
        "public_cell_index": int(candidate.get("public_cell_index", -1)),
        "public_cell_xyz": [float(item) for item in list(candidate.get("public_cell_xyz") or [])],
        "altitude_m": float(candidate.get("altitude_m", 0.0)),
        "candidate_sources": sorted(str(item) for item in list(candidate.get("candidate_sources") or [])),
        "heuristic_score": float(candidate.get("heuristic_score", 0.0)),
        "heuristic_default_score": float(candidate.get("heuristic_default_score", 0.0)),
        "heuristic_default_score_gap": float(candidate.get("heuristic_default_score_gap", 0.0)),
        "heuristic_default_policy": str(candidate.get("heuristic_default_policy") or ""),
        "rl_opportunity_candidate": bool(candidate.get("rl_opportunity_candidate")),
        "hard_negative_candidate": bool(candidate.get("hard_negative_candidate")),
        "features": [float(item) for item in list(candidate.get("features") or [])],
    }


def _jaccard(left: set[tuple[Any, ...]], right: set[tuple[Any, ...]]) -> float:
    union = left | right
    return 1.0 if not union else len(left & right) / len(union)


def _max_pairwise_l2(values: list[list[float]]) -> float:
    maximum = 0.0
    for index, left in enumerate(values):
        for right in values[index + 1 :]:
            if len(left) != len(right):
                continue
            maximum = max(
                maximum,
                math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right))),
            )
    return maximum


def _row(job: dict[str, Any]) -> dict[str, Any] | None:
    job_dir = Path(str(job["output_dir"])).resolve()
    gate_path = job_dir / "gate_decision.json"
    if not gate_path.is_file():
        return None
    gate = _load(gate_path)
    if str(gate.get("gate_status") or "") != "matrix_row_complete":
        return None
    contract = gate.get("candidate_set_contract")
    if not isinstance(contract, dict):
        return {
            "job_id": str(job["job_id"]),
            "seed": int(job["seed"]),
            "token": int(job["descriptor_token_index"]),
            "error": "missing_candidate_set_contract",
        }
    candidates = [dict(item) for item in list(contract.get("candidate_actions") or []) if isinstance(item, dict)]
    identities = {_candidate_identity(item) for item in candidates}
    payloads = sorted((_candidate_payload(item) for item in candidates), key=lambda item: item["action_id"])
    realized = [float(item) for item in list(gate.get("realized_descriptor") or [])]
    non_quality = [realized[index] for index in (2, 3, 4, 5, 6) if index < len(realized)]
    semantic_route = {
        "selected_agent_id": int(gate.get("actor_selected_agent_id", -1)),
        "selected_public_cell_index": int(gate.get("actor_selected_public_cell_index", -1)),
        "selected_route_cells": [int(item) for item in list(gate.get("candidate_action_selected_route_cells") or [])],
        "selected_assignments": [int(item) for item in list(gate.get("candidate_action_selected_assignments") or [])],
        "physical_command_target_xyz": [
            round(float(item), 2) for item in list(gate.get("physical_control_command_target_xyz") or [])
        ],
    }
    return {
        "job_id": str(job["job_id"]),
        "seed": int(job["seed"]),
        "token": int(job["descriptor_token_index"]),
        "gate_path": str(gate_path),
        "public_state_hash": str(contract.get("public_state_hash") or gate.get("public_state_hash") or ""),
        "candidate_count": len(candidates),
        "candidate_identity_set": identities,
        "selector_input_payload_hash": _hash(payloads),
        "heuristic_default_identity": _normalise_action_id(contract.get("heuristic_default_action_id")),
        "selected_action_identity": _normalise_action_id(gate.get("actor_selected_action_id")),
        "semantic_route_signature": _hash(semantic_route),
        "semantic_route": semantic_route,
        "non_quality_realized_descriptor": non_quality,
        "raw_selected_action_id": str(gate.get("actor_selected_action_id") or ""),
        "route_hash": str(gate.get("actor_raw_route_hash") or ""),
        "executed_route_hash": str(gate.get("executed_route_hash") or ""),
    }


def audit(manifest_path: Path) -> dict[str, Any]:
    manifest = _load(manifest_path)
    rows = [row for job in list(manifest.get("jobs") or []) if (row := _row(dict(job))) is not None]
    blocks: list[dict[str, Any]] = []
    for seed in sorted({int(row["seed"]) for row in rows}):
        items = sorted((row for row in rows if int(row["seed"]) == seed), key=lambda row: int(row["token"]))
        anchor = items[0]
        pairwise: list[dict[str, Any]] = []
        for item in items[1:]:
            anchor_set = set(anchor.get("candidate_identity_set") or set())
            item_set = set(item.get("candidate_identity_set") or set())
            pairwise.append(
                {
                    "anchor_token": int(anchor["token"]),
                    "token": int(item["token"]),
                    "same_public_state": item.get("public_state_hash") == anchor.get("public_state_hash"),
                    "candidate_count_anchor": int(anchor.get("candidate_count", 0)),
                    "candidate_count_token": int(item.get("candidate_count", 0)),
                    "candidate_identity_jaccard": _jaccard(anchor_set, item_set),
                    "exact_selector_input_payload_equal": (
                        item.get("selector_input_payload_hash") == anchor.get("selector_input_payload_hash")
                    ),
                    "heuristic_default_identity_equal": (
                        item.get("heuristic_default_identity") == anchor.get("heuristic_default_identity")
                    ),
                }
            )
        same_state = bool(items) and len({str(item.get("public_state_hash") or "") for item in items}) == 1
        fixed_slate = bool(items) and len(
            {str(item.get("selector_input_payload_hash") or "") for item in items}
        ) == 1
        candidate_membership_changed = any(
            float(item["candidate_identity_jaccard"]) < 1.0 for item in pairwise
        )
        semantic_action_changed = len(
            {str(item.get("selected_action_identity") or "") for item in items}
        ) > 1
        semantic_route_changed = len(
            {str(item.get("semantic_route_signature") or "") for item in items}
        ) > 1
        raw_action_hash_changed = len(
            {str(item.get("raw_selected_action_id") or "") for item in items}
        ) > 1
        raw_route_hash_changed = len(
            {str(item.get("route_hash") or "") for item in items}
        ) > 1
        non_quality_l2 = _max_pairwise_l2(
            [list(item.get("non_quality_realized_descriptor") or []) for item in items]
        )
        blocks.append(
            {
                "seed": seed,
                "completed_token_count": len(items),
                "same_initial_public_state_so_far": same_state,
                "fixed_selector_input_slate_so_far": fixed_slate,
                "candidate_membership_changed_with_descriptor": candidate_membership_changed,
                "semantic_selected_action_changed_so_far": semantic_action_changed,
                "semantic_route_changed_so_far": semantic_route_changed,
                "non_quality_realized_descriptor_max_pairwise_l2": non_quality_l2,
                "raw_action_id_changed_so_far": raw_action_hash_changed,
                "raw_route_hash_changed_so_far": raw_route_hash_changed,
                "token_contaminated_hash_response_risk": bool(
                    (raw_action_hash_changed or raw_route_hash_changed)
                    and not semantic_action_changed
                    and not semantic_route_changed
                ),
                "pairwise_against_first_completed_token": pairwise,
            }
        )
    contaminated = any(
        block["completed_token_count"] >= 2 and not block["fixed_selector_input_slate_so_far"]
        for block in blocks
    )
    hash_response_contaminated = any(
        bool(block.get("token_contaminated_hash_response_risk")) for block in blocks
    )
    complete = len(rows) == len(list(manifest.get("jobs") or []))
    if contaminated:
        status = "blocked_fixed_slate_selector_causality_candidate_generator_depends_on_descriptor"
    elif complete:
        status = "pass_fixed_slate_pathway_separation"
    else:
        status = "incomplete_no_pathway_violation_observed_yet"
    serialisable_rows = [
        {key: value for key, value in row.items() if key != "candidate_identity_set"} for row in rows
    ]
    return {
        "schema": SCHEMA,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path.resolve()),
        "study_id": str(manifest.get("study_id") or ""),
        "status": status,
        "execution_complete": complete,
        "completed_rows": len(rows),
        "planned_rows": len(list(manifest.get("jobs") or [])),
        "same_public_state_is_not_fixed_slate": True,
        "candidate_generator_descriptor_dependence_detected": contaminated,
        "token_contaminated_hash_response_detected": hash_response_contaminated,
        "selector_only_causality_established": False,
        "end_to_end_descriptor_activation_may_still_be_measurable": True,
        "scientific_unlock": False,
        "retrain_permission": False,
        "formal_qd_archive_permission": False,
        "recommended_resolution": [
            "Preserve this run as end-to-end descriptor activation evidence only.",
            "Create a versioned fixed-slate adapter that freezes candidate identities, sources, features, order, and strong default before changing desc_prime.",
            "Run the fixed-slate selector intervention separately from a descriptor-conditioned proposal-path intervention.",
            "Require executed-route and non-quality realized-behavior response; action-id changes alone are insufficient.",
            "Canonicalize descriptor token labels out of action/route identity before any response gate.",
        ],
        "rows": serialisable_rows,
        "seed_blocks": blocks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = audit(Path(args.job_manifest).resolve())
    _write(Path(args.output).resolve(), result)
    print(json.dumps({key: result[key] for key in ("status", "completed_rows", "planned_rows")}, sort_keys=True))
    return 1 if result["candidate_generator_descriptor_dependence_detected"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
