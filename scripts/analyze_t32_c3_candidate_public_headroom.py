"""Screen one realized public CandidateSet for route-regret headroom.

This is deliberately a CPU-only public-state analysis.  It neither opens a
target manifest nor reads realized return events: the only accepted input is a
CandidateSet already embedded in a discovery semantic result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from run_t32_c3_candidate_discovery import _assert_no_hidden_keys


SCHEMA = "md_qd_swarm_t32_c3_public_candidate_headroom_screen_v2"
DIFFUSION_SOURCE = "diffusion_route_proposal"
VISIBILITY_UTILITY_MODE = "public_range_vertical_fov_line_of_sight_v1"


class PublicHeadroomError(ValueError):
    """Raised when a candidate result cannot be evaluated public-only."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicHeadroomError(f"cannot read semantic result: {path}") from exc
    if not isinstance(value, dict):
        raise PublicHeadroomError("semantic result must be a JSON object")
    return value


def _number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublicHeadroomError(f"public route field is not numeric: {name}")
    return float(value)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def analyze(*, semantic_result: Path) -> dict[str, Any]:
    semantic_result = semantic_result.resolve()
    payload = _read(semantic_result)
    decision = dict(payload.get("candidate_decision") or {})
    candidate_set = dict(decision.get("candidate_set") or {})
    actions = list(candidate_set.get("candidate_actions") or [])
    if not actions or not str(candidate_set.get("candidate_set_hash") or ""):
        raise PublicHeadroomError("semantic result has no complete CandidateSet")
    _assert_no_hidden_keys(candidate_set)

    rows: list[dict[str, Any]] = []
    for raw in actions:
        if not isinstance(raw, dict):
            raise PublicHeadroomError("CandidateSet action must be an object")
        sources = {str(value) for value in raw.get("candidate_sources") or []}
        if DIFFUSION_SOURCE not in sources:
            continue
        metadata = dict(raw.get("metadata") or {})
        contract = dict(metadata.get("public_route_contract") or {})
        if not contract:
            raise PublicHeadroomError("diffusion candidate lacks a public route contract")
        hidden_used = contract.get("evaluator_hidden_state_used")
        executable = contract.get("route_executable") is True
        endpoint_only = contract.get("endpoint_only_route_semantics") is True
        projected_u220_delta = _number(
            contract.get("projected_team_unique_coverage_delta_u220"), name="projected_u220_delta"
        )
        projected_u500_delta = _number(
            contract.get("projected_team_unique_coverage_delta_u500"), name="projected_u500_delta"
        )
        unique_cells = _number(
            contract.get("candidate_unique_public_coverage_cells"), name="candidate_unique_cells"
        )
        gain_per_update = _number(
            contract.get("candidate_gain_per_expected_update"), name="gain_per_update"
        )
        regret = _number(contract.get("public_route_regret"), name="public_route_regret")
        utility_mode = str(contract.get("public_visibility_utility_mode") or "radius_only_legacy")
        visibility_relation_hash = str(contract.get("public_visibility_relation_hash") or "")
        row = {
            "action_id": str(raw.get("action_id") or ""),
            "agent_id": int(raw.get("agent_id", -1)),
            "primary_source": str(raw.get("primary_source") or ""),
            "proposal_route_hash": str(contract.get("proposal_route_hash") or ""),
            "route_executable": executable,
            "endpoint_only_route_semantics": endpoint_only,
            "evaluator_hidden_state_used": hidden_used,
            "terminal_public_coverage_non_regression": contract.get("terminal_public_coverage_non_regression"),
            "projected_team_unique_coverage_delta_u220": projected_u220_delta,
            "projected_team_unique_coverage_delta_u500": projected_u500_delta,
            "candidate_unique_public_coverage_cells": unique_cells,
            "candidate_gain_per_expected_update": gain_per_update,
            "public_route_regret": regret,
            "public_visibility_utility_mode": utility_mode,
            "public_visibility_relation_hash": visibility_relation_hash,
        }
        row["screen_positive"] = bool(
            executable
            and not endpoint_only
            and hidden_used is False
            and contract.get("terminal_public_coverage_non_regression") is True
            and projected_u220_delta > 0.0
            and projected_u500_delta >= 0.0
            and unique_cells > 0.0
        )
        rows.append(row)
    if not rows:
        raise PublicHeadroomError("CandidateSet contains no diffusion candidate")
    rows.sort(
        key=lambda row: (
            not bool(row["screen_positive"]),
            -float(row["projected_team_unique_coverage_delta_u220"]),
            -float(row["candidate_gain_per_expected_update"]),
            float(row["public_route_regret"]),
            str(row["action_id"]),
        )
    )
    positive = [row for row in rows if row["screen_positive"]]
    utility_mode_counts: dict[str, int] = {}
    for row in rows:
        utility_mode = str(row["public_visibility_utility_mode"])
        utility_mode_counts[utility_mode] = int(utility_mode_counts.get(utility_mode, 0)) + 1
    checks = {
        "candidate_set_is_public_only": True,
        "diffusion_candidates_present": bool(rows),
        "all_diffusion_candidates_explicitly_report_hidden_state": all(
            row["evaluator_hidden_state_used"] is False for row in rows
        ),
        "screen_positive_diffusion_exists": bool(positive),
        "utility_mode_explicit_for_every_diffusion_candidate": all(
            bool(str(row["public_visibility_utility_mode"])) for row in rows
        ),
    }
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_public_candidate_headroom_screen" if all(checks.values()) else "fail_c3_public_candidate_headroom_screen",
        "semantic_result": _binding(semantic_result),
        "candidate_set_hash": str(candidate_set["candidate_set_hash"]),
        "public_state_hash": str(candidate_set.get("public_state_hash") or ""),
        "checks": checks,
        "diffusion_candidate_count": len(rows),
        "screen_positive_action_count": len(positive),
        "public_visibility_utility_mode_counts": utility_mode_counts,
        "visibility_utility_is_current": bool(
            set(utility_mode_counts) == {VISIBILITY_UTILITY_MODE}
            and all(bool(row["public_visibility_relation_hash"]) for row in rows)
        ),
        "ranked_diffusion_actions": rows,
        "claim_boundary": (
            "CPU-only public CandidateSet headroom screen. It consumes no hidden target "
            "coordinates or realized return, starts no Isaac process, and is not a "
            "performance, paired-cohort, C3 training, RL, QD, validation, or full-City result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = analyze(semantic_result=args.semantic_result)
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise PublicHeadroomError(f"refusing to overwrite immutable output: {output}")
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (PublicHeadroomError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"status": result["status"], "positive": result["screen_positive_action_count"]}, sort_keys=True))
    return 0 if result["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
