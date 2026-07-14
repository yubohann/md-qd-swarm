"""Audit paired live route effects for the C1b fixed-slate construction smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_c1b_live_fixed_slate_smoke_manifest import validate  # noqa: E402


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-paired-blocks", type=int, default=4)
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    summary_path = Path(args.summary).resolve()
    manifest = validate(manifest_path)
    manifest_v2 = str(manifest.get("schema")) == "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v2"
    summary = read(summary_path)
    if summary.get("job_manifest_payload_sha256") != manifest.get("payload_sha256"):
        raise SystemExit("parallel summary is not bound to the supplied C1b manifest")
    if manifest_v2 and summary.get("schema") != "md_qd_swarm_t32_c1b_live_fixed_slate_parallel_summary_v2":
        raise SystemExit("C1b-v2 parallel summary schema is stale")
    latest: dict[tuple[int, str], dict[str, Any]] = {}
    for record in list(summary.get("records") or []):
        latest[(int(record["job_index"]), str(record["arm"]))] = dict(record)
    pairs: list[dict[str, Any]] = []
    for index, job in enumerate(manifest["jobs"]):
        results: dict[str, dict[str, Any]] = {}
        for arm in ("descriptor_a", "descriptor_b"):
            record = latest.get((index, arm))
            result_path = Path(str(record.get("output_dir"))) / "c1b_fixed_slate_row_result.json" if record else Path("__missing__")
            results[arm] = read(result_path) if result_path.is_file() else {}
        a, b = results["descriptor_a"], results["descriptor_b"]
        lineage_a, lineage_b = dict(a.get("decision_lineage") or {}), dict(b.get("decision_lineage") or {})
        same_input = bool(
            a.get("source_candidate_set_hash")
            and a.get("source_candidate_set_hash") == b.get("source_candidate_set_hash")
            and a.get("source_public_state_hash") == b.get("source_public_state_hash")
            and a.get("decision_update_index") == b.get("decision_update_index")
        )
        selected_differs = bool(a.get("semantic_action_id") and a.get("semantic_action_id") != b.get("semantic_action_id"))
        realized_differs = bool(
            lineage_a.get("executed_route_hash")
            and (
                lineage_a.get("executed_route_hash") != lineage_b.get("executed_route_hash")
                or lineage_a.get("physical_control_command_target_xyz") != lineage_b.get("physical_control_command_target_xyz")
                or lineage_a.get("actor_selected_agent_id") != lineage_b.get("actor_selected_agent_id")
            )
        )
        schema_ok = bool(
            not manifest_v2
            or (
                a.get("schema") == "md_qd_swarm_t32_c1b_live_fixed_slate_row_result_v2"
                and b.get("schema") == "md_qd_swarm_t32_c1b_live_fixed_slate_row_result_v2"
                and a.get("job_manifest_schema") == manifest.get("schema")
                and b.get("job_manifest_schema") == manifest.get("schema")
            )
        )
        pair_pass = bool(a.get("execution_ok") and b.get("execution_ok") and schema_ok and same_input and selected_differs and realized_differs)
        pairs.append({
            "job_id": job["job_id"],
            "seed": job["seed"],
            "decision_context": job["decision_context"],
            "decision_update_index": job["decision_update_index"],
            "same_public_state_and_candidate_set": same_input,
            "descriptor_selected_semantic_actions_differ": selected_differs,
            "realized_route_or_control_target_differs": realized_differs,
            "both_rows_execution_safe": bool(a.get("execution_ok") and b.get("execution_ok")),
            "row_schema_binding_pass": schema_ok,
            "pair_pass": pair_pass,
            "arms": {"descriptor_a": a, "descriptor_b": b},
        })
    passed_pairs = sum(bool(pair["pair_pass"]) for pair in pairs)
    checks = {
        "execution_activation_pass": summary.get("execution_gate_status") == "pass_c1b_live_fixed_slate_execution_activation",
        "minimum_paired_blocks": len(pairs) >= args.min_paired_blocks,
        "all_pairs_matched_input": bool(pairs) and all(bool(pair["same_public_state_and_candidate_set"]) for pair in pairs),
        "all_pairs_selected_action_differs": bool(pairs) and all(bool(pair["descriptor_selected_semantic_actions_differ"]) for pair in pairs),
        "all_pairs_realized_route_differs": bool(pairs) and all(bool(pair["realized_route_or_control_target_differs"]) for pair in pairs),
        "all_pairs_execution_safe": bool(pairs) and all(bool(pair["both_rows_execution_safe"]) for pair in pairs),
        "all_pairs_schema_bound": bool(pairs) and all(bool(pair["row_schema_binding_pass"]) for pair in pairs),
    }
    passed = all(checks.values())
    result = {
        "schema": "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_audit_v2" if manifest_v2 else "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "parallel_summary": str(summary_path),
        "paired_block_count": len(pairs),
        "passed_pair_count": passed_pairs,
        "checks": checks,
        "pairs": pairs,
        "gate_status": "pass_c1b_live_fixed_slate_route_causality_smoke" if passed else "fail_c1b_live_fixed_slate_route_causality_smoke",
        "allowed_claim": "C1b descriptor-conditioned fixed-slate action selection can produce distinct safe live route/control responses on matched train-side replays.",
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
        "c3_permission": False,
        "c4_permission": False,
        "claim_boundary": "This construction smoke preselects actions offline and forces them live. Native live Actor intervention and fresh formal controls remain required.",
    }
    dump(Path(args.output).resolve(), result)
    print(json.dumps({"gate_status": result["gate_status"], "paired_block_count": len(pairs), "passed_pair_count": passed_pairs}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
