"""CPU smoke for the final public eight-route QD+RL adapter."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.qdr_candidate_adapter import (  # noqa: E402
    ADAPTER_SCHEMA,
    PublicTeamRouteAdapterError,
    adapt_public_team_route_catalogue,
    adapt_real_macro_evidence,
    public_route_sha256,
)
from method.t32_qd_rl.qdr_forward_authority import (  # noqa: E402
    load_fast_qdr_forward_authority,
)
from method.t32_qd_rl.qdr_high_level_core import (  # noqa: E402
    CoupledQDRCore,
    PublicFeatureABI,
    QDRVariant,
    REAL_ROLLOUT_SOURCE,
    ResourceContract,
)


def sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def expect_failure(callback, expected_text: str) -> None:
    try:
        callback()
    except PublicTeamRouteAdapterError as exc:
        if expected_text not in str(exc):
            raise AssertionError(f"unexpected failure: {exc}") from exc
    else:
        raise AssertionError("expected PublicTeamRouteAdapterError")


def make_route(index: int, *, task_id: str, resource_hash: str) -> dict:
    x = index % 4
    y = index // 4
    spatial = 0.16 + 0.18 * x
    efficiency = 0.18 + 0.26 * y
    action_id = f"team_route_{index:02d}"
    chains = [sha(f"route-{index}-agent-{agent}") for agent in range(8)]
    tokens = [f"vp-{index}-a", f"vp-{index}-b", f"vp-{index}-c"]
    safe_proof = sha(f"safe-proof-{index}")
    geometry = sha("public-city-lite-geometry")
    catalogue = sha("public-viewpose-catalogue")
    route_sha = public_route_sha256(
        task_id=task_id,
        action_id=action_id,
        fleet_agent_route_chain_sha256s=chains,
        public_route_tokens=tokens,
        safe_route_proof_sha256=safe_proof,
        public_geometry_sha256=geometry,
        catalogue_sha256=catalogue,
        resource_contract_sha256=resource_hash,
        emitter_kind="static_catalogue",
    )
    return {
        "action_id": action_id,
        "route_sha256": route_sha,
        "fleet_agent_route_chain_sha256s": chains,
        "public_route_tokens": tokens,
        "safe_route_proof_sha256": safe_proof,
        "public_geometry_sha256": geometry,
        "catalogue_sha256": catalogue,
        "resource_contract_sha256": resource_hash,
        "emitter_kind": "static_catalogue",
        "descriptor": [spatial, efficiency],
        "descriptor_components": {
            "altitude_coverage": spatial,
            "spatial_dispersion": spatial,
            "team_nonoverlap": efficiency,
            "workload_balance": efficiency,
            "route_time_efficiency": efficiency,
        },
        "public_action_features": {
            "public_volume_coverage": 0.22 + 0.04 * index,
            "predicted_route_time_efficiency": efficiency,
            "predicted_team_nonoverlap": efficiency,
            "predicted_workload_balance": 0.95 - 0.03 * x,
        },
    }


def run(output: Path) -> dict:
    authority = load_fast_qdr_forward_authority()
    authority.require_prephysics_compatibility()
    abi = PublicFeatureABI.freeze(
        context_feature_names=(
            "public_fleet_pose_summary",
            "public_executed_volume_ratio",
            "public_remaining_route_budget",
            "public_safety_state",
        ),
        action_feature_names=(
            "public_volume_coverage",
            "predicted_route_time_efficiency",
            "predicted_team_nonoverlap",
            "predicted_workload_balance",
        ),
    )
    resource = ResourceContract()
    raw = {
        "schema": ADAPTER_SCHEMA,
        "task_id": authority.task_id,
        "public_context": {
            "context_id": "city_lite_final_single_start",
            "source_sha256": sha("public-context-source"),
            "decision_phase": 0,
            "features": {
                "public_fleet_pose_summary": 0.30,
                "public_executed_volume_ratio": 0.00,
                "public_remaining_route_budget": 1.00,
                "public_safety_state": 1.00,
            },
        },
        "team_routes": [
            make_route(index, task_id=authority.task_id, resource_hash=resource.contract_sha256)
            for index in range(12)
        ],
    }
    context, candidates = adapt_public_team_route_catalogue(
        raw, feature_abi=abi, resource_contract=resource
    )
    assert len(candidates) == 12 and context.decision_phase == 0

    core = CoupledQDRCore(feature_abi=abi, resource_contract=resource, seed=21)
    q1r1 = next(variant for variant in QDRVariant.factorial() if variant.variant_id == "Q1R1")
    decision = core.ask(context=context, candidates=candidates, variant=q1r1, deterministic=True)
    selected = next(row for row in candidates if row.route_sha256 == decision.selected_route_sha256)
    evidence = adapt_real_macro_evidence(
        {
            "artifact_class": "formal_training_real",
            "source_contract": REAL_ROLLOUT_SOURCE,
            "decision_id": decision.decision_id,
            "decision_phase": 0,
            "action_id": selected.action_id,
            "selected_route_sha256": selected.route_sha256,
            "executed_route_sha256": selected.route_sha256,
            "route_lineage_sha256": sha("route-lineage"),
            "artifact_sha256": sha("real-artifact"),
            "execution_segment_complete": True,
            "execution_valid": True,
            "scientific_eligibility": True,
            "incremental_normalized_confirmed_auc": 0.42,
            "realized_descriptor": list(selected.descriptor),
            "realized_descriptor_trace_sha256": sha("realized-descriptor"),
            "admission_sha256": sha("execution-admission"),
        }
    )
    receipt = core.tell(evidence)
    assert receipt.actor_updated and receipt.archive_updated

    hidden = copy.deepcopy(raw)
    hidden["team_routes"][0]["hidden_target_count"] = 32
    expect_failure(
        lambda: adapt_public_team_route_catalogue(hidden, feature_abi=abi, resource_contract=resource),
        "forbidden non-public field",
    )
    short_fleet = copy.deepcopy(raw)
    short_fleet["team_routes"][0]["fleet_agent_route_chain_sha256s"] = short_fleet["team_routes"][0]["fleet_agent_route_chain_sha256s"][:-1]
    expect_failure(
        lambda: adapt_public_team_route_catalogue(short_fleet, feature_abi=abi, resource_contract=resource),
        "exactly eight agent route chains",
    )
    tampered = copy.deepcopy(raw)
    tampered["team_routes"][0]["route_sha256"] = sha("tampered-route")
    expect_failure(
        lambda: adapt_public_team_route_catalogue(tampered, feature_abi=abi, resource_contract=resource),
        "not bound to its public route contract",
    )
    expect_failure(
        lambda: adapt_public_team_route_catalogue(
            {"schema": "md_qd_swarm_t32_candidate_set_v1", "candidate_actions": []},
            feature_abi=abi,
            resource_contract=resource,
        ),
        "not the final public team-route adapter schema",
    )
    expect_failure(
        lambda: adapt_real_macro_evidence(
            {
                "artifact_class": "integration_rehearsal",
                "source_contract": REAL_ROLLOUT_SOURCE,
            }
        ),
        "not a formal-training real artifact",
    )

    report = {
        "schema": "md_qd_swarm_qdr_candidate_adapter_smoke_v1",
        "pass": True,
        "checks": {
            "machine_authority_allows_prephysics_adapter_regression": True,
            "public_eight_agent_route_artifact_adapts": True,
            "route_hash_binds_chains_tokens_safety_geometry_catalogue_and_resource": True,
            "real_macro_artifact_updates_q1r1": receipt.actor_updated and receipt.archive_updated,
            "hidden_fields_fail_closed": True,
            "incomplete_fleet_chain_fails_closed": True,
            "tampered_route_hash_fails_closed": True,
            "legacy_action_level_candidateset_is_not_silently_upgraded": True,
            "rehearsal_evidence_is_not_adapted_as_training_evidence": True,
        },
        "task_id": authority.task_id,
        "resource_contract_sha256": resource.contract_sha256,
        "selected_route_sha256": selected.route_sha256,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "debug" / "t32_qdr_candidate_adapter_smoke_20260719_001" / "report.json",
    )
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
