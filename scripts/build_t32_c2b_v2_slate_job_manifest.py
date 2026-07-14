"""Build/validate the final-round C2b-v2 four-role forced-slate micro manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OVERLAY_VALIDATOR = ROOT / "scripts" / "build_t32_c2b_v2_actoroff_job_manifest.py"
PREREG = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_V2_PREREGISTRATION_2026-07-11.json"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_slate_oracle_parallel.py"
AUDITOR = ROOT / "scripts" / "audit_t32_c2b_v2_slate_oracle.py"
PARENT_LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"
PARENT_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_parallel.py"
PARENT_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_slate_oracle.py"
SCHEMA = "md_qd_swarm_t32_c2b_v2_slate_job_manifest_v1"
ROLES = (
    "forced_default_anchor",
    "f9_tempting_hard_negative",
    "f9_useful_peer",
    "mixed_opportunity_candidate",
)

from scripts.build_t32_c2b_slate_job_manifest import slate_from  # noqa: E402


class ContractError(ValueError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def validate_overlay(path: Path) -> dict[str, Any]:
    raw = read(path)
    runtime = Path(str(raw["runtime"]["isaac_python"]["path"])).resolve()
    result = subprocess.run(
        [str(runtime), str(OVERLAY_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise ContractError("actor-off overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def one_report(gate: dict[str, Any], binding: dict[str, Any]) -> dict[str, Any]:
    matches = [
        dict(item)
        for item in gate.get("candidate_action_decision_reports") or []
        if str(item.get("t32_candidate_action_decision_context", item.get("decision_context", "")))
        == str(binding["decision_context"])
        and int(item.get("t32_candidate_action_decision_policy_update_index", item.get("decision_update_index", -1)))
        == int(binding["decision_update_index"])
        and str(item.get("candidate_set_hash", "")) == str(binding["candidate_set_hash"])
        and str(item.get("public_state_hash", "")) == str(binding["public_state_hash"])
    ]
    if len(matches) != 1:
        raise ContractError(f"expected one matched public-state report, found {len(matches)}")
    return matches[0]


def command_value(command: list[str], flag: str) -> str:
    indices = [index for index, value in enumerate(command) if value == flag]
    if len(indices) != 1 or indices[0] + 1 >= len(command):
        raise ContractError(f"source command must contain one {flag}")
    return str(command[indices[0] + 1])


def normalized_replay_binding(item: dict[str, Any]) -> dict[str, Any]:
    """Merge the candidate-job decision identity into its replay binding.

    The generic forced-candidate manifest keeps ``decision_context`` at the
    job level while the replay binding carries the remaining matched-state
    identity.  C2b-v2 must accept that canonical contract without silently
    tolerating conflicts between duplicated fields.
    """

    binding = dict(item.get("matched_public_state_replay_binding") or {})
    required = (
        "decision_context",
        "decision_update_index",
        "candidate_set_hash",
        "public_state_hash",
        "seed",
    )
    for field in required:
        top_value = item.get(field)
        nested_value = binding.get(field)
        if top_value is not None and nested_value is not None and str(top_value) != str(nested_value):
            raise ContractError(f"candidate job/replay binding conflict for {field}")
        value = nested_value if nested_value is not None else top_value
        if value is None or (isinstance(value, str) and not value):
            raise ContractError(f"candidate replay binding is missing {field}")
        binding[field] = value
    return binding


def jobs_for(overlay_path: Path, candidate_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    overlay = validate_overlay(overlay_path)
    base = read(Path(str(overlay["base_actoroff_job_manifest"]["path"])).resolve())
    scenario = str(overlay["scenario_cell_id"])
    candidate = read(candidate_path)
    if candidate.get("schema") != "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1":
        raise ContractError("wrong forced-candidate manifest schema")
    rows: list[dict[str, Any]] = []
    for raw in candidate.get("jobs") or []:
        item = dict(raw)
        seed = int(item.get("seed", -1))
        if seed not in [int(value) for value in base["train_side"]["seeds"]]:
            continue
        if str(item.get("decision_context")) != "runtime_retask" or int(item.get("decision_update_index", -1)) != 24:
            continue
        binding = normalized_replay_binding(item)
        gate_path = Path(str(item["baseline_gate_decision"])).resolve()
        row_dir = gate_path.parent
        plan_path = row_dir / "c2b_v2_actoroff_row_plan.json"
        result_path = row_dir / "c2b_v2_actoroff_row_result.json"
        provenance_path = row_dir / "external_contact_provenance_v2.json"
        visual_path = row_dir / "visual_integrity_gate.json"
        for source in (gate_path, plan_path, result_path, provenance_path, visual_path):
            if not source.is_file():
                raise ContractError(f"missing actor-off source artifact: {source}")
        gate, plan, result = read(gate_path), read(plan_path), read(result_path)
        provenance, visual = read(provenance_path), read(visual_path)
        if not bool(result.get("execution_ok")):
            raise ContractError(f"{scenario}/seed_{seed}: actor-off row did not pass")
        if not bool(provenance.get("external_contact_gate_pass")) or not bool(visual.get("video_export_allowed")):
            raise ContractError(f"{scenario}/seed_{seed}: safety/visual source did not pass")
        report = one_report(gate, binding)
        slate = slate_from(report, binding)
        if tuple(str(value.get("role")) for value in slate) != ROLES:
            raise ContractError(f"{scenario}/seed_{seed}: deterministic slate roles are incomplete")
        command = [str(value) for value in plan.get("command") or []]
        if len(command) < 2:
            raise ContractError("actor-off row plan has no bound command")
        runtime = Path(command[0]).resolve()
        runner = Path(command[1]).resolve()
        if sha(runtime) != str(overlay["runtime"]["isaac_python"]["sha256"]):
            raise ContractError("source runtime hash mismatch")
        if sha(runner) != str(overlay["runtime"]["c2b_v2_runner"]["sha256"]):
            raise ContractError("source C2b-v2 runner hash mismatch")
        source_updates = int(command_value(command, "--policy-updates"))
        response = int(report.get("physical_control_response_max_updates", -1))
        decision_time = float(report.get("t32_candidate_action_decision_time_s"))
        timing = {
            "decision_context": "runtime_retask",
            "decision_update_index": 24,
            "decision_time_s": decision_time,
            "source_policy_updates": source_updates,
            "outcome_horizon_updates": 440,
            "post_decision_horizon_updates": 416,
            "control_response_max_updates": response,
            "early_stop_disabled": True,
        }
        configuration = {
            "scenario_cell_id": scenario,
            "seed": seed,
            "source_command": command,
            "public_state_hash": str(binding["public_state_hash"]),
            "candidate_set_hash": str(binding["candidate_set_hash"]),
            "decision_timing": timing,
        }
        rows.append(
            {
                "job_id": f"c2bv2_{scenario.lower()}_seed_{seed}",
                "scenario_cell_id": scenario,
                "seed": seed,
                "decision_context": "runtime_retask",
                "decision_update_index": 24,
                "replay_binding": {
                    **binding,
                    "protocol": "matched_public_state_replay_pre_registered_candidate_slate",
                    "true_snapshot_clone_implemented": False,
                    "decision_timing": timing,
                    "configuration_sha256": canonical(configuration),
                    "configuration_hash_payload": configuration,
                },
                "source": {
                    "actoroff_overlay_path": str(overlay_path),
                    "actoroff_overlay_sha256": sha(overlay_path),
                    "candidate_manifest_path": str(candidate_path),
                    "candidate_manifest_sha256": sha(candidate_path),
                    "baseline_gate_decision_path": str(gate_path),
                    "baseline_gate_decision_sha256": sha(gate_path),
                    "actoroff_plan_path": str(plan_path),
                    "actoroff_plan_sha256": sha(plan_path),
                    "actoroff_result_path": str(result_path),
                    "actoroff_result_sha256": sha(result_path),
                    "external_contact_provenance_path": str(provenance_path),
                    "external_contact_provenance_sha256": sha(provenance_path),
                    "visual_integrity_gate_path": str(visual_path),
                    "visual_integrity_gate_sha256": sha(visual_path),
                },
                "episode_input": {
                    "e8g_command": command,
                    "runtime_interpreter": {"path": str(runtime), "sha256": sha(runtime)},
                    "e8g_runner": {"path": str(runner), "sha256": sha(runner)},
                    "public_manifest": command_value(command, "--public-manifest"),
                    "public_manifest_sha256": sha(Path(command_value(command, "--public-manifest")).resolve()),
                    "hidden_manifest": command_value(command, "--hidden-manifest"),
                    "hidden_manifest_sha256": sha(Path(command_value(command, "--hidden-manifest")).resolve()),
                    "source_policy_updates": source_updates,
                    "row_timeout_sec": int(base["budget"]["row_timeout_sec"]),
                },
                "forced_actions": slate,
                "oracle_evaluation": {
                    "policy_updates": 440,
                    "row_timeout_sec": int(base["budget"]["row_timeout_sec"]),
                    "primary_outcome": "confirmed_by_budget.U440",
                    "secondary_outcomes": ["aurc_confirmed", "quality", "duplicate_coverage_rate_penalty"],
                    "safety_noninferiority_required": True,
                },
                "formal_qd_score_allowed": False,
                "paper_main_table_permission": False,
            }
        )
    if {int(row["seed"]) for row in rows} != {2026079260, 2026079261, 2026079262, 2026079263}:
        raise ContractError(f"{scenario}: candidate manifest does not provide exactly one U24 row per fresh seed")
    if len(rows) != 4:
        raise ContractError(f"{scenario}: expected 4 slate jobs, found {len(rows)}")
    rows.sort(key=lambda value: int(value["seed"]))
    return rows, overlay


def construct(
    g0_overlay: Path,
    g0_candidate: Path,
    g1_overlay: Path,
    g1_candidate: Path,
    actoroff_gate: Path,
    output_root: Path,
) -> dict[str, Any]:
    gate = read(actoroff_gate)
    if gate.get("gate_status") != "pass_c2b_v2_actoroff_execution_lineage" or not bool(
        gate.get("candidate_slate_build_allowed")
    ):
        raise ContractError("actor-off collection gate does not allow slate construction")
    g0_jobs, g0 = jobs_for(g0_overlay.resolve(), g0_candidate.resolve())
    g1_jobs, g1 = jobs_for(g1_overlay.resolve(), g1_candidate.resolve())
    if {g0["scenario_cell_id"], g1["scenario_cell_id"]} != {"G0T1", "G1T1"}:
        raise ContractError("slate inputs must bind exactly G0T1 and G1T1")
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": read(PREREG)["study_id"],
        "study_mode": "micro",
        "oracle_protocol": "matched_public_state_replay_pre_registered_candidate_slate",
        "snapshot_clone": False,
        "required_scenario_cells": ["G0T1", "G1T1"],
        "jobs_per_scenario": 4,
        "decision_timing_preregistration": {
            "decision_context": "runtime_retask",
            "selection_rule": "fixed_U24_once_per_fresh_seed_before_any_U440_outcome",
            "decision_update_index": 24,
            "outcome_horizon_updates": 440,
            "early_stop_disabled": True,
        },
        "action_roles": list(ROLES),
        "contracts": {
            "c2b_v2_preregistration": {"path": str(PREREG), "sha256": sha(PREREG)},
            "actoroff_collection_gate": {"path": str(actoroff_gate.resolve()), "sha256": sha(actoroff_gate.resolve())},
        },
        "source_inputs": {
            "g0_overlay": str(g0_overlay.resolve()),
            "g0_candidate_manifest": str(g0_candidate.resolve()),
            "g1_overlay": str(g1_overlay.resolve()),
            "g1_candidate_manifest": str(g1_candidate.resolve()),
        },
        "execution_code": {
            "builder": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())},
            "live_runner": {"path": str(LIVE_RUNNER), "sha256": sha(LIVE_RUNNER)},
            "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)},
            "auditor": {"path": str(AUDITOR), "sha256": sha(AUDITOR)},
            "implementation_parent_live_runner": {"path": str(PARENT_LIVE_RUNNER), "sha256": sha(PARENT_LIVE_RUNNER)},
            "implementation_parent_parallel_runner": {"path": str(PARENT_PARALLEL_RUNNER), "sha256": sha(PARENT_PARALLEL_RUNNER)},
            "implementation_parent_auditor": {"path": str(PARENT_AUDITOR), "sha256": sha(PARENT_AUDITOR)},
        },
        "output_root": str(output_root.resolve()),
        "jobs": [*g0_jobs, *g1_jobs],
        "forced_oracle_execution_allowed": True,
        "training_permission": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": (
            "This manifest authorizes only the 8-job x 4-role final-round train-side U440 micro. "
            "A pass may only authorize a separately preregistered confirmatory oracle."
        ),
    }
    unhashed = dict(payload)
    payload["payload_sha256"] = canonical(unhashed)
    return payload


def validate(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema") != SCHEMA:
        raise ContractError("wrong slate manifest schema")
    unhashed = dict(payload)
    stored = str(unhashed.pop("payload_sha256", ""))
    if stored != canonical(unhashed):
        raise ContractError("slate payload hash mismatch")
    source = dict(payload["source_inputs"])
    contract = dict(payload["contracts"])
    rebuilt = construct(
        Path(source["g0_overlay"]),
        Path(source["g0_candidate_manifest"]),
        Path(source["g1_overlay"]),
        Path(source["g1_candidate_manifest"]),
        Path(contract["actoroff_collection_gate"]["path"]),
        Path(str(payload["output_root"])),
    )
    if rebuilt["jobs"] != payload.get("jobs"):
        raise ContractError("slate jobs differ from deterministic current source selection")
    if rebuilt["execution_code"] != payload.get("execution_code"):
        raise ContractError("slate execution code bindings are stale")
    if rebuilt["decision_timing_preregistration"] != payload.get("decision_timing_preregistration"):
        raise ContractError("slate decision-timing preregistration changed")
    if len(payload.get("jobs") or []) != 8:
        raise ContractError("C2b-v2 slate must contain eight scenario/seed jobs")
    if tuple(payload.get("action_roles") or []) != ROLES:
        raise ContractError("C2b-v2 action role order changed")
    if payload.get("training_permission") is not False:
        raise ContractError("micro slate cannot grant training permission")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    for name in ("g0-overlay", "g0-candidate-manifest", "g1-overlay", "g1-candidate-manifest", "actoroff-collection-gate", "output-root", "output"):
        b.add_argument("--" + name, required=True)
    v = sub.add_parser("validate")
    v.add_argument("--job-manifest", required=True)
    v.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = construct(
                Path(args.g0_overlay),
                Path(args.g0_candidate_manifest),
                Path(args.g1_overlay),
                Path(args.g1_candidate_manifest),
                Path(args.actoroff_collection_gate),
                Path(args.output_root),
            )
            output = Path(args.output).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"status": "written", "job_manifest": str(output), "job_count": len(payload["jobs"])}))
            return 0
        payload = validate(read(Path(args.job_manifest).resolve()))
        if not args.quiet:
            print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    except (ContractError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[c2b-v2-slate-builder] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
