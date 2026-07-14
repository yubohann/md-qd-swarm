"""Execute one C2b-v2 actor-off row from a validated overlay JobManifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from t32_actoroff_lineage_contract import (
    normalize_trace_item,
    replay_binding_complete,
    trace_lineage_complete,
)


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "scripts" / "build_t32_c2b_v2_actoroff_job_manifest.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_overlay(path: Path) -> dict[str, Any]:
    raw = read(path)
    runtime_path = Path(str(raw.get("runtime", {}).get("isaac_python", {}).get("path", ""))).resolve()
    result = subprocess.run(
        [str(runtime_path), str(VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise RuntimeError("C2b-v2 overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()

    overlay_path = Path(args.job_manifest).resolve()
    overlay = validate_overlay(overlay_path)
    base_path = Path(str(overlay["base_actoroff_job_manifest"]["path"])).resolve()
    base = read(base_path)
    if int(args.seed) not in [int(value) for value in base["train_side"]["seeds"]]:
        raise SystemExit("seed is not bound by the C2b-v2 JobManifest")

    index = read(Path(str(base["target_manifest"]["index_path"])).resolve())
    rows = index.get("manifests") or index.get("items") or index.get("rows") or index.get("entries") or []
    row = next(
        (
            item
            for item in rows
            if int(item.get("seed", item.get("layout_seed", -1))) == int(args.seed)
            and int(item.get("target_count", 0)) == int(base["budget"]["target_count"])
        ),
        None,
    )
    if row is None:
        raise SystemExit("bound seed/target count is absent from manifest_index.json")
    public = (ROOT / str(row["public_manifest"])).resolve()
    hidden = (ROOT / str(row["hidden_manifest"])).resolve()
    if not public.is_file() or not hidden.is_file():
        raise SystemExit("public/hidden manifest binding is missing")

    runtime = Path(str(overlay["runtime"]["isaac_python"]["path"])).resolve()
    runtime_runner = Path(str(overlay["runtime"]["c2b_v2_runner"]["path"])).resolve()
    if sha(runtime) != str(overlay["runtime"]["isaac_python"]["sha256"]):
        raise SystemExit("bound Isaac interpreter is stale")
    if sha(runtime_runner) != str(overlay["runtime"]["c2b_v2_runner"]["sha256"]):
        raise SystemExit("bound C2b-v2 runtime runner is stale")

    out = Path(args.output_dir).resolve()
    budget = dict(base["budget"])
    pool = dict(base["candidate_pool"])
    descriptor = dict(base["descriptor"])
    checkpoints = dict(base["checkpoints"])
    command = [
        str(runtime),
        str(runtime_runner),
        "--matrix-row-mode",
        "--live-method",
        "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest",
        str(public),
        "--hidden-manifest",
        str(hidden),
        "--e8g-gate",
        str(checkpoints["e8g_gate"]["path"]),
        "--output-dir",
        str(out),
        "--smoke-seed",
        str(args.seed),
        "--policy-updates",
        str(budget["policy_updates"]),
        "--steps-per-update",
        str(budget["steps_per_update"]),
        "--settle-steps",
        "80",
        "--telemetry-stride-updates",
        "1",
        "--disable-early-stop-on-all-confirmed",
        "--contact-force-hard-fail-n",
        "0.20",
        "--trajectory-segment-clearance-m",
        "0.50",
        "--local-safety-clearance-m",
        "0.50",
        "--visual-agent-clearance-m",
        "0.75",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-t32-candidate-action-actor-route-starts",
        "--t32-candidate-action-selector",
        "actor_off",
        "--t32-candidate-action-runtime-selector",
        "actor_off",
        "--enable-t32-candidate-action-actor-post-confirm",
        "--t32-candidate-action-post-confirm-selector",
        "actor_off",
        "--t32-candidate-action-post-confirm-missing-actor-policy",
        "fail_closed",
        "--enable-t32-candidate-action-actor-runtime-retask",
        "--t32-candidate-action-runtime-period-updates",
        str(budget["runtime_period_updates"]),
        "--t32-candidate-action-runtime-min-age-updates",
        str(budget["runtime_min_age_updates"]),
        "--t32-candidate-action-runtime-age-source",
        str(budget["runtime_age_source"]),
        "--t32-candidate-action-runtime-max-decisions",
        str(budget["runtime_max_decisions"]),
        "--t32-candidate-action-runtime-agent-cooldown-decisions",
        str(budget["runtime_agent_cooldown_decisions"]),
        "--t32-candidate-action-control-response-max-updates",
        str(budget["control_response_max_updates"]),
        "--t32-descriptor-cell-ranker-checkpoint",
        str(checkpoints["descriptor_cell_ranker"]["path"]),
        "--t32-candidate-action-top-k-per-source",
        str(pool["top_k_per_source"]),
        "--t32-candidate-action-max-candidates",
        str(pool["max_candidates"]),
        "--t32-candidate-action-ranker-top-k-per-agent",
        str(pool["ranker_top_k_per_agent"]),
        "--live-descriptor-mode",
        str(descriptor["mode"]),
        "--live-descriptor-pool-size",
        str(descriptor["pool_size"]),
        "--live-descriptor-pool-seed",
        str(descriptor["pool_seed"]),
        "--live-descriptor-token-index",
        str(descriptor["token_index"]),
    ]
    plan = {
        "schema": "md_qd_swarm_t32_c2b_v2_actoroff_row_plan_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(overlay_path),
        "job_manifest_sha256": sha(overlay_path),
        "job_manifest_payload_sha256": str(overlay["payload_sha256"]),
        "base_job_manifest": str(base_path),
        "base_job_manifest_sha256": sha(base_path),
        "base_job_manifest_payload_sha256": str(base["payload_sha256"]),
        "scenario_cell_id": str(overlay["scenario_cell_id"]),
        "seed": int(args.seed),
        "public_manifest": str(public),
        "hidden_manifest_evaluator_only": str(hidden),
        "runtime_runner": {"path": str(runtime_runner), "sha256": sha(runtime_runner)},
        "command": command,
        "command_only": bool(args.command_only),
        "descriptor_parameters_explicitly_bridged": True,
        "external_contact_threshold_n": 0.20,
        "visual_min_separation_m": 0.75,
        "forced_oracle_permission": False,
        "training_permission": False,
    }
    dump(out / "c2b_v2_actoroff_row_plan.json", plan)
    if args.command_only:
        print(json.dumps(plan, sort_keys=True))
        return 0

    result = subprocess.run(command, cwd=ROOT)
    gate_path = out / "gate_decision.json"
    provenance_path = out / "external_contact_provenance_v2.json"
    visual_path = out / "visual_integrity_gate.json"
    gate = read(gate_path) if gate_path.is_file() else {}
    provenance = read(provenance_path) if provenance_path.is_file() else {}
    visual = read(visual_path) if visual_path.is_file() else {}
    reports = list(gate.get("candidate_action_decision_reports") or [])
    trace = [normalize_trace_item(item) for item in reports if isinstance(item, dict)]
    contexts = {str(item.get("context")) for item in trace}
    replay_complete = replay_binding_complete(trace)
    lineage_complete = trace_lineage_complete(trace)
    execution_ok = bool(
        result.returncode == 0
        and gate.get("gate_status") == "matrix_row_complete"
        and bool(gate.get("matrix_row_execution_ok"))
        and bool(provenance.get("external_contact_gate_pass"))
        and bool(visual.get("video_export_allowed"))
        and lineage_complete
        and replay_complete
        and "runtime_retask" in contexts
    )
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_v2_actoroff_row_result_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(overlay_path),
        "job_manifest_sha256": sha(overlay_path),
        "seed": int(args.seed),
        "scenario_cell_id": str(overlay["scenario_cell_id"]),
        "execution_returncode": int(result.returncode),
        "gate_status": gate.get("gate_status"),
        "external_contact_gate_pass": bool(provenance.get("external_contact_gate_pass")),
        "external_collider_max_force_n": provenance.get("authoritative_external_collider_max_force_n"),
        "aggregate_contact_force_max_n_telemetry": provenance.get("aggregate_contact_force_max_n_telemetry"),
        "visual_integrity_gate_status": visual.get("gate_status"),
        "video_export_allowed": bool(visual.get("video_export_allowed")),
        "decision_trace": trace,
        "full_replay_binding_complete": replay_complete,
        "lineage_complete": lineage_complete,
        "observed_contexts": sorted(contexts),
        "runtime_retask_observed": "runtime_retask" in contexts,
        "post_confirm_observed": "post_confirm" in contexts,
        "execution_ok": execution_ok,
        "forced_oracle_permission": False,
        "training_permission": False,
    }
    dump(out / "c2b_v2_actoroff_row_result.json", artifact)
    return 0 if execution_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
