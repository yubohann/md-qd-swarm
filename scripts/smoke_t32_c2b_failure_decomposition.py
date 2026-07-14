"""Synthetic fail-closed smoke for the C2b read-only failure decomposition."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import analyze_t32_c2b_failure_decomposition as decomposition  # noqa: E402


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _result(job_id: str, action_role: str, forced_action_id: str) -> dict:
    return {
        "schema": "md_qd_swarm_t32_c2b_slate_live_result_v2",
        "job_id": job_id,
        "action_role": action_role,
        "action_estimand_role": "default" if action_role == "forced_default_anchor" else "useful",
        "scenario_cell_id": "G0T1",
        "seed": 7,
        "execution_ok": True,
        "outcome_horizon_completed": True,
        "activation_gate_status": "pass_c2b_slate_activation",
        "quality_telemetry": {
            "quality_safety_rejected": True,
            "aurc_confirmed": 10.0,
            "targets_confirmed": 2,
            "confirmed_by_budget": {"U440": 2.0},
        },
        "decision_lineage": {
            "candidate_set_hash": "candidate-set",
            "public_state_hash": "public-state",
            "actor_selected_action_id": forced_action_id,
            "route_hash": f"route-{action_role}",
            "executed_route_hash": f"executed-{action_role}",
            "route_execution_ok": True,
            "t32_candidate_action_decision_context": "runtime_retask",
            "t32_candidate_action_decision_policy_update_index": 24,
        },
        "activation_checks": {
            "candidate_set_hash_match": True,
            "public_state_hash_match": True,
            "forced_hash_match": True,
            "forced_selector_applied": True,
            "forced_update_match": True,
            "per_decision_control_handoff": True,
            "per_decision_execution_hash": True,
            "route_execution_ok": True,
            "selected_action_match": True,
        },
        "replay_binding": {"configuration_hash_payload": {"command": ["runner.py"]}},
    }


def _episode_gate() -> dict:
    return {
        # Deliberately wrong top-level action: the analyzer must read the U24
        # identity from C2b live result, not from this final-episode field.
        "actor_selected_action_id": "wrong-final-episode-action",
        "contact_force_max_n": 0.25,
        "out_of_bounds_count": 0,
        "trajectory_segment_collision_count": 0,
        "trajectory_guard_intervention_count": 0,
        "quality_safety_rejected": True,
        "route_execution_ok": True,
        "contact_sensor_report": {
            "mounted": True,
            "net_forces_w_shape": [8, 5, 3],
            "force_threshold_n": 0.01,
            "contact_body_count_above_threshold": 0,
            "max_net_force_n": 0.0,
            "force_norm_stats_n": {"max": 0.0},
        },
        "quality_input_metrics": {"safety_failure": True, "route_failure_rate": 0.0},
        "sensor_mount_report": {"sensor_contact_prim": "/World/Env_.*/Robot/.*"},
        "gate_checks": {
            "contact_hard_fail_false": False,
            "out_of_bounds_count_zero": True,
            "trajectory_segment_collision_count_zero": True,
            "live_loop_complete": True,
        },
    }


def _telemetry() -> dict:
    records = []
    for update, force in ((0, 0.0), (24, 0.0), (30, 0.25)):
        records.append(
            {
                "policy_update_index": update,
                "time_s": 0.4 * (update + 1),
                "assigned_public_cell_indices": [update],
                "agent_route_sources": ["test"],
                "agent_route_chain_ages": [update],
                "agent_scan_goal_cell_indices": [update],
                "city_rescue_sensor_sample": {
                    "contact": {
                        "max_net_force_n": force,
                        "contact_body_count_above_threshold": int(force > 0.01),
                        "net_forces_w_shape": [8, 5, 3],
                    }
                },
            }
        )
    return {"records": records}


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t32_c2b_decomposition_") as raw:
        root = Path(raw)
        input_dir = root / "frozen_input"
        job_id = "micro_g0t1_seed7"
        gate = {
            "schema": "md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
            "mode": "micro",
            "gate_status": "fail_c2b_slate_oracle",
            "retrain_permission": False,
            "rows": [
                {
                    "job_id": job_id,
                    "actions": {
                        "forced_default_anchor": {"safety_rejected": True},
                        "f9_useful_peer": {"safety_rejected": True},
                    },
                }
            ],
        }
        _write(input_dir / "c2b_micro_gate.json", gate)
        for role in ("forced_default_anchor", "f9_useful_peer"):
            action_dir = input_dir / "c2b_micro_live_rows" / job_id / role / "attempt_1"
            forced_id = f"forced-u24-{role}"
            _write(action_dir / decomposition.LIVE_RESULT_NAME, _result(job_id, role, forced_id))
            _write(action_dir / decomposition.GATE_DECISION_NAME, _episode_gate())
            _write(action_dir / decomposition.LIVE_TELEMETRY_NAME, _telemetry())

        payload = decomposition.build_decomposition(input_dir)
        assert payload["source_integrity"]["passed"], payload["source_integrity"]
        assert payload["decomposition_gate"]["retrain_permission"] is False
        assert payload["decomposition_gate"]["confirmatory_permission"] is False
        assert payload["common_mode_contact_seed_count"] == 1
        row = payload["action_rows"][0]
        assert row["forced_decision_lineage"]["selected_action_id"].startswith("forced-u24-"), row
        assert row["safety"]["contact_time_series"]["peak_contact_after_forced_decision"] is True
        assert row["safety"]["contact_time_series"]["peak_samples"][0]["policy_update_index"] == 30
        assert row["failure_classification"]["hard_contact"] is True
        assert row["failure_classification"]["execution_failure"] is False

        # The CLI must reject diagnostic output inside the frozen input tree.
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "analyze_t32_c2b_failure_decomposition.py"),
                "--input-dir",
                str(input_dir),
                "--output-dir",
                str(input_dir / "forbidden_output"),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert process.returncode != 0, process.stdout + process.stderr

    print(
        json.dumps(
            {
                "status": "pass",
                "checks": [
                    "source_integrity",
                    "common_mode_hard_contact",
                    "u24_lineage_not_top_level_episode_action",
                    "late_peak_timing",
                    "no_unlock",
                    "frozen_output_boundary",
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
