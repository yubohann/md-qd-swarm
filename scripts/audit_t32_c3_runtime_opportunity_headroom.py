"""Post-hoc, audit-only diagnosis for a completed bounded C3 paired pilot.

The script may read evaluator-only target manifests only after the bounded pilot
has completed.  It emits aggregate distance and confirmation-geometry evidence,
never target coordinates or IDs, and never feeds an actor, ranker, or label.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_c3_runtime_opportunity_headroom_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha(path)}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _distance_summary(records: list[dict[str, Any]], targets: list[list[float]], radius_xy: float, radius_z: float) -> dict[str, Any]:
    positions = [position for record in records for position in list(record.get("root_pos_w") or [])]
    if not positions or not targets:
        raise ValueError("telemetry has no positions or evaluator manifest has no targets")
    distances = [
        (
            math.hypot(float(position[0]) - target[0], float(position[1]) - target[1]),
            abs(float(position[2]) - target[2]),
            math.dist([float(position[0]), float(position[1]), float(position[2])], target),
        )
        for position in positions
        for target in targets
    ]
    best = min(distances, key=lambda item: item[2])
    confirmation_geometry_samples = sum(
        xy <= radius_xy and z <= radius_z for xy, z, _ in distances
    )
    per_agent_paths: list[float] = []
    agent_count = len(list(records[0].get("root_pos_w") or []))
    for agent_index in range(agent_count):
        series = [record["root_pos_w"][agent_index] for record in records]
        per_agent_paths.append(sum(math.dist(left, right) for left, right in zip(series, series[1:])))
    return {
        "minimum_xy_distance_m": round(best[0], 6),
        "minimum_z_distance_m": round(best[1], 6),
        "minimum_3d_distance_m": round(best[2], 6),
        "confirmation_geometry_sample_count": int(confirmation_geometry_samples),
        "mean_observed_path_length_m": round(sum(per_agent_paths) / len(per_agent_paths), 6),
        "max_observed_path_length_m": round(max(per_agent_paths), 6),
        "record_count": len(records),
        "agent_count": agent_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch-manifest", required=True, type=Path)
    parser.add_argument("--paired-pilot-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dispatch_path = args.dispatch_manifest.resolve()
    paired_path = args.paired_pilot_audit.resolve()
    dispatch = _read(dispatch_path)
    paired = _read(paired_path)
    if paired.get("strict_execution_and_label_chain_pass") is not True:
        raise SystemExit("headroom diagnosis requires a valid strict pilot execution chain")
    if paired.get("nondefault_return_difference_observed") is not False:
        raise SystemExit("headroom diagnosis is only valid for a non-discriminative pilot")

    jobs = {str(job.get("scenario_cell_id") or ""): dict(job) for job in list(dispatch.get("jobs") or [])}
    rows: list[dict[str, Any]] = []
    for cell in ("G0T1", "G1T1"):
        job = jobs.get(cell)
        if not job:
            raise SystemExit(f"dispatch is missing {cell}")
        hidden_path = Path(str(dict(job.get("inputs") or {}).get("hidden_manifest_evaluator_only", {}).get("path") or "")).resolve()
        hidden = _read(hidden_path)
        if hidden.get("audit_only") is not True or hidden.get("policy_loadable") is not False:
            raise SystemExit(f"hidden manifest is not evaluator-only: {hidden_path}")
        targets = [list(map(float, dict(target).get("xyz_m") or [])) for target in list(hidden.get("targets") or [])]
        if not targets or any(len(target) != 3 for target in targets):
            raise SystemExit(f"hidden manifest has invalid target geometry: {hidden_path}")
        for index in range(4):
            action_dir = Path(str(job.get("output_dir") or "")).resolve() / "forced_returns" / f"action_{index:02d}"
            result_path = action_dir / "c3_forced_return_result.json"
            result = _read(result_path)
            if result.get("status") != "pass_c3_forced_return" or result.get("hidden_leakage") is not False:
                raise SystemExit(f"invalid forced result for post-hoc diagnosis: {result_path}")
            gate_path = action_dir / "gate_decision.json"
            gate = _read(gate_path)
            radius_xy = float(gate.get("target_confirmation_radius_m"))
            radius_z = float(gate.get("target_confirmation_z_radius_m"))
            telemetry_path = action_dir / "live_cf2x_city_policy_telemetry.json"
            telemetry = _read(telemetry_path)
            summary = _distance_summary(
                list(telemetry.get("records") or []), targets, radius_xy, radius_z
            )
            rows.append({
                "scenario_cell_id": cell,
                "action_index": index,
                "action_role": str(result.get("action_role") or ""),
                "forced_result": _binding(result_path),
                "gate": _binding(gate_path),
                "telemetry": _binding(telemetry_path),
                "confirmation_radius_xy_m": radius_xy,
                "confirmation_radius_z_m": radius_z,
                "target_state_event_count": len(list(telemetry.get("target_state_events") or [])),
                "discovery_event_count": len(list(telemetry.get("discovery_events") or [])),
                **summary,
            })

    no_confirmation_geometry = all(row["confirmation_geometry_sample_count"] == 0 for row in rows)
    no_target_events = all(
        row["target_state_event_count"] == 0 and row["discovery_event_count"] == 0 for row in rows
    )
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch_manifest": _binding(dispatch_path),
        "paired_pilot_audit": _binding(paired_path),
        "posthoc_evaluator_only": True,
        "hidden_target_coordinates_emitted": False,
        "rows": rows,
        "all_runs_lack_confirmation_geometry": no_confirmation_geometry,
        "all_runs_lack_target_discovery_or_confirmation_events": no_target_events,
        "diagnosis": (
            "runtime_opportunity_headroom_absent_no_confirmable_target_encounter_within_u120"
            if no_confirmation_geometry and no_target_events
            else "inconclusive_requires_separate_authorized_diagnosis"
        ),
        "next_gate": "blocked_full_c3_collection_and_training",
        "claim_boundary": "Post-hoc evaluator-only diagnosis of the completed bounded pilot. It does not leak target coordinates into the actor/ranker, alter labels, authorize a new rollout, alter horizons/targets/reward, or support C3/RL/QD performance claims.",
    }
    _write(args.output.resolve(), report)
    print(json.dumps({"diagnosis": report["diagnosis"], "output": str(args.output.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
