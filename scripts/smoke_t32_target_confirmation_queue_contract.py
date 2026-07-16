"""CPU smoke for queued one-drone target confirmation semantics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.target_confirmation_protocol import audit_queued_confirmation_protocol


def _event(name: str, target: int, ids: list[int], continuing: list[int] | None = None) -> dict:
    payload = {"event": name, "target_index": target, "assigned_confirm_agent_ids": ids}
    if name == "team_broadcast_target_found":
        payload.update(
            {
                "continuing_non_confirm_agent_ids": continuing if continuing is not None else [],
                "search_agents_continue_other_targets": True,
            }
        )
    if name == "target_confirmed_release_agents":
        payload = {"event": name, "target_index": target, "released_agent_ids": ids}
    return payload


def main() -> int:
    queued_then_reassigned = [
        _event("team_broadcast_target_found", 4, [], list(range(8))),
        _event("target_detected_assign_confirmers", 4, []),
        _event("target_reassign_missing_confirmer", 4, [2]),
        _event("target_confirmed_release_agents", 4, [2]),
    ]
    immediate = [
        _event("team_broadcast_target_found", 5, [4], [0, 1, 2, 3, 5, 6, 7]),
        _event("target_detected_assign_confirmers", 5, [4]),
        _event("target_confirmed_release_agents", 5, [4]),
    ]
    invalid_two_confirmers = [
        _event("team_broadcast_target_found", 6, [1, 2], [0, 3, 4, 5, 6, 7]),
        _event("target_detected_assign_confirmers", 6, [1, 2]),
    ]
    valid = audit_queued_confirmation_protocol(queued_then_reassigned + immediate, agent_count=8, confirmation_agents=1)
    invalid = audit_queued_confirmation_protocol(invalid_two_confirmers, agent_count=8, confirmation_agents=1)
    checks = {
        "queued_zero_initial_assignment_is_legal": valid["one_confirmer_per_target_assignment"] is True,
        "queued_broadcast_leaves_all_eight_searching": valid["broadcast_keeps_non_confirming_drones_searching"] is True,
        "deferred_assignment_is_recorded": valid["deferred_assignment_event_count"] == 1,
        "multi_confirmer_assignment_rejected": invalid["one_confirmer_per_target_assignment"] is False,
    }
    output = ROOT / "debug" / "c3_v6_discovery_completion_bug_20260716" / "target_confirmation_queue_contract_smoke.json"
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable smoke: {output}")
    output.write_text(json.dumps({"result": "pass" if all(checks.values()) else "fail", "checks": checks, "valid": valid, "invalid": invalid}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": "pass" if all(checks.values()) else "fail", "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
