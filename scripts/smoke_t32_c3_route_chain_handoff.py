"""CPU fixtures for the C3 frozen-route physical handoff witness."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.route_chain_handoff import (
    validate_ordered_route_chain_handoff,
    validate_physical_route_response,
)


def main() -> int:
    advanced = validate_ordered_route_chain_handoff([152, 238, 248, 258], 238)
    assert advanced == {
        "valid": True,
        "reason": "ordered_route_chain_member",
        "route_cells": [152, 238, 248, 258],
        "applied_cell": 238,
        "execution_index": 1,
    }

    wrong_chain = validate_ordered_route_chain_handoff([229, 238, 248], 17)
    assert wrong_chain["valid"] is False
    assert wrong_chain["reason"] == "applied_cell_not_in_frozen_route_chain"

    missing = validate_ordered_route_chain_handoff([229, 238, 248], None)
    assert missing["valid"] is False
    assert missing["reason"] == "missing_applied_public_cell"

    guard = validate_physical_route_response(
        handoff_applied=True,
        trajectory_guard_intervened=True,
        distance_before_m=9.0,
        distance_after_m=8.0,
    )
    assert guard["valid"] is False
    assert guard["reason"] == "trajectory_guard_intervened"

    print("PASS: route-chain advance accepted; wrong/missing cells and guard intervention rejected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
