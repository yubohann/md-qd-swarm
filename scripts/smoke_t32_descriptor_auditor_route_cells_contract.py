"""Regression smoke for the descriptor-auditor/live route-cell ABI."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from audit_t32_descriptor_causality_smoke import _has_nonempty_selected_route_cells


def main() -> int:
    checks = {
        "one_cell_route_accepted": _has_nonempty_selected_route_cells([78]),
        "multi_cell_route_accepted": _has_nonempty_selected_route_cells([78, 91]),
        "empty_route_rejected": not _has_nonempty_selected_route_cells([]),
        "missing_route_rejected": not _has_nonempty_selected_route_cells(None),
        "scalar_count_rejected": not _has_nonempty_selected_route_cells(1),
    }
    if not all(checks.values()):
        raise SystemExit("descriptor auditor route-cell ABI smoke failed")
    print(json.dumps({"gate_status": "pass_descriptor_auditor_route_cells_contract_smoke", "checks": checks}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
