"""CPU-only audit that the live aggregate smoke commits before native shutdown."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LIVE_SMOKE = ROOT / "scripts" / "smoke_t32_e8g_layout_aggregate_live.py"
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "e8g_layout_aggregate_durable_contract_smoke_v1.json"
)
SCHEMA = "md_qd_swarm_t32_e8g_layout_aggregate_durable_contract_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(output: Path) -> dict[str, Any]:
    tree = ast.parse(LIVE_SMOKE.read_text(encoding="utf-8-sig"), filename=str(LIVE_SMOKE))
    run_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    write_lines = [
        node.lineno for node in ast.walk(run_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_write"
    ]
    close_lines = [
        node.lineno for node in ast.walk(run_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "close"
    ]
    durable_flag_present = "artifact_committed_before_app_close" in LIVE_SMOKE.read_text(encoding="utf-8-sig")
    primary_commit_before_close = bool(write_lines and close_lines and min(write_lines) < min(close_lines))
    passed = primary_commit_before_close and durable_flag_present
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_e8g_layout_aggregate_durable_contract" if passed else "fail_e8g_layout_aggregate_durable_contract",
        "passed": passed,
        "isaac_started": False,
        "live_smoke": {"path": str(LIVE_SMOKE), "sha256": _sha(LIVE_SMOKE)},
        "primary_commit_before_close": primary_commit_before_close,
        "durable_flag_present": durable_flag_present,
        "write_call_lines": sorted(write_lines),
        "close_call_lines": sorted(close_lines),
        "claim_boundary": "Source-order durability audit only; no Isaac process or scientific result is produced.",
    }
    _write(output.resolve(), payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
