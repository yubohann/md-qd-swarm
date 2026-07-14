"""Bind the completed r8 G0T1/G1T1 slates into one City-only pilot gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _cell_check(payload: dict[str, Any], scenario: str, schema: str) -> dict[str, bool]:
    actions = list(payload.get("actions") or [])
    scope = str(payload.get("bounded_scope") or "")
    return {
        "schema": payload.get("schema") == schema,
        "scenario_scope": scenario in scope,
        "strict_chain": payload.get("strict_execution_and_label_chain_pass") is True,
        "return_difference": payload.get("nondefault_return_difference_observed") is True,
        "gate": str(payload.get("gate_status") or "").startswith("pass_city_only_c3_"),
        "four_actions": len(actions) == 4,
        "within_city_only": "RIVERMARK_CITY" in str(payload.get("bounded_scope") or ""),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--g0-slate", required=True, type=Path)
    parser.add_argument("--g1-slate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dispatch_path, g0_path, g1_path = args.dispatch.resolve(), args.g0_slate.resolve(), args.g1_slate.resolve()
    dispatch, g0, g1 = _read(dispatch_path), _read(g0_path), _read(g1_path)
    checks = {
        "dispatch_schema": dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1",
        "dispatch_payload": bool(str(dispatch.get("payload_sha256") or "")),
        "g0": _cell_check(g0, "G0T1", "md_qd_swarm_t32_city_only_c3_g0t1_four_action_slate_audit_v1"),
        "g1": _cell_check(g1, "G1T1", "md_qd_swarm_t32_city_only_c3_r8_g1t1_four_action_slate_audit_v1"),
        "same_seed": "seed2026079702" in str(g0.get("bounded_scope") or "")
        and "seed2026079702" in str(g1.get("bounded_scope") or ""),
        "same_dispatch": str(dict(g0.get("dispatch") or {}).get("sha256") or "") == _sha(dispatch_path)
        and str(dict(g1.get("dispatch") or {}).get("sha256") or "") == _sha(dispatch_path),
    }
    passed = checks["dispatch_schema"] and checks["dispatch_payload"] and checks["same_seed"] and checks["same_dispatch"] and all(checks["g0"].values()) and all(checks["g1"].values())
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "cells": {"G0T1": _binding(g0_path), "G1T1": _binding(g1_path)},
        "checks": checks,
        "strict_execution_and_label_chain_pass": bool(all(checks["g0"].values()) and all(checks["g1"].values())),
        "nondefault_return_difference_observed": bool(checks["g0"]["return_difference"] or checks["g1"]["return_difference"]),
        "gate_status": "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only" if passed else "fail_city_only_c3_r8_paired_pilot",
        "next_gate": "new_fresh_city_collection_block_cpu_preflight_only" if passed else "preserve_pilot_result_and_block_collection",
        "within_city_only": True,
        "map_disjoint": False,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "One r8 City-only paired forced-return pilot. It permits only a separate fresh collection-block CPU preflight; it is not C3 training, true RL, QD, validation, blind, map-disjoint, or generalization evidence.",
    }
    _write_new(args.output, report)
    print(json.dumps({"audit": _binding(args.output), "gate_status": report["gate_status"]}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
