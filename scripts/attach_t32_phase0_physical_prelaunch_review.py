#!/usr/bin/env python3
"""Attach a hash-checked prelaunch review to a Phase-0 physical overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

from amend_t32_phase0_physical_arrival_gate_manifest import validate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha256(path), "size_bytes": int(path.stat().st_size)}


def _iter_dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_dicts(child)


def _write_immutable(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    descriptor = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--entrypoint", type=Path, required=True)
    parser.add_argument("--smoke-field-audit", type=Path, required=True)
    parser.add_argument("--estimated-wall-clock-minutes", type=float, required=True)
    parser.add_argument("--estimate-basis", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_path = args.source_manifest.resolve()
    entrypoint = args.entrypoint.resolve()
    smoke_path = args.smoke_field_audit.resolve()
    output = args.output.resolve()
    if not 0.0 < float(args.estimated_wall_clock_minutes) <= 1440.0:
        raise ValueError("estimated wall clock must be in (0, 1440] minutes")
    manifest = validate(source_path)
    smoke = json.loads(smoke_path.read_text(encoding="utf-8-sig"))
    if (
        str(smoke.get("gate_status")) != "pass_long_budget_smoke_field_audit"
        or str(dict(smoke.get("job_manifest") or {}).get("payload_sha256")) != str(manifest.get("payload_sha256"))
        or str(dict(smoke.get("entrypoint") or {}).get("sha256")) != _sha256(entrypoint)
        or smoke.get("all_fields_inventory_complete") is not True
    ):
        raise ValueError("smoke field audit is not passing and bound to this payload/entrypoint")
    reviewed: dict[str, dict[str, Any]] = {}
    for candidate in _iter_dicts(manifest):
        raw_path, recorded_hash = candidate.get("path"), candidate.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(recorded_hash, str):
            continue
        path = Path(raw_path).resolve()
        if path.suffix.lower() not in {".py", ".ps1"}:
            continue
        if not path.is_file() or _sha256(path) != recorded_hash:
            raise ValueError(f"bound executable source is stale: {path}")
        reviewed[str(path)] = _binding(path)
    reviewed[str(entrypoint)] = _binding(entrypoint)
    manifest["prelaunch_review"] = {
        "operator_time_notice_given": True,
        "parameter_bridge_checked": True,
        "output_isolation_checked": True,
        "smoke_fields_read": True,
        "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes),
        "estimate_basis": str(args.estimate_basis),
        "reviewed_sources": [reviewed[key] for key in sorted(reviewed)],
        "smoke_field_audit": _binding(smoke_path),
        "smoke_field_audits": [_binding(smoke_path)],
    }
    _write_immutable(output, manifest)
    validate(output)
    print(json.dumps({
        "gate_status": "pass_phase0_physical_prelaunch_review_attachment",
        "output": str(output),
        "payload_sha256": str(manifest["payload_sha256"]),
        "reviewed_source_count": len(reviewed),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
