"""Bind a pre-dispatch smoke result to the exact long-budget code contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any, Iterator


SCHEMA = "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"


class AuditError(ValueError):
    """Raised when a smoke result cannot be used for a long-budget dispatch."""


def _reject_non_finite(value: str) -> None:
    raise AuditError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise AuditError(f"duplicate JSON key is forbidden: {key}")
        payload[key] = value
    return payload


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            value = json.load(stream, parse_constant=_reject_non_finite, object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"cannot read strict JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AuditError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _manifest_payload_sha256(manifest: dict[str, Any]) -> str:
    return _canonical_sha256(
        {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    )


def _field_paths(value: Any, prefix: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        if not value:
            yield prefix, "object(empty)"
        for key, child in value.items():
            yield from _field_paths(child, f"{prefix}.{key}")
    elif isinstance(value, list):
        if not value:
            yield prefix, "array(empty)"
        for index, child in enumerate(value):
            yield from _field_paths(child, f"{prefix}[{index}]")
    else:
        yield prefix, type(value).__name__


def _find_bound_path(value: Any, expected_path: Path, expected_hash: str) -> bool:
    if isinstance(value, dict):
        raw_path = value.get("path")
        raw_hash = value.get("sha256")
        if isinstance(raw_path, str) and isinstance(raw_hash, str):
            try:
                if Path(raw_path).resolve() == expected_path and raw_hash == expected_hash:
                    return True
            except OSError:
                pass
        return any(_find_bound_path(child, expected_path, expected_hash) for child in value.values())
    if isinstance(value, list):
        return any(_find_bound_path(child, expected_path, expected_hash) for child in value)
    return False


def _smoke_binds_manifest(smoke: dict[str, Any], manifest: Path, manifest_hash: str, payload_hash: str) -> bool:
    if _find_bound_path(smoke, manifest, manifest_hash):
        return True
    smoke_payload_hash = str(smoke.get("job_manifest_payload_sha256") or "")
    smoke_manifest = dict(smoke.get("job_manifest") or {})
    if smoke_payload_hash == payload_hash and str(smoke_manifest.get("path") or ""):
        try:
            return Path(str(smoke_manifest["path"])).resolve() == manifest
        except OSError:
            return False
    if str(smoke_manifest.get("payload_sha256") or "") == payload_hash:
        try:
            return Path(str(smoke_manifest.get("path") or "")).resolve() == manifest
        except OSError:
            return False
    raw_path = smoke.get("job_manifest")
    raw_hash = smoke.get("job_manifest_sha256")
    if not isinstance(raw_path, str) or not isinstance(raw_hash, str):
        return False
    try:
        return Path(raw_path).resolve() == manifest and raw_hash == manifest_hash
    except OSError:
        return False


def _smoke_binds_entrypoint(smoke: dict[str, Any], entrypoint: Path, entrypoint_hash: str) -> bool:
    if _find_bound_path(smoke, entrypoint, entrypoint_hash):
        return True
    return str(smoke.get("runner") or "") == str(entrypoint) and str(smoke.get("runner_sha256") or "") == entrypoint_hash


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--entrypoint", type=Path, required=True)
    parser.add_argument("--smoke-artifact", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    entrypoint = args.entrypoint.resolve()
    smoke_path = args.smoke_artifact.resolve()
    output = args.output.resolve()
    errors: list[str] = []
    try:
        manifest = _read_json(manifest_path)
        smoke = _read_json(smoke_path)
    except AuditError as exc:
        manifest, smoke = {}, {}
        errors.append(str(exc))
    manifest_hash = _sha256(manifest_path) if manifest_path.is_file() else ""
    payload_hash = str(manifest.get("payload_sha256") or "")
    if not payload_hash or payload_hash != _manifest_payload_sha256(manifest):
        errors.append("JobManifest executable payload hash is missing or stale")
    entrypoint_hash = _sha256(entrypoint) if entrypoint.is_file() else ""
    smoke_gate = str(smoke.get("gate_status") or "")
    if not entrypoint_hash:
        errors.append(f"entrypoint is missing: {entrypoint}")
    if not smoke_gate.startswith("pass_"):
        errors.append(f"smoke gate is not a pass: {smoke_gate or '<missing>'}")
    if not _smoke_binds_manifest(smoke, manifest_path, manifest_hash, payload_hash):
        errors.append("smoke artifact is not bound to the executable JobManifest payload")
    if not _smoke_binds_entrypoint(smoke, entrypoint, entrypoint_hash):
        errors.append("smoke artifact is not bound to the exact entrypoint")
    manifest_fields = list(_field_paths(manifest))
    smoke_fields = list(_field_paths(smoke))
    inventory = {"manifest": manifest_fields, "smoke": smoke_fields}
    inventory_hash = hashlib.sha256(json.dumps(inventory, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": {"path": str(manifest_path), "sha256": manifest_hash, "payload_sha256": payload_hash},
        "entrypoint": {"path": str(entrypoint), "sha256": entrypoint_hash},
        "smoke_artifact": {"path": str(smoke_path), "sha256": _sha256(smoke_path) if smoke_path.is_file() else "", "gate_status": smoke_gate},
        "manifest_field_count": len(manifest_fields),
        "smoke_field_count": len(smoke_fields),
        "field_inventory_sha256": inventory_hash,
        "all_fields_inventory_complete": True,
        "errors": errors,
        "gate_status": "pass_long_budget_smoke_field_audit" if not errors else "fail_long_budget_smoke_field_audit",
        "claim_boundary": "This is a dispatch smoke/field-integrity audit, not a performance result.",
    }
    _write_json(output, report)
    print(json.dumps({"gate_status": report["gate_status"], "output": str(output), "manifest_field_count": len(manifest_fields), "smoke_field_count": len(smoke_fields)}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
