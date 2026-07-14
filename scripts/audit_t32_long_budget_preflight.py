"""Fail-closed dispatch preflight for a manifest-bound long T32 budget.

This is deliberately a dispatch-integrity audit, not an experiment evaluator.
It blocks common accidental runs: stale code bindings, held-out split access,
parallel/retry excess, duplicate row identities, and reuse of a nonempty output
directory. The report is bound to the exact manifest and entrypoint hashes.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
POLICY_PATH = PLAN / "T32_LONG_BUDGET_PREFLIGHT_POLICY_2026-07-12.json"
SCHEMA = "md_qd_swarm_t32_long_budget_preflight_v1"


class PreflightError(ValueError):
    """Raised for a dispatch condition that must fail closed."""


def _reject_non_finite(value: str) -> None:
    raise PreflightError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise PreflightError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            value = json.load(
                stream,
                parse_constant=_reject_non_finite,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PreflightError(f"cannot read strict JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise PreflightError(f"JSON root must be an object: {path}")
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
    """Keep the executable payload stable while recording post-smoke review."""

    return _canonical_sha256(
        {key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}}
    )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _iter_dicts(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _iter_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_dicts(child)


def _iter_strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _iter_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_strings(child)


def _iter_split_routing_strings(value: Any) -> Iterator[str]:
    """Yield only values that can actually route a job to a held-out split.

    Claim boundaries routinely say that validation/blind access is forbidden.
    Treating that prose as an access attempt would make a correct manifest
    fail merely for documenting the safeguard.
    """

    route_key_tokens = ("path", "dir", "root", "manifest", "split", "layout")
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, str) and any(token in str(key).lower() for token in route_key_tokens):
                yield child
            yield from _iter_split_routing_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_split_routing_strings(child)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _resolve_manifest_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _entrypoint_syntax(entrypoint: Path) -> tuple[bool, str]:
    if entrypoint.suffix.lower() == ".py":
        try:
            ast.parse(entrypoint.read_text(encoding="utf-8"), filename=str(entrypoint))
        except (OSError, UnicodeError, SyntaxError) as exc:
            return False, repr(exc)
        return True, "python_ast_parse_pass"
    if entrypoint.suffix.lower() == ".ps1":
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            return False, "PowerShell parser is unavailable"
        escaped = str(entrypoint).replace("'", "''")
        command = (
            "$tokens=$null; $errors=$null; "
            f"[System.Management.Automation.Language.Parser]::ParseFile('{escaped}', [ref]$tokens, [ref]$errors) | Out-Null; "
            "if($errors.Count){$errors | ForEach-Object { $_.ToString() }; exit 1}"
        )
        completed = subprocess.run([powershell, "-NoProfile", "-Command", command], capture_output=True, text=True)
        return completed.returncode == 0, (completed.stderr or completed.stdout or "powershell_parse_pass").strip()
    return False, f"unsupported entrypoint suffix: {entrypoint.suffix}"


def _manifest_entrypoint_is_bound(manifest: dict[str, Any], entrypoint: Path) -> bool:
    entry_hash = _sha256(entrypoint)
    for candidate in _iter_dicts(manifest):
        raw_path = candidate.get("path")
        raw_hash = candidate.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(raw_hash, str):
            continue
        if _resolve_manifest_path(raw_path) == entrypoint.resolve() and raw_hash == entry_hash:
            return True
    return False


def _bound_executable_paths(manifest: dict[str, Any]) -> set[Path]:
    """Return executable sources whose hashes are already bound by the manifest."""

    sources: set[Path] = set()
    for candidate in _iter_dicts(manifest):
        raw_path, raw_hash = candidate.get("path"), candidate.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(raw_hash, str):
            continue
        path = _resolve_manifest_path(raw_path)
        if path.suffix.lower() in {".py", ".ps1"}:
            sources.add(path)
    return sources


def _prelaunch_review_errors(manifest: dict[str, Any], manifest_path: Path, entrypoint: Path, policy: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Validate the explicit human/code review record required before long runs."""

    review = dict(manifest.get("prelaunch_review") or {})
    errors: list[str] = []
    required_flags = ("operator_time_notice_given", "parameter_bridge_checked", "output_isolation_checked", "smoke_fields_read")
    for key in required_flags:
        if review.get(key) is not True:
            errors.append(f"prelaunch_review.{key} must be true")
    estimate = review.get("estimated_wall_clock_minutes")
    maximum = float(dict(policy.get("hard_limits") or {}).get("maximum_expected_wall_clock_minutes", 1440))
    if not isinstance(estimate, (int, float)) or isinstance(estimate, bool) or not 0 < float(estimate) <= maximum:
        errors.append(f"estimated_wall_clock_minutes must be in (0, {maximum:g}]")
    if not isinstance(review.get("estimate_basis"), str) or not str(review["estimate_basis"]).strip():
        errors.append("prelaunch_review.estimate_basis is required")
    reviewed_paths: set[Path] = set()
    raw_sources = review.get("reviewed_sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        errors.append("prelaunch_review.reviewed_sources is required")
    else:
        for ordinal, raw in enumerate(raw_sources):
            if not isinstance(raw, dict):
                errors.append(f"reviewed_sources[{ordinal}] is not an object")
                continue
            path = _resolve_manifest_path(str(raw.get("path") or ""))
            recorded_hash = str(raw.get("sha256") or "")
            if not path.is_file():
                errors.append(f"reviewed source is missing: {path}")
            elif not recorded_hash or _sha256(path) != recorded_hash:
                errors.append(f"reviewed source hash is stale: {path}")
            reviewed_paths.add(path)
    bound_sources = _bound_executable_paths(manifest)
    expected_sources = bound_sources | {entrypoint.resolve()}
    missing_review = sorted(str(path) for path in expected_sources - reviewed_paths)
    if missing_review:
        errors.append("bound executable source missing from reviewed_sources: " + ", ".join(missing_review))
    raw_smoke_audit = review.get("smoke_field_audit")
    if not isinstance(raw_smoke_audit, dict):
        errors.append("prelaunch_review.smoke_field_audit is required")
    else:
        smoke_path = _resolve_manifest_path(str(raw_smoke_audit.get("path") or ""))
        smoke_hash = str(raw_smoke_audit.get("sha256") or "")
        if not smoke_path.is_file() or not smoke_hash or _sha256(smoke_path) != smoke_hash:
            errors.append("smoke_field_audit path/hash is stale")
        else:
            try:
                smoke_audit = _read_json(smoke_path)
            except PreflightError as exc:
                errors.append(f"smoke_field_audit is unreadable: {exc}")
            else:
                if str(smoke_audit.get("gate_status")) != "pass_long_budget_smoke_field_audit":
                    errors.append("smoke_field_audit did not pass")
                if str(dict(smoke_audit.get("job_manifest") or {}).get("payload_sha256")) != str(manifest.get("payload_sha256") or ""):
                    errors.append("smoke_field_audit binds a different executable JobManifest payload")
                if str(dict(smoke_audit.get("entrypoint") or {}).get("sha256")) != _sha256(entrypoint):
                    errors.append("smoke_field_audit binds a different entrypoint")
                if smoke_audit.get("all_fields_inventory_complete") is not True:
                    errors.append("smoke_field_audit field inventory is incomplete")
    return errors, {
        "estimated_wall_clock_minutes": estimate,
        "estimate_basis": review.get("estimate_basis"),
        "reviewed_source_count": len(reviewed_paths),
        "expected_source_count": len(expected_sources),
        "operator_time_notice_given": review.get("operator_time_notice_given"),
        "parameter_bridge_checked": review.get("parameter_bridge_checked"),
        "output_isolation_checked": review.get("output_isolation_checked"),
        "smoke_fields_read": review.get("smoke_fields_read"),
    }


def _binding_errors(manifest: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for candidate in _iter_dicts(manifest):
        raw_path, raw_hash = candidate.get("path"), candidate.get("sha256")
        if not isinstance(raw_path, str) or not isinstance(raw_hash, str):
            continue
        if any(token in raw_path for token in ("*", "?", "{")):
            continue
        path = _resolve_manifest_path(raw_path)
        if not path.is_file():
            errors.append(f"missing bound file: {path}")
        elif _sha256(path) != raw_hash:
            errors.append(f"stale bound file hash: {path}")
    return errors


def _numeric_limit_errors(manifest: dict[str, Any], policy: dict[str, Any]) -> list[str]:
    limits = dict(policy.get("hard_limits") or {})
    max_parallel = int(limits.get("maximum_parallel_isaac_processes", 4))
    max_retries = int(limits.get("maximum_retries_per_row", 1))
    errors: list[str] = []
    for candidate in _iter_dicts(manifest):
        for key, value in candidate.items():
            normalized = str(key).lower()
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            if "parallel" in normalized and value > max_parallel:
                errors.append(f"{key}={value} exceeds parallel limit {max_parallel}")
            if "retr" in normalized and value > max_retries:
                errors.append(f"{key}={value} exceeds retry limit {max_retries}")
    return errors


def _collection_errors(manifest: dict[str, Any]) -> list[str]:
    blocks = manifest.get("collection_blocks") or manifest.get("jobs") or []
    if not isinstance(blocks, list) or not blocks:
        return ["manifest has no collection_blocks/jobs"]
    identities: set[str] = set()
    output_dirs: set[str] = set()
    errors: list[str] = []
    for ordinal, raw_block in enumerate(blocks):
        if not isinstance(raw_block, dict):
            errors.append(f"block {ordinal} is not an object")
            continue
        identity = str(raw_block.get("collection_id") or raw_block.get("job_id") or "")
        if not identity:
            errors.append(f"block {ordinal} has no collection_id/job_id")
        elif identity in identities:
            errors.append(f"duplicate block identity: {identity}")
        else:
            identities.add(identity)
        output_dir = str(raw_block.get("output_dir") or "")
        if output_dir:
            if output_dir in output_dirs:
                errors.append(f"duplicate block output_dir: {output_dir}")
            output_dirs.add(output_dir)
    return errors


def _preflight_output_root_is_clean(run_root: Path, manifest: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Allow only declared command-only plans before the first Isaac dispatch."""

    if not run_root.exists():
        return True, {"state": "absent"}
    allowed_names = set(
        str(value) for value in list(
            dict(manifest.get("execution") or {}).get("preflight_allowed_output_artifacts") or []
        )
    )
    if not allowed_names:
        return not any(run_root.iterdir()), {"allowed_artifacts": [], "entries": []}
    job_dirs = {
        Path(str(row.get("output_dir") or "")).resolve()
        for row in list(manifest.get("collection_blocks") or manifest.get("jobs") or [])
        if str(row.get("output_dir") or "")
    }
    violations: list[str] = []
    allowed: list[str] = []
    for entry in run_root.rglob("*"):
        if entry.is_dir():
            continue
        parent = entry.parent.resolve()
        if parent in job_dirs and entry.name in allowed_names:
            allowed.append(str(entry))
        else:
            violations.append(str(entry))
    return not violations, {
        "allowed_artifacts": sorted(allowed),
        "violations": sorted(violations),
        "declared_allowlist": sorted(allowed_names),
    }


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    command = [
        executable,
        "--query-gpu=name,memory.total,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=20)
    return {
        "available": completed.returncode == 0,
        "returncode": int(completed.returncode),
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--entrypoint", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    manifest_path = args.job_manifest.resolve()
    entrypoint = args.entrypoint.resolve()
    run_root = args.run_root.resolve()
    output_path = args.output.resolve()
    try:
        policy = _read_json(POLICY_PATH)
        check("P00_POLICY", str(policy.get("status")) == "active", str(POLICY_PATH))
    except PreflightError as exc:
        policy = {}
        check("P00_POLICY", False, str(exc))
    try:
        manifest = _read_json(manifest_path)
        required_fields = list(policy.get("required_manifest_fields") or [])
        check("P01_MANIFEST_STRICT", all(field in manifest for field in required_fields), str(manifest_path))
        declared_hash = str(manifest.get("payload_sha256", ""))
        check("P02_MANIFEST_PAYLOAD_HASH", bool(declared_hash) and declared_hash == _manifest_payload_sha256(manifest), declared_hash)
    except PreflightError as exc:
        manifest = {}
        check("P01_MANIFEST_STRICT", False, str(exc))
        check("P02_MANIFEST_PAYLOAD_HASH", False, "manifest unavailable")

    forbidden = tuple(str(value).lower() for value in list(dict(policy.get("hard_limits") or {}).get("forbidden_split_tokens") or []))
    all_text = "\n".join(_iter_split_routing_strings(manifest)).lower()
    check("P03_HELDOUT_SPLIT_REJECT", not any(token in all_text for token in forbidden), "forbidden token scan")
    permissions = dict(manifest.get("permissions") or {})
    check(
        "P04_HELDOUT_PERMISSION_REJECT",
        not any(bool(permissions.get(key)) for key in ("validation64", "blind128", "blind64")),
        permissions,
    )
    binding_errors = _binding_errors(manifest)
    check("P05_BOUND_FILE_HASHES", not binding_errors, binding_errors)
    limit_errors = _numeric_limit_errors(manifest, policy)
    check("P06_PARALLEL_RETRY_LIMITS", not limit_errors, limit_errors)
    block_errors = _collection_errors(manifest)
    check("P07_UNIQUE_COLLECTION_BLOCKS", not block_errors, block_errors)
    permitted_roots = [ROOT / str(value) for value in list(dict(policy.get("hard_limits") or {}).get("permitted_output_roots") or [])]
    run_root_allowed = any(_is_within(run_root, parent) for parent in permitted_roots)
    run_root_clean, run_root_evidence = _preflight_output_root_is_clean(run_root, manifest)
    check("P08_NEW_OUTPUT_ROOT", run_root_allowed and run_root_clean, {"allowed": run_root_allowed, "clean": run_root_clean, "path": str(run_root), **run_root_evidence})
    syntax_ok, syntax_evidence = _entrypoint_syntax(entrypoint) if entrypoint.is_file() else (False, "entrypoint is missing")
    check("P09_ENTRYPOINT_SYNTAX", syntax_ok, syntax_evidence)
    check("P10_ENTRYPOINT_HASH_BOUND", syntax_ok and _manifest_entrypoint_is_bound(manifest, entrypoint), str(entrypoint))
    review_errors, review_evidence = _prelaunch_review_errors(manifest, manifest_path, entrypoint, policy)
    check("P11_PRELAUNCH_CODE_REVIEW_AND_ESTIMATE", not review_errors, {"errors": review_errors, **review_evidence})
    gpu = _gpu_snapshot()
    check("P12_GPU_SNAPSHOT", bool(gpu.get("available")), gpu)

    passed = all(bool(item["passed"]) for item in checks)
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "policy": {"path": str(POLICY_PATH), "sha256": _sha256(POLICY_PATH) if POLICY_PATH.is_file() else ""},
        "job_manifest": {"path": str(manifest_path), "sha256": _sha256(manifest_path) if manifest_path.is_file() else "", "payload_sha256": str(manifest.get("payload_sha256") or "")},
        "entrypoint": {"path": str(entrypoint), "sha256": _sha256(entrypoint) if entrypoint.is_file() else ""},
        "run_root": str(run_root),
        "gpu_snapshot": gpu,
        "checks": checks,
        "gate_status": "pass_long_budget_dispatch_preflight" if passed else "fail_long_budget_dispatch_preflight",
        "claim_boundary": "Dispatch integrity only; this artifact does not evaluate method performance.",
    }
    _write_json(output_path, report)
    print(json.dumps({"gate_status": report["gate_status"], "output": str(output_path)}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
