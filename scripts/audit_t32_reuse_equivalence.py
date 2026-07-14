"""Audit whether an old T32 artifact may be reused in a new plan/version.

The rule is minimal rerun, not blind rerun.  A row can be reused only when the
artifact proves that every contract field relevant to the intended claim is
identical, or when the reuse scope is explicitly non-performance diagnostic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
FORMAL_SCOPES = {"performance_row", "baseline_row", "paired_comparison", "formal_table_row"}
DIAGNOSTIC_TOKENS = ("diagnostic", "smoke", "debug", "toy", "framework_only", "not_ready_for_paper")
DEFAULT_REQUIRED_EXACT_KEYS = (
    "public_manifest_sha256",
    "hidden_manifest_sha256",
    "geometry_hash",
    "route_graph_hash",
    "sensor_radius_m",
    "budget_updates",
    "safety_contract_hash",
    "hidden_leakage_contract_hash",
    "target_count",
    "method",
    "selector",
    "candidate_feature_dim",
    "candidate_action_heuristic_default_policy",
)


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _walk(obj: Any) -> Iterable[Any]:
    yield obj
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _walk(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk(value)


def _collect_values(obj: Any, key: str) -> list[Any]:
    values: list[Any] = []
    if isinstance(obj, dict):
        for item_key, value in obj.items():
            if str(item_key) == str(key):
                values.append(value)
            values.extend(_collect_values(value, key))
    elif isinstance(obj, list):
        for value in obj:
            values.extend(_collect_values(value, key))
    return values


def _has_diagnostic_marker(obj: Any, artifact_path: Path) -> bool:
    text_parts = [str(artifact_path).lower()]
    for value in _walk(obj):
        if isinstance(value, str):
            text_parts.append(value.lower())
    text = "\n".join(text_parts)
    return any(token in text for token in DIAGNOSTIC_TOKENS)


def _matches_expected(values: list[Any], expected: Any) -> bool:
    expected_text = str(expected)
    return any(str(value) == expected_text for value in values)


def _audit_row(row: dict[str, Any], *, default_required_exact_keys: tuple[str, ...]) -> dict[str, Any]:
    artifact_path = _resolve(str(row.get("artifact_path") or row.get("source_artifact") or ""))
    errors: list[str] = []
    warnings: list[str] = []
    if not artifact_path.exists():
        return {
            "method": str(row.get("method", "")),
            "reuse_scope": str(row.get("reuse_scope", "")),
            "artifact_path": str(artifact_path),
            "passed": False,
            "errors": [f"artifact does not exist: {artifact_path}"],
            "warnings": warnings,
        }
    try:
        payload = _read_json(artifact_path)
    except Exception as exc:  # noqa: BLE001
        return {
            "method": str(row.get("method", "")),
            "reuse_scope": str(row.get("reuse_scope", "")),
            "artifact_path": str(artifact_path),
            "passed": False,
            "errors": [f"artifact failed to parse as JSON: {exc}"],
            "warnings": warnings,
        }

    reuse_scope = str(row.get("reuse_scope", "diagnostic"))
    formal = reuse_scope in FORMAL_SCOPES or bool(row.get("formal_claim", False))
    if formal and _has_diagnostic_marker(payload, artifact_path) and not bool(row.get("allow_diagnostic_reuse", False)):
        errors.append("formal reuse requested from diagnostic/smoke/framework-only artifact")

    expected_contract = dict(row.get("expected_contract") or {})
    for key in list(row.get("required_exact_keys") or default_required_exact_keys):
        if key in expected_contract:
            values = _collect_values(payload, key)
            if not values:
                errors.append(f"missing required contract key in artifact: {key}")
            elif not _matches_expected(values, expected_contract[key]):
                errors.append(
                    f"contract mismatch for {key}: expected {expected_contract[key]!r}, observed {sorted({str(v) for v in values})[:5]}"
                )

    if bool(row.get("target_manifest_changed", False)):
        exact_public = "public_manifest_sha256" in expected_contract and _matches_expected(
            _collect_values(payload, "public_manifest_sha256"), expected_contract.get("public_manifest_sha256")
        )
        exact_hidden = "hidden_manifest_sha256" in expected_contract and _matches_expected(
            _collect_values(payload, "hidden_manifest_sha256"), expected_contract.get("hidden_manifest_sha256")
        )
        if formal and not (exact_public and exact_hidden):
            errors.append(
                "target_manifest_changed=true: formal performance reuse requires exact public_manifest_sha256 and hidden_manifest_sha256 match"
            )

    changed_dimensions = [str(value) for value in list(row.get("changed_dimensions") or [])]
    allowed_changed_dimensions = {str(value) for value in list(row.get("allowed_changed_dimensions_for_reuse") or [])}
    unexpected_changes = sorted(set(changed_dimensions).difference(allowed_changed_dimensions))
    if formal and unexpected_changes:
        errors.append(f"formal reuse has unapproved changed dimensions: {unexpected_changes}")

    if not expected_contract:
        warnings.append("no expected_contract provided; reuse can only be treated as diagnostic precheck")
    if not str(row.get("reason", "")).strip():
        warnings.append("reuse reason is empty")

    return {
        "method": str(row.get("method", "")),
        "reuse_scope": reuse_scope,
        "artifact_path": str(artifact_path),
        "formal": bool(formal),
        "diagnostic_marker_detected": bool(_has_diagnostic_marker(payload, artifact_path)),
        "changed_dimensions": changed_dimensions,
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
    }


def audit(manifest_path: Path) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    rows = list(manifest.get("rows") or manifest.get("reuse_rows") or [])
    default_keys = tuple(manifest.get("default_required_exact_keys") or DEFAULT_REQUIRED_EXACT_KEYS)
    results = [_audit_row(dict(row), default_required_exact_keys=default_keys) for row in rows]
    failed = [row for row in results if not bool(row.get("passed"))]
    return {
        "schema": "md_qd_swarm_t32_reuse_equivalence_audit_v1",
        "manifest_path": str(manifest_path),
        "target_version": str(manifest.get("target_version", "")),
        "row_count": len(results),
        "failed_count": len(failed),
        "passed": len(failed) == 0 and bool(results),
        "results": results,
        "claim_boundary": [
            "This audit permits minimal rerun only when exact contract equivalence is proven.",
            "Rows from a changed target manifest cannot support a formal paired performance claim unless public/hidden manifest hashes match.",
            "Diagnostic artifacts may be reused for debugging, not for formal performance claims, unless explicitly allowed and justified.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-manifest", required=True)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    manifest_path = _resolve(str(args.reuse_manifest))
    report = audit(manifest_path)
    text = json.dumps(report, indent=2, sort_keys=True)
    if str(args.output).strip():
        output = _resolve(str(args.output))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
