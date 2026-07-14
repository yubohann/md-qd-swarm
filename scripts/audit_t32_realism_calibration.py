"""Audit the realism-calibration ladder without inflating proxy evidence."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import load_t32_machine_contract  # noqa: E402


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY_PATH = PLAN_DIR / "T32_REALISM_CALIBRATION_REGISTRY_2026-07-11.json"
OUTPUT_JSON = PLAN_DIR / "REALISM_CALIBRATION_AUDIT.json"
OUTPUT_MD = PLAN_DIR / "REALISM_CALIBRATION_AUDIT.md"
SARENV_PDF = Path(r"E:\md_qd_swarm_文献包_20260710\34_Grontved2025_SAREnv.pdf")

SOURCE_SCHEMA = "md_qd_swarm_t32_sarenv_neutral_source_control_v2"
REGISTRY_SCHEMA = "md_qd_swarm_t32_realism_calibration_registry_v2"
MAPPING_VERSION = "t32_sarenv_public_geometry_mapping_spec_v2"
EXPECTED_AXES = {f"F{index}" for index in range(1, 10)}
PROMOTION_GATE_KEYS = {
    "axis_coverage_complete",
    "source_holdout_passed",
    "metric_contract_unit_smoke_passed",
    "all_preregistered_thresholds_passed",
    "all_evidence_artifacts_passed",
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _root_path(value: Any, *, field: str, errors: list[str]) -> Path | None:
    text = str(value or "").strip()
    if not text:
        errors.append(f"{field}: missing path")
        return None
    path = Path(text)
    path = path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        errors.append(f"{field}: artifact must be inside the project root: {path}")
        return None
    return path


def _exact_keys(value: Any, expected: set[str], *, field: str, errors: list[str]) -> bool:
    if not isinstance(value, dict):
        errors.append(f"{field}: expected object")
        return False
    actual = set(value)
    if actual != expected:
        errors.append(
            f"{field}: exact-key mismatch missing={sorted(expected - actual)} "
            f"extra={sorted(actual - expected)}"
        )
        return False
    return True


def _source_file_hashes(source_payload: dict[str, Any]) -> dict[str, str]:
    rows = ((source_payload.get("provenance") or {}).get("source_files") or {})
    return {
        str(name): str((row or {}).get("sha256") or "")
        for name, row in sorted(rows.items())
    }


def _source_inventory_hashes_current(source_payload: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    source_files = ((source_payload.get("provenance") or {}).get("source_files") or {})
    for name, row_any in sorted(source_files.items()):
        row = row_any if isinstance(row_any, dict) else {}
        path = _root_path(row.get("path"), field=f"source.provenance.source_files.{name}.path", errors=errors)
        if path is None or not path.is_file():
            errors.append(f"source.provenance.source_files.{name}: file missing")
            continue
        if _sha256(path) != str(row.get("sha256") or ""):
            errors.append(f"source.provenance.source_files.{name}: stale SHA-256")
        if path.stat().st_size != int(row.get("size_bytes", -1)):
            errors.append(f"source.provenance.source_files.{name}: stale size")

    dataset_signature_rows: list[dict[str, str]] = []
    for index, dataset_any in enumerate(source_payload.get("datasets") or []):
        dataset = dataset_any if isinstance(dataset_any, dict) else {}
        dataset_id = str(dataset.get("dataset_id") or "")
        provenance = dataset.get("provenance") or {}
        current_hashes: dict[str, str] = {}
        for kind in ("geojson", "heatmap"):
            row = provenance.get(kind) or {}
            path = _root_path(
                row.get("path"),
                field=f"source.datasets[{index}].provenance.{kind}.path",
                errors=errors,
            )
            if path is None or not path.is_file():
                errors.append(f"source.datasets[{index}].provenance.{kind}: file missing")
                continue
            actual_hash = _sha256(path)
            current_hashes[kind] = actual_hash
            if actual_hash != str(row.get("sha256") or ""):
                errors.append(f"source.datasets[{index}].provenance.{kind}: stale SHA-256")
            if path.stat().st_size != int(row.get("size_bytes", -1)):
                errors.append(f"source.datasets[{index}].provenance.{kind}: stale size")
        if set(current_hashes) == {"geojson", "heatmap"}:
            dataset_signature_rows.append(
                {
                    "dataset_id": dataset_id,
                    "geojson_sha256": current_hashes["geojson"],
                    "heatmap_sha256": current_hashes["heatmap"],
                }
            )
    actual_signature = hashlib.sha256(
        json.dumps(dataset_signature_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    recorded_signature = str(
        (source_payload.get("provenance") or {}).get("dataset_content_signature_sha256") or ""
    )
    if actual_signature != recorded_signature:
        errors.append("source.provenance.dataset_content_signature_sha256: stale")
    return not errors, errors


def _validate_evidence_artifact(
    name: str,
    row: Any,
    *,
    expected_schema: str,
    expected_split: str,
    errors: list[str],
) -> bool:
    if not _exact_keys(
        row,
        {"path", "sha256", "schema", "passed", "split_name"},
        field=f"promotion.evidence_artifacts.{name}",
        errors=errors,
    ):
        return False
    if row.get("passed") is not True:
        return False
    if str(row.get("schema")) != expected_schema:
        errors.append(f"promotion.evidence_artifacts.{name}: schema mismatch")
        return False
    if str(row.get("split_name")) != expected_split:
        errors.append(f"promotion.evidence_artifacts.{name}: split mismatch")
        return False
    path = _root_path(row.get("path"), field=f"promotion.evidence_artifacts.{name}.path", errors=errors)
    if path is None or not path.is_file():
        errors.append(f"promotion.evidence_artifacts.{name}: file missing")
        return False
    actual_hash = _sha256(path)
    if str(row.get("sha256")) != actual_hash:
        errors.append(f"promotion.evidence_artifacts.{name}: stale or incorrect SHA-256")
        return False
    try:
        payload = _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"promotion.evidence_artifacts.{name}: invalid JSON: {exc!r}")
        return False
    if str(payload.get("schema")) != expected_schema:
        errors.append(f"promotion.evidence_artifacts.{name}: payload schema mismatch")
        return False
    if str(payload.get("split_name")) != expected_split:
        errors.append(f"promotion.evidence_artifacts.{name}: payload split mismatch")
        return False
    return payload.get("passed") is True


def _validate_promotion(
    payload: dict[str, Any],
    *,
    contract: dict[str, Any],
    registry: dict[str, Any],
    source_payload: dict[str, Any],
    source_path: Path,
) -> tuple[bool, dict[str, Any]]:
    errors: list[str] = []
    spec = registry.get("promotion_artifact_contract") or {}
    expected_top = {
        "schema",
        "created_utc",
        "machine_contract_sha256",
        "registry_binding",
        "source_control_binding",
        "split",
        "preregistration",
        "axis_coverage",
        "evidence_artifacts",
        "gate_results",
        "claim_scope",
    }
    _exact_keys(payload, expected_top, field="promotion", errors=errors)
    if str(payload.get("schema")) != str(spec.get("artifact_schema")):
        errors.append("promotion.schema: mismatch")
    try:
        created = datetime.fromisoformat(str(payload.get("created_utc") or "").replace("Z", "+00:00"))
        if created.tzinfo is None:
            raise ValueError("timezone missing")
    except ValueError as exc:
        errors.append(f"promotion.created_utc: invalid timezone-aware timestamp: {exc!r}")

    current_contract_hash = str(contract.get("_contract_sha256") or "")
    if str(payload.get("machine_contract_sha256")) != current_contract_hash:
        errors.append("promotion.machine_contract_sha256: not current")

    registry_binding = payload.get("registry_binding") or {}
    _exact_keys(
        registry_binding,
        {"path", "sha256", "schema"},
        field="promotion.registry_binding",
        errors=errors,
    )
    if str(registry_binding.get("path")) != _rel(REGISTRY_PATH):
        errors.append("promotion.registry_binding.path: mismatch")
    if str(registry_binding.get("sha256")) != _sha256(REGISTRY_PATH):
        errors.append("promotion.registry_binding.sha256: not current")
    if str(registry_binding.get("schema")) != REGISTRY_SCHEMA:
        errors.append("promotion.registry_binding.schema: mismatch")

    source_binding = payload.get("source_control_binding") or {}
    _exact_keys(
        source_binding,
        {
            "path",
            "sha256",
            "schema",
            "mapping_version",
            "dataset_content_signature_sha256",
            "source_files_sha256",
        },
        field="promotion.source_control_binding",
        errors=errors,
    )
    if str(source_binding.get("path")) != _rel(source_path):
        errors.append("promotion.source_control_binding.path: mismatch")
    if str(source_binding.get("sha256")) != _sha256(source_path):
        errors.append("promotion.source_control_binding.sha256: not current")
    if str(source_binding.get("schema")) != SOURCE_SCHEMA:
        errors.append("promotion.source_control_binding.schema: mismatch")
    if str(source_binding.get("mapping_version")) != MAPPING_VERSION:
        errors.append("promotion.source_control_binding.mapping_version: mismatch")
    current_dataset_signature = str(
        (source_payload.get("provenance") or {}).get("dataset_content_signature_sha256") or ""
    )
    if str(source_binding.get("dataset_content_signature_sha256")) != current_dataset_signature:
        errors.append("promotion.source_control_binding.dataset_content_signature_sha256: mismatch")
    if source_binding.get("source_files_sha256") != _source_file_hashes(source_payload):
        errors.append("promotion.source_control_binding.source_files_sha256: mismatch")

    split_spec = spec.get("split") or {}
    split = payload.get("split") or {}
    _exact_keys(split, {"name", "role", "seeds"}, field="promotion.split", errors=errors)
    if split != {key: split_spec.get(key) for key in ("name", "role", "seeds")}:
        errors.append("promotion.split: does not match the frozen train-side split")
    contract_holdout = list((contract.get("split_contract") or {}).get("profile_holdout_seeds") or [])
    if list(split_spec.get("seeds") or []) != contract_holdout:
        errors.append("registry promotion split seeds disagree with current machine contract")
    if str(split.get("name")) in set(split_spec.get("forbidden_splits") or []):
        errors.append("promotion.split: protected evaluation split is forbidden")

    preregistration = payload.get("preregistration") or {}
    if preregistration != (spec.get("preregistration") or {}):
        errors.append("promotion.preregistration: metrics, thresholds or look rules changed")

    axis_rows = payload.get("axis_coverage")
    if not isinstance(axis_rows, list):
        errors.append("promotion.axis_coverage: expected list")
        axis_rows = []
    axis_by_name: dict[str, dict[str, Any]] = {}
    for index, row_any in enumerate(axis_rows):
        row = row_any if isinstance(row_any, dict) else {}
        _exact_keys(
            row,
            {"axis", "support_class", "status", "metric_ids", "evidence_artifact_ids", "claim_scope"},
            field=f"promotion.axis_coverage[{index}]",
            errors=errors,
        )
        axis = str(row.get("axis") or "")
        if axis in axis_by_name:
            errors.append(f"promotion.axis_coverage: duplicate {axis}")
        axis_by_name[axis] = row
    if set(axis_by_name) != EXPECTED_AXES:
        errors.append("promotion.axis_coverage: must contain exactly F1-F9")

    direct_axes = set(((spec.get("axis_coverage") or {}).get("direct_promotion_axes") or []))
    direct_metric_ids = set(
        list(((spec.get("preregistration") or {}).get("metric_order") or []))[:3]
    )
    direct_axes_passed = True
    for axis in sorted(EXPECTED_AXES):
        registry_axis = (registry.get("axes") or {}).get(axis) or {}
        row = axis_by_name.get(axis) or {}
        expected_support = str(registry_axis.get("sarenv_support_class") or "")
        if str(row.get("support_class")) != expected_support:
            errors.append(f"promotion.axis_coverage.{axis}: support class mismatch")
        status = str(row.get("status") or "")
        if axis in direct_axes:
            if status not in {"passed", "failed"}:
                errors.append(f"promotion.axis_coverage.{axis}: direct axis needs passed/failed status")
            if not direct_metric_ids.issubset(set(row.get("metric_ids") or [])):
                errors.append(f"promotion.axis_coverage.{axis}: missing direct preregistered metrics")
            direct_axes_passed = direct_axes_passed and status == "passed"
        elif expected_support == "transferred":
            if status != "transferred_not_validated":
                errors.append(f"promotion.axis_coverage.{axis}: transferred evidence cannot be promoted")
        elif status != "unsupported_by_source":
            errors.append(f"promotion.axis_coverage.{axis}: unsupported source must stay blocked")

    required_artifacts = spec.get("required_evidence_artifacts") or {}
    evidence = payload.get("evidence_artifacts") or {}
    _exact_keys(evidence, set(required_artifacts), field="promotion.evidence_artifacts", errors=errors)
    artifact_passes = {
        name: _validate_evidence_artifact(
            name,
            evidence.get(name),
            expected_schema=str(expected_schema),
            expected_split=str(split_spec.get("name")),
            errors=errors,
        )
        for name, expected_schema in required_artifacts.items()
    }

    gates = payload.get("gate_results") or {}
    _exact_keys(gates, PROMOTION_GATE_KEYS, field="promotion.gate_results", errors=errors)
    if gates.get("axis_coverage_complete") is not (set(axis_by_name) == EXPECTED_AXES):
        errors.append("promotion.gate_results.axis_coverage_complete: inconsistent")
    if gates.get("all_evidence_artifacts_passed") is not all(artifact_passes.values()):
        errors.append("promotion.gate_results.all_evidence_artifacts_passed: inconsistent")
    metric_smoke_passed = bool(
        (((source_payload.get("synchronous_multi_agent_first_visible_quality_contract") or {}).get("unit_smoke") or {}).get("passed"))
    )
    if gates.get("metric_contract_unit_smoke_passed") is not metric_smoke_passed:
        errors.append("promotion.gate_results.metric_contract_unit_smoke_passed: inconsistent")

    claim_scope = payload.get("claim_scope") or {}
    _exact_keys(
        claim_scope,
        {"validated_scope", "excluded_axes", "forbidden_claim"},
        field="promotion.claim_scope",
        errors=errors,
    )
    if str(claim_scope.get("validated_scope")) != "sarenv_direct_2d_density_radial_tail_cluster_only":
        errors.append("promotion.claim_scope.validated_scope: overbroad or unknown")
    if set(claim_scope.get("excluded_axes") or []) != EXPECTED_AXES - direct_axes:
        errors.append("promotion.claim_scope.excluded_axes: must exclude every non-direct axis")

    schema_and_bindings_valid = not errors
    gates_passed = bool(gates) and all(gates.get(key) is True for key in PROMOTION_GATE_KEYS)
    validated = bool(schema_and_bindings_valid and direct_axes_passed and gates_passed)
    return validated, {
        "schema_and_bindings_valid": schema_and_bindings_valid,
        "all_direct_axes_passed": direct_axes_passed,
        "all_gates_passed": gates_passed,
        "artifact_passes": artifact_passes,
        "errors": errors,
    }


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# T32 realism calibration audit",
        "",
        f"status: `{report['overall_status']}`",
        f"source_adapter_ready: `{str(report['source_adapter_ready']).lower()}`",
        f"validated_realism_claim_ready: `{str(report['validated_realism_claim_ready']).lower()}`",
        "",
        "| axis | source support | implementation | calibration | claim status |",
        "|---|---|---|---|---|",
    ]
    for row in report["axes"]:
        lines.append(
            f"| `{row['axis']}` | `{row['sarenv_support_class']}` | `{row['implementation']}` | "
            f"`{row['empirical_calibration']}` | {row['claim_status']} |"
        )
    lines.extend(["", "## Missing promotion evidence", ""])
    for item in report["missing_promotion_evidence"]:
        lines.append(f"- {item}")
    if report["consistency_errors"]:
        lines.extend(["", "## Integrity errors", ""])
        for item in report["consistency_errors"]:
            lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    contract = load_t32_machine_contract()
    registry = _read_json(REGISTRY_PATH)
    errors: list[str] = []
    if str(registry.get("schema")) != REGISTRY_SCHEMA:
        errors.append("Realism registry schema mismatch")
    if str(registry.get("overall_status")) != "operationally_motivated_not_empirically_calibrated":
        errors.append("Realism registry overstates current calibration status")

    neutral = registry.get("neutral_reference") or {}
    neutral_source = ROOT / str(neutral.get("local_source") or "")
    source_artifact_text = neutral.get("source_adapter_artifact")
    source_artifact = ROOT / str(source_artifact_text) if source_artifact_text else None
    calibration_artifact_text = neutral.get("current_t32_calibration_artifact")
    calibration_artifact = ROOT / str(calibration_artifact_text) if calibration_artifact_text else None
    source_payload: dict[str, Any] = {}
    if source_artifact and source_artifact.is_file():
        try:
            source_payload = _read_json(source_artifact)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid SAREnv source-adapter artifact: {exc!r}")

    source_inventory = source_payload.get("dataset_inventory") or {}
    source_integrity = source_payload.get("dataset_integrity") or {}
    source_mapping = source_payload.get("t32_public_geometry_mapping_specification") or {}
    source_split = source_payload.get("source_center_stratified_fit_holdout") or {}
    metric_contract = source_payload.get("synchronous_multi_agent_first_visible_quality_contract") or {}
    metric_smoke = metric_contract.get("unit_smoke") or {}
    support = (source_payload.get("source_support_boundary") or {}).get("axis_support") or {}
    registry_axes = registry.get("axes") or {}
    source_hashes_current, source_hash_errors = _source_inventory_hashes_current(source_payload)
    errors.extend(source_hash_errors)
    support_matches = set(support) == EXPECTED_AXES and all(
        str((support.get(axis) or {}).get("support_class"))
        == str((registry_axes.get(axis) or {}).get("sarenv_support_class"))
        and list((support.get(axis) or {}).get("source_observables") or [])
        == list((registry_axes.get(axis) or {}).get("sarenv_source_observables") or [])
        for axis in EXPECTED_AXES
    )
    smoke_checks = metric_smoke.get("checks") or {}
    source_adapter_ready = bool(
        source_payload.get("schema") == SOURCE_SCHEMA
        and (source_payload.get("source_adapter_readiness") or {}).get("ready") is True
        and source_inventory.get("complete") is True
        and int(source_inventory.get("audited_dataset_count", 0))
        == int(source_inventory.get("discovered_dataset_count", -1))
        and source_integrity.get("passed") is True
        and int(source_integrity.get("failure_count", -1)) == 0
        and source_mapping.get("status") == "specification_only_t32_neutral_manifests_not_generated"
        and source_mapping.get("version") == MAPPING_VERSION
        and source_split.get("center_disjoint") is True
        and int(source_split.get("fit_count", 0)) + int(source_split.get("holdout_count", 0))
        == int(source_inventory.get("audited_dataset_count", -1))
        and int(source_split.get("fit_count", 0)) > 0
        and int(source_split.get("holdout_count", 0)) > 0
        and metric_contract.get("version") == "t32_synchronous_first_visible_quality_v1"
        and metric_smoke.get("passed") is True
        and set(smoke_checks) == {
            "input_order_invariant",
            "same_step_multi_agent_overlap_counted_once",
            "repeated_path_does_not_increase_quality",
        }
        and all(value is True for value in smoke_checks.values())
        and support_matches
        and source_hashes_current
    )
    if bool((registry.get("promotion_evidence") or {}).get("source_adapter_ready")) != source_adapter_ready:
        errors.append("Realism registry source_adapter_ready disagrees with the source artifact")

    axes: list[dict[str, Any]] = []
    for axis in sorted(EXPECTED_AXES, key=lambda value: int(value[1:])):
        row = dict((registry.get("axes") or {}).get(axis) or {})
        implementation = str(row.get("implementation") or "missing")
        calibration = str(row.get("empirical_calibration") or "missing")
        support_class = str(row.get("sarenv_support_class") or "missing")
        if support_class == "direct":
            claim_status = "direct SAREnv source observable; T32 calibration artifact still required"
        elif support_class == "transferred":
            claim_status = "transferred metric only; no direct realism claim"
        else:
            claim_status = "unsupported by SAREnv; empirical realism claim blocked"
        axes.append(
            {
                "axis": axis,
                "name": str(row.get("name") or ""),
                "implementation": implementation,
                "empirical_calibration": calibration,
                "sarenv_support_class": support_class,
                "sarenv_source_observables": list(row.get("sarenv_source_observables") or []),
                "claim_status": claim_status,
            }
        )

    promotion_present = bool(calibration_artifact and calibration_artifact.is_file())
    promotion_validated = False
    promotion_validation: dict[str, Any] = {
        "schema_and_bindings_valid": False,
        "all_direct_axes_passed": False,
        "all_gates_passed": False,
        "artifact_passes": {},
        "errors": [],
    }
    if promotion_present and calibration_artifact is not None and source_artifact is not None:
        try:
            promotion_payload = _read_json(calibration_artifact)
            promotion_validated, promotion_validation = _validate_promotion(
                promotion_payload,
                contract=contract,
                registry=registry,
                source_payload=source_payload,
                source_path=source_artifact,
            )
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            promotion_validation["errors"] = [f"Invalid promotion artifact: {exc!r}"]
        errors.extend(promotion_validation["errors"])

    required = list(((registry.get("paper_language") or {}).get("validated_realism_claim_requires") or []))
    artifact_passes = promotion_validation.get("artifact_passes") or {}
    missing = [item for item in required if artifact_passes.get(item) is not True]
    if not promotion_present:
        missing.insert(0, "strict current-contract train-side promotion artifact")
    validated_ready = bool(source_adapter_ready and promotion_validated)
    report = {
        "schema": "md_qd_swarm_t32_realism_calibration_audit_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "registry_sha256": _sha256(REGISTRY_PATH),
        "overall_status": str(registry.get("overall_status")),
        "source_adapter_ready": source_adapter_ready,
        "validated_realism_claim_ready": validated_ready,
        "neutral_control": {
            "source_path": str(neutral_source),
            "source_present": neutral_source.exists(),
            "literature_path": str(SARENV_PDF),
            "literature_present": SARENV_PDF.is_file(),
            "source_adapter_artifact": None if source_artifact is None else str(source_artifact),
            "source_adapter_artifact_present": bool(source_artifact and source_artifact.is_file()),
            "source_adapter_artifact_sha256": (
                _sha256(source_artifact) if source_artifact and source_artifact.is_file() else None
            ),
            "source_dataset_inventory": source_inventory,
            "source_dataset_integrity": source_integrity,
            "source_inventory_hashes_current": source_hashes_current,
            "source_center_stratified_fit_holdout": source_split,
            "mapping_specification_status": source_mapping.get("status"),
            "axis_source_support_matches_registry": support_matches,
            "first_visible_metric_unit_smoke": metric_smoke,
            "calibration_artifact": None if calibration_artifact is None else str(calibration_artifact),
            "calibration_artifact_present": promotion_present,
        },
        "promotion_artifact_validation": promotion_validation,
        "axes": axes,
        "missing_promotion_evidence": missing,
        "consistency_errors": errors,
        "allowed_paper_language": str((registry.get("paper_language") or {}).get("allowed")),
        "forbidden_paper_language": str((registry.get("paper_language") or {}).get("forbidden")),
    }
    OUTPUT_JSON.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    OUTPUT_MD.write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(OUTPUT_JSON),
                "error_count": len(errors),
                "source_adapter_ready": source_adapter_ready,
                "validated_realism_claim_ready": validated_ready,
            },
            indent=2,
        )
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
