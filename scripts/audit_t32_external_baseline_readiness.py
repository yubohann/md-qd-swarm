"""Audit four independent readiness layers for T32 external baselines."""

from __future__ import annotations

import argparse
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
MARVEL_ROOT = ROOT / "external" / "public_benchmarks" / "MARVEL"
DEFAULT_OUTPUT_JSON = PLAN_DIR / "EXTERNAL_BASELINE_READINESS.json"
DEFAULT_INTERFACE_SMOKE_PATH = PLAN_DIR / "T32_EXTERNAL_BASELINE_INTERFACE_SMOKE_2026-07-11.json"
DEFAULT_MODEL_PREFLIGHT_PATH = PLAN_DIR / "T32_EXTERNAL_BASELINE_MODEL_PREFLIGHT_2026-07-11.json"
LITERATURE_ROOT = Path(r"E:\md_qd_swarm_文献包_20260710")
CODE_LIBRARY_ROOT = Path(r"E:\github_repos")
LIVE_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
INTERFACE_SCHEMA = "md_qd_swarm_t32_external_baseline_interface_smoke_v2"
MODEL_PREFLIGHT_SCHEMA = "md_qd_swarm_t32_external_baseline_model_preflight_v1"
QDAC_PREFLIGHT_SCHEMA = "md_qd_swarm_t32_qdac_brax_fidelity_preflight_v1"
SARENV_INTERFACE_SMOKE_SCHEMA = "md_qd_swarm_t32_sarenv_neutral_mapping_interface_smoke_v1"
ADAPTER_EXECUTION_SMOKE_SCHEMA = "md_qd_swarm_t32_external_adapter_execution_smoke_v1"
MARVEL_SOURCE_PROVENANCE_SCHEMA = "md_qd_swarm_t32_marvel_source_provenance_audit_v1"
STYLE_IMPLEMENTATION_ID = "md_qd_swarm.racer_fuel_style.coverage_segment_v1"

PAPER_HINTS = {
    "MARVEL": "13_Chiun2025_MARVEL_Constrained-FoV_MARL_Exploration.pdf",
    "DARE": "41_DARE2025_Diffusion_Policy_Autonomous_Robot_Exploration.pdf",
    "QDAC": "03_Grillotti2024_QDAC_Quality-Diversity_Actor-Critic.pdf",
    "SAREnv": "34_Grontved2025_SAREnv.pdf",
    "FUEL": "25_Zhou2021_FUEL.pdf",
    "RACER": "26_Zhou2023_RACER.pdf",
}

FORMAL_IMPLEMENTATION_DENYLIST = {
    "marvel_adapter",
    "envs.public_adapters.marvel_adapter",
    "sarenv_adapter",
    "envs.public_adapters.sarenv_adapter",
    "sarenv_official_adapter",
    "envs.public_adapters.sarenv_official_adapter",
    "sarenv_proxy",
    "proxy",
    "fallback",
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
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _implementation_denied(implementation_id: str) -> bool:
    normalized = str(implementation_id or "").strip().lower().replace("/", ".")
    return any(
        normalized == token or normalized.endswith(f".{token}") or token in normalized.split(":")
        for token in FORMAL_IMPLEMENTATION_DENYLIST
    ) or "fallback" in normalized or "proxy" in normalized


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _exact_directory_matches(root: Path, method: str) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(
        str(path)
        for path in root.iterdir()
        if path.is_dir() and path.name.casefold() == method.casefold()
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-smoke", type=Path, default=DEFAULT_INTERFACE_SMOKE_PATH)
    parser.add_argument("--model-preflight", type=Path, default=DEFAULT_MODEL_PREFLIGHT_PATH)
    parser.add_argument(
        "--qdac-preflight",
        type=Path,
        help="Optional CPU-only QDAC/Brax fidelity preflight artifact.",
    )
    parser.add_argument(
        "--sarenv-interface-smoke",
        type=Path,
        help=(
            "Optional CPU-only SAREnv public-input mapping smoke artifact. "
            "It can establish only neutral-control interface readiness, never a policy baseline."
        ),
    )
    parser.add_argument(
        "--marvel-source-provenance",
        type=Path,
        help=(
            "Optional CPU-only MARVEL local-mirror versus official-checkout provenance audit. "
            "A valid failed provenance gate records a source-integrity blocker; it is not a "
            "readiness-audit consistency failure or an algorithm result."
        ),
    )
    parser.add_argument(
        "--adapter-execution-smoke",
        action="append",
        default=[],
        metavar="METHOD=PATH",
        help=(
            "Optional actual public-only T32 adapter execution artifact for MARVEL, DARE or QDAC. "
            "A valid artifact proves one non-training action smoke only, never formal readiness."
        ),
    )
    parser.add_argument("--output-json", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--output-md",
        type=Path,
        help="Defaults to the JSON output path with a .md suffix.",
    )
    return parser.parse_args()


def _strict_source_hash_check(source: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    critical = source.get("critical_files")
    if not isinstance(critical, list) or not critical:
        return False, ["missing critical_files hash inventory"]
    signature_rows: list[dict[str, str]] = []
    for index, row_any in enumerate(critical):
        row = row_any if isinstance(row_any, dict) else {}
        if set(row) != {"path", "sha256", "size_bytes"}:
            errors.append(f"critical_files[{index}] exact-key mismatch")
            continue
        path = ROOT / str(row.get("path") or "")
        if not path.is_file():
            errors.append(f"critical source missing: {path}")
            continue
        actual_hash = _sha256(path)
        if actual_hash != str(row.get("sha256")):
            errors.append(f"critical source hash stale: {_rel(path)}")
        if path.stat().st_size != int(row.get("size_bytes", -1)):
            errors.append(f"critical source size stale: {_rel(path)}")
        signature_rows.append({"path": _rel(path), "sha256": actual_hash})
    actual_signature = hashlib.sha256(
        json.dumps(signature_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual_signature != str(source.get("content_signature_sha256") or ""):
        errors.append("critical source content signature stale")
    return not errors, errors


def _preflight_source_authenticity(
    source: dict[str, Any], expected_origin_token: str
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    critical = source.get("critical_files")
    if not isinstance(critical, list) or not critical:
        return False, ["missing CPU-preflight critical-file inventory"]
    signature_rows: list[dict[str, str | None]] = []
    for index, row_any in enumerate(critical):
        row = row_any if isinstance(row_any, dict) else {}
        path = ROOT / str(row.get("path") or "")
        if row.get("present") is not True or not path.is_file():
            errors.append(f"CPU-preflight critical source missing at index {index}: {_rel(path)}")
            continue
        actual_hash = _sha256(path)
        if actual_hash != str(row.get("sha256") or ""):
            errors.append(f"CPU-preflight critical source hash stale: {_rel(path)}")
        if path.stat().st_size != int(row.get("size_bytes", -1)):
            errors.append(f"CPU-preflight critical source size stale: {_rel(path)}")
        signature_rows.append({"path": _rel(path), "sha256": actual_hash})
    actual_signature = hashlib.sha256(
        json.dumps(signature_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if actual_signature != str(source.get("content_signature_sha256") or ""):
        errors.append("CPU-preflight critical source content signature stale")
    revision = source.get("revision") or {}
    origin = str(revision.get("origin") or "").lower().replace(".git", "")
    if not (
        revision.get("git_revision_available") is True
        and str(revision.get("commit") or "")
        and expected_origin_token in origin
    ):
        errors.append("CPU-preflight Git revision/origin does not authenticate the claimed upstream")
    return not errors, errors


def _source_authenticity(method: str, source: dict[str, Any]) -> tuple[bool, list[str]]:
    hashes_current, errors = _strict_source_hash_check(source)
    revision = source.get("revision") or {}
    origin = str(revision.get("origin") or "").lower()
    expected_origin_token = {
        "MARVEL": "marmotlab/marvel",
        "DARE": "marmotlab/dare",
    }.get(method, "")
    revision_ready = bool(
        revision.get("git_revision_available") is True
        and str(revision.get("commit") or "")
        and expected_origin_token
        and expected_origin_token in origin.replace(".git", "")
    )
    if not revision_ready:
        errors.append("Git revision/origin does not authenticate the claimed upstream")
    return bool(hashes_current and revision_ready), errors


def _project_artifact_hash_matches(
    path_text: Any,
    expected_sha256: Any,
    *,
    field: str,
) -> tuple[bool, list[str]]:
    """Verify a referenced project artifact without trusting an arbitrary path."""
    errors: list[str] = []
    candidate = Path(str(path_text or ""))
    candidate = candidate if candidate.is_absolute() else ROOT / candidate
    try:
        candidate = candidate.resolve()
        candidate.relative_to(ROOT.resolve())
    except ValueError:
        return False, [f"{field} escapes the project root"]
    if not candidate.is_file():
        return False, [f"{field} is missing"]
    if _sha256(candidate) != str(expected_sha256 or ""):
        errors.append(f"{field} hash is stale")
    return not errors, errors


def _is_sha256(value: Any) -> bool:
    text = str(value or "")
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text.lower())


def _parse_adapter_execution_specs(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Adapter execution smoke must be METHOD=PATH, received {value!r}")
        method, path_text = value.split("=", 1)
        method = method.strip().upper()
        if method not in {"MARVEL", "DARE", "QDAC"}:
            raise ValueError(
                "Adapter execution smoke supports MARVEL, DARE or QDAC only; "
                "SAREnv is a neutral control, not a policy baseline."
            )
        if method in parsed:
            raise ValueError(f"Duplicate adapter execution smoke for {method}")
        path = Path(path_text.strip())
        parsed[method] = path if path.is_absolute() else ROOT / path
    return parsed


def _validate_adapter_execution_smoke(
    payload: dict[str, Any],
    *,
    method: str,
    machine_contract_sha256: str,
    expected_preflight_sha256: str,
    source_authenticity_ready: bool,
) -> tuple[bool, list[str]]:
    """Fail closed unless a real public-only T32 action was executed and audited."""
    errors: list[str] = []
    if payload.get("schema") != ADAPTER_EXECUTION_SMOKE_SCHEMA:
        errors.append("adapter execution smoke schema mismatch")
    if str(payload.get("method") or "").upper() != method:
        errors.append("adapter execution smoke method mismatch")
    if str(payload.get("machine_contract_sha256") or "") != machine_contract_sha256:
        errors.append("adapter execution smoke is bound to a stale machine contract")
    if str(payload.get("upstream_preflight_sha256") or "") != expected_preflight_sha256:
        errors.append("adapter execution smoke upstream preflight hash is stale or mismatched")
    if payload.get("public_state_only") is not True:
        errors.append("adapter execution smoke must declare public_state_only=true")
    if payload.get("hidden_target_access_detected") is not False:
        errors.append("adapter execution smoke must record hidden_target_access_detected=false")
    if payload.get("formal_row_generated") is not False or payload.get("formal_ready") is not False:
        errors.append("adapter execution smoke must not claim a formal row or formal readiness")
    adapter = payload.get("adapter") or {}
    implementation_id = str(adapter.get("implementation_id") or "")
    if not implementation_id or _implementation_denied(implementation_id):
        errors.append("adapter execution smoke implementation_id is missing or formal-denylisted")
    fidelity_class = str(adapter.get("fidelity_class") or "")
    if fidelity_class not in {"official", "reduced"}:
        errors.append("adapter execution smoke fidelity_class must be official or reduced")
    if fidelity_class == "official" and not source_authenticity_ready:
        errors.append("official adapter claim requires source-authenticity readiness")
    source_ok, source_errors = _project_artifact_hash_matches(
        adapter.get("source_path"),
        adapter.get("source_sha256"),
        field="adapter execution source",
    )
    if not source_ok:
        errors.extend(source_errors)
    execution = payload.get("execution") or {}
    for key in (
        "t32_environment_episode_started",
        "selector_invoked",
        "frozen_safety_executor_invoked",
        "route_executed",
    ):
        if execution.get(key) is not True:
            errors.append(f"adapter execution smoke must record {key}=true")
    if execution.get("training_started") is not False:
        errors.append("adapter execution smoke must record training_started=false")
    lineage = payload.get("lineage") or {}
    if not str(lineage.get("seed") or "").strip():
        errors.append("adapter execution smoke lineage seed is missing")
    for key in (
        "public_state_hash",
        "candidate_set_hash",
        "route_hash",
        "executed_route_hash",
    ):
        if not _is_sha256(lineage.get(key)):
            errors.append(f"adapter execution smoke lineage {key} must be a SHA-256")
    if not str(lineage.get("selector_source") or "").strip():
        errors.append("adapter execution smoke lineage selector_source is missing")
    audits = payload.get("safety_and_leakage_audit") or {}
    if audits.get("passed") is not True:
        errors.append("adapter execution smoke safety/leakage audit did not pass")
    audit_ok, audit_errors = _project_artifact_hash_matches(
        audits.get("artifact_path"),
        audits.get("artifact_sha256"),
        field="adapter execution safety/leakage artifact",
    )
    if not audit_ok:
        errors.extend(audit_errors)
    return not errors, errors


def _validate_sarenv_neutral_interface_smoke(
    payload: dict[str, Any],
    *,
    machine_contract_sha256: str,
) -> tuple[bool, list[str]]:
    """Validate an executed SAREnv public-input smoke without promoting it."""
    errors: list[str] = []
    if payload.get("schema") != SARENV_INTERFACE_SMOKE_SCHEMA:
        errors.append("SAREnv neutral interface smoke schema mismatch")
    if payload.get("passed") is not True:
        errors.append("SAREnv neutral interface smoke did not pass")
    if str(payload.get("status") or "") != "interface_smoke_passed_not_empirical_t32_realism_calibration":
        errors.append("SAREnv neutral interface smoke status is not the required non-promotion status")
    checks = payload.get("checks") or {}
    required_checks = {
        "all_public_manifests_public_only",
        "all_public_supports_derived",
        "public_geometry_target_independent",
        "source_adapter_explicitly_does_not_unlock_protected_work",
        "source_control_valid_and_pending_only",
    }
    if not isinstance(checks, dict) or any(checks.get(key) is not True for key in required_checks):
        errors.append("SAREnv neutral interface smoke lacks required public-only checks")
    calibration = payload.get("calibration_contract") or {}
    machine = calibration.get("machine_contract") or {}
    if str(machine.get("sha256") or "") != machine_contract_sha256:
        errors.append("SAREnv neutral interface smoke is bound to a stale machine contract")
    source_control = payload.get("source_control") or {}
    source_ok, source_errors = _project_artifact_hash_matches(
        source_control.get("path"),
        source_control.get("sha256"),
        field="SAREnv source-control artifact",
    )
    if not source_ok:
        errors.extend(source_errors)
    promotion = payload.get("promotion_eligibility") or {}
    if promotion.get("eligible") is not False:
        errors.append("SAREnv mapping smoke must not claim realism promotion eligibility")
    return not errors, errors


def _validate_marvel_source_provenance(payload: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate provenance evidence without requiring its source gate to pass."""
    errors: list[str] = []
    if payload.get("schema") != MARVEL_SOURCE_PROVENANCE_SCHEMA:
        errors.append("MARVEL source-provenance schema mismatch")
    scope = str(payload.get("scope") or "")
    if "CPU-only source-provenance audit" not in scope:
        errors.append("MARVEL source-provenance scope is not CPU-only")
    audit_source = payload.get("audit_source") or {}
    expected_audit_path = "scripts/audit_t32_marvel_source_provenance.py"
    if str(audit_source.get("path") or "") != expected_audit_path:
        errors.append("MARVEL source-provenance audit-source path mismatch")
    audit_source_ok, audit_source_errors = _project_artifact_hash_matches(
        audit_source.get("path"),
        audit_source.get("sha256"),
        field="MARVEL source-provenance audit source",
    )
    if not audit_source_ok:
        errors.extend(audit_source_errors)
    execution_guard = payload.get("execution_guard") or {}
    for key in (
        "model_inference_executed",
        "isaac_started",
        "brax_episode_started",
        "external_environment_episode_started",
        "training_started",
        "t32_rollout_started",
        "formal_row_generated",
    ):
        if execution_guard.get(key) is not False:
            errors.append(f"MARVEL source-provenance must keep {key}=false")
    inputs = payload.get("inputs") or {}
    if str(inputs.get("local_root") or "") != _rel(MARVEL_ROOT):
        errors.append("MARVEL source-provenance local root mismatch")
    checkout = inputs.get("official_checkout") or {}
    origin = str(checkout.get("origin") or "").lower().replace(".git", "")
    if "marmotlab/marvel" not in origin or checkout.get("origin_matches_expected") is not True:
        errors.append("MARVEL source-provenance official origin is not authenticated")
    if checkout.get("git_work_tree") is not True or checkout.get("worktree_clean") is not True:
        errors.append("MARVEL source-provenance official checkout is not a clean Git worktree")
    comparison = payload.get("comparison") or {}
    mismatch_count = comparison.get("source_content_mismatch_count")
    if not isinstance(mismatch_count, int) or isinstance(mismatch_count, bool) or mismatch_count < 0:
        errors.append("MARVEL source-provenance mismatch count is invalid")
    gate = payload.get("gate") or {}
    source_ready = gate.get("source_authenticity_ready")
    if not isinstance(source_ready, bool):
        errors.append("MARVEL source-provenance source_authenticity_ready must be boolean")
    if gate.get("passed") is not source_ready:
        errors.append("MARVEL source-provenance gate/pass disagreement")
    status = str(gate.get("status") or "")
    expected_status = (
        "pass_marvel_local_source_exactly_matches_official_checkout"
        if source_ready is True
        else "fail_marvel_local_source_diverges_from_official_checkout"
    )
    if status != expected_status:
        errors.append("MARVEL source-provenance gate status mismatch")
    if source_ready is True and mismatch_count != 0:
        errors.append("MARVEL source-provenance passed despite source-content mismatch")
    if source_ready is False and mismatch_count == 0:
        errors.append("MARVEL source-provenance failed without a source-content mismatch")
    if gate.get("formal_external_baseline_ready") is not False:
        errors.append("MARVEL source-provenance must never grant formal external readiness")
    return not errors, errors


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# T32 external baseline readiness",
        "",
        f"created_utc: `{report['created_utc']}`",
        "",
        "| method | source authenticity | CPU model preflight | bridge contract | executable adapter smoke | T32 bridge | neutral-control smoke | fidelity | formal |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for row in report["methods"]:
        lines.append(
            f"| `{row['method']}` | {row['source_authenticity_ready']} | "
            f"{row['model_cpu_preflight_ready']} | {row['adapter_contract_valid']} | "
            f"{row['executable_t32_adapter_smoke_ready']} | {row['t32_bridge_ready']} | "
            f"{row['neutral_control_interface_smoke_ready']} | `{row['fidelity_class']}` | "
            f"{row['formal_rows_ready']} |"
        )
    lines.extend(["", "## Boundary", ""])
    for item in report["claim_boundary"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    interface_smoke_path = _rooted(args.interface_smoke)
    model_preflight_path = _rooted(args.model_preflight)
    qdac_preflight_path = _rooted(args.qdac_preflight) if args.qdac_preflight else None
    adapter_execution_paths = _parse_adapter_execution_specs(args.adapter_execution_smoke)
    sarenv_interface_smoke_path = (
        _rooted(args.sarenv_interface_smoke) if args.sarenv_interface_smoke else None
    )
    marvel_source_provenance_path = (
        _rooted(args.marvel_source_provenance) if args.marvel_source_provenance else None
    )
    output_json = _rooted(args.output_json)
    output_md = _rooted(args.output_md) if args.output_md else output_json.with_suffix(".md")
    contract = load_t32_machine_contract()
    methods = ((contract.get("external_baseline_contract") or {}).get("methods") or {})
    method_names = sorted(str(method) for method in methods)
    external_source_inventory = {
        "scope": "Exact directory-name inventory only; it is not source-authenticity or adapter-readiness evidence.",
        "github_repos_root": {
            "path": str(CODE_LIBRARY_ROOT),
            "present": CODE_LIBRARY_ROOT.is_dir(),
            "exact_method_directory_matches": {
                method: _exact_directory_matches(CODE_LIBRARY_ROOT, method)
                for method in method_names
            },
        },
        "public_benchmarks_root": {
            "path": str(ROOT / "external" / "public_benchmarks"),
            "present": (ROOT / "external" / "public_benchmarks").is_dir(),
            "exact_method_directory_matches": {
                method: _exact_directory_matches(ROOT / "external" / "public_benchmarks", method)
                for method in method_names
            },
        },
        "literature_exact_files": {
            method: {
                "path": str(LITERATURE_ROOT / PAPER_HINTS[method]),
                "present": (LITERATURE_ROOT / PAPER_HINTS[method]).is_file(),
            }
            for method in method_names
            if method in PAPER_HINTS
        },
    }
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    registry_path = PLAN_DIR / "EXPERIMENT_REGISTRY.yaml"
    try:
        experiment_registry = _read_json(registry_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        experiment_registry = {}
        errors.append(f"Experiment registry is missing or invalid: {exc!r}")
    external_resource_domain = (
        ((experiment_registry.get("resources") or {}).get("budget_domains") or {}).get(
            "external_reproduction"
        )
        or {}
    )
    if not isinstance(external_resource_domain, dict):
        external_resource_domain = {}
        errors.append("Experiment registry external_reproduction budget domain is invalid")
    try:
        interface_smoke = _read_json(interface_smoke_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        interface_smoke = {}
        errors.append(f"External baseline interface smoke artifact is missing or invalid: {exc!r}")
    if interface_smoke.get("schema") != INTERFACE_SCHEMA:
        errors.append("External baseline interface smoke schema mismatch")
    if str(interface_smoke.get("machine_contract_sha256") or "") != str(contract["_contract_sha256"]):
        errors.append("External baseline interface smoke is bound to a stale machine contract")
    execution_guard = interface_smoke.get("execution_guard") or {}
    if set(execution_guard) != {
        "training_started",
        "isaac_started",
        "official_environment_episode_started",
        "model_inference_executed",
        "formal_row_generated",
    } or any(value is not False for value in execution_guard.values()):
        errors.append("Interface smoke execution guard is incomplete or reports forbidden execution")
    try:
        model_preflight = _read_json(model_preflight_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        model_preflight = {}
        errors.append(f"External baseline model preflight artifact is missing or invalid: {exc!r}")
    if model_preflight.get("schema") != MODEL_PREFLIGHT_SCHEMA:
        errors.append("External baseline model preflight schema mismatch")
    if str(model_preflight.get("machine_contract_sha256") or "") != str(contract["_contract_sha256"]):
        errors.append("External baseline model preflight is bound to a stale machine contract")
    qdac_preflight: dict[str, Any] = {}
    if qdac_preflight_path is not None:
        try:
            qdac_preflight = _read_json(qdac_preflight_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"QDAC/Brax fidelity preflight artifact is missing or invalid: {exc!r}")
        if qdac_preflight.get("schema") != QDAC_PREFLIGHT_SCHEMA:
            errors.append("QDAC/Brax fidelity preflight schema mismatch")
    sarenv_interface_smoke: dict[str, Any] = {}
    sarenv_neutral_interface_smoke_ready = False
    sarenv_interface_errors: list[str] = []
    if sarenv_interface_smoke_path is not None:
        try:
            sarenv_interface_smoke = _read_json(sarenv_interface_smoke_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            sarenv_interface_errors.append(
                f"SAREnv neutral interface smoke artifact is missing or invalid: {exc!r}"
            )
        else:
            (
                sarenv_neutral_interface_smoke_ready,
                sarenv_interface_errors,
            ) = _validate_sarenv_neutral_interface_smoke(
                sarenv_interface_smoke,
                machine_contract_sha256=str(contract["_contract_sha256"]),
            )
        errors.extend(sarenv_interface_errors)
    marvel_source_provenance: dict[str, Any] = {}
    marvel_source_provenance_valid = False
    marvel_source_provenance_errors: list[str] = []
    if marvel_source_provenance_path is not None:
        try:
            marvel_source_provenance = _read_json(marvel_source_provenance_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            marvel_source_provenance_errors.append(
                f"MARVEL source-provenance artifact is missing or invalid: {exc!r}"
            )
        else:
            (
                marvel_source_provenance_valid,
                marvel_source_provenance_errors,
            ) = _validate_marvel_source_provenance(marvel_source_provenance)
        # An invalid provenance artifact is an audit-integrity error. A valid artifact
        # whose own source gate fails is an expected MARVEL readiness blocker instead.
        errors.extend(marvel_source_provenance_errors)
    adapter_execution_artifacts: dict[str, dict[str, Any]] = {}
    adapter_execution_artifact_errors: dict[str, list[str]] = {}
    for method_name, path in adapter_execution_paths.items():
        try:
            adapter_execution_artifacts[method_name] = _read_json(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            message = f"{method_name}: adapter execution smoke artifact is missing or invalid: {exc!r}"
            adapter_execution_artifact_errors[method_name] = [message]
            errors.append(message)
    model_preflight_methods = model_preflight.get("model_preflights") or {}
    adapter_contract_preflights = model_preflight.get("adapter_contract_preflights") or {}
    model_preflight_guard = model_preflight.get("execution_guard") or {}
    for guard_key in (
        "training_started",
        "isaac_started",
        "official_environment_episode_started",
        "t32_environment_episode_started",
        "formal_row_generated",
    ):
        if model_preflight_guard.get(guard_key) is not False:
            errors.append(f"External baseline model preflight must keep {guard_key}=false")
    interface_methods = {
        str(row.get("method")): dict(row)
        for row in (interface_smoke.get("methods") or [])
        if isinstance(row, dict) and row.get("method")
    }
    live_runner_hash = _sha256(LIVE_RUNNER)
    live_runner_text = LIVE_RUNNER.read_text(encoding="utf-8-sig")
    style_identity_current = all(
        token in live_runner_text
        for token in (
            'RACER_FUEL_STYLE_METHOD = "racer_fuel_style"',
            'LEGACY_RACER_FUEL_STYLE_ALIAS = "racer_fuel_coverage_baseline"',
            f'RACER_FUEL_STYLE_IMPLEMENTATION_ID = "{STYLE_IMPLEMENTATION_ID}"',
            '"fidelity_class": "style"',
            '"official_method": False',
        )
    )

    for method, spec_any in methods.items():
        method_name = str(method)
        spec = dict(spec_any or {})
        source_text = spec.get("local_source")
        source_path = ROOT / str(source_text) if source_text else None
        source_present = bool(source_path and source_path.exists())
        classification = str(spec.get("classification") or "")
        if "source_present" in classification and not source_present:
            errors.append(f"{method_name}: contract says source present but path is missing: {source_text}")
        paper_path = LITERATURE_ROOT / PAPER_HINTS[method_name] if method_name in PAPER_HINTS else None
        paper_present = bool(paper_path and paper_path.is_file())
        smoke_row = interface_methods.get(method_name) or {}
        smoke_readiness = smoke_row.get("readiness") or {}
        layers = smoke_readiness.get("layers") or {}

        interface_ready = False
        executable_ready = False
        adapter_present = False
        source_authenticity_ready = False
        native_reproduction_ready = False
        t32_bridge_ready = False
        formal_ready = False
        fidelity_class = "unclassified"
        official_method = False
        implementation_id = ""
        blocker: str | None = None
        permitted: str
        layer_details: dict[str, Any] = {}
        model_cpu_preflight_ready = False
        model_preflight_status = "not_applicable"
        model_preflight_failure_class: str | None = None
        model_cpu_smoke_scope: str | None = None
        adapter_contract_valid = False
        executable_t32_adapter_smoke_ready = False
        neutral_control_interface_smoke_ready = False
        adapter_execution_validation_errors: list[str] = []
        earliest_truthful_next_milestone = ""

        if method_name in {"MARVEL", "DARE"}:
            permitted = "Phase03 source/interface audit only; no official-method result row"
            if not smoke_row:
                errors.append(f"{method_name}: missing from interface smoke artifact")
            smoke_source = smoke_row.get("source") or {}
            if str(smoke_source.get("path") or "") != str(source_text or ""):
                errors.append(f"{method_name}: interface artifact source path mismatch")
            hashes_and_origin_ready, authenticity_errors = _source_authenticity(method_name, smoke_source)
            claimed_authenticity = bool(((layers.get("source_authenticity") or {}).get("ready")))
            if claimed_authenticity != hashes_and_origin_ready:
                errors.append(f"{method_name}: source-authenticity claim disagrees with strict current hashes/origin")
            source_authenticity_ready = hashes_and_origin_ready
            interface_ready = bool(smoke_readiness.get("interface_smoke_ready"))
            executable_ready = bool(smoke_readiness.get("executable_model_smoke_ready"))
            adapter_present = bool(smoke_readiness.get("adapter_implementation_present"))
            fidelity_class = str(smoke_readiness.get("fidelity_class") or "unclassified")
            official_method = smoke_readiness.get("official_method") is True
            implementation_id = str(smoke_readiness.get("implementation_id") or "")
            native_reproduction_ready = bool(
                ((layers.get("native_reproduction") or {}).get("ready"))
                and executable_ready
                and (smoke_row.get("execution_guard") or {}).get("model_inference_executed") is True
            )
            t32_bridge_ready = bool(
                ((layers.get("t32_bridge") or {}).get("ready"))
                and adapter_present
                and implementation_id
                and not _implementation_denied(implementation_id)
            )
            formal_ready = bool(
                source_authenticity_ready
                and native_reproduction_ready
                and t32_bridge_ready
                and ((layers.get("formal") or {}).get("ready"))
                and smoke_readiness.get("formal_ready") is True
                and official_method
                and fidelity_class in {"official", "reduced"}
            )
            blockers = [str(item) for item in (smoke_readiness.get("blockers") or [])]
            blockers.extend(authenticity_errors)
            if method_name == "MARVEL" and marvel_source_provenance_path is not None:
                provenance_gate = marvel_source_provenance.get("gate") or {}
                provenance_comparison = marvel_source_provenance.get("comparison") or {}
                provenance_source_ready = provenance_gate.get("source_authenticity_ready") is True
                layer_details = dict(layers)
                layer_details["source_provenance"] = {
                    "ready": provenance_source_ready,
                    "artifact_path": _rel(marvel_source_provenance_path),
                    "artifact_sha256": (
                        _sha256(marvel_source_provenance_path)
                        if marvel_source_provenance_path.is_file()
                        else None
                    ),
                    "gate_status": provenance_gate.get("status"),
                    "source_content_mismatch_count": provenance_comparison.get(
                        "source_content_mismatch_count"
                    ),
                    "line_ending_only_difference_count": provenance_comparison.get(
                        "line_ending_only_difference_count"
                    ),
                }
                source_authenticity_ready = source_authenticity_ready and provenance_source_ready
                if not provenance_source_ready:
                    formal_ready = False
                    blockers.append(
                        "MARVEL local-mirror provenance gate="
                        f"{provenance_gate.get('status')}; source-content mismatches="
                        f"{provenance_comparison.get('source_content_mismatch_count')}"
                    )
            model_preflight_row = model_preflight_methods.get(method_name) or {}
            adapter_preflight_row = adapter_contract_preflights.get(method_name) or {}
            if not model_preflight_row:
                errors.append(f"{method_name}: missing from model preflight artifact")
            if not adapter_preflight_row:
                errors.append(f"{method_name}: missing adapter-contract preflight row")
            model_cpu_preflight_ready = bool(model_preflight_row.get("model_cpu_preflight_ready"))
            model_preflight_status = str(model_preflight_row.get("status") or "missing")
            failure_value = model_preflight_row.get("failure_class")
            model_preflight_failure_class = None if failure_value is None else str(failure_value)
            model_cpu_smoke_scope = model_preflight_row.get("claim_boundary")
            adapter_contract_valid = bool(adapter_preflight_row.get("adapter_contract_valid"))
            if bool(adapter_preflight_row.get("formal_ready")):
                errors.append(f"{method_name}: adapter-contract preflight must never grant formal readiness")
            if method_name == "MARVEL":
                if model_cpu_preflight_ready:
                    if model_preflight_status != "pass_cpu_official_model_preflight":
                        errors.append("MARVEL: CPU preflight status/readiness disagreement")
                    if model_preflight_guard.get("marvel_cpu_synthetic_forward_executed") is not True:
                        errors.append("MARVEL: ready CPU preflight lacks a recorded synthetic forward")
                    blockers = [
                        item
                        for item in blockers
                        if item != "checkpoint was not loaded and official inference was not executed"
                    ]
                    blockers.append(
                        "official MARVEL checkpoint passed only a synthetic CPU forward; native reproduction and an implemented T32 bridge remain absent"
                    )
                else:
                    blockers.append("official MARVEL CPU checkpoint/model compatibility preflight is not ready")
            if method_name == "DARE":
                checkpoint_rows = model_preflight_row.get("checkpoints") or []
                if not checkpoint_rows and model_preflight_failure_class != "execution_prerequisite_missing":
                    errors.append("DARE: missing official checkpoint must be classified as an execution prerequisite")
                if not model_cpu_preflight_ready:
                    blockers.append("official DARE checkpoint/dependencies are not locally ready")
                missing_dependencies = list(
                    ((model_preflight_row.get("execution_prerequisites") or {}).get("missing_dependencies") or [])
                )
                if missing_dependencies:
                    blockers.append(
                        "DARE local execution prerequisites missing: " + ", ".join(map(str, missing_dependencies))
                    )
            adapter_execution_payload = adapter_execution_artifacts.get(method_name)
            adapter_execution_validation_errors = list(
                adapter_execution_artifact_errors.get(method_name) or []
            )
            if adapter_execution_payload:
                execution_ok, execution_errors = _validate_adapter_execution_smoke(
                    adapter_execution_payload,
                    method=method_name,
                    machine_contract_sha256=str(contract["_contract_sha256"]),
                    expected_preflight_sha256=(
                        _sha256(model_preflight_path) if model_preflight_path.is_file() else ""
                    ),
                    source_authenticity_ready=source_authenticity_ready,
                )
                adapter_execution_validation_errors.extend(execution_errors)
                if not execution_ok:
                    errors.extend(f"{method_name}: {item}" for item in execution_errors)
                else:
                    executable_t32_adapter_smoke_ready = True
                    adapter_present = True
                    adapter = adapter_execution_payload["adapter"]
                    implementation_id = str(adapter["implementation_id"])
                    fidelity_class = str(adapter["fidelity_class"])
                    official_method = fidelity_class == "official"
                    t32_bridge_ready = True
                    layer_details = dict(layers)
                    layer_details["t32_bridge"] = {
                        "ready": True,
                        "evidence": "one public-only non-training T32 adapter action through frozen executor",
                    }
                    blockers.append(
                        "one adapter smoke passed, but native reproduction, multi-seed same-contract rows and formal gates remain required"
                    )
            blocker = None if formal_ready else "; ".join(dict.fromkeys(blockers))
            if not layer_details:
                layer_details = layers
            if _implementation_denied(implementation_id) and adapter_present:
                errors.append(f"{method_name}: denylisted implementation cannot be a T32 bridge")
            if method_name == "MARVEL":
                earliest_truthful_next_milestone = (
                    "Implement and smoke one public-state graph-to-neighbor-heading T32 bridge action through "
                    "the frozen executor with complete lineage. Until native reproduction and source provenance pass, "
                    "the result may be named only MARVEL-reduced-adapter."
                )
            else:
                earliest_truthful_next_milestone = (
                    "Acquire the official checkpoint and declared diffusion dependencies, then run a native "
                    "non-training inference preflight before proposing any T32 bridge."
                )
        elif method_name in {"FUEL", "RACER"}:
            permitted = "canonical local style baseline only; never an official FUEL/RACER row"
            fidelity_class = "style"
            official_method = False
            implementation_id = STYLE_IMPLEMENTATION_ID
            t32_bridge_ready = style_identity_current
            blocker = "official source/native reproduction absent; style implementation is formal-ineligible"
            earliest_truthful_next_milestone = (
                "Obtain official source and provenance or retain the current local route heuristic as a style-only baseline."
            )
            layer_details = {
                "source_authenticity": {"ready": False},
                "native_reproduction": {"ready": False},
                "t32_bridge": {
                    "ready": t32_bridge_ready,
                    "implementation_path": _rel(LIVE_RUNNER),
                    "implementation_sha256": live_runner_hash,
                },
                "formal": {"ready": False},
            }
        elif method_name == "QDAC":
            permitted = "algorithmic QD-RL reference; not a direct task baseline"
            fidelity_class = "reference"
            implementation_id = "reference.qdac.source_only"
            qdac_readiness = qdac_preflight.get("readiness") or {}
            qdac_probe = (qdac_preflight.get("probe") or {}).get("details") or {}
            qdac_status = str(qdac_readiness.get("status") or "not_preflighted")
            qdac_import_error = str(qdac_probe.get("import_error") or "")
            qdac_authenticity_errors: list[str] = []
            if qdac_preflight_path is not None:
                source_authenticity_ready, qdac_authenticity_errors = _preflight_source_authenticity(
                    qdac_preflight.get("source") or {}, "adaptive-intelligent-robotics/qdac"
                )
                if not source_authenticity_ready:
                    errors.extend(f"QDAC: {item}" for item in qdac_authenticity_errors)
                qdac_guard = qdac_preflight.get("execution_guard") or {}
                for guard_key in (
                    "training_started",
                    "brax_episode_started",
                    "isaac_started",
                    "t32_environment_episode_started",
                    "formal_row_generated",
                ):
                    if qdac_guard.get(guard_key) is not False:
                        errors.append(f"QDAC: preflight must keep {guard_key}=false")
                if qdac_readiness.get("formal_ready") is True:
                    errors.append("QDAC: source/runtime preflight must never grant formal readiness")
            adapter_execution_payload = adapter_execution_artifacts.get(method_name)
            adapter_execution_validation_errors = list(
                adapter_execution_artifact_errors.get(method_name) or []
            )
            if adapter_execution_payload:
                execution_ok, execution_errors = _validate_adapter_execution_smoke(
                    adapter_execution_payload,
                    method=method_name,
                    machine_contract_sha256=str(contract["_contract_sha256"]),
                    expected_preflight_sha256=(
                        _sha256(qdac_preflight_path)
                        if qdac_preflight_path is not None and qdac_preflight_path.is_file()
                        else ""
                    ),
                    source_authenticity_ready=source_authenticity_ready,
                )
                adapter_execution_validation_errors.extend(execution_errors)
                if not execution_ok:
                    errors.extend(f"QDAC: {item}" for item in execution_errors)
                else:
                    executable_t32_adapter_smoke_ready = True
                    adapter_present = True
                    adapter = adapter_execution_payload["adapter"]
                    implementation_id = str(adapter["implementation_id"])
                    fidelity_class = str(adapter["fidelity_class"])
                    official_method = fidelity_class == "official"
                    t32_bridge_ready = True
            blocker = "task/action/state mismatch; independent T32 adapter validation required"
            if qdac_preflight_path is not None:
                blocker += f"; QDAC/Brax CPU preflight={qdac_status}"
                if qdac_import_error:
                    blocker += f"; import prerequisite: {qdac_import_error}"
                if qdac_authenticity_errors:
                    blocker += "; source provenance: " + ", ".join(qdac_authenticity_errors)
            if executable_t32_adapter_smoke_ready:
                blocker += "; one adapter smoke passed, but QDAC is still not formal-ready"
            earliest_truthful_next_milestone = (
                "Pin a declared-compatible QDAC/Brax runtime and pass the CPU source-import preflight; "
                "this remains an algorithmic reference, not a direct T32 baseline."
            )
        elif method_name == "SAREnv":
            permitted = "neutral realism/metric control, not a policy baseline"
            fidelity_class = "neutral-control"
            implementation_id = "neutral_control.sarenv.source_adapter_v2"
            blocker = "not eligible as a policy-performance baseline"
            neutral_control_interface_smoke_ready = sarenv_neutral_interface_smoke_ready
            if sarenv_interface_smoke_path is not None:
                if neutral_control_interface_smoke_ready:
                    blocker += "; public-only neutral mapping interface smoke passed, but no empirical realism promotion is allowed"
                else:
                    blocker += "; supplied public-only neutral mapping smoke failed validation"
            earliest_truthful_next_milestone = (
                "Generate versioned neutral T32 target manifests and run the preregistered source-holdout "
                "distribution-distance and ranking-robustness checks; do not create a policy-performance row."
            )
        else:
            permitted = "unclassified external reference only"
            blocker = "method is not covered by the frozen external-baseline contract"
            earliest_truthful_next_milestone = "Classify source, task compatibility, and permitted evidence scope first."

        if fidelity_class == "style" and (official_method or not implementation_id):
            errors.append(f"{method_name}: style row must set official_method=false and implementation_id")
        if formal_ready and _implementation_denied(implementation_id):
            errors.append(f"{method_name}: formal readiness attempted with a denylisted implementation")
            formal_ready = False
        rows.append(
            {
                "method": method_name,
                "classification": classification,
                "required_fidelity": str(spec.get("required_fidelity") or ""),
                "source_path": None if source_path is None else str(source_path),
                "source_present": source_present,
                "source_authenticity_ready": source_authenticity_ready,
                "source_provenance": (
                    layer_details.get("source_provenance") if method_name == "MARVEL" else None
                ),
                "interface_smoke_ready": interface_ready,
                "model_cpu_preflight_ready": model_cpu_preflight_ready,
                "model_preflight_status": model_preflight_status,
                "model_preflight_failure_class": model_preflight_failure_class,
                "model_cpu_smoke_scope": model_cpu_smoke_scope,
                "adapter_contract_valid": adapter_contract_valid,
                "adapter_execution_validation_errors": adapter_execution_validation_errors,
                "native_reproduction_ready": native_reproduction_ready,
                "executable_model_smoke_ready": executable_ready,
                "executable_t32_adapter_smoke_ready": executable_t32_adapter_smoke_ready,
                "t32_bridge_ready": t32_bridge_ready,
                "adapter_present": adapter_present,
                "neutral_control_interface_smoke_ready": neutral_control_interface_smoke_ready,
                "fidelity_class": fidelity_class,
                "official_method": official_method,
                "implementation_id": implementation_id,
                "implementation_denylisted": _implementation_denied(implementation_id),
                "literature_path": None if paper_path is None else str(paper_path),
                "literature_present": paper_present,
                "formal_rows_ready": formal_ready,
                "readiness_layers": layer_details,
                "readiness_blocker": blocker,
                "permitted_current_use": permitted,
                "earliest_truthful_next_milestone": earliest_truthful_next_milestone,
            }
        )

    report = {
        "schema": "md_qd_swarm_t32_external_baseline_readiness_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "interface_smoke_sha256": _sha256(interface_smoke_path) if interface_smoke_path.is_file() else None,
        "local_literature_library": {"path": str(LITERATURE_ROOT), "present": LITERATURE_ROOT.is_dir()},
        "local_code_library": {
            "path": str(CODE_LIBRARY_ROOT),
            "present": CODE_LIBRARY_ROOT.is_dir(),
            "note": "QD libraries are references; they are not automatically T32 external baselines.",
        },
        "external_source_inventory": external_source_inventory,
        "formal_implementation_denylist": sorted(FORMAL_IMPLEMENTATION_DENYLIST),
        "style_baseline_contract": {
            "canonical_method": "racer_fuel_style",
            "legacy_alias": "racer_fuel_coverage_baseline",
            "fidelity_class": "style",
            "official_method": False,
            "implementation_id": STYLE_IMPLEMENTATION_ID,
            "implementation_path": _rel(LIVE_RUNNER),
            "implementation_sha256": live_runner_hash,
            "identity_current": style_identity_current,
        },
        "methods": rows,
        "interface_smoke_artifact": {
            "path": str(interface_smoke_path),
            "present": interface_smoke_path.is_file(),
            "schema": interface_smoke.get("schema"),
            "execution_guard": execution_guard,
        },
        "model_preflight_artifact": {
            "path": str(model_preflight_path),
            "present": model_preflight_path.is_file(),
            "schema": model_preflight.get("schema"),
            "sha256": _sha256(model_preflight_path) if model_preflight_path.is_file() else None,
            "execution_guard": model_preflight_guard,
        },
        "qdac_brax_preflight_artifact": {
            "path": None if qdac_preflight_path is None else str(qdac_preflight_path),
            "present": bool(qdac_preflight_path and qdac_preflight_path.is_file()),
            "schema": qdac_preflight.get("schema") if qdac_preflight_path is not None else None,
            "sha256": (
                _sha256(qdac_preflight_path)
                if qdac_preflight_path is not None and qdac_preflight_path.is_file()
                else None
            ),
            "status": ((qdac_preflight.get("readiness") or {}).get("status")),
            "formal_ready": ((qdac_preflight.get("readiness") or {}).get("formal_ready")),
        },
        "sarenv_neutral_interface_smoke_artifact": {
            "path": (
                None if sarenv_interface_smoke_path is None else str(sarenv_interface_smoke_path)
            ),
            "present": bool(
                sarenv_interface_smoke_path and sarenv_interface_smoke_path.is_file()
            ),
            "schema": (
                sarenv_interface_smoke.get("schema")
                if sarenv_interface_smoke_path is not None
                else None
            ),
            "sha256": (
                _sha256(sarenv_interface_smoke_path)
                if sarenv_interface_smoke_path is not None and sarenv_interface_smoke_path.is_file()
                else None
            ),
            "validated_public_only_nonpromotion_smoke": sarenv_neutral_interface_smoke_ready,
            "validation_errors": sarenv_interface_errors,
        },
        "marvel_source_provenance_artifact": {
            "path": (
                None if marvel_source_provenance_path is None else str(marvel_source_provenance_path)
            ),
            "present": bool(
                marvel_source_provenance_path and marvel_source_provenance_path.is_file()
            ),
            "schema": (
                marvel_source_provenance.get("schema")
                if marvel_source_provenance_path is not None
                else None
            ),
            "sha256": (
                _sha256(marvel_source_provenance_path)
                if marvel_source_provenance_path is not None
                and marvel_source_provenance_path.is_file()
                else None
            ),
            "valid": marvel_source_provenance_valid,
            "source_authenticity_ready": (
                ((marvel_source_provenance.get("gate") or {}).get("source_authenticity_ready"))
                if marvel_source_provenance_path is not None
                else None
            ),
            "validation_errors": marvel_source_provenance_errors,
        },
        "adapter_execution_smoke_artifacts": {
            method: {
                "path": str(path),
                "present": path.is_file(),
                "sha256": _sha256(path) if path.is_file() else None,
                "schema": (adapter_execution_artifacts.get(method) or {}).get("schema"),
                "read_errors": list(adapter_execution_artifact_errors.get(method) or []),
            }
            for method, path in sorted(adapter_execution_paths.items())
        },
        "executable_t32_adapter_smoke_gate": {
            "status": (
                "pass_at_least_one_external_adapter_smoke"
                if any(row["executable_t32_adapter_smoke_ready"] for row in rows)
                else "blocked_no_executable_external_t32_adapter_smoke"
            ),
            "ready_method_count": sum(
                1 for row in rows if row["executable_t32_adapter_smoke_ready"]
            ),
            "rule": (
                "A model CPU forward, source import, bridge registration manifest, public-input mapping, "
                "or local style route does not pass this gate. A passing artifact must execute one non-training "
                "public-only T32 selector action through the frozen executor with candidate, route, executed-route, "
                "safety and leakage lineage. This gate alone never grants formal readiness."
            ),
            "required_before_true": [
                "versioned adapter source and SHA-256",
                f"schema={ADAPTER_EXECUTION_SMOKE_SCHEMA}",
                "current machine-contract binding",
                "public_state_only=true with hidden-target rejection evidence",
                "same CandidateSet/action/executor contract as internal methods",
                "one actual non-training T32 selector action executed through the frozen safety executor",
                "seed/public_state/candidate_set/route/executed_route/selector_source lineage",
                "safety and leakage audit artifact",
                "registered pilot GPU/wall-clock/storage/retry budget",
            ],
        },
        "resource_freeze_before_external_execution": {
            "registry_path": _rel(registry_path),
            "registry_sha256": _sha256(registry_path) if registry_path.is_file() else None,
            "current_external_reproduction_domain": external_resource_domain,
            "required_freeze_fields": [
                "adapter_gpu_hour_cap",
                "wall_clock_hour_cap",
                "native_reproduction_episode_cap",
                "maximum_retries_per_row",
                "artifact_gib_cap and retention_policy",
                "environment/package lock plus source/checkpoint hashes",
                "per-method split, seeds, CandidateSet and evaluation-budget caps",
            ],
            "rule": (
                "The registry's external_reproduction budget must be frozen before an external native/reduced "
                "adapter execution beyond CPU/public-input interface smoke. The 2048 confirmatory evidence cap "
                "does not fund adapter engineering, native reproduction, retries or storage."
            ),
        },
        "source_authenticity_ready_method_count": sum(1 for row in rows if row["source_authenticity_ready"]),
        "interface_smoke_ready_method_count": sum(1 for row in rows if row["interface_smoke_ready"]),
        "model_cpu_preflight_ready_method_count": sum(1 for row in rows if row["model_cpu_preflight_ready"]),
        "adapter_contract_valid_method_count": sum(1 for row in rows if row["adapter_contract_valid"]),
        "native_reproduction_ready_method_count": sum(1 for row in rows if row["native_reproduction_ready"]),
        "executable_model_smoke_ready_method_count": sum(1 for row in rows if row["executable_model_smoke_ready"]),
        "executable_t32_adapter_smoke_ready_method_count": sum(
            1 for row in rows if row["executable_t32_adapter_smoke_ready"]
        ),
        "neutral_control_interface_smoke_ready_method_count": sum(
            1 for row in rows if row["neutral_control_interface_smoke_ready"]
        ),
        # Keep local FUEL/RACER style implementations visible, but never let
        # them inflate the count of external methods with a usable T32 bridge.
        # Their route bridge is a local heuristic implementation, not an
        # official/reduced external adapter.
        "external_t32_bridge_ready_method_count": sum(
            1
            for row in rows
            if row["t32_bridge_ready"] and row["fidelity_class"] != "style"
        ),
        "local_style_route_implementation_method_count": sum(
            1
            for row in rows
            if row["t32_bridge_ready"] and row["fidelity_class"] == "style"
        ),
        "adapter_implementation_present_method_count": sum(1 for row in rows if row["adapter_present"]),
        "formal_ready_method_count": sum(1 for row in rows if row["formal_rows_ready"]),
        "consistency_errors": errors,
        "claim_boundary": [
            "Source authenticity, native reproduction, T32 bridge readiness and formal readiness are independent layers.",
            "Current source hashes are rechecked; a stale interface artifact cannot grant readiness.",
            "A valid MARVEL provenance audit that reports local-source divergence is a source-integrity blocker, not an audit inconsistency or an algorithm result.",
            "A CPU model preflight checks local official model/checkpoint compatibility only; it never substitutes for a native episode or a T32 bridge.",
            "Missing dependencies or a missing official checkpoint are execution prerequisites, not negative algorithm results.",
            "Internal candidate sources inspired by a paper are not external baseline implementations.",
            "marvel_adapter, SAREnv proxy adapters and every fallback implementation are formal-denylisted.",
            "racer_fuel_style is a local style heuristic; racer_fuel_coverage_baseline is only a legacy alias.",
            "SAREnv is a neutral realism/metric control, not a policy-performance baseline.",
            "QDAC/Brax source compatibility is separate from a T32 adapter and cannot create a formal QDAC row by itself.",
            "The SAREnv public-input mapping smoke is a neutral-control interface check, not a policy baseline or empirical realism claim.",
            "executable_t32_adapter_smoke_ready requires an actual public-only T32 action through the frozen executor and remains below formal readiness.",
            "external_t32_bridge_ready_method_count excludes local FUEL/RACER-style route implementations; those are reported separately and never grant external-baseline readiness.",
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    output_md.write_text(_markdown(report), encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output_json),
                "error_count": len(errors),
                "source_authenticity_ready_method_count": report["source_authenticity_ready_method_count"],
                "model_cpu_preflight_ready_method_count": report["model_cpu_preflight_ready_method_count"],
                "adapter_contract_valid_method_count": report["adapter_contract_valid_method_count"],
                "native_reproduction_ready_method_count": report["native_reproduction_ready_method_count"],
                "executable_t32_adapter_smoke_ready_method_count": report[
                    "executable_t32_adapter_smoke_ready_method_count"
                ],
                "neutral_control_interface_smoke_ready_method_count": report[
                    "neutral_control_interface_smoke_ready_method_count"
                ],
                "external_t32_bridge_ready_method_count": report["external_t32_bridge_ready_method_count"],
                "local_style_route_implementation_method_count": report[
                    "local_style_route_implementation_method_count"
                ],
                "formal_ready_method_count": report["formal_ready_method_count"],
            },
            indent=2,
        )
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
