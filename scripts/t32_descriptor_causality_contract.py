"""Shared fail-closed helpers for the train-side T32 descriptor smoke."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SEED_MIN = 2026079000
TRAIN_SEED_MAX = 2026079271
G1_PROFILE_ID = "v4_qd_hypothesis_f1_f3_diag_f2_f6"
SMOKE_SCHEMA = "md_qd_swarm_t32_descriptor_causality_smoke_job_manifest_v1"
SMOKE_GATE_SCHEMA = "md_qd_swarm_t32_descriptor_causality_smoke_gate_v1"
FRESH_STATIC_BINDING_GATE_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_gate_v1"
FRESH_STATIC_BINDING_PASS_STATUS = "pass_fresh_train_innerdev_gxt_static_binding"
FRESH_STATIC_BINDING_GATE_SCHEMA_V2 = "md_qd_swarm_t32_descriptor_static_binding_gate_v2"
FRESH_STATIC_BINDING_PASS_STATUS_V2 = "pass_fresh_train_innerdev_gxt_static_binding_v2"
SMOKE_TOKENS = (0, 1, 2, 3)
SMOKE_SEED_BLOCK = (2026079256, 2026079257, 2026079258, 2026079259)
SMOKE_SEED_COUNT = len(SMOKE_SEED_BLOCK)
NON_QUALITY_REALIZED_DESCRIPTOR_INDICES = (2, 3, 4, 5, 6)
RUNTIME_CODE_FILES = {
    "smoke_contract": "scripts/t32_descriptor_causality_contract.py",
    "descriptor_activation_row_adapter": "scripts/run_t32_descriptor_activation_row.py",
    "live_runner": "scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
    "candidate_contract_types": "method/t32_qd_rl/contracts.py",
    "smoke_runner": "scripts/run_t32_descriptor_causality_smoke.py",
    "smoke_auditor": "scripts/audit_t32_descriptor_causality_smoke.py",
    "manifest_builder": "scripts/build_t32_descriptor_causality_job_manifest.py",
    "fresh_static_binding_builder": "scripts/build_t32_descriptor_static_binding_job_manifest.py",
    "fresh_static_binding_runner": "scripts/run_t32_descriptor_static_binding.py",
    "fresh_static_binding_auditor": "scripts/audit_t32_descriptor_static_binding.py",
    "fresh_static_binding_v2_builder": "scripts/build_t32_descriptor_static_binding_job_manifest_v2.py",
    "fresh_static_binding_v2_runner": "scripts/run_t32_descriptor_static_binding_v2.py",
    "fresh_static_binding_v2_auditor": "scripts/audit_t32_descriptor_static_binding_v2.py",
}


class ContractError(RuntimeError):
    """Raised when a descriptor-causality artifact violates its frozen contract."""


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def hash_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path.resolve()


def relative_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def load_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ContractError(f"Missing JSON artifact: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ContractError(f"Malformed JSON artifact {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ContractError(f"JSON artifact must be an object: {path}")
    return raw


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_int_values(values: Iterable[str | int]) -> list[int]:
    parsed: list[int] = []
    for value in values:
        for part in str(value).split(","):
            text = part.strip()
            if text:
                parsed.append(int(text))
    return parsed


def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ContractError(f"Missing {label}: {path}")
    return path


def current_runtime_code_hashes() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for label, relative in RUNTIME_CODE_FILES.items():
        path = require_file(REPO_ROOT / relative, f"runtime code {label}")
        hashes[label] = file_sha256(path)
    return hashes


def verify_runtime_code_hashes(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Manifest lacks runtime_code_sha256 object")
    current = current_runtime_code_hashes()
    missing = sorted(set(current) - set(recorded))
    unexpected = sorted(set(recorded) - set(current))
    stale = [
        name
        for name, expected in current.items()
        if str(recorded.get(name, "")).lower() != expected.lower()
    ]
    if missing or unexpected or stale:
        raise ContractError(
            "Stale descriptor-causality code binding: "
            f"missing={missing}, unexpected={unexpected}, stale={stale}. "
            "Build a fresh JobManifest; do not mutate the frozen artifact."
        )


def verify_artifact_records(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Manifest lacks input_artifacts object")
    required = {
        "target_manifest_index",
        "static_eligibility",
        "fresh_static_binding",
        "candidate_actor_checkpoint",
        "descriptor_cell_ranker_checkpoint",
        "e8g_gate",
        "isaac_python",
    }
    missing = sorted(required - set(recorded))
    if missing:
        raise ContractError(f"Manifest lacks required input artifacts: {missing}")
    stale: list[str] = []
    for label in sorted(required):
        item = recorded.get(label)
        if not isinstance(item, dict):
            stale.append(f"{label}:malformed")
            continue
        path_text = str(item.get("path") or "")
        expected = str(item.get("sha256") or "").lower()
        path = Path(path_text)
        if not path.is_file():
            stale.append(f"{label}:missing")
        elif not expected or file_sha256(path).lower() != expected:
            stale.append(f"{label}:stale")
    if stale:
        raise ContractError(
            "Stale descriptor-causality input binding: "
            f"{stale}. Build a fresh JobManifest; do not mutate the frozen artifact."
        )


def extract_manifest_seeds(index: dict[str, Any]) -> set[int]:
    seeds: set[int] = set()
    for raw in index.get("seeds") or []:
        try:
            seeds.add(int(raw))
        except (TypeError, ValueError):
            continue
    for key in ("manifests", "items", "rows"):
        for row in index.get(key) or []:
            if not isinstance(row, dict):
                continue
            for seed_key in ("seed", "layout_seed"):
                try:
                    if row.get(seed_key) is not None:
                        seeds.add(int(row[seed_key]))
                except (TypeError, ValueError):
                    pass
    return seeds


def validate_g1t0_inputs(
    *,
    target_manifest_root: Path,
    static_eligibility_artifact: Path,
    fresh_static_binding_artifact: Path,
    seeds: Iterable[int],
) -> tuple[Path, dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    index_path = require_file(target_manifest_root / "manifest_index.json", "G1 target manifest index")
    index = load_json(index_path)
    selected_profile = str(
        ((index.get("constraints") or {}).get("selected_composite_profile")) or ""
    )
    if selected_profile != G1_PROFILE_ID:
        raise ContractError(
            f"Descriptor smoke requires G1T0 profile {G1_PROFILE_ID}; "
            f"manifest records {selected_profile or '<missing>'}."
        )

    static_eligibility_artifact = require_file(
        static_eligibility_artifact, "GxT static eligibility artifact"
    )
    eligibility = load_json(static_eligibility_artifact)
    if str(eligibility.get("schema")) != "md_qd_swarm_t32_plan02_profile_static_control_v3":
        raise ContractError("Descriptor smoke requires the v3 GxT static eligibility schema")
    if str(eligibility.get("gate_status")) != "pass_static_profile_eligibility":
        raise ContractError("Descriptor smoke requires a passing GxT static eligibility artifact")
    matched = [
        row
        for row in eligibility.get("profile_reports") or []
        if isinstance(row, dict)
        and str(row.get("profile")) == G1_PROFILE_ID
        and bool(row.get("descriptor_causality_probe_allowed"))
        and bool(row.get("eligible_for_descriptor_causality_smoke"))
    ]
    if len(matched) != 1:
        raise ContractError(
            "Static eligibility must contain exactly one eligible G1T0 descriptor row; "
            f"found {len(matched)}."
        )

    fresh_static_binding_artifact = require_file(
        fresh_static_binding_artifact, "fresh train-innerdev G0/G1 static binding gate"
    )
    fresh_binding = load_json(fresh_static_binding_artifact)
    fresh_schema = str(fresh_binding.get("schema") or "")
    fresh_status = str(fresh_binding.get("gate_status") or "")
    expected_fresh_status = {
        FRESH_STATIC_BINDING_GATE_SCHEMA: FRESH_STATIC_BINDING_PASS_STATUS,
        FRESH_STATIC_BINDING_GATE_SCHEMA_V2: FRESH_STATIC_BINDING_PASS_STATUS_V2,
    }.get(fresh_schema)
    if expected_fresh_status is None:
        raise ContractError("Descriptor smoke requires a supported fresh G0/G1 static-binding gate schema")
    if fresh_status != expected_fresh_status:
        raise ContractError("Descriptor smoke requires a passing fresh G0/G1 static-binding gate")
    requested_seeds = [int(seed) for seed in seeds]
    if list(fresh_binding.get("seeds") or []) != requested_seeds:
        raise ContractError("Fresh G0/G1 static-binding gate does not bind the requested descriptor seeds")
    if not bool(fresh_binding.get("fresh_binding_eligible_for_descriptor_smoke")):
        raise ContractError("Fresh G0/G1 static-binding gate does not permit descriptor smoke construction")
    g1_record = fresh_binding.get("g1_descriptor_target_manifest") or {}
    g1_path = Path(str(g1_record.get("path") or ""))
    if not g1_path.is_file() or g1_path.resolve() != index_path.resolve():
        raise ContractError("Fresh G0/G1 static-binding gate is not bound to this G1 target manifest index")
    if str(g1_record.get("sha256") or "").lower() != file_sha256(index_path).lower():
        raise ContractError("Fresh G0/G1 static-binding G1 target manifest hash is stale")
    identities = fresh_binding.get("logical_scenario_cells") or {}
    g1_identity = identities.get("G1") or {}
    if not bool(g1_identity.get("same_exact_target_index")):
        raise ContractError("Fresh G0/G1 static-binding gate did not verify G1T0/G1T1 target identity")

    available_seeds = extract_manifest_seeds(index)
    missing_seeds = sorted(set(requested_seeds) - available_seeds)
    if missing_seeds:
        raise ContractError(
            f"G1 target manifest does not contain requested train-side seeds: {missing_seeds}"
        )
    alias = str(matched[0].get("alias") or "")
    return index_path, index, eligibility, alias, fresh_binding


def validate_smoke_seeds(seeds: Iterable[int]) -> list[int]:
    values = [int(seed) for seed in seeds]
    if len(values) != SMOKE_SEED_COUNT:
        raise ContractError(
            f"Descriptor smoke is frozen at exactly {SMOKE_SEED_COUNT} train-side seeds; got {len(values)}"
        )
    if len(set(values)) != len(values):
        raise ContractError("Descriptor smoke seeds must be unique")
    invalid = [seed for seed in values if seed < TRAIN_SEED_MIN or seed > TRAIN_SEED_MAX]
    if invalid:
        raise ContractError(
            f"Descriptor smoke only accepts train256/train-innerdev seeds {TRAIN_SEED_MIN}-{TRAIN_SEED_MAX}: {invalid}"
        )
    if values != list(SMOKE_SEED_BLOCK):
        raise ContractError(
            "Descriptor smoke seed block is preregistered and must be exactly "
            f"{list(SMOKE_SEED_BLOCK)}. Earlier G1 descriptor seeds and active C2b "
            "seeds 2026079252-2026079255 are excluded."
        )
    return values


def require_manifest_shape(manifest: dict[str, Any]) -> None:
    if str(manifest.get("schema")) != SMOKE_SCHEMA:
        raise ContractError(f"Unexpected descriptor smoke manifest schema: {manifest.get('schema')!r}")
    if str(manifest.get("scenario_cell")) != "G1T0":
        raise ContractError("Descriptor smoke manifest must be G1T0")
    intervention = manifest.get("descriptor_intervention") or {}
    if str(intervention.get("mode")) != "token_index":
        raise ContractError("Descriptor smoke only permits fixed token_index intervention")
    if list(intervention.get("token_indices") or []) != list(SMOKE_TOKENS):
        raise ContractError(f"Descriptor smoke tokens are frozen at {list(SMOKE_TOKENS)}")
    if bool(intervention.get("runtime_retask_enabled")):
        raise ContractError("G1T0 descriptor smoke must disable runtime retask")
    if not bool(intervention.get("same_initial_public_state_required")):
        raise ContractError("Descriptor smoke must require same initial public state")
    if not bool(intervention.get("same_public_candidate_slate_required")):
        raise ContractError("Descriptor smoke must require descriptor-excluded public candidate-slate parity")
    execution = manifest.get("execution") or {}
    for field in (
        "candidate_top_k_per_source",
        "candidate_max_candidates",
        "candidate_ranker_top_k_per_agent",
        "runtime_retask_period_updates",
        "runtime_retask_min_age_updates",
        "runtime_retask_age_source",
    ):
        if field not in execution:
            raise ContractError(f"Descriptor smoke manifest lacks frozen execution field: {field}")
    if str(execution.get("selector")) != "actor_on":
        raise ContractError("Descriptor smoke must use actor_on only")
    if int(execution.get("max_parallel_isaac_processes", 0)) != 4:
        raise ContractError("Descriptor smoke manifest must retain the four-process resource cap")
    validate_smoke_seeds(manifest.get("seeds") or [])
    jobs = manifest.get("jobs") or []
    if len(jobs) != SMOKE_SEED_COUNT * len(SMOKE_TOKENS):
        raise ContractError("Descriptor smoke JobManifest has an unexpected row count")
