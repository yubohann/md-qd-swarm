"""Version-isolated contract for the registered eight-token descriptor smoke.

The r4 fresh-static gate hashes ``t32_descriptor_causality_contract.py`` as a
static-binding helper.  This module deliberately leaves that frozen helper
unchanged while making the later eight-token live smoke independently
reproducible and code-bound.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from t32_descriptor_causality_contract import (
    ContractError,
    REPO_ROOT,
    SMOKE_SCHEMA,
    SMOKE_SEED_BLOCK,
    current_runtime_code_hashes,
    file_sha256,
    validate_smoke_seeds,
)


SMOKE_TOKENS = (0, 1, 2, 3, 4, 5, 6, 7)
FORMAL_CAUSALITY_REQUIRED_CONTROLS = (
    "deterministic_or_reference_descriptor_intervention_without_learned_checkpoint_dependence",
    "same_learned_checkpoint_zero_descriptor_control",
    "same_learned_checkpoint_shuffled_descriptor_control",
)
V2_CONTRACT_PATH = REPO_ROOT / "scripts" / "t32_descriptor_causality_smoke_contract_v2.py"


def current_smoke_v2_runtime_code_hashes() -> dict[str, str]:
    """Bind both the frozen shared helper and this versioned smoke contract."""

    hashes = current_runtime_code_hashes()
    hashes["smoke_v2_contract"] = file_sha256(V2_CONTRACT_PATH)
    return hashes


def verify_smoke_v2_runtime_code_hashes(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Descriptor smoke JobManifest lacks runtime_code_sha256 object")
    current = current_smoke_v2_runtime_code_hashes()
    missing = sorted(set(current) - set(recorded))
    unexpected = sorted(set(recorded) - set(current))
    stale = [
        name
        for name, expected in current.items()
        if str(recorded.get(name) or "").lower() != expected.lower()
    ]
    if missing or unexpected or stale:
        raise ContractError(
            "Stale eight-token descriptor-smoke code binding: "
            f"missing={missing}, unexpected={unexpected}, stale={stale}. "
            "Build a fresh JobManifest; do not mutate the frozen artifact."
        )


def require_smoke_v2_manifest_shape(manifest: dict[str, Any]) -> None:
    if str(manifest.get("schema") or "") != SMOKE_SCHEMA:
        raise ContractError(f"Unexpected descriptor smoke manifest schema: {manifest.get('schema')!r}")
    if str(manifest.get("scenario_cell") or "") != "G1T0":
        raise ContractError("Descriptor smoke manifest must be G1T0")
    intervention = manifest.get("descriptor_intervention") or {}
    if str(intervention.get("mode") or "") != "token_index":
        raise ContractError("Descriptor smoke only permits fixed token_index intervention")
    if list(intervention.get("token_indices") or []) != list(SMOKE_TOKENS):
        raise ContractError(f"Eight-token descriptor smoke is frozen at {list(SMOKE_TOKENS)}")
    if bool(intervention.get("runtime_retask_enabled")):
        raise ContractError("G1T0 descriptor smoke must disable runtime retask")
    if not bool(intervention.get("same_initial_public_state_required")):
        raise ContractError("Descriptor smoke must require same initial public state")
    if not bool(intervention.get("same_public_candidate_slate_required")):
        raise ContractError("Descriptor smoke must require descriptor-excluded public candidate-slate parity")

    outcome = manifest.get("outcome_contract") or {}
    if not isinstance(outcome, dict) or outcome.get("smoke_activation_only") is not True:
        raise ContractError("Descriptor smoke must remain an activation-only study")
    if outcome.get("learned_checkpoint_activation_probe_only") is not True:
        raise ContractError("Descriptor smoke must label its learned checkpoint as an activation probe only")
    if outcome.get("policy_independent_descriptor_controllability_established") is not False:
        raise ContractError("Descriptor smoke cannot claim policy-independent descriptor controllability")
    if tuple(outcome.get("formal_causality_required_controls") or []) != FORMAL_CAUSALITY_REQUIRED_CONTROLS:
        raise ContractError("Descriptor smoke must preserve the formal causality control requirements")

    execution = manifest.get("execution") or {}
    if str(execution.get("execution_backend") or "") != "direct_manifest_bound_e8g_row_adapter_v1":
        raise ContractError("Descriptor smoke requires the current direct manifest-bound E8g row adapter")
    if execution.get("legacy_e9_matrix_runner_used") is not False:
        raise ContractError("Descriptor smoke must not use the retired E9 matrix orchestrator")
    for field in (
        "settle_steps",
        "telemetry_stride_updates",
        "candidate_top_k_per_source",
        "candidate_max_candidates",
        "candidate_ranker_top_k_per_agent",
        "runtime_retask_period_updates",
        "runtime_retask_min_age_updates",
        "runtime_retask_age_source",
    ):
        if field not in execution:
            raise ContractError(f"Descriptor smoke manifest lacks frozen execution field: {field}")
    if str(execution.get("selector") or "") != "actor_on":
        raise ContractError("Descriptor smoke must use actor_on only")
    if int(execution.get("max_parallel_isaac_processes", 0)) != 4:
        raise ContractError("Descriptor smoke manifest must retain the four-process resource cap")

    validate_smoke_seeds(manifest.get("seeds") or [])
    jobs = list(manifest.get("jobs") or [])
    if len(jobs) != len(SMOKE_SEED_BLOCK) * len(SMOKE_TOKENS):
        raise ContractError("Eight-token descriptor smoke JobManifest has an unexpected row count")
    expected_pairs = {(int(seed), int(token)) for seed in SMOKE_SEED_BLOCK for token in SMOKE_TOKENS}
    actual_pairs: set[tuple[int, int]] = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ContractError("Descriptor smoke JobManifest has a malformed job")
        try:
            actual_pairs.add((int(job["seed"]), int(job["descriptor_token_index"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError("Descriptor smoke JobManifest has an unreadable seed/token pair") from exc
    if actual_pairs != expected_pairs:
        raise ContractError("Eight-token descriptor smoke JobManifest does not cover the frozen seed/token grid")
