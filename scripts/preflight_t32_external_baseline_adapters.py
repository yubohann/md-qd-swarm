"""CPU-only model and adapter-contract preflight for MARVEL and DARE.

This is intentionally narrower than an external-baseline experiment.  It can
prove that an official model definition and checkpoint load on this machine,
or classify a missing dependency/checkpoint as an execution prerequisite.  It
cannot establish native reproduction, a T32 bridge, or a formal result row.

An optional JSON adapter manifest is checked fail-closed.  The manifest is a
registration contract for a future real T32 bridge, not an adapter substitute.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import load_t32_machine_contract  # noqa: E402


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
EXTERNAL_ROOT = ROOT / "external" / "public_benchmarks"
MARVEL_ROOT = EXTERNAL_ROOT / "MARVEL"
DARE_ROOT = EXTERNAL_ROOT / "DARE"
DEFAULT_OUTPUT = PLAN_DIR / "T32_EXTERNAL_BASELINE_MODEL_PREFLIGHT_2026-07-11.json"
DEFAULT_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"

SCHEMA = "md_qd_swarm_t32_external_baseline_model_preflight_v1"
ADAPTER_MANIFEST_SCHEMA = "md_qd_swarm_t32_external_baseline_adapter_contract_v1"
REQUIRED_ADAPTER_FIELDS = {
    "schema",
    "method",
    "implementation_id",
    "implementation_source",
    "machine_contract_sha256",
    "model_preflight_sha256",
    "public_state_only",
    "candidate_contract_schema",
    "action_contract",
    "executor_contract",
    "lineage_fields",
    "safety_and_leakage_audit",
}
REQUIRED_LINEAGE_FIELDS = {
    "seed",
    "public_state_hash",
    "candidate_set_hash",
    "route_hash",
    "executed_route_hash",
    "selector_source",
}


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _strict_json_text(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run_probe(
    python_executable: Path,
    code: str,
    *,
    cwd: Path,
    timeout_seconds: int,
) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [str(python_executable), "-c", code],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "executed": False,
            "passed": False,
            "return_code": None,
            "stdout": "",
            "stderr": repr(exc),
        }
    return {
        "executed": True,
        "passed": result.returncode == 0,
        "return_code": result.returncode,
        "stdout": result.stdout.strip()[-8000:],
        "stderr": result.stderr.strip()[-8000:],
    }


def _parse_probe_json(probe: dict[str, Any]) -> dict[str, Any]:
    if not probe.get("passed"):
        return {}
    try:
        payload = json.loads(str(probe.get("stdout") or ""))
    except json.JSONDecodeError:
        probe["passed"] = False
        probe["stderr"] = "probe did not emit strict JSON"
        return {}
    return payload if isinstance(payload, dict) else {}


def _reject_non_finite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"Duplicate JSON key is forbidden: {key!r}")
        payload[key] = value
    return payload


def _marvel_model_probe(python_executable: Path, timeout_seconds: int) -> dict[str, Any]:
    checkpoint = MARVEL_ROOT / "load_model" / "MARVEL" / "checkpoint.pth"
    if not checkpoint.is_file():
        return {
            "method": "MARVEL",
            "status": "not_ready_checkpoint_missing",
            "failure_class": "execution_prerequisite_missing",
            "checkpoint": {"path": _rel(checkpoint), "present": False},
            "probe": None,
            "model_cpu_preflight_ready": False,
        }
    code = r'''
import json
import torch
from test_parameter import (
    EMBEDDING_DIM,
    K_SIZE,
    NODE_INPUT_DIM,
    NUM_ANGLES_BIN,
    NUM_HEADING_CANDIDATES,
)
from utils.model import PolicyNet

checkpoint_path = "load_model/MARVEL/checkpoint.pth"
try:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights_only = True
except TypeError as exc:
    raise RuntimeError("PyTorch lacks safe weights_only checkpoint loading") from exc

model = PolicyNet(NODE_INPUT_DIM, EMBEDDING_DIM, NUM_ANGLES_BIN)
model.load_state_dict(checkpoint["policy_model"], strict=True)
model.eval()
node_count = K_SIZE
node_inputs = torch.zeros((1, node_count, NODE_INPUT_DIM), dtype=torch.float32)
node_padding_mask = torch.zeros((1, node_count), dtype=torch.float32)
edge_mask = torch.zeros((1, node_count, node_count), dtype=torch.float32)
current_index = torch.zeros((1, 1, 1), dtype=torch.long)
current_edge = torch.zeros((1, K_SIZE, 1), dtype=torch.long)
edge_padding_mask = torch.zeros((1, 1, K_SIZE), dtype=torch.float32)
frontier_distribution = torch.zeros((1, node_count, NUM_ANGLES_BIN), dtype=torch.float32)
headings_visited = torch.zeros((1, node_count, NUM_ANGLES_BIN), dtype=torch.float32)
neighbor_best_headings = torch.zeros(
    (1, K_SIZE, NUM_HEADING_CANDIDATES, NUM_ANGLES_BIN), dtype=torch.float32
)
with torch.inference_mode():
    logp = model(
        node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
        frontier_distribution,
        headings_visited,
        neighbor_best_headings,
    )
if logp.shape != (1, K_SIZE * NUM_HEADING_CANDIDATES):
    raise RuntimeError(f"unexpected policy output shape: {tuple(logp.shape)}")
if not bool(torch.isfinite(logp).all()):
    raise RuntimeError("policy output contains non-finite values")
logsumexp = torch.logsumexp(logp, dim=-1)
if not bool(torch.allclose(logsumexp, torch.zeros_like(logsumexp), atol=1.0e-4)):
    raise RuntimeError(f"policy output is not normalized: {logsumexp.tolist()}")
print(json.dumps({
    "checkpoint_keys": sorted(checkpoint),
    "weights_only": weights_only,
    "strict_state_dict_compatible": True,
    "synthetic_forward_shape": list(logp.shape),
    "synthetic_forward_finite": True,
    "logsumexp": float(logsumexp[0]),
    "device": "cpu",
}, sort_keys=True))
'''
    probe = _run_probe(python_executable, code, cwd=MARVEL_ROOT, timeout_seconds=timeout_seconds)
    payload = _parse_probe_json(probe)
    ready = bool(
        probe.get("passed")
        and payload.get("strict_state_dict_compatible") is True
        and payload.get("synthetic_forward_finite") is True
    )
    return {
        "method": "MARVEL",
        "status": "pass_cpu_official_model_preflight" if ready else "fail_cpu_official_model_preflight",
        "failure_class": None if ready else "execution_or_model_compatibility_failure",
        "checkpoint": {
            "path": _rel(checkpoint),
            "present": True,
            "sha256": _sha256(checkpoint),
            "size_bytes": checkpoint.stat().st_size,
        },
        "probe": probe,
        "details": payload,
        "model_cpu_preflight_ready": ready,
        "claim_boundary": "A synthetic CPU forward confirms local weight/model compatibility only; it is not native environment reproduction or T32 inference.",
    }


def _dare_model_probe(python_executable: Path, timeout_seconds: int) -> dict[str, Any]:
    checkpoints = sorted(
        path
        for path in DARE_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".ckpt", ".pth", ".pt"}
    )
    code = r'''
import importlib.util
import json

modules = ["torch", "hydra", "omegaconf", "diffusers", "einops", "zarr", "dill", "ortools"]
available = {name: importlib.util.find_spec(name) is not None for name in modules}
result = {"dependencies": available, "policy_definition_imported": False}
if all(available[name] for name in ("torch", "diffusers", "einops")):
    from diffusion_policy.policy.diffusion_transformer_node_discrete_policy import DiffusionTransformerNodeDiscretePolicy
    result["policy_definition_imported"] = True
    result["policy_class"] = DiffusionTransformerNodeDiscretePolicy.__name__
print(json.dumps(result, sort_keys=True))
'''
    probe = _run_probe(python_executable, code, cwd=DARE_ROOT, timeout_seconds=timeout_seconds)
    payload = _parse_probe_json(probe)
    dependency_map = payload.get("dependencies") if isinstance(payload.get("dependencies"), dict) else {}
    missing_dependencies = sorted(name for name, present in dependency_map.items() if present is not True)
    checkpoint_present = bool(checkpoints)
    import_ready = bool(probe.get("passed") and payload.get("policy_definition_imported") is True)
    ready = bool(import_ready and checkpoint_present)
    if not checkpoint_present and not import_ready:
        status = "not_ready_checkpoint_and_dependencies_missing"
        failure_class = "execution_prerequisite_missing"
    elif not checkpoint_present:
        status = "not_ready_checkpoint_missing"
        failure_class = "execution_prerequisite_missing"
    elif not import_ready:
        status = "not_ready_dependency_or_import_failure"
        failure_class = "execution_prerequisite_missing"
    else:
        status = "ready_for_checkpoint_compatibility_probe"
        failure_class = None
    return {
        "method": "DARE",
        "status": status,
        "failure_class": failure_class,
        "checkpoints": [
            {"path": _rel(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            for path in checkpoints
        ],
        "expected_checkpoint": "runs/2025.03.02/17.54.33_train_diffusion_transformer_node_exploration_node/checkpoints/epoch=0130-val_loss=0.059.ckpt",
        "probe": probe,
        "details": payload,
        "missing_dependencies": missing_dependencies,
        "execution_prerequisites": {
            "official_checkpoint_present": checkpoint_present,
            "policy_definition_importable": import_ready,
            "missing_dependencies": missing_dependencies,
        },
        "model_cpu_preflight_ready": ready,
        "claim_boundary": "No DARE checkpoint load or inference is attempted until both official weights and required dependencies are present.",
    }


def _parse_adapter_specs(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Adapter spec must be METHOD=PATH, received {value!r}")
        method, path_text = value.split("=", 1)
        method = method.strip().upper()
        if method not in {"MARVEL", "DARE"}:
            raise ValueError(f"Unsupported adapter method in --adapter-manifest: {method!r}")
        if method in parsed:
            raise ValueError(f"Duplicate adapter manifest for {method}")
        path = Path(path_text.strip())
        parsed[method] = path if path.is_absolute() else ROOT / path
    return parsed


def _adapter_contract_preflight(
    method: str,
    manifest_path: Path | None,
    *,
    machine_contract_sha256: str,
    model_preflight_sha256: str,
) -> dict[str, Any]:
    required_contract = {
        "schema": ADAPTER_MANIFEST_SCHEMA,
        "candidate_contract_schema": "md_qd_swarm_t32_candidate_set_contract_v1",
        "public_state_only": True,
        "required_lineage_fields": sorted(REQUIRED_LINEAGE_FIELDS),
        "required_action_contract_fields": ["input_action_type", "output_route_contract", "no_hidden_target_access"],
        "required_executor_contract_fields": ["frozen_safety_executor", "executed_route_hash", "failure_mode"],
        "required_safety_and_leakage_fields": ["audit_command", "artifact_path", "pass_required_before_formal_rows"],
    }
    if manifest_path is None:
        return {
            "method": method,
            "status": "not_ready_adapter_manifest_not_registered",
            "failure_class": "integration_not_implemented",
            "adapter_implementation_present": False,
            "adapter_contract_valid": False,
            "formal_ready": False,
            "required_contract": required_contract,
            "blockers": [
                "no versioned T32 bridge manifest was supplied",
                "no same-contract T32 action/executor/lineage smoke can be run",
            ],
        }
    if not manifest_path.is_file():
        return {
            "method": method,
            "status": "not_ready_adapter_manifest_missing",
            "failure_class": "execution_prerequisite_missing",
            "adapter_implementation_present": False,
            "adapter_contract_valid": False,
            "formal_ready": False,
            "manifest_path": _rel(manifest_path),
            "required_contract": required_contract,
            "blockers": ["registered adapter manifest path does not exist"],
        }
    try:
        payload = json.loads(
            manifest_path.read_text(encoding="utf-8-sig"),
            parse_constant=_reject_non_finite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return {
            "method": method,
            "status": "fail_adapter_manifest_invalid",
            "failure_class": "integration_contract_failure",
            "adapter_implementation_present": False,
            "adapter_contract_valid": False,
            "formal_ready": False,
            "manifest_path": _rel(manifest_path),
            "error": repr(exc),
            "required_contract": required_contract,
        }
    errors: list[str] = []
    if not isinstance(payload, dict):
        errors.append("adapter manifest must be a JSON object")
        payload = {}
    missing = sorted(REQUIRED_ADAPTER_FIELDS - set(payload))
    if missing:
        errors.append(f"missing required fields: {missing}")
    if payload.get("schema") != ADAPTER_MANIFEST_SCHEMA:
        errors.append("adapter schema mismatch")
    if payload.get("method") != method:
        errors.append("adapter method mismatch")
    if not str(payload.get("implementation_id") or "").strip():
        errors.append("adapter implementation_id must be non-empty")
    if payload.get("machine_contract_sha256") != machine_contract_sha256:
        errors.append("adapter manifest machine-contract hash is stale")
    if payload.get("model_preflight_sha256") != model_preflight_sha256:
        errors.append("adapter manifest model-preflight hash is stale")
    if payload.get("public_state_only") is not True:
        errors.append("adapter must declare public_state_only=true")
    if payload.get("candidate_contract_schema") != "md_qd_swarm_t32_candidate_set_contract_v1":
        errors.append("adapter candidate contract schema mismatch")
    lineage_fields = payload.get("lineage_fields")
    if not isinstance(lineage_fields, list) or not REQUIRED_LINEAGE_FIELDS.issubset(set(lineage_fields)):
        errors.append("adapter lineage field set is incomplete")
    action_contract = payload.get("action_contract")
    if not isinstance(action_contract, dict) or any(
        not str(action_contract.get(key) or "").strip()
        for key in ("input_action_type", "output_route_contract")
    ) or action_contract.get("no_hidden_target_access") is not True:
        errors.append("adapter action contract is incomplete")
    executor_contract = payload.get("executor_contract")
    if not isinstance(executor_contract, dict) or any(
        not str(executor_contract.get(key) or "").strip()
        for key in ("frozen_safety_executor", "executed_route_hash", "failure_mode")
    ):
        errors.append("adapter executor contract is incomplete")
    safety_audit = payload.get("safety_and_leakage_audit")
    if not isinstance(safety_audit, dict) or any(
        not str(safety_audit.get(key) or "").strip()
        for key in ("audit_command", "artifact_path")
    ) or safety_audit.get("pass_required_before_formal_rows") is not True:
        errors.append("adapter safety/leakage contract is incomplete")
    source = payload.get("implementation_source")
    if not isinstance(source, dict):
        errors.append("adapter implementation_source must be an object")
    else:
        source_path = Path(str(source.get("path") or ""))
        source_path = source_path if source_path.is_absolute() else ROOT / source_path
        if not source_path.is_file():
            errors.append("adapter implementation source is missing")
        elif str(source.get("sha256") or "") != _sha256(source_path):
            errors.append("adapter implementation source hash is stale")
    valid = not errors
    return {
        "method": method,
        "status": "pass_adapter_contract_preflight" if valid else "fail_adapter_contract_preflight",
        "failure_class": None if valid else "integration_contract_failure",
        # A registration contract proves only that a future bridge has declared
        # its intended inputs and audits.  It is never executable-bridge evidence.
        "adapter_contract_registered": valid,
        "adapter_implementation_present": False,
        "adapter_contract_valid": valid,
        "executable_t32_bridge_smoke_ready": False,
        "formal_ready": False,
        "manifest_path": _rel(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "required_contract": required_contract,
        "errors": errors,
        "claim_boundary": "A valid bridge contract is registration evidence only. It still needs an executable public-only T32 bridge smoke, native reproduction, and same-contract multi-seed evidence before it can become formal-ready.",
        "blockers": (
            [
                "contract registration is not an adapter implementation",
                "no executable public-only T32 bridge smoke has been supplied or run",
            ]
            if valid
            else []
        ),
    }


def _adapter_contract_boundary_self_test(
    *,
    machine_contract_sha256: str,
    model_preflight_sha256: str,
) -> dict[str, Any]:
    """Prove a valid registration never becomes executable-bridge evidence."""
    source = Path(__file__).resolve()
    fixture = {
        "schema": ADAPTER_MANIFEST_SCHEMA,
        "method": "MARVEL",
        "implementation_id": "test_only.contract_registration_fixture",
        "implementation_source": {"path": _rel(source), "sha256": _sha256(source)},
        "machine_contract_sha256": machine_contract_sha256,
        "model_preflight_sha256": model_preflight_sha256,
        "public_state_only": True,
        "candidate_contract_schema": "md_qd_swarm_t32_candidate_set_contract_v1",
        "action_contract": {
            "input_action_type": "test_only",
            "output_route_contract": "test_only",
            "no_hidden_target_access": True,
        },
        "executor_contract": {
            "frozen_safety_executor": "test_only",
            "executed_route_hash": "test_only",
            "failure_mode": "test_only",
        },
        "lineage_fields": sorted(REQUIRED_LINEAGE_FIELDS),
        "safety_and_leakage_audit": {
            "audit_command": "test_only",
            "artifact_path": "test_only",
            "pass_required_before_formal_rows": True,
        },
    }
    with tempfile.TemporaryDirectory(prefix="t32_external_adapter_contract_") as temporary:
        manifest_path = Path(temporary) / "registration_fixture.json"
        manifest_path.write_text(_strict_json_text(fixture), encoding="utf-8")
        row = _adapter_contract_preflight(
            "MARVEL",
            manifest_path,
            machine_contract_sha256=machine_contract_sha256,
            model_preflight_sha256=model_preflight_sha256,
        )
    passed = bool(
        row.get("adapter_contract_valid")
        and row.get("adapter_contract_registered")
        and row.get("adapter_implementation_present") is False
        and row.get("executable_t32_bridge_smoke_ready") is False
        and row.get("formal_ready") is False
    )
    if not passed:
        raise RuntimeError("adapter-contract boundary self-test failed")
    return {
        "passed": True,
        "scope": "temporary registration fixture only; it is not an adapter implementation",
        "validated_fields": {
            key: row.get(key)
            for key in (
                "adapter_contract_valid",
                "adapter_contract_registered",
                "adapter_implementation_present",
                "executable_t32_bridge_smoke_ready",
                "formal_ready",
            )
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument(
        "--adapter-manifest",
        action="append",
        default=[],
        metavar="METHOD=PATH",
        help="Optional versioned bridge contract; repeat once per method.",
    )
    parser.add_argument(
        "--require-marvel-model",
        action="store_true",
        help="Return nonzero unless the MARVEL CPU model preflight passes.",
    )
    parser.add_argument(
        "--self-test-adapter-contract",
        action="store_true",
        help="Run an ephemeral fail-closed registration-boundary self-test.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")
    python_executable = args.python
    if not python_executable.is_file():
        raise FileNotFoundError(f"Python executable does not exist: {python_executable}")
    adapter_paths = _parse_adapter_specs(list(args.adapter_manifest))
    contract = load_t32_machine_contract()
    marvel = _marvel_model_probe(python_executable, args.timeout_seconds)
    dare = _dare_model_probe(python_executable, args.timeout_seconds)
    provisional = {
        "schema": SCHEMA,
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "model_preflights": {"MARVEL": marvel, "DARE": dare},
    }
    model_preflight_sha256 = hashlib.sha256(
        json.dumps(provisional, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    boundary_self_test = (
        _adapter_contract_boundary_self_test(
            machine_contract_sha256=str(contract["_contract_sha256"]),
            model_preflight_sha256=model_preflight_sha256,
        )
        if args.self_test_adapter_contract
        else None
    )
    adapters = {
        method: _adapter_contract_preflight(
            method,
            adapter_paths.get(method),
            machine_contract_sha256=str(contract["_contract_sha256"]),
            model_preflight_sha256=model_preflight_sha256,
        )
        for method in ("MARVEL", "DARE")
    }
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "preflight_python": str(python_executable),
        "scope": "cpu_only_official_model_checkpoint_compatibility_and_fail_closed_t32_bridge_contract",
        "execution_guard": {
            "training_started": False,
            "isaac_started": False,
            "official_environment_episode_started": False,
            "t32_environment_episode_started": False,
            "formal_row_generated": False,
            "marvel_cpu_synthetic_forward_executed": bool(marvel.get("probe", {}).get("executed")),
            "dare_checkpoint_inference_executed": False,
        },
        "model_preflight_sha256": model_preflight_sha256,
        "adapter_contract_boundary_self_test": boundary_self_test,
        "model_preflights": {"MARVEL": marvel, "DARE": dare},
        "adapter_contract_preflights": adapters,
        "counts": {
            "model_cpu_preflight_ready": sum(
                bool(row.get("model_cpu_preflight_ready")) for row in (marvel, dare)
            ),
            "adapter_contract_valid": sum(
                bool(row.get("adapter_contract_valid")) for row in adapters.values()
            ),
            "formal_ready": 0,
        },
        "claim_boundary": [
            "MARVEL CPU checkpoint loading and a synthetic official-policy forward do not reproduce MARVEL's environment or establish a T32 method row.",
            "DARE prerequisite absence is classified as an execution/integration prerequisite, never an algorithm failure.",
            "No adapter manifest is treated as no bridge implementation; a specification or historical MARVEL-lite module cannot satisfy this contract by implication.",
            "formal_ready is hard-coded false until independent native reproduction, live T32 bridge, safety/leakage, lineage and same-contract multi-seed gates pass.",
        ],
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    _atomic_write(output, _strict_json_text(report))
    print(
        json.dumps(
            {
                "output": _rel(output),
                "marvel_status": marvel["status"],
                "dare_status": dare["status"],
                "adapter_contract_boundary_self_test_passed": (
                    None if boundary_self_test is None else boundary_self_test["passed"]
                ),
                **report["counts"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if (not args.require_marvel_model or marvel["model_cpu_preflight_ready"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
