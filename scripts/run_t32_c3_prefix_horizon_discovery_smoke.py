"""Run a same-manifest U50/U150 discovery diagnostic from a bound U50 bundle.

This is not a paired label or a fresh-cohort result.  It holds seed, scene,
target manifests, controller, command flags, and candidate sampling fixed while
changing only the requested rollout horizon and writing a fresh output root.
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
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_t32_c3_u50_discovery_semantic_smoke as source_contract  # noqa: E402
import run_t32_c3_candidate_discovery as discovery  # noqa: E402
from method.t32_qd_rl.route_candidate_selection import (  # noqa: E402
    PROPOSAL_GENERATOR_SEMANTICS,
)


SCHEMA = "md_qd_swarm_t32_c3_prefix_horizon_discovery_smoke_v1"


class PrefixSmokeError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise PrefixSmokeError(f"missing bound input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PrefixSmokeError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise PrefixSmokeError(f"{label} must be a JSON object")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise PrefixSmokeError(f"refusing to overwrite prefix-smoke result: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _replace_option(command: list[str], name: str, value: str) -> None:
    if command.count(name) != 1:
        raise PrefixSmokeError(f"source command must contain exactly one {name}")
    index = command.index(name)
    if index + 1 >= len(command):
        raise PrefixSmokeError(f"source command has no value for {name}")
    command[index + 1] = value


def _bound_source(bundle: dict[str, Any], key: str) -> Path:
    binding = dict(bundle.get(key) or {})
    path = Path(str(binding.get("path") or "")).resolve()
    if binding != _binding(path):
        raise PrefixSmokeError(f"source binding drifted: {key}")
    return path


def _route_contracts_valid(selected: list[dict[str, Any]]) -> bool:
    for row in selected:
        role = str(row.get("role") or "")
        if role not in discovery.OPPORTUNITY_FAMILIES:
            continue
        action = dict(row.get("action") or {})
        contract = dict(dict(action.get("metadata") or {}).get("public_route_contract") or {})
        if (
            contract.get("public_only") is not True
            or contract.get("evaluator_hidden_state_used") is not False
            or contract.get("route_executable") is not True
            or not list(contract.get("proposal_route_cells") or [])
            or not str(contract.get("proposal_route_hash") or "")
        ):
            return False
        if role == "diffusion_opportunity" and (
            contract.get("endpoint_only_route_semantics") is True
            or len(list(contract.get("proposal_route_cells") or [])) < 2
            or contract.get("proposal_generator_semantics") != PROPOSAL_GENERATOR_SEMANTICS
        ):
            return False
    return True


def run(*, source_bundle: Path, policy_updates: int, output_root: Path) -> dict[str, Any]:
    source_bundle = source_bundle.resolve()
    output_root = output_root.resolve()
    if output_root.exists() or not output_root.is_relative_to(ROOT):
        raise PrefixSmokeError("output root must be fresh and project-local")
    if int(policy_updates) not in {50, 150}:
        raise PrefixSmokeError("diagnostic horizon must be U50 or U150")
    bundle = _read(source_bundle, label="source U50 semantic bundle")
    if bundle.get("schema") != source_contract.SCHEMA:
        raise PrefixSmokeError("source is not the bound U50 semantic bundle")
    for key in (
        "scene_contract",
        "runtime_admission",
        "isaac_python",
        "runner",
        "descriptor_ranker",
        "public_manifest",
        "hidden_manifest_evaluator_only",
        "target_geometry_audit",
    ):
        _bound_source(bundle, key)
    command = [str(value) for value in list(bundle.get("child_command") or [])]
    if not command or Path(command[0]).resolve() != _bound_source(bundle, "isaac_python"):
        raise PrefixSmokeError("source command is not bound to Isaac Python")
    run_output = output_root / "run" / f"candidate_discovery_u{int(policy_updates)}"
    _replace_option(command, "--policy-updates", str(int(policy_updates)))
    _replace_option(command, "--output-dir", str(run_output))
    output_root.mkdir(parents=True)
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise PrefixSmokeError(f"prefix discovery child returned {completed.returncode}")
    gate = discovery._promote_after_child_exit(
        output=run_output,
        child_returncode=int(completed.returncode),
        expected_policy_updates=int(policy_updates),
        runner_path=_bound_source(bundle, "runner"),
    )
    discovery._assert_e8g_gate_allows_discovery(gate, control_contract=None)
    report, candidate_set, selected = discovery.select_candidate_decision(
        list(gate.get("candidate_action_decision_reports") or []),
        dict(bundle.get("candidate_sampling") or {}),
    )
    curve = dict(gate.get("confirmed_return_curve") or {})
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    discovery_events = [dict(event) for event in gate.get("target_discovery_events") or []]
    confirmation_events = [
        dict(event)
        for event in gate.get("target_state_events") or []
        if event.get("event") == "target_confirmed_release_agents"
    ]
    checks = {
        "same_seed_as_source": int(gate.get("seed", gate.get("smoke_seed", -1))) == int(bundle["seed"]),
        "durable_parent_completion": gate.get("live_run_state") == "process_exit_ready",
        "requested_horizon_completed": int(gate.get("policy_update_count", -1)) == int(policy_updates),
        "event_updates_within_completed_horizon": all(
            0 <= int(event.get("policy_update_index", -1)) <= int(policy_updates)
            for event in [*discovery_events, *confirmation_events]
        ),
        "common_u10_to_u500_curve": set(curve) == {f"U{point}" for point in range(10, 501, 10)},
        "unobserved_horizons_are_null": all(
            (value is not None and float(value) >= 0.0)
            if point <= int(policy_updates)
            else value is None
            for point, value in ((point, curve.get(f"U{point}")) for point in range(10, 501, 10))
        ),
        "honest_prefix_completion_marker": int(curve_contract.get("completed_policy_updates", -1)) == int(policy_updates)
        and curve_contract.get("complete_through_curve_horizon") is (int(policy_updates) >= 500),
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "four_slot_candidate_set": len(selected) == 4
        and [str(row.get("role") or "") for row in selected]
        == [discovery.DEFAULT_ROLE, *discovery.OPPORTUNITY_FAMILIES, discovery.F9_ROLE],
        "route_contracts_bound": _route_contracts_valid(selected),
        "candidate_set_hash_bound": candidate_set.candidate_set_hash
        == str(candidate_set.to_dict().get("candidate_set_hash") or ""),
    }
    result = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_prefix_horizon_discovery_smoke" if all(checks.values()) else "fail_c3_prefix_horizon_discovery_smoke",
        "source_bundle": _binding(source_bundle),
        "source_seed": int(bundle["seed"]),
        "policy_updates": int(policy_updates),
        "command": command,
        "source_gate": _binding(run_output / "gate_decision.json"),
        "source_status": _binding(run_output / "live_run_status.json"),
        "checks": checks,
        "candidate_decision": {
            "context": discovery._context(report),
            "update_index": discovery._update(report),
            "public_state_hash": candidate_set.public_state_hash,
            "candidate_set_hash": candidate_set.candidate_set_hash,
            "candidate_set": candidate_set.to_dict(),
        },
        "selected_actions": selected,
        "observed_results": {
            "targets_found": int(gate.get("targets_found", len(discovery_events)) or 0),
            "targets_confirmed": int(gate.get("targets_confirmed", len(confirmation_events)) or 0),
            "discovery_event_updates": sorted(int(event.get("policy_update_index", -1)) for event in discovery_events),
            "confirmation_event_updates": sorted(int(event.get("policy_update_index", -1)) for event in confirmation_events),
            "confirmed_return_curve_prefix": {
                f"U{point}": float(curve[f"U{point}"])
                for point in range(10, int(policy_updates) + 1, 10)
            },
        },
        "hidden_leakage": False,
        "formal_claim_allowed": False,
        "claim_boundary": (
            f"Same-seed, same-manifest U{int(policy_updates)} diagnostic smoke. It changes only the requested horizon relative to the bound command template and is not a paired label, fresh-cohort result, training datum, C3 gate, RL/QD result, validation, sealed-final, or full-City evidence."
        ),
    }
    destination = output_root / f"u{int(policy_updates)}_prefix_discovery_smoke_result.json"
    _atomic(destination, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", required=True, type=Path)
    parser.add_argument("--policy-updates", required=True, type=int, choices=(50, 150))
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(
            source_bundle=args.source_bundle,
            policy_updates=args.policy_updates,
            output_root=args.output_root,
        )
    except (PrefixSmokeError, discovery.DiscoveryError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"status": result["status"], "observed_results": result["observed_results"]}, sort_keys=True))
    return 0 if result["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
