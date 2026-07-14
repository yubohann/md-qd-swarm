"""Audit the completed R13 City/U500 C2-to-C3 transfer wave.

This is a post-hoc, CPU-only evidence audit. It validates strict forced labels,
measures public CandidateSet endpoint diversity, and reports whether the two
rankable runtime-opportunity actions show stable positive realized return.
R13 is transfer-gate evidence only and can never grant gradient-training
permission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DISPATCH_SCHEMA = "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1"
TRANSFER_ROLE = "fresh_city_transfer_gate_not_gradient_or_development"
ROLES = ("heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative")


class TransferAuditError(ValueError):
    """Raised when R13 evidence is incomplete or violates its frozen contract."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise TransferAuditError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise TransferAuditError(f"missing required artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _project(path: Path, role: str) -> Path:
    path = path.resolve()
    if not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise TransferAuditError(f"{role} must be project-local and outside F:")
    return path


def _payload_hash(dispatch: dict[str, Any]) -> str:
    body = {key: value for key, value in dispatch.items() if key not in {"payload_sha256", "prelaunch_review"}}
    return _canonical(body)


def _strict_path(audit_root: Path, job_id: str, index: int) -> Path:
    filename = f"city_only_c3_{job_id}_action{index:02d}_strict_audit_v1.json"
    flat = audit_root / filename
    nested = audit_root / job_id / filename
    return flat if flat.is_file() else nested


def _endpoint_id(action_id: str) -> str:
    for part in action_id.split("|"):
        if len(part) > 1 and part.startswith("p") and part[1:].isdigit():
            return part
    raise TransferAuditError(f"candidate action has no public endpoint id: {action_id}")


def _correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    variance_x = sum((x - mean_x) ** 2 for x in xs)
    variance_y = sum((y - mean_y) ** 2 for y in ys)
    if variance_x == 0.0 or variance_y == 0.0:
        return None
    return covariance / math.sqrt(variance_x * variance_y)


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise TransferAuditError(f"refusing to overwrite immutable output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def audit(dispatch_path: Path, audit_root: Path, dataset_manifest_path: Path, output: Path) -> dict[str, Any]:
    dispatch_path = _project(dispatch_path, "dispatch")
    audit_root = _project(audit_root, "audit root")
    dataset_manifest_path = _project(dataset_manifest_path, "dataset manifest")
    output = _project(output, "output")
    dispatch = _read(dispatch_path)
    dataset_manifest = _read(dataset_manifest_path)
    if dispatch.get("schema") != DISPATCH_SCHEMA or dispatch.get("payload_sha256") != _payload_hash(dispatch):
        raise TransferAuditError("R13 dispatch schema or payload hash is invalid")
    if dataset_manifest.get("status") != "complete_city_only_c3_transfer_dataset_not_training_eligible":
        raise TransferAuditError("R13 dataset health artifact does not preserve transfer-only status")
    if dataset_manifest.get("training_input_permission") is not False:
        raise TransferAuditError("R13 transfer evidence must not have training permission")

    jobs = [dict(item) for item in dispatch.get("jobs") or []]
    if len(jobs) != 4 or {str(job.get("layout_split_role") or "") for job in jobs} != {TRANSFER_ROLE}:
        raise TransferAuditError("R13 must contain exactly four transfer-only blocks")

    rows: list[dict[str, Any]] = []
    integrity_failures: list[str] = []
    endpoint_unique_per_block: list[bool] = []
    opportunity_rows: list[dict[str, Any]] = []
    f9_rows: list[dict[str, Any]] = []
    for job in sorted(jobs, key=lambda item: (int(item.get("base_seed", -1)), str(item.get("scenario_cell_id") or ""))):
        job_id = str(job.get("job_id") or "")
        output_dir = Path(str(job.get("output_dir") or "")).resolve()
        discovery_path = output_dir / "c3_candidate_discovery_result.json"
        discovery = _read(discovery_path)
        selected = list(discovery.get("selected_actions") or [])
        decision = dict(discovery.get("decision") or {})
        candidate_set_hash = str(decision.get("candidate_set_hash") or "")
        public_state_hash = str(decision.get("public_state_hash") or "")
        if (
            discovery.get("status") != "pass_c3_candidate_discovery"
            or len(selected) != 4
            or [str(item.get("role") or "") for item in selected] != list(ROLES)
            or not candidate_set_hash
            or not public_state_hash
        ):
            integrity_failures.append(f"{job_id}:discovery_contract")
            continue
        endpoints: list[str] = []
        for index, selected_row in enumerate(selected):
            action = dict(selected_row.get("action") or {})
            action_id = str(action.get("action_id") or "")
            endpoint = _endpoint_id(action_id)
            endpoints.append(endpoint)
            action_dir = output_dir / "forced_returns" / f"action_{index:02d}"
            result_path = action_dir / "c3_forced_return_result.json"
            label_path = action_dir / "c3_closed_loop_label.json"
            strict_path = _strict_path(audit_root, job_id, index)
            result, label, strict = _read(result_path), _read(label_path), _read(strict_path)
            weights = dict(label.get("return_weights") or {})
            checks = {
                "strict_audit": str(strict.get("gate_status") or "").startswith("pass"),
                "result": result.get("status") == "pass_c3_forced_return",
                "action_identity": result.get("candidate_action_id") == action_id and int(result.get("action_index", -1)) == index,
                "decision_identity": result.get("candidate_set_hash") == candidate_set_hash and result.get("public_state_hash") == public_state_hash,
                "strict_label": label.get("closed_loop_label_training_eligible") is True and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict"),
                "route": label.get("route_executed") is True and bool(str(label.get("executed_route_hash") or "")),
                "safe": label.get("safety_fail") is False,
                "no_hidden_leakage": label.get("hidden_leakage") is False and result.get("hidden_leakage") is False,
                "zero_qd_f6_weight": float(weights.get("qd_score", -1.0)) == 0.0 and float(weights.get("duplicate_coverage", -1.0)) == 0.0,
                "teacher_excluded": action.get("teacher_score") is None,
            }
            failed = [name for name, passed in checks.items() if not passed]
            if failed:
                integrity_failures.append(f"{job_id}:action_{index:02d}:" + ",".join(failed))
            row = {
                "job_id": job_id,
                "base_seed": int(job["base_seed"]),
                "scenario_cell_id": job["scenario_cell_id"],
                "action_index": index,
                "role": ROLES[index],
                "candidate_action_id": action_id,
                "public_endpoint_id": endpoint,
                "public_proxy_score": float(action.get("heuristic_score")),
                "strict_return": float(label.get("score")),
                "delta_u500": float(dict(label.get("delta_confirmed_by_budget") or {}).get("U500")),
                "delta_aurc_confirmed": float(label.get("delta_aurc_confirmed")),
                "confirmed_u500": float(dict(label.get("confirmed_by_budget") or {}).get("U500")),
                "result": _binding(result_path),
                "label": _binding(label_path),
                "strict_audit": _binding(strict_path),
                "checks": checks,
            }
            rows.append(row)
            if ROLES[index] == "runtime_opportunity":
                opportunity_rows.append(row)
            elif ROLES[index] == "f9_hard_negative":
                f9_rows.append(row)
        endpoint_unique_per_block.append(len(set(endpoints)) == 4)

    positive_opportunities = [row for row in opportunity_rows if row["strict_return"] > 0.0]
    per_seed = {
        str(seed): [row for row in opportunity_rows if row["base_seed"] == seed]
        for seed in sorted({row["base_seed"] for row in opportunity_rows})
    }
    each_seed_has_positive = all(any(row["strict_return"] > 0.0 for row in seed_rows) for seed_rows in per_seed.values())
    positive_rate = len(positive_opportunities) / len(opportunity_rows) if opportunity_rows else 0.0
    proxy_return_correlation = _correlation(
        [row["public_proxy_score"] for row in opportunity_rows],
        [row["strict_return"] for row in opportunity_rows],
    )
    strict_integrity = not integrity_failures and len(rows) == 16 and len(opportunity_rows) == 8 and len(f9_rows) == 4
    diversity_ok = len(endpoint_unique_per_block) == 4 and all(endpoint_unique_per_block)
    stable_headroom = (
        strict_integrity
        and diversity_ok
        and 2 * len(positive_opportunities) > len(opportunity_rows)
        and each_seed_has_positive
    )
    payload = {
        "schema": "md_qd_swarm_t32_city_u500_r13_transfer_gate_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "dataset_health": _binding(dataset_manifest_path),
        "audit_root": str(audit_root),
        "transfer_role": TRANSFER_ROLE,
        "training_input_permission": False,
        "rows": rows,
        "strict_label_health": {
            "expected_label_count": 16,
            "strict_label_count": len(rows),
            "all_integrity_checks_pass": strict_integrity,
            "integrity_failures": integrity_failures,
            "f9_label_count": len(f9_rows),
            "f9_excluded_from_rankable_headroom": True,
        },
        "candidate_uniqueness": {
            "endpoint_unique_per_block": endpoint_unique_per_block,
            "all_blocks_have_four_unique_public_endpoints": diversity_ok,
        },
        "opportunity_headroom": {
            "rankable_opportunity_count": len(opportunity_rows),
            "strict_positive_count": len(positive_opportunities),
            "strict_positive_rate": positive_rate,
            "strictly_more_than_half_positive": 2 * len(positive_opportunities) > len(opportunity_rows),
            "each_fresh_seed_has_at_least_one_positive_opportunity": each_seed_has_positive,
            "by_seed": {
                seed: {
                    "opportunity_count": len(seed_rows),
                    "positive_count": sum(row["strict_return"] > 0.0 for row in seed_rows),
                    "strict_returns": [row["strict_return"] for row in seed_rows],
                }
                for seed, seed_rows in per_seed.items()
            },
        },
        "public_proxy_calibration": {
            "scope": "runtime_opportunity_only; F9 excluded because it has no return semantics",
            "public_proxy_to_strict_return_pearson": proxy_return_correlation,
            "rows": [
                {
                    "job_id": row["job_id"],
                    "action_index": row["action_index"],
                    "public_proxy_score": row["public_proxy_score"],
                    "strict_return": row["strict_return"],
                    "delta_u500": row["delta_u500"],
                }
                for row in opportunity_rows
            ],
        },
        "integrity_gate": "pass_r13_transfer_execution_and_label_integrity" if strict_integrity else "fail_r13_transfer_execution_or_label_integrity",
        "headroom_gate": "pass_r13_c2_to_city_u500_stable_opportunity_headroom" if stable_headroom else "fail_r13_c2_to_city_u500_insufficient_stable_opportunity_headroom",
        "formal_collection_permission": False,
        "claim_boundary": "R13 is fresh City-only C2-to-C3 transfer evidence. It is not gradient data, C3 training, true actor-critic RL, QD, validation, blind, map-disjoint, or generalization evidence. A failed headroom gate is a candidate-contract scientific result, not an execution failure.",
    }
    payload["payload_sha256"] = _canonical(payload)
    _atomic_write(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--audit-root", type=Path, required=True)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload = audit(args.dispatch, args.audit_root, args.dataset_manifest, args.output)
    except (OSError, TransferAuditError, json.JSONDecodeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"integrity_gate": payload["integrity_gate"], "headroom_gate": payload["headroom_gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
