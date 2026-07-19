"""Machine-readable forward authority for new high-level QD+RL entrypoints.

Historical C3 launchers intentionally do not import this module.  New final
QDR adapters must load it before creating a task or accepting rollout evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


AUTHORITY_KEY = "fast_qdr_forward_authority_20260719"
AUTHORITY_SCHEMA = "md_qd_swarm_fast_qdr_machine_authority_v2"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STATUS_PATH = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "CURRENT_STATUS.json"


class ForwardAuthorityError(ValueError):
    """Raised when a new QDR entrypoint would use stale machine authority."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class FastQDRForwardAuthority:
    task_id: str
    next_gate: str
    status: str
    macro_decision_boundaries: tuple[int, int, int]
    authority_path: Path
    core_path: Path
    raw: Mapping[str, Any]

    def require_prephysics_compatibility(self) -> None:
        if self.status not in {
            "active_prephysics_cpu_revision",
            "active_prephysics_canary_revision",
        }:
            raise ForwardAuthorityError("QDR machine authority is outside its prephysics revision")
        if self.next_gate not in {
            "candidate_adapter_cpu_smoke",
            "target_free_unit_scale_u20_canary",
        }:
            raise ForwardAuthorityError("QDR machine authority names an unsupported next gate")

    def require_cpu_adapter_gate(self) -> None:
        self.require_prephysics_compatibility()
        if self.next_gate != "candidate_adapter_cpu_smoke":
            raise ForwardAuthorityError("the next authorized action is not the CandidateSet adapter CPU smoke")


def load_fast_qdr_forward_authority(
    status_path: Path = DEFAULT_STATUS_PATH,
) -> FastQDRForwardAuthority:
    """Load and validate the only machine authority for new final QDR work."""

    try:
        document = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ForwardAuthorityError(f"cannot load machine authority: {type(exc).__name__}") from exc
    payload = document.get(AUTHORITY_KEY)
    if not isinstance(payload, Mapping):
        raise ForwardAuthorityError(f"CURRENT_STATUS.json lacks {AUTHORITY_KEY}")
    if payload.get("schema") != AUTHORITY_SCHEMA:
        raise ForwardAuthorityError("QDR machine authority schema is stale or invalid")
    authority_path = ROOT / str(payload.get("sole_forward_authority_path", ""))
    core_path = ROOT / str(payload.get("core_path", ""))
    if not authority_path.is_file() or not core_path.is_file():
        raise ForwardAuthorityError("QDR authority or core source path is missing")
    if _sha256_file(authority_path) != str(payload.get("authority_sha256", "")):
        raise ForwardAuthorityError("forward authority markdown hash does not match machine authority")
    if _sha256_file(core_path) != str(payload.get("core_sha256", "")):
        raise ForwardAuthorityError("QDR core hash does not match machine authority")
    boundaries = tuple(int(value) for value in payload.get("macro_decision_boundaries", ()))
    if boundaries != (0, 34, 67):
        raise ForwardAuthorityError("machine authority macro decision boundaries are not U0/U34/U67")
    if payload.get("single_start_layout") is not True:
        raise ForwardAuthorityError("machine authority does not freeze one start layout")
    task_id = str(payload.get("task_id", "")).strip()
    if not task_id:
        raise ForwardAuthorityError("machine authority lacks a fresh QDR task ID")
    if payload.get("status") == "active_prephysics_canary_revision":
        completed = payload.get("completed_cpu_gates")
        if not isinstance(completed, Mapping):
            raise ForwardAuthorityError("canary revision lacks completed CPU gate bindings")
        for gate_name in ("coupled_core_smoke", "public_team_route_adapter_smoke"):
            gate = completed.get(gate_name)
            if not isinstance(gate, Mapping):
                raise ForwardAuthorityError(f"canary revision lacks {gate_name}")
            report_path = ROOT / str(gate.get("path", ""))
            if not report_path.is_file() or _sha256_file(report_path) != str(gate.get("sha256", "")):
                raise ForwardAuthorityError(f"completed CPU gate hash is invalid: {gate_name}")
    return FastQDRForwardAuthority(
        task_id=task_id,
        next_gate=str(payload.get("next_gate", "")),
        status=str(payload.get("status", "")),
        macro_decision_boundaries=boundaries,
        authority_path=authority_path,
        core_path=core_path,
        raw=dict(payload),
    )
