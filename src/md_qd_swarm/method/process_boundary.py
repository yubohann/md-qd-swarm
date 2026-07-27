"""Public-only IPC boundary between an evaluator and a method process."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..contracts import MethodSpec, PublicEpisodeSpec
from ..runtime.receipts import ActionProposal, PublicActionOutcome
from .io_contract import canonical_sha256, validate_finite_diagnostics, write_json_atomic
from .policy_contract import (
    POLICY_ABI_SCHEMA,
    PublicRouteFeatures,
    default_rb_sf_sac_config,
    policy_abi_payload_sha256,
    rb_sf_sac_policy_abi_payload,
    unavailable_public_route_features,
)
from .qdr import (
    PublicContext,
    RealizedArchiveFeedback,
    RouteCandidate,
    realized_archive_feedback_digest,
)

METHOD_REQUEST_SCHEMA = "md-qd-swarm.public-method-request"
METHOD_RESULT_SCHEMA = "md-qd-swarm.public-method-result"
METHOD_UPDATE_REQUEST_SCHEMA = "md-qd-swarm.public-method-update-request"
METHOD_UPDATE_RESULT_SCHEMA = "md-qd-swarm.public-method-update-result"
METHOD_ARCHIVE_PREVIEW_REQUEST_SCHEMA = "md-qd-swarm.public-archive-preview-request"
METHOD_ARCHIVE_PREVIEW_RESULT_SCHEMA = "md-qd-swarm.public-archive-preview-result"
PUBLIC_RL_PROBE_SCHEMA = "md-qd-swarm.public-rl-probe"
_FORBIDDEN_KEYS = frozenset(
    {
        "scenario_hash",
        "episode_hash",
        "scenario_seed",
        "target_count",
        "target_id",
        "target_ids",
        "target_coordinates",
        "target_positions",
        "private_manifest",
        "target_manifest",
        "witness_map",
        "n2_route",
        "oracle_route",
        "retained_ids",
        "loss_sets",
    }
)
_FORBIDDEN_KEY_FRAGMENTS = ("private_target", "evaluator_private", "oracle_target")
_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "TEMP",
        "TMP",
        "COMSPEC",
        "CUDA_VISIBLE_DEVICES",
    }
)


@dataclass(frozen=True, slots=True)
class MethodProcessResult:
    proposal: ActionProposal
    request_sha256: str
    result_sha256: str
    process_id: int
    stdout_sha256: str
    stderr_sha256: str
    loaded_checkpoint_sha256: str | None
    policy_abi_sha256: str
    action_probabilities: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class MethodUpdateResult:
    child_checkpoint: PublicCheckpointReference
    request_sha256: str
    result_sha256: str
    process_id: int
    stdout_sha256: str
    stderr_sha256: str
    diagnostics: dict[str, float]
    archive_feedback: tuple[RealizedArchiveFeedback, ...]
    archive_feedback_sha256: str


@dataclass(frozen=True, slots=True)
class MethodArchivePreviewResult:
    request_sha256: str
    result_sha256: str
    process_id: int
    stdout_sha256: str
    stderr_sha256: str
    loaded_checkpoint_sha256: str | None
    archive_feedback: tuple[RealizedArchiveFeedback, ...]
    archive_feedback_sha256: str


@dataclass(frozen=True, slots=True)
class PublicCheckpointReference:
    """Content-addressed checkpoint metadata safe to expose to the method process."""

    public_filename: str
    checkpoint_sha256: str
    parent_checkpoint_sha256: str | None
    data_manifest_sha256: str

    def validate(self) -> None:
        if (
            not self.public_filename
            or Path(self.public_filename).name != self.public_filename
            or self.public_filename in {".", ".."}
        ):
            raise ValueError("checkpoint public filename must be one safe basename")
        for name in ("checkpoint_sha256", "data_manifest_sha256"):
            value = str(getattr(self, name))
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        parent = self.parent_checkpoint_sha256
        if parent is not None and (
            len(parent) != 64 or any(char not in "0123456789abcdef" for char in parent)
        ):
            raise ValueError("parent checkpoint must be a lowercase SHA-256 digest or None")


def _walk_public(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key = str(raw_key).lower()
            forbidden_fragment = any(
                fragment in key for fragment in _FORBIDDEN_KEY_FRAGMENTS
            )
            if key in _FORBIDDEN_KEYS or forbidden_fragment:
                raise ValueError(f"public method IPC contains forbidden field at {path}.{raw_key}")
            _walk_public(item, f"{path}.{raw_key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk_public(item, f"{path}[{index}]")


def build_public_method_request(
    *,
    episode: PublicEpisodeSpec,
    method: MethodSpec,
    context: PublicContext,
    candidates: Sequence[RouteCandidate],
    candidate_public_features: Sequence[PublicRouteFeatures] | None = None,
    legal_mask: Sequence[bool],
    policy_seed: int,
    admission_sha256: str,
    deterministic: bool = True,
    checkpoint: PublicCheckpointReference | None = None,
    policy_abi: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if method.episode_public_hash != episode.public_hash:
        raise ValueError("method is not bound to the public episode")
    context.validate_against(episode)
    if not candidates or len(candidates) != len(legal_mask):
        raise ValueError("candidate pool and legal mask must be non-empty and aligned")
    if any(not isinstance(value, bool) for value in legal_mask):
        raise ValueError("legal mask must contain booleans")
    if not isinstance(policy_seed, int) or isinstance(policy_seed, bool) or policy_seed < 0:
        raise ValueError("policy_seed must be a non-negative integer")
    if len(admission_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in admission_sha256
    ):
        raise ValueError("admission_sha256 must be a lowercase SHA-256 digest")
    candidate_rows = [asdict(candidate) for candidate in candidates]
    public_features = tuple(candidate_public_features or ())
    if not public_features:
        public_features = tuple(
            unavailable_public_route_features(candidate.digest()) for candidate in candidates
        )
    if len(public_features) != len(candidates) or any(
        features.candidate_sha256 != candidate.digest()
        for candidate, features in zip(candidates, public_features, strict=True)
    ):
        raise ValueError("public route features must align with candidate digests")
    public_feature_rows = [asdict(features) for features in public_features]
    if checkpoint is not None:
        checkpoint.validate()
    resolved_policy_abi = dict(
        policy_abi
        if policy_abi is not None
        else rb_sf_sac_policy_abi_payload(method, default_rb_sf_sac_config())
    )
    if resolved_policy_abi.get("schema") != POLICY_ABI_SCHEMA:
        raise ValueError("public policy ABI schema mismatch")
    if policy_abi_payload_sha256(resolved_policy_abi) != method.policy_abi_sha256:
        raise ValueError("public policy ABI content does not match MethodSpec")
    base: dict[str, Any] = {
        "schema": METHOD_REQUEST_SCHEMA,
        "episode": asdict(episode),
        "method": asdict(method),
        "context": asdict(context),
        "candidates": candidate_rows,
        "candidate_bundle_sha256": canonical_sha256(candidate_rows),
        "candidate_public_features": public_feature_rows,
        "candidate_public_features_sha256": canonical_sha256(public_feature_rows),
        "legal_mask": list(legal_mask),
        "policy_seed": policy_seed,
        "admission_sha256": admission_sha256,
        "deterministic": bool(deterministic),
        "checkpoint": asdict(checkpoint) if checkpoint is not None else None,
        "policy_abi": resolved_policy_abi,
    }
    _walk_public(base)
    return {**base, "request_sha256": canonical_sha256(base)}


def validate_public_method_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    _walk_public(payload)
    if payload.get("schema") != METHOD_REQUEST_SCHEMA:
        raise ValueError("public method request schema mismatch")
    base = dict(payload)
    supplied = base.pop("request_sha256", None)
    if supplied != canonical_sha256(base):
        raise ValueError("public method request content hash mismatch")
    candidates = payload.get("candidates")
    supplied_candidates = payload.get("candidate_bundle_sha256")
    if not isinstance(candidates, list) or supplied_candidates != canonical_sha256(candidates):
        raise ValueError("public candidate bundle hash mismatch")
    feature_rows = payload.get("candidate_public_features")
    if not isinstance(feature_rows, list) or payload.get(
        "candidate_public_features_sha256"
    ) != canonical_sha256(feature_rows):
        raise ValueError("public route feature bundle hash mismatch")
    if len(feature_rows) != len(candidates):
        raise ValueError("public route features do not align with candidates")
    for candidate_row, feature_row in zip(candidates, feature_rows, strict=True):
        candidate = RouteCandidate(**candidate_row)
        if not isinstance(feature_row, Mapping):
            raise ValueError("public route feature row must be an object")
        features = PublicRouteFeatures(**feature_row)
        if features.candidate_sha256 != candidate.digest():
            raise ValueError("public route features belong to another candidate")
    checkpoint = payload.get("checkpoint")
    if checkpoint is not None:
        if not isinstance(checkpoint, Mapping):
            raise ValueError("public checkpoint reference must be an object or null")
        PublicCheckpointReference(**checkpoint).validate()
    method = payload.get("method")
    policy_abi = payload.get("policy_abi")
    if not isinstance(method, Mapping) or not isinstance(policy_abi, Mapping):
        raise ValueError("public method request lacks method or policy ABI")
    if policy_abi.get("schema") != POLICY_ABI_SCHEMA:
        raise ValueError("public policy ABI schema mismatch")
    if policy_abi_payload_sha256(policy_abi) != method.get("policy_abi_sha256"):
        raise ValueError("public policy ABI digest mismatch")
    return dict(payload)


def validate_proposal_against_admitted_candidates(
    request: Mapping[str, Any], proposal: ActionProposal
) -> int:
    """Return the selected index only when the proposal is an admitted candidate."""

    validated = validate_public_method_request(request)
    episode = PublicEpisodeSpec(**validated["episode"])
    method = MethodSpec(**validated["method"])
    context = PublicContext(**validated["context"])
    if proposal.episode_public_hash != episode.public_hash:
        raise ValueError("public method proposal belongs to another episode")
    if proposal.method_hash != method.method_hash:
        raise ValueError("public method proposal belongs to another method")
    if proposal.context_hash != context.digest():
        raise ValueError("public method proposal belongs to another context")
    candidates = tuple(RouteCandidate(**row) for row in validated["candidates"])
    matches = tuple(
        index
        for index, (candidate, legal) in enumerate(
            zip(candidates, validated["legal_mask"], strict=True)
        )
        if legal
        and proposal.action_budget_s == candidate.expected_cost_s
        and proposal.descriptor == candidate.descriptor
        and proposal.agent_route_pose_ids == candidate.agent_route_pose_ids
        and proposal.agent_route_headings_deg == candidate.agent_route_headings_deg
        and proposal.agent_region_subtask_ids == candidate.agent_region_subtask_ids
        and proposal.agent_communication_pose_ids
        == candidate.agent_communication_pose_ids
        and proposal.action_id.endswith("-" + candidate.candidate_id)
    )
    if len(matches) != 1:
        raise ValueError(
            "public method proposal does not uniquely match an admitted candidate"
        )
    return matches[0]


def _receipt_data_manifest(
    selection: Mapping[str, Any],
    proposal: ActionProposal,
    outcome: PublicActionOutcome,
) -> dict[str, str]:
    return {
        "selection_request_sha256": str(selection["request_sha256"]),
        "proposal_sha256": proposal.digest(),
        "action_token_sha256": outcome.action_token_sha256,
        "receipt_sha256": outcome.receipt_sha256,
        "realized_descriptor_evidence_sha256": outcome.realized_descriptor_evidence_hash,
        "outcome_sha256": canonical_sha256(asdict(outcome)),
    }


def build_public_archive_preview_request(
    *,
    selection_request: Mapping[str, Any],
    proposal: ActionProposal,
    outcome: PublicActionOutcome,
) -> dict[str, Any]:
    """Bind an archive-only receipt preview before successor pool generation."""

    selection = validate_public_method_request(selection_request)
    validate_proposal_against_admitted_candidates(selection, proposal)
    if outcome.proposal_digest != proposal.digest():
        raise ValueError("preview outcome is not bound to the supplied proposal")
    if outcome.method_hash != MethodSpec(**selection["method"]).method_hash:
        raise ValueError("preview outcome belongs to another method")
    data_manifest = _receipt_data_manifest(selection, proposal, outcome)
    base: dict[str, Any] = {
        "schema": METHOD_ARCHIVE_PREVIEW_REQUEST_SCHEMA,
        "selection_request": selection,
        "proposal": asdict(proposal),
        "outcome": asdict(outcome),
        "data_manifest": data_manifest,
        "data_manifest_sha256": canonical_sha256(data_manifest),
    }
    _walk_public(base)
    return {**base, "request_sha256": canonical_sha256(base)}


def validate_public_archive_preview_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    _walk_public(payload)
    if payload.get("schema") != METHOD_ARCHIVE_PREVIEW_REQUEST_SCHEMA:
        raise ValueError("public archive preview schema mismatch")
    base = dict(payload)
    supplied = base.pop("request_sha256", None)
    if supplied != canonical_sha256(base):
        raise ValueError("public archive preview content hash mismatch")
    selection = payload.get("selection_request")
    proposal_payload = payload.get("proposal")
    outcome_payload = payload.get("outcome")
    if (
        not isinstance(selection, Mapping)
        or not isinstance(proposal_payload, Mapping)
        or not isinstance(outcome_payload, Mapping)
    ):
        raise ValueError("public archive preview lacks its receipt binding")
    validated_selection = validate_public_method_request(selection)
    proposal = ActionProposal(**proposal_payload)
    outcome = PublicActionOutcome(**outcome_payload)
    validate_proposal_against_admitted_candidates(validated_selection, proposal)
    if outcome.proposal_digest != proposal.digest():
        raise ValueError("public archive preview proposal and outcome are not bound")
    if outcome.method_hash != MethodSpec(**validated_selection["method"]).method_hash:
        raise ValueError("public archive preview outcome belongs to another method")
    manifest = payload.get("data_manifest")
    expected_manifest = _receipt_data_manifest(validated_selection, proposal, outcome)
    if (
        not isinstance(manifest, Mapping)
        or payload.get("data_manifest_sha256") != canonical_sha256(manifest)
        or dict(manifest) != expected_manifest
    ):
        raise ValueError("public archive preview is not receipt-grounded")
    return dict(payload)


def build_public_update_request(
    *,
    selection_request: Mapping[str, Any],
    proposal: ActionProposal,
    outcome: PublicActionOutcome,
    child_checkpoint_filename: str,
    terminal: bool = True,
    next_context: PublicContext | None = None,
    next_candidates: Sequence[RouteCandidate] = (),
    next_candidate_public_features: Sequence[PublicRouteFeatures] | None = None,
    next_legal_mask: Sequence[bool] | None = None,
) -> dict[str, Any]:
    selection = validate_public_method_request(selection_request)
    if not child_checkpoint_filename or Path(child_checkpoint_filename).name != (
        child_checkpoint_filename
    ):
        raise ValueError("child checkpoint filename must be one safe basename")
    if child_checkpoint_filename in {".", ".."}:
        raise ValueError("child checkpoint filename is invalid")
    if outcome.proposal_digest != proposal.digest():
        raise ValueError("update outcome is not bound to the supplied proposal")
    if outcome.method_hash != MethodSpec(**selection["method"]).method_hash:
        raise ValueError("update outcome belongs to another method")
    if terminal and (next_context is not None or next_candidates or next_legal_mask is not None):
        raise ValueError("terminal update cannot contain a next state")
    if not terminal and (next_context is None or not next_candidates):
        raise ValueError("non-terminal update requires a next state")
    next_rows = [asdict(candidate) for candidate in next_candidates]
    next_features = tuple(next_candidate_public_features or ())
    if next_rows and not next_features:
        next_features = tuple(
            unavailable_public_route_features(candidate.digest())
            for candidate in next_candidates
        )
    if len(next_features) != len(next_candidates) or any(
        features.candidate_sha256 != candidate.digest()
        for candidate, features in zip(next_candidates, next_features, strict=True)
    ):
        raise ValueError("next public route features must align with candidate digests")
    next_feature_rows = [asdict(features) for features in next_features]
    next_mask = None if next_legal_mask is None else list(next_legal_mask)
    if next_mask is not None and len(next_mask) != len(next_rows):
        raise ValueError("next legal mask must align with next candidates")
    data_manifest = _receipt_data_manifest(selection, proposal, outcome)
    base: dict[str, Any] = {
        "schema": METHOD_UPDATE_REQUEST_SCHEMA,
        "selection_request": selection,
        "proposal": asdict(proposal),
        "outcome": asdict(outcome),
        "terminal": terminal,
        "next_context": asdict(next_context) if next_context is not None else None,
        "next_candidates": next_rows,
        "next_candidate_public_features": next_feature_rows,
        "next_candidate_public_features_sha256": canonical_sha256(next_feature_rows),
        "next_legal_mask": next_mask,
        "data_manifest": data_manifest,
        "data_manifest_sha256": canonical_sha256(data_manifest),
        "child_checkpoint_filename": child_checkpoint_filename,
    }
    _walk_public(base)
    return {**base, "request_sha256": canonical_sha256(base)}


def validate_public_update_request(payload: Mapping[str, Any]) -> dict[str, Any]:
    _walk_public(payload)
    if payload.get("schema") != METHOD_UPDATE_REQUEST_SCHEMA:
        raise ValueError("public method update request schema mismatch")
    base = dict(payload)
    supplied = base.pop("request_sha256", None)
    if supplied != canonical_sha256(base):
        raise ValueError("public method update request content hash mismatch")
    selection = payload.get("selection_request")
    if not isinstance(selection, Mapping):
        raise ValueError("public update lacks its selection request")
    validate_public_method_request(selection)
    proposal_payload = payload.get("proposal")
    outcome_payload = payload.get("outcome")
    if not isinstance(proposal_payload, Mapping) or not isinstance(outcome_payload, Mapping):
        raise ValueError("public update lacks proposal or outcome")
    proposal = ActionProposal(**proposal_payload)
    outcome = PublicActionOutcome(**outcome_payload)
    if outcome.proposal_digest != proposal.digest():
        raise ValueError("public update proposal and outcome are not bound")
    expected_method = MethodSpec(**selection["method"])
    if outcome.method_hash != expected_method.method_hash:
        raise ValueError("public update outcome belongs to another method")
    next_candidates = payload.get("next_candidates")
    next_feature_rows = payload.get("next_candidate_public_features")
    if not isinstance(next_candidates, list) or not isinstance(next_feature_rows, list):
        raise ValueError("public update next route features are malformed")
    if payload.get("next_candidate_public_features_sha256") != canonical_sha256(
        next_feature_rows
    ):
        raise ValueError("public update next route feature hash mismatch")
    if len(next_candidates) != len(next_feature_rows):
        raise ValueError("public update next route features are misaligned")
    for candidate_row, feature_row in zip(
        next_candidates, next_feature_rows, strict=True
    ):
        candidate = RouteCandidate(**candidate_row)
        if not isinstance(feature_row, Mapping):
            raise ValueError("public update route feature row must be an object")
        if PublicRouteFeatures(**feature_row).candidate_sha256 != candidate.digest():
            raise ValueError("public update route features belong to another candidate")
    manifest = payload.get("data_manifest")
    if not isinstance(manifest, Mapping) or payload.get("data_manifest_sha256") != (
        canonical_sha256(manifest)
    ):
        raise ValueError("public update data manifest mismatch")
    expected_manifest = _receipt_data_manifest(selection, proposal, outcome)
    if dict(manifest) != expected_manifest:
        raise ValueError("public update data manifest is not receipt-grounded")
    filename = payload.get("child_checkpoint_filename")
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {".", ".."}:
        raise ValueError("public update child checkpoint filename is invalid")
    return dict(payload)


def build_public_rl_probe(update_request: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze one target-free public transition for deterministic CPU replay."""

    validated = validate_public_update_request(update_request)
    base = {
        "schema": PUBLIC_RL_PROBE_SCHEMA,
        "update_request": validated,
    }
    _walk_public(base)
    return {**base, "probe_sha256": canonical_sha256(base)}


def validate_public_rl_probe(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Reject a probe unless its public transition and content digest are intact."""

    _walk_public(payload)
    if payload.get("schema") != PUBLIC_RL_PROBE_SCHEMA:
        raise ValueError("public RL probe schema mismatch")
    base = dict(payload)
    supplied = base.pop("probe_sha256", None)
    if supplied != canonical_sha256(base):
        raise ValueError("public RL probe content hash mismatch")
    update_request = payload.get("update_request")
    if not isinstance(update_request, Mapping):
        raise ValueError("public RL probe lacks an update request")
    validate_public_update_request(update_request)
    return dict(payload)


def sanitized_method_environment() -> dict[str, str]:
    environment = {
        key: value for key, value in os.environ.items() if key.upper() in _ENV_ALLOWLIST
    }
    source_root = str(Path(__file__).resolve().parents[2])
    inherited = os.environ.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = source_root + (
        os.pathsep + inherited if inherited else ""
    )
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def _contains_canary(payloads: Sequence[bytes], canaries: Sequence[str]) -> bool:
    return any(
        canary.encode("utf-8") in payload
        for canary in canaries
        if canary
        for payload in payloads
    )


def _stage_public_checkpoint(
    source: str | Path,
    destination_root: Path,
    reference: PublicCheckpointReference,
) -> bytes:
    source_path = Path(source).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"checkpoint source does not exist: {source_path}")
    checkpoint_bytes = source_path.read_bytes()
    actual_digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    if actual_digest != reference.checkpoint_sha256:
        raise ValueError("checkpoint source digest does not match the public reference")
    destination = (destination_root / reference.public_filename).resolve()
    if destination.parent != destination_root:
        raise ValueError("checkpoint destination escapes the public IPC workspace")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{reference.public_filename}.",
            suffix=".tmp",
            dir=destination_root,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            with source_path.open("rb") as source_handle:
                shutil.copyfileobj(source_handle, handle)
        if hashlib.sha256(temporary_path.read_bytes()).hexdigest() != reference.checkpoint_sha256:
            raise ValueError("staged checkpoint digest changed during copy")
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return checkpoint_bytes


def run_public_method_process(
    request: Mapping[str, Any],
    *,
    workspace: str | Path,
    private_canaries: Sequence[str] = (),
    timeout_s: float = 120.0,
    checkpoint_source: str | Path | None = None,
) -> MethodProcessResult:
    validated = validate_public_method_request(request)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    request_path = root / "method-request.json"
    result_path = root / "method-result.json"
    checkpoint_payload = validated.get("checkpoint")
    checkpoint_bytes = b""
    if checkpoint_payload is None:
        if checkpoint_source is not None:
            raise ValueError("checkpoint source was supplied without a public reference")
    else:
        if checkpoint_source is None:
            raise ValueError("public checkpoint reference has no evaluator-side source")
        reference = PublicCheckpointReference(**checkpoint_payload)
        checkpoint_bytes = _stage_public_checkpoint(checkpoint_source, root, reference)
    request_bytes = (
        json.dumps(validated, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if _contains_canary((request_bytes, checkpoint_bytes), private_canaries):
        raise ValueError("private canary leaked into public method request")
    write_json_atomic(request_path, validated)
    command = (
        sys.executable,
        "-m",
        "md_qd_swarm.method.process_worker",
        "--request-json",
        str(request_path),
        "--result-json",
        str(result_path),
    )
    process = subprocess.run(
        command,
        cwd=root,
        env=sanitized_method_environment(),
        check=False,
        capture_output=True,
        timeout=timeout_s,
    )
    result_bytes = result_path.read_bytes() if result_path.is_file() else b""
    if _contains_canary(
        (request_bytes, result_bytes, process.stdout, process.stderr), private_canaries
    ):
        raise ValueError("private canary crossed the method process boundary")
    if process.returncode != 0:
        raise RuntimeError(
            "public method process failed: "
            + process.stderr.decode("utf-8", errors="replace").strip()
        )
    payload = json.loads(result_bytes)
    if not isinstance(payload, Mapping) or payload.get("schema") != METHOD_RESULT_SCHEMA:
        raise ValueError("public method result schema mismatch")
    base = dict(payload)
    result_sha256 = base.pop("result_sha256", None)
    if result_sha256 != canonical_sha256(base):
        raise ValueError("public method result content hash mismatch")
    if payload.get("request_sha256") != validated["request_sha256"]:
        raise ValueError("public method result belongs to another request")
    expected_checkpoint = (
        None if checkpoint_payload is None else checkpoint_payload["checkpoint_sha256"]
    )
    if payload.get("loaded_checkpoint_sha256") != expected_checkpoint:
        raise ValueError("public method result checkpoint lineage mismatch")
    expected_policy_abi = validated["method"].get("policy_abi_sha256")
    if payload.get("policy_abi_sha256") != expected_policy_abi:
        raise ValueError("public method result policy ABI mismatch")
    proposal_payload = payload.get("proposal")
    if not isinstance(proposal_payload, Mapping):
        raise ValueError("public method result lacks a proposal")
    proposal = ActionProposal(**proposal_payload)
    if payload.get("proposal_sha256") != proposal.digest():
        raise ValueError("public method proposal digest mismatch")
    selected_index = validate_proposal_against_admitted_candidates(validated, proposal)
    raw_probabilities = payload.get("action_probabilities")
    if not isinstance(raw_probabilities, (list, tuple)) or len(raw_probabilities) != len(
        validated["candidates"]
    ):
        raise ValueError("public method action probabilities are missing or misaligned")
    probabilities = tuple(float(value) for value in raw_probabilities)
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("public method action probabilities must be finite probabilities")
    if not math.isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("public method action probabilities must sum to one")
    if any(
        not allowed and not math.isclose(probability, 0.0, rel_tol=0.0, abs_tol=1e-9)
        for allowed, probability in zip(
            validated["legal_mask"], probabilities, strict=True
        )
    ):
        raise ValueError("public method assigned probability to a masked candidate")
    if validated["deterministic"] and selected_index != max(
        range(len(probabilities)), key=probabilities.__getitem__
    ):
        raise ValueError("deterministic proposal is not the policy argmax")
    process_id = payload.get("process_id")
    if not isinstance(process_id, int) or process_id == os.getpid():
        raise ValueError("method was not executed in a distinct process")
    return MethodProcessResult(
        proposal,
        str(validated["request_sha256"]),
        str(result_sha256),
        process_id,
        hashlib.sha256(process.stdout).hexdigest(),
        hashlib.sha256(process.stderr).hexdigest(),
        expected_checkpoint,
        str(expected_policy_abi),
        probabilities,
    )


def run_public_archive_preview_process(
    request: Mapping[str, Any],
    *,
    workspace: str | Path,
    private_canaries: Sequence[str] = (),
    timeout_s: float = 120.0,
    checkpoint_source: str | Path | None = None,
) -> MethodArchivePreviewResult:
    """Execute a target-free archive preview in the isolated method process."""

    validated = validate_public_archive_preview_request(request)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    request_path = root / "archive-preview-request.json"
    result_path = root / "archive-preview-result.json"
    selection = validated["selection_request"]
    checkpoint_payload = selection.get("checkpoint")
    checkpoint_bytes = b""
    if checkpoint_payload is None:
        if checkpoint_source is not None:
            raise ValueError("checkpoint source was supplied for a fresh archive preview")
    else:
        if checkpoint_source is None:
            raise ValueError("checkpointed archive preview has no evaluator-side source")
        reference = PublicCheckpointReference(**checkpoint_payload)
        checkpoint_bytes = _stage_public_checkpoint(checkpoint_source, root, reference)
    request_bytes = (
        json.dumps(validated, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if _contains_canary((request_bytes, checkpoint_bytes), private_canaries):
        raise ValueError("private canary leaked into public archive preview")
    write_json_atomic(request_path, validated)
    command = (
        sys.executable,
        "-m",
        "md_qd_swarm.method.process_worker",
        "--archive-preview-json",
        str(request_path),
        "--result-json",
        str(result_path),
    )
    process = subprocess.run(
        command,
        cwd=root,
        env=sanitized_method_environment(),
        check=False,
        capture_output=True,
        timeout=timeout_s,
    )
    result_bytes = result_path.read_bytes() if result_path.is_file() else b""
    if _contains_canary(
        (request_bytes, result_bytes, process.stdout, process.stderr), private_canaries
    ):
        raise ValueError("private canary crossed the archive preview boundary")
    if process.returncode != 0:
        raise RuntimeError(
            "public archive preview process failed: "
            + process.stderr.decode("utf-8", errors="replace").strip()
        )
    payload = json.loads(result_bytes)
    if (
        not isinstance(payload, Mapping)
        or payload.get("schema") != METHOD_ARCHIVE_PREVIEW_RESULT_SCHEMA
    ):
        raise ValueError("public archive preview result schema mismatch")
    base = dict(payload)
    result_sha256 = base.pop("result_sha256", None)
    if result_sha256 != canonical_sha256(base):
        raise ValueError("public archive preview result content hash mismatch")
    if payload.get("request_sha256") != validated["request_sha256"]:
        raise ValueError("public archive preview result belongs to another request")
    expected_checkpoint = (
        None if checkpoint_payload is None else checkpoint_payload["checkpoint_sha256"]
    )
    if payload.get("loaded_checkpoint_sha256") != expected_checkpoint:
        raise ValueError("public archive preview checkpoint lineage mismatch")
    raw_feedback = payload.get("archive_feedback")
    if not isinstance(raw_feedback, list):
        raise ValueError("public archive preview feedback is malformed")
    feedback = tuple(RealizedArchiveFeedback(**row) for row in raw_feedback)
    feedback_sha256 = realized_archive_feedback_digest(feedback)
    if payload.get("archive_feedback_sha256") != feedback_sha256:
        raise ValueError("public archive preview feedback digest mismatch")
    process_id = payload.get("process_id")
    if not isinstance(process_id, int) or process_id == os.getpid():
        raise ValueError("archive preview was not executed in a distinct process")
    return MethodArchivePreviewResult(
        str(validated["request_sha256"]),
        str(result_sha256),
        process_id,
        hashlib.sha256(process.stdout).hexdigest(),
        hashlib.sha256(process.stderr).hexdigest(),
        expected_checkpoint,
        feedback,
        feedback_sha256,
    )


def run_public_update_process(
    request: Mapping[str, Any],
    *,
    workspace: str | Path,
    child_checkpoint_destination: str | Path,
    private_canaries: Sequence[str] = (),
    timeout_s: float = 120.0,
    checkpoint_source: str | Path | None = None,
) -> MethodUpdateResult:
    validated = validate_public_update_request(request)
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    request_path = root / "method-update-request.json"
    result_path = root / "method-update-result.json"
    selection = validated["selection_request"]
    checkpoint_payload = selection.get("checkpoint")
    checkpoint_bytes = b""
    if checkpoint_payload is None:
        if checkpoint_source is not None:
            raise ValueError("checkpoint source was supplied for a fresh update")
    else:
        if checkpoint_source is None:
            raise ValueError("checkpointed update has no evaluator-side source")
        parent = PublicCheckpointReference(**checkpoint_payload)
        checkpoint_bytes = _stage_public_checkpoint(checkpoint_source, root, parent)
    request_bytes = (
        json.dumps(validated, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    if _contains_canary((request_bytes, checkpoint_bytes), private_canaries):
        raise ValueError("private canary leaked into public method update")
    write_json_atomic(request_path, validated)
    command = (
        sys.executable,
        "-m",
        "md_qd_swarm.method.process_worker",
        "--update-request-json",
        str(request_path),
        "--result-json",
        str(result_path),
    )
    process = subprocess.run(
        command,
        cwd=root,
        env=sanitized_method_environment(),
        check=False,
        capture_output=True,
        timeout=timeout_s,
    )
    result_bytes = result_path.read_bytes() if result_path.is_file() else b""
    child_path = (root / validated["child_checkpoint_filename"]).resolve()
    child_bytes = child_path.read_bytes() if child_path.is_file() else b""
    if _contains_canary(
        (request_bytes, result_bytes, child_bytes, process.stdout, process.stderr),
        private_canaries,
    ):
        raise ValueError("private canary crossed the method update boundary")
    if process.returncode != 0:
        raise RuntimeError(
            "public method update process failed: "
            + process.stderr.decode("utf-8", errors="replace").strip()
        )
    payload = json.loads(result_bytes)
    if not isinstance(payload, Mapping) or payload.get("schema") != METHOD_UPDATE_RESULT_SCHEMA:
        raise ValueError("public method update result schema mismatch")
    base = dict(payload)
    result_sha256 = base.pop("result_sha256", None)
    if result_sha256 != canonical_sha256(base):
        raise ValueError("public method update result content hash mismatch")
    if payload.get("request_sha256") != validated["request_sha256"]:
        raise ValueError("public method update result belongs to another request")
    child_payload = payload.get("child_checkpoint")
    if not isinstance(child_payload, Mapping):
        raise ValueError("public method update result lacks a child checkpoint")
    child = PublicCheckpointReference(**child_payload)
    child.validate()
    expected_parent = (
        None if checkpoint_payload is None else checkpoint_payload["checkpoint_sha256"]
    )
    if child.parent_checkpoint_sha256 != expected_parent:
        raise ValueError("child checkpoint parent lineage mismatch")
    if child.data_manifest_sha256 != validated["data_manifest_sha256"]:
        raise ValueError("child checkpoint data lineage mismatch")
    if hashlib.sha256(child_bytes).hexdigest() != child.checkpoint_sha256:
        raise ValueError("child checkpoint file digest mismatch")
    destination = Path(child_checkpoint_destination)
    if destination.exists():
        raise FileExistsError(f"child checkpoint already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(child_bytes)
        temporary.replace(destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    diagnostics = validate_finite_diagnostics(payload.get("diagnostics"))
    raw_feedback = payload.get("archive_feedback")
    if not isinstance(raw_feedback, list):
        raise ValueError("public method update feedback is malformed")
    feedback = tuple(RealizedArchiveFeedback(**row) for row in raw_feedback)
    feedback_sha256 = realized_archive_feedback_digest(feedback)
    if payload.get("archive_feedback_sha256") != feedback_sha256:
        raise ValueError("public method update feedback digest mismatch")
    process_id = payload.get("process_id")
    if not isinstance(process_id, int) or process_id == os.getpid():
        raise ValueError("method update was not executed in a distinct process")
    return MethodUpdateResult(
        child,
        str(validated["request_sha256"]),
        str(result_sha256),
        process_id,
        hashlib.sha256(process.stdout).hexdigest(),
        hashlib.sha256(process.stderr).hexdigest(),
        diagnostics,
        feedback,
        feedback_sha256,
    )
