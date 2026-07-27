"""Entrypoint for public-only RB-SF-SAC route selection."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from ..contracts import MethodSpec, PublicEpisodeSpec
from ..runtime.receipts import ActionProposal, PublicActionOutcome
from .io_contract import canonical_sha256, validate_finite_diagnostics, write_json_atomic
from .neural_selector import ReceiptGroundedNeuralSelector
from .policy_contract import PublicRouteFeatures
from .process_boundary import (
    METHOD_ARCHIVE_PREVIEW_RESULT_SCHEMA,
    METHOD_RESULT_SCHEMA,
    METHOD_UPDATE_RESULT_SCHEMA,
    PublicCheckpointReference,
    validate_public_archive_preview_request,
    validate_public_method_request,
    validate_public_update_request,
)
from .qdr import PublicContext, RouteCandidate, realized_archive_feedback_digest
from .rb_sf_sac import RBSFSACConfig


def _selector_from_request(request: dict, *, workspace: Path | None):
    episode = PublicEpisodeSpec(**request["episode"])
    method = MethodSpec(**request["method"])
    policy_abi = request["policy_abi"]
    config = RBSFSACConfig(**policy_abi["rb_sf_sac_config"])
    training = policy_abi["training_contract"]
    selector = ReceiptGroundedNeuralSelector(
        episode,
        method,
        config=config,
        seed=int(request["policy_seed"]),
        replay_capacity=int(training["replay_capacity"]),
        batch_size=int(training["batch_size"]),
    )
    checkpoint_payload = request.get("checkpoint")
    loaded_checkpoint_sha256: str | None = None
    if checkpoint_payload is not None:
        if workspace is None:
            raise ValueError("checkpointed method request requires an IPC workspace")
        checkpoint = PublicCheckpointReference(**checkpoint_payload)
        checkpoint.validate()
        checkpoint_path = (workspace.resolve() / checkpoint.public_filename).resolve()
        if checkpoint_path.parent != workspace.resolve():
            raise ValueError("checkpoint path escapes the public IPC workspace")
        selector.load_checkpoint(
            checkpoint_path,
            expected_checkpoint_sha256=checkpoint.checkpoint_sha256,
            expected_parent_checkpoint_sha256=checkpoint.parent_checkpoint_sha256,
            expected_data_manifest_sha256=checkpoint.data_manifest_sha256,
        )
        loaded_checkpoint_sha256 = checkpoint.checkpoint_sha256
    selector.set_admission(True, reason=f"receipt:{request['admission_sha256']}")
    return episode, method, selector, loaded_checkpoint_sha256


def execute_public_request(payload: dict, *, workspace: Path | None = None) -> dict:
    request = validate_public_method_request(payload)
    _episode, method, selector, loaded_checkpoint_sha256 = _selector_from_request(
        request, workspace=workspace
    )
    context = PublicContext(**request["context"])
    candidates = tuple(RouteCandidate(**item) for item in request["candidates"])
    public_features = tuple(
        PublicRouteFeatures(**item) for item in request["candidate_public_features"]
    )
    legal_mask = tuple(request["legal_mask"])
    action_probabilities = selector.action_probabilities(
        context,
        candidates,
        legal_mask=legal_mask,
        candidate_public_features=public_features,
    )
    proposal = selector.propose(
        context,
        candidates,
        legal_mask=legal_mask,
        candidate_public_features=public_features,
        deterministic=bool(request["deterministic"]),
    )
    base = {
        "schema": METHOD_RESULT_SCHEMA,
        "request_sha256": request["request_sha256"],
        "proposal": asdict(proposal),
        "proposal_sha256": proposal.digest(),
        "action_probabilities": action_probabilities,
        "process_id": os.getpid(),
        "loaded_checkpoint_sha256": loaded_checkpoint_sha256,
        "policy_abi_sha256": method.policy_abi_sha256,
    }
    return {**base, "result_sha256": canonical_sha256(base)}


def execute_public_update(payload: dict, *, workspace: Path) -> dict:
    request = validate_public_update_request(payload)
    selection = request["selection_request"]
    _episode, _method, selector, loaded_checkpoint_sha256 = _selector_from_request(
        selection, workspace=workspace
    )
    context = PublicContext(**selection["context"])
    candidates = tuple(RouteCandidate(**item) for item in selection["candidates"])
    public_features = tuple(
        PublicRouteFeatures(**item)
        for item in selection["candidate_public_features"]
    )
    replayed = selector.propose(
        context,
        candidates,
        legal_mask=tuple(selection["legal_mask"]),
        candidate_public_features=public_features,
        deterministic=bool(selection["deterministic"]),
    )
    supplied = ActionProposal(**request["proposal"])
    if replayed.digest() != supplied.digest():
        raise ValueError("update process could not reproduce the selected action")
    next_context_payload = request.get("next_context")
    next_context = (
        None if next_context_payload is None else PublicContext(**next_context_payload)
    )
    diagnostics = validate_finite_diagnostics(
        selector.update_from_outcome(
            replayed,
            PublicActionOutcome(**request["outcome"]),
            next_context=next_context,
            next_candidates=tuple(
                RouteCandidate(**item) for item in request.get("next_candidates", ())
            ),
            next_candidate_public_features=tuple(
                PublicRouteFeatures(**item)
                for item in request.get("next_candidate_public_features", ())
            ),
            next_legal_mask=(
                None
                if request.get("next_legal_mask") is None
                else tuple(request["next_legal_mask"])
            ),
            terminal=bool(request["terminal"]),
        )
    )
    child_filename = request["child_checkpoint_filename"]
    child_path = (workspace.resolve() / child_filename).resolve()
    if child_path.parent != workspace.resolve():
        raise ValueError("child checkpoint path escapes the public IPC workspace")
    child_sha256 = selector.save_checkpoint(
        child_path,
        parent_checkpoint_sha256=loaded_checkpoint_sha256,
        data_manifest_sha256=request["data_manifest_sha256"],
    )
    child = PublicCheckpointReference(
        public_filename=child_filename,
        checkpoint_sha256=child_sha256,
        parent_checkpoint_sha256=loaded_checkpoint_sha256,
        data_manifest_sha256=request["data_manifest_sha256"],
    )
    feedback = selector.realized_archive_feedback(context)
    base = {
        "schema": METHOD_UPDATE_RESULT_SCHEMA,
        "request_sha256": request["request_sha256"],
        "child_checkpoint": asdict(child),
        "diagnostics": diagnostics,
        "archive_feedback": [asdict(row) for row in feedback],
        "archive_feedback_sha256": realized_archive_feedback_digest(feedback),
        "process_id": os.getpid(),
    }
    return {**base, "result_sha256": canonical_sha256(base)}


def execute_public_archive_preview(payload: dict, *, workspace: Path | None = None) -> dict:
    """Expose a receipt-conditioned Q1 emitter summary through public IPC only."""

    request = validate_public_archive_preview_request(payload)
    selection = request["selection_request"]
    _episode, _method, selector, loaded_checkpoint_sha256 = _selector_from_request(
        selection, workspace=workspace
    )
    context = PublicContext(**selection["context"])
    outcome = PublicActionOutcome(**request["outcome"])
    feedback = selector.preview_realized_archive_feedback(context, outcome)
    base = {
        "schema": METHOD_ARCHIVE_PREVIEW_RESULT_SCHEMA,
        "request_sha256": request["request_sha256"],
        "archive_feedback": [asdict(row) for row in feedback],
        "archive_feedback_sha256": realized_archive_feedback_digest(feedback),
        "process_id": os.getpid(),
        "loaded_checkpoint_sha256": loaded_checkpoint_sha256,
    }
    return {**base, "result_sha256": canonical_sha256(base)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--request-json", type=Path)
    group.add_argument("--update-request-json", type=Path)
    group.add_argument("--archive-preview-json", type=Path)
    parser.add_argument("--result-json", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    request_path = args.request_json or args.update_request_json or args.archive_preview_json
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("public method request must be a JSON object")
    if args.update_request_json is not None:
        result = execute_public_update(payload, workspace=request_path.parent)
    elif args.archive_preview_json is not None:
        result = execute_public_archive_preview(payload, workspace=request_path.parent)
    else:
        result = execute_public_request(payload, workspace=request_path.parent)
    write_json_atomic(args.result_json, result)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
