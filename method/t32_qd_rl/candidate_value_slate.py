"""Fail-closed long-horizon value slate selection for the C2c repair path.

The selector intentionally ignores ``candidate_rank`` and every F9 proxy-role
name.  A non-default action is eligible only when it carries an out-of-fold,
train-side, uncertainty-aware prediction of U440 improvement over the same
default action.  This module constructs a slate; it grants no live-execution,
training, validation or paper-evidence permission.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, Iterable, Mapping


VALUE_SCHEMA = "md_qd_swarm_t32_candidate_long_horizon_value_v1"
VALUE_TARGET = "delta_confirmed_u440_vs_same_state_default"
ALLOWED_SPLITS = {"train256/train_fit224", "train256/train_innerdev32"}
PASS_CALIBRATION = "pass_candidate_long_horizon_value_calibration"


class CandidateValueContractError(ValueError):
    pass


@dataclass(frozen=True)
class ValueSlateConfig:
    nondefault_count: int = 3
    minimum_lcb_delta_u440: float = 0.0
    confidence_z: float = 1.645
    require_source_diversity: bool = True


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise CandidateValueContractError(f"{name} must be finite numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise CandidateValueContractError(f"{name} must be finite numeric") from exc
    if not math.isfinite(parsed):
        raise CandidateValueContractError(f"{name} must be finite numeric")
    return parsed


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()


def _sources(candidate: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(sorted({str(value) for value in candidate.get("candidate_sources", []) if str(value)}))


def _validated_value(candidate: Mapping[str, Any], *, confidence_z: float) -> dict[str, Any]:
    action_id = str(candidate.get("action_id") or "")
    if not action_id:
        raise CandidateValueContractError("candidate action_id is required")
    value = candidate.get("long_horizon_value")
    if not isinstance(value, Mapping):
        raise CandidateValueContractError(f"{action_id}: long_horizon_value is required")
    value = dict(value)
    if value.get("schema") != VALUE_SCHEMA:
        raise CandidateValueContractError(f"{action_id}: wrong value schema")
    if value.get("prediction_target") != VALUE_TARGET:
        raise CandidateValueContractError(f"{action_id}: wrong prediction target")
    if value.get("oof_prediction") is not True:
        raise CandidateValueContractError(f"{action_id}: prediction is not out-of-fold")
    if value.get("confirmation_seed_disjoint") is not True:
        raise CandidateValueContractError(f"{action_id}: confirmation seeds are not disjoint")
    if str(value.get("training_split") or "") not in ALLOWED_SPLITS:
        raise CandidateValueContractError(f"{action_id}: non-train split used for value fitting")
    if value.get("calibration_gate_status") != PASS_CALIBRATION:
        raise CandidateValueContractError(f"{action_id}: value calibration gate did not pass")
    model_sha = str(value.get("model_sha256") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", model_sha):
        raise CandidateValueContractError(f"{action_id}: invalid value-model sha256")
    mean = _finite(value.get("prediction_mean_delta_u440"), "prediction mean")
    std = _finite(value.get("prediction_std_delta_u440"), "prediction std")
    if std < 0.0:
        raise CandidateValueContractError(f"{action_id}: negative prediction uncertainty")
    computed_lcb = mean - float(confidence_z) * std
    declared_lcb = _finite(value.get("prediction_lcb_delta_u440"), "prediction LCB")
    if not math.isclose(computed_lcb, declared_lcb, rel_tol=0.0, abs_tol=1e-9):
        raise CandidateValueContractError(f"{action_id}: declared LCB is inconsistent")
    return {
        "action_id": action_id,
        "model_sha256": model_sha,
        "mean_delta_u440": mean,
        "std_delta_u440": std,
        "lcb_delta_u440": declared_lcb,
        "candidate_sources": _sources(candidate),
        "candidate_order_index_ignored": candidate.get("candidate_rank"),
        "f9_proxy_role_ignored": candidate.get("f9_proxy_risk_pair_role")
        or candidate.get("f9_ambiguity_pair_role"),
    }


def select_value_diverse_slate(
    candidates: Iterable[Mapping[str, Any]],
    *,
    default_action_id: str,
    config: ValueSlateConfig = ValueSlateConfig(),
) -> dict[str, Any]:
    rows = [dict(candidate) for candidate in candidates]
    by_id = {str(row.get("action_id") or ""): row for row in rows}
    if len(by_id) != len(rows) or "" in by_id:
        raise CandidateValueContractError("candidate action IDs must be nonempty and unique")
    if default_action_id not in by_id:
        raise CandidateValueContractError("default action is absent from CandidateSet")
    if config.nondefault_count < 1:
        raise CandidateValueContractError("nondefault_count must be positive")

    valued = [
        _validated_value(row, confidence_z=config.confidence_z)
        for action_id, row in by_id.items()
        if action_id != default_action_id
    ]
    model_hashes = {row["model_sha256"] for row in valued}
    if len(model_hashes) != 1:
        raise CandidateValueContractError("one CandidateSet must use one calibrated value model")
    eligible = [
        row
        for row in valued
        if row["lcb_delta_u440"] >= float(config.minimum_lcb_delta_u440)
    ]
    if not eligible:
        raise CandidateValueContractError("no non-default candidate has positive calibrated LCB")
    eligible.sort(
        key=lambda row: (
            -float(row["lcb_delta_u440"]),
            -float(row["mean_delta_u440"]),
            str(row["action_id"]),
        )
    )

    selected: list[dict[str, Any]] = []
    used_source_signatures: set[tuple[str, ...]] = set()
    if config.require_source_diversity:
        for row in eligible:
            signature = tuple(row["candidate_sources"])
            if signature in used_source_signatures:
                continue
            selected.append(row)
            used_source_signatures.add(signature)
            if len(selected) >= config.nondefault_count:
                break
    for row in eligible:
        if row in selected:
            continue
        selected.append(row)
        if len(selected) >= config.nondefault_count:
            break

    if len(selected) < config.nondefault_count:
        raise CandidateValueContractError(
            f"only {len(selected)} value-eligible candidates for requested {config.nondefault_count}"
        )
    selected = selected[: config.nondefault_count]
    payload = {
        "schema": "md_qd_swarm_t32_c2c_value_diverse_slate_v1",
        "default_action_id": str(default_action_id),
        "selected_nondefault_actions": selected,
        "selected_action_ids": [default_action_id, *[row["action_id"] for row in selected]],
        "value_model_sha256": next(iter(model_hashes)),
        "selection_config": {
            "nondefault_count": int(config.nondefault_count),
            "minimum_lcb_delta_u440": float(config.minimum_lcb_delta_u440),
            "confidence_z": float(config.confidence_z),
            "require_source_diversity": bool(config.require_source_diversity),
        },
        "candidate_rank_used_for_selection": False,
        "f9_proxy_role_used_for_value": False,
        "live_execution_permission": False,
        "c3_permission": False,
        "c4_permission": False,
        "claim_boundary": (
            "Construction-only C2c slate. Predictions must be confirmed on fresh train-side "
            "seeds before any runtime-headroom or training claim."
        ),
    }
    payload["payload_sha256"] = _sha256(payload)
    return payload
