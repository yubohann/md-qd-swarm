"""Candidate oracle upper-bound checks for Phase03.

The oracle is a mechanical guard, not a training method.  It answers one
question before spending GPU time on an Actor: does the candidate pool contain
at least one forced candidate that beats the heuristic default under closed-loop
rollout labels?

If this check fails, a stronger Actor cannot help; the candidate sources must be
expanded or fixed first.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

from .closed_loop_labels import CandidateReturnLabel
from .contracts import hash_json


CANDIDATE_ORACLE_SCHEMA = "md_qd_swarm_t32_candidate_oracle_upper_bound_v1"


@dataclass(frozen=True)
class CandidateOracleConfig:
    """Pass thresholds for a candidate-pool learnability gate."""

    min_candidates: int = 2
    min_candidate_sets: int = 1
    min_passed_candidate_sets: int = 1
    min_pass_rate: float = 0.10
    min_delta_score: float = 1.0
    min_delta_confirmed_u220: float = 1.0
    min_delta_confirmed_u440: float = 1.0
    require_heuristic_default_label: bool = True
    require_route_executed: bool = True
    require_no_safety_fail: bool = True
    require_no_hidden_leakage: bool = True


@dataclass(frozen=True)
class CandidateOracleResult:
    candidate_set_hash: str
    heuristic_default_action_id: str
    best_candidate_action_id: str
    best_score: float
    heuristic_score: float
    delta_score: float
    best_delta_confirmed_by_budget: Mapping[str, float]
    candidate_count: int
    has_heuristic_default_label: bool
    best_route_executed: bool
    best_safety_fail: bool
    best_hidden_leakage: bool
    passed: bool
    failure_reasons: tuple[str, ...] = field(default_factory=tuple)
    schema: str = CANDIDATE_ORACLE_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["best_delta_confirmed_by_budget"] = dict(self.best_delta_confirmed_by_budget)
        data["failure_reasons"] = list(self.failure_reasons)
        data["claim_boundary"] = [
            "Candidate oracle proves only that the candidate pool has learnable headroom.",
            "It is not Actor training and not live actor-on evidence.",
            "If oracle fails, expand candidate sources before retraining the Actor.",
        ]
        data["oracle_result_hash"] = hash_json(
            {
                "candidate_set_hash": self.candidate_set_hash,
                "heuristic_default_action_id": self.heuristic_default_action_id,
                "best_candidate_action_id": self.best_candidate_action_id,
                "delta_score": self.delta_score,
                "best_delta_confirmed_by_budget": dict(self.best_delta_confirmed_by_budget),
                "passed": self.passed,
            }
        )
        return data


def _label_to_mapping(label: CandidateReturnLabel | Mapping[str, Any]) -> Mapping[str, Any]:
    if isinstance(label, CandidateReturnLabel):
        return label.to_dict()
    return label


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if math.isfinite(parsed) else float(default)


def _bool_value(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return bool(value)


def _delta_by_budget(label: Mapping[str, Any]) -> dict[str, float]:
    raw = label.get("delta_confirmed_by_budget", {})
    if not isinstance(raw, Mapping):
        raw = {}
    return {
        "U120": _safe_float(raw.get("U120", label.get("delta_confirmed@U120", 0.0))),
        "U220": _safe_float(raw.get("U220", label.get("delta_confirmed@U220", 0.0))),
        "U440": _safe_float(raw.get("U440", label.get("delta_confirmed@U440", 0.0))),
        "U660": _safe_float(raw.get("U660", label.get("delta_confirmed@U660", 0.0))),
    }


def _candidate_set_hash(label: Mapping[str, Any]) -> str:
    value = label.get("candidate_set_hash", "")
    return str(value) if value is not None else ""


def _heuristic_id(label: Mapping[str, Any]) -> str:
    value = label.get("heuristic_default_action_id", "")
    return str(value) if value is not None else ""


def _action_id(label: Mapping[str, Any]) -> str:
    value = label.get("candidate_action_id", label.get("action_id", ""))
    return str(value) if value is not None else ""


def evaluate_candidate_oracle_for_set(
    labels: Sequence[CandidateReturnLabel | Mapping[str, Any]],
    *,
    config: CandidateOracleConfig | None = None,
) -> CandidateOracleResult:
    """Evaluate one candidate set worth of closed-loop labels."""

    cfg = config or CandidateOracleConfig()
    mapped = [_label_to_mapping(label) for label in labels]
    if not mapped:
        return CandidateOracleResult(
            candidate_set_hash="",
            heuristic_default_action_id="",
            best_candidate_action_id="",
            best_score=0.0,
            heuristic_score=0.0,
            delta_score=0.0,
            best_delta_confirmed_by_budget={},
            candidate_count=0,
            has_heuristic_default_label=False,
            best_route_executed=False,
            best_safety_fail=False,
            best_hidden_leakage=False,
            passed=False,
            failure_reasons=("missing_closed_loop_labels",),
        )

    candidate_set_hash = _candidate_set_hash(mapped[0])
    heuristic_default_action_id = _heuristic_id(mapped[0])
    default_labels = [
        item
        for item in mapped
        if _action_id(item) == heuristic_default_action_id and heuristic_default_action_id
    ]
    has_default = bool(default_labels)
    heuristic_score = _safe_float(default_labels[0].get("score", 0.0)) if default_labels else 0.0
    non_default = [item for item in mapped if _action_id(item) != heuristic_default_action_id]
    if non_default:
        best = max(non_default, key=lambda item: _safe_float(item.get("score", 0.0)))
    else:
        best = default_labels[0] if default_labels else mapped[0]
    best_score = _safe_float(best.get("score", 0.0))
    delta_score = float(best_score - heuristic_score)
    delta = _delta_by_budget(best)
    route_executed = _bool_value(best.get("route_executed", False))
    safety_fail = _bool_value(best.get("safety_fail", False))
    hidden_leakage = _bool_value(best.get("hidden_leakage", False))

    reasons: list[str] = []
    if len(mapped) < int(cfg.min_candidates):
        reasons.append("too_few_forced_candidate_labels")
    if bool(cfg.require_heuristic_default_label) and not has_default:
        reasons.append("missing_heuristic_default_label")
    if not non_default:
        reasons.append("no_non_default_candidate_label")
    if delta_score < float(cfg.min_delta_score):
        reasons.append("best_candidate_score_delta_below_threshold")
    if (
        delta.get("U220", 0.0) < float(cfg.min_delta_confirmed_u220)
        and delta.get("U440", 0.0) < float(cfg.min_delta_confirmed_u440)
    ):
        reasons.append("best_candidate_confirmed_delta_below_u220_u440_threshold")
    if bool(cfg.require_route_executed) and not route_executed:
        reasons.append("best_candidate_route_not_executed")
    if bool(cfg.require_no_safety_fail) and safety_fail:
        reasons.append("best_candidate_safety_fail")
    if bool(cfg.require_no_hidden_leakage) and hidden_leakage:
        reasons.append("best_candidate_hidden_leakage")

    return CandidateOracleResult(
        candidate_set_hash=candidate_set_hash,
        heuristic_default_action_id=heuristic_default_action_id,
        best_candidate_action_id=_action_id(best),
        best_score=best_score,
        heuristic_score=heuristic_score,
        delta_score=delta_score,
        best_delta_confirmed_by_budget=delta,
        candidate_count=len(mapped),
        has_heuristic_default_label=has_default,
        best_route_executed=route_executed,
        best_safety_fail=safety_fail,
        best_hidden_leakage=hidden_leakage,
        passed=not reasons,
        failure_reasons=tuple(reasons),
    )


def evaluate_candidate_oracle_upper_bound(
    labels: Sequence[CandidateReturnLabel | Mapping[str, Any]],
    *,
    config: CandidateOracleConfig | None = None,
) -> dict[str, Any]:
    """Group labels by candidate_set_hash and run the Phase03 C2 gate."""

    cfg = config or CandidateOracleConfig()
    groups: dict[str, list[CandidateReturnLabel | Mapping[str, Any]]] = {}
    for label in labels:
        mapping = _label_to_mapping(label)
        key = _candidate_set_hash(mapping) or "missing_candidate_set_hash"
        groups.setdefault(key, []).append(label)

    results = [
        evaluate_candidate_oracle_for_set(group_labels, config=cfg)
        for _key, group_labels in sorted(groups.items())
    ]
    passed_count = sum(1 for result in results if result.passed)
    candidate_set_count = len(results)
    pass_rate = float(passed_count / max(1, candidate_set_count))
    failure_reasons: list[str] = []
    if not labels:
        failure_reasons.append("missing_closed_loop_labels")
    if candidate_set_count < int(cfg.min_candidate_sets):
        failure_reasons.append("too_few_candidate_sets")
    if passed_count < int(cfg.min_passed_candidate_sets):
        failure_reasons.append("too_few_passed_candidate_sets")
    if pass_rate < float(cfg.min_pass_rate):
        failure_reasons.append("oracle_pass_rate_below_threshold")

    passed = bool(not failure_reasons)
    return {
        "schema": CANDIDATE_ORACLE_SCHEMA,
        "passed": passed,
        "config": asdict(cfg),
        "candidate_set_count": int(candidate_set_count),
        "passed_candidate_set_count": int(passed_count),
        "pass_rate": pass_rate,
        "failure_reasons": failure_reasons,
        "results": [result.to_dict() for result in results],
        "claim_boundary": [
            "This is Phase03 C2 candidate-pool headroom evidence only.",
            "It does not prove RL, QD, or actor-on live performance.",
            "A failed oracle blocks blind retraining and requires candidate-source repair.",
        ],
    }
