"""Build a manifest of one-seed forced-candidate rollout jobs from runtime rows.

The manifest targets candidate sets that currently fail oracle headroom or
show suspicious actor_on choices.  It selects a small, source-diverse batch of
candidate action ids from the actor_off contract so the existing single-seed
forced rollout wrapper can be parallelized safely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.contracts import (  # noqa: E402
    F9_LEGACY_ARTIFACT_VERSIONS,
    F9_PUBLIC_STATE_DETECTOR_VERSION,
)

OPPORTUNITY_SOURCES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
HARD_NEGATIVE_SOURCES = {"myopic_confusable_candidate"}
CONSERVATIVE_SOURCES = {
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "spread_balance",
    "route_continuity",
}


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _iter_gate_paths(root: Path, *, require_subdir_token: str = "") -> list[Path]:
    if root.is_file():
        return [root]
    paths = sorted(root.rglob("gate_decision.json"))
    token = str(require_subdir_token or "").strip().lower()
    if token:
        filtered = []
        for path in paths:
            if any(str(part).lower() == token for part in path.parts):
                filtered.append(path)
        if filtered:
            return filtered
    return paths


def _read_oracle_failures(path: Path) -> set[str]:
    payload = _read_json(path)
    reports_to_scan: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        reports_to_scan.append(payload)
        for key in ("oracle_filter_report", "final_oracle_report"):
            nested = payload.get(key)
            if isinstance(nested, dict):
                reports_to_scan.append(nested)
    failures = set()
    for report in reports_to_scan:
        for row in list(report.get("results") or []):
            if not bool(row.get("passed")):
                failures.add(str(row.get("candidate_set_hash", "")))
    return {value for value in failures if value}


def _read_excluded_decision_keys(items: list[str]) -> set[str]:
    excluded: set[str] = set()
    for item in items:
        path = _resolve(item)
        payload = _read_json(path)
        for job in list(payload.get("jobs") or []):
            normalized_key = str(job.get("normalized_decision_key", "") or "")
            if not normalized_key:
                normalized_key = hashlib.sha256(
                    json.dumps(
                        {
                            "smoke_seed": _safe_int(job.get("seed", -1), -1),
                            "decision_context": str(job.get("decision_context", "") or ""),
                            "decision_update_index": _safe_int(job.get("decision_update_index", -1), -1),
                            "heuristic_default_action_id": str(job.get("heuristic_default_action_id", "") or ""),
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()[:16]
            if normalized_key:
                excluded.add(normalized_key)
    return excluded


def _safe_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _normalized_decision_key(*, top_row: dict[str, Any], report: dict[str, Any], heuristic_action_id: str) -> str:
    payload = {
        "smoke_seed": _safe_int(top_row.get("smoke_seed", top_row.get("seed", -1)), -1),
        "decision_context": str(report.get("t32_candidate_action_decision_context", report.get("decision_context", "")) or ""),
        "decision_update_index": _safe_int(report.get("t32_candidate_action_decision_policy_update_index", -1), -1),
        "heuristic_default_action_id": str(heuristic_action_id or ""),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


def _candidate_rank(candidate: dict[str, Any]) -> int:
    metadata = candidate.get("metadata") or {}
    try:
        return int(metadata.get("candidate_rank", 10**9))
    except (TypeError, ValueError):
        return 10**9


def _candidate_sources_key(candidate: dict[str, Any]) -> str:
    sources = [str(value) for value in list(candidate.get("candidate_sources") or []) if str(value)]
    return "+".join(sources)


def _candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(value) for value in list(candidate.get("candidate_sources") or []) if str(value)}


def _candidate_metadata(candidate: dict[str, Any]) -> dict[str, Any]:
    value = candidate.get("metadata") or {}
    return dict(value) if isinstance(value, dict) else {}


def _candidate_f9_value(candidate: dict[str, Any], key: str, legacy_key: str | None = None) -> Any:
    metadata = _candidate_metadata(candidate)
    if key in metadata:
        return metadata.get(key)
    if key in candidate:
        return candidate.get(key)
    if legacy_key:
        if legacy_key in metadata:
            return metadata.get(legacy_key)
        return candidate.get(legacy_key)
    return None


def _candidate_is_f9_pair(candidate: dict[str, Any]) -> bool:
    return bool(
        _candidate_f9_value(
            candidate,
            "f9_public_state_ambiguity_pair_candidate",
            "f9_ambiguity_cluster_candidate",
        )
    )


def _candidate_f9_pair_id(candidate: dict[str, Any]) -> str:
    return str(
        _candidate_f9_value(candidate, "f9_ambiguity_pair_id", "f9_ambiguity_cluster_id")
        or ""
    )


def _candidate_f9_pair_role(candidate: dict[str, Any]) -> str:
    canonical = str(_candidate_f9_value(candidate, "f9_proxy_risk_pair_role") or "")
    if canonical:
        return canonical
    legacy = str(
        _candidate_f9_value(candidate, "f9_ambiguity_pair_role", "f9_ambiguity_cluster_role")
        or "none"
    )
    return {
        "tempting_myopic_hard_negative": "higher_proxy_risk_member",
        "useful_lower_risk_alternative": "lower_proxy_risk_member",
    }.get(legacy, legacy)


def _candidate_f9_peer_action_id(candidate: dict[str, Any]) -> str:
    return str(
        _candidate_f9_value(
            candidate,
            "f9_ambiguity_pair_peer_action_id",
            "f9_ambiguity_peer_action_id",
        )
        or ""
    )


def _f9_annotation_records(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    supported_versions = {F9_PUBLIC_STATE_DETECTOR_VERSION, *F9_LEGACY_ARTIFACT_VERSIONS}
    for candidate in candidates:
        metadata = _candidate_metadata(candidate)
        version = str(
            metadata.get("f9_detector_version")
            or metadata.get("f9_runtime_candidate_logic_version")
            or candidate.get("f9_detector_version")
            or candidate.get("f9_runtime_candidate_logic_version")
            or ""
        )
        if not _candidate_is_f9_pair(candidate) and not version:
            continue
        records.append(
            {
                "action_id": str(candidate.get("action_id", "") or ""),
                "detector_version": version,
                "version_supported": bool(version in supported_versions),
                "pair_candidate": bool(_candidate_is_f9_pair(candidate)),
                "pair_id": _candidate_f9_pair_id(candidate) or None,
                "pair_role": _candidate_f9_pair_role(candidate),
                "peer_action_id": _candidate_f9_peer_action_id(candidate) or None,
                "default_score_gap": _candidate_f9_value(candidate, "f9_default_score_gap"),
                "risk_contrast": _candidate_f9_value(candidate, "f9_risk_contrast"),
                "target_coordinates_used": bool(
                    _candidate_f9_value(candidate, "f9_target_coordinates_used")
                ),
            }
        )
    return sorted(records, key=lambda item: str(item["action_id"]))


def _safe_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _candidate_is_opportunity(candidate: dict[str, Any]) -> bool:
    if bool(candidate.get("rl_opportunity_candidate", False)):
        return True
    return bool(_candidate_sources(candidate).intersection(OPPORTUNITY_SOURCES))


def _candidate_is_hard_negative(candidate: dict[str, Any]) -> bool:
    if bool(candidate.get("hard_negative_candidate", False)):
        return True
    return bool(_candidate_sources(candidate).intersection(HARD_NEGATIVE_SOURCES))


def _candidate_is_pure_conservative(candidate: dict[str, Any]) -> bool:
    sources = _candidate_sources(candidate)
    return bool(sources) and sources.issubset(CONSERVATIVE_SOURCES)


def _candidate_is_mixed(candidate: dict[str, Any]) -> bool:
    if "candidate_mixed_opportunity_conservative" in candidate:
        return bool(candidate.get("candidate_mixed_opportunity_conservative", False))
    return bool(_candidate_is_opportunity(candidate) and not _candidate_is_pure_conservative(candidate))


def _candidate_hard_negative_pressure(candidate: dict[str, Any]) -> float:
    return max(0.0, min(1.0, _safe_float(candidate.get("hard_negative_pressure", 0.0), 0.0)))


def _candidate_priority_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
    rank = _candidate_rank(candidate)
    return (
        1 if _candidate_is_f9_pair(candidate) else 0,
        1 if _candidate_is_mixed(candidate) else 0,
        1 if _candidate_is_opportunity(candidate) else 0,
        1 if _candidate_is_hard_negative(candidate) else 0,
        0 if _candidate_is_pure_conservative(candidate) else 1,
        _candidate_hard_negative_pressure(candidate),
        max(-1.0, min(1.0, _safe_float(candidate.get("heuristic_default_score_gap", 0.0), 0.0))),
        max(-1.0, min(1.0, _safe_float(candidate.get("heuristic_score", 0.0), 0.0))),
        -int(rank),
        str(candidate.get("action_id", "")),
    )


def _best_candidate_rank(
    candidates: list[dict[str, Any]],
    *,
    predicate,
) -> int:
    ranks = [_candidate_rank(candidate) for candidate in candidates if predicate(candidate)]
    if not ranks:
        return 10**9
    return min(int(value) for value in ranks)


def _best_candidate_position(
    candidates: list[dict[str, Any]],
    *,
    predicate,
) -> int:
    for index, candidate in enumerate(candidates):
        if predicate(candidate):
            return int(index)
    return 10**9


def _selection_reason_priority(selection_reason: str) -> int:
    if selection_reason == "oracle_failure":
        return 3
    if selection_reason == "actor_on_mismatch":
        return 2
    if selection_reason == "actor_on_missing_paired_hash":
        return 1
    return 0


def _job_priority_key(job: dict[str, Any]) -> tuple[Any, ...]:
    return (
        int(job.get("_selection_reason_priority", 0)),
        int(job.get("_f9_complete_pair_available", 0)),
        int(job.get("_f9_pair_candidate_count", 0)),
        int(job.get("_mixed_in_preview", 0)),
        int(job.get("_hard_negative_in_preview", 0)),
        int(job.get("_opportunity_in_preview", 0)),
        -int(job.get("_best_mixed_position", 10**9)),
        -int(job.get("_best_hard_negative_position", 10**9)),
        -int(job.get("_best_opportunity_position", 10**9)),
        int(job.get("_mixed_count", 0)),
        int(job.get("_hard_negative_count", 0)),
        int(job.get("_opportunity_count", 0)),
        max(0.0, min(1.0, _safe_float(job.get("_max_hard_negative_pressure", 0.0), 0.0))),
        -int(job.get("decision_update_index", -1)),
        -int(job.get("seed", -1)),
    )


def _report_candidate_feature_dim(report: dict[str, Any]) -> int:
    feature_dim = _safe_int(report.get("candidate_actor_candidate_feature_dim", 0), 0)
    if feature_dim > 0:
        return feature_dim
    contract = dict(report.get("candidate_set_contract") or {})
    feature_dim = _safe_int(contract.get("candidate_feature_dim", 0), 0)
    if feature_dim > 0:
        return feature_dim
    candidates = list(contract.get("candidate_actions") or [])
    if candidates:
        candidate = dict(candidates[0])
        feature = candidate.get("candidate_feature")
        if isinstance(feature, list):
            return len(feature)
        feature = candidate.get("features")
        if isinstance(feature, list):
            return len(feature)
    return 0


def _report_meets_candidate_pool_v2_contract(
    report: dict[str, Any],
    *,
    required_feature_dim: int,
) -> tuple[bool, dict[str, Any]]:
    contract = dict(report.get("candidate_set_contract") or {})
    candidates = list(contract.get("candidate_actions") or [])
    feature_dim = _report_candidate_feature_dim(report)
    heuristic_default_policy = str(report.get("candidate_action_heuristic_default_policy", "") or "")
    hard_negative_count = _safe_int(
        report.get("candidate_action_hard_negative_candidate_count", contract.get("hard_negative_candidate_count", 0)),
        0,
    )
    opportunity_count = _safe_int(
        report.get("candidate_action_rl_opportunity_candidate_count", contract.get("rl_opportunity_candidate_count", 0)),
        0,
    )
    selected_default_score_present = report.get("candidate_action_selected_heuristic_default_score") is not None
    candidate_has_explicit_v2_fields = any(
        isinstance(candidate, dict)
        and "candidate_feature" in candidate
        and "heuristic_default_score" in candidate
        and ("rl_opportunity_candidate" in candidate or "hard_negative_candidate" in candidate)
        for candidate in candidates[: min(len(candidates), 8)]
    )
    candidate_has_raw_live_fields = any(
        isinstance(candidate, dict)
        and (
            (
                isinstance(candidate.get("candidate_feature"), list)
                and len(candidate.get("candidate_feature", [])) > 0
            )
            or (
                isinstance(candidate.get("features"), list)
                and len(candidate.get("features", [])) > 0
            )
        )
        and isinstance(candidate.get("candidate_sources"), list)
        and len(candidate.get("candidate_sources", [])) > 0
        for candidate in candidates[: min(len(candidates), 8)]
    )
    passed = (
        int(feature_dim) == int(required_feature_dim)
        and heuristic_default_policy == "fixed_strong_default"
        and hard_negative_count > 0
        and opportunity_count > 0
        and selected_default_score_present
        and (candidate_has_explicit_v2_fields or candidate_has_raw_live_fields)
    )
    return passed, {
        "feature_dim": int(feature_dim),
        "heuristic_default_policy": heuristic_default_policy,
        "hard_negative_candidate_count": int(hard_negative_count),
        "rl_opportunity_candidate_count": int(opportunity_count),
        "selected_heuristic_default_score_present": bool(selected_default_score_present),
        "candidate_has_explicit_v2_fields": bool(candidate_has_explicit_v2_fields),
        "candidate_has_raw_live_fields": bool(candidate_has_raw_live_fields),
        "required_feature_dim": int(required_feature_dim),
    }


def _select_forced_actions(
    *,
    candidates: list[dict[str, Any]],
    heuristic_default_action_id: str,
    actor_on_selected_action_id: str,
    include_heuristic_default: bool,
    include_actor_on_selected: bool,
    top_k_per_set: int,
    top_rank_scan_limit: int,
) -> list[str]:
    ordered_by_rank = sorted(candidates, key=lambda candidate: (_candidate_rank(candidate), candidate.get("action_id", "")))
    ordered = sorted(candidates, key=_candidate_priority_key, reverse=True)
    selected: list[str] = []
    seen_ids: set[str] = set()
    seen_sources: set[str] = set()

    def maybe_add(
        action_id: str,
        *,
        allow_heuristic_default: bool = False,
        bypass_source_diversity: bool = False,
    ) -> None:
        if len(selected) >= int(top_k_per_set):
            return
        if not action_id or action_id in seen_ids:
            return
        if action_id == heuristic_default_action_id and not allow_heuristic_default:
            return
        candidate = next((item for item in ordered if str(item.get("action_id", "")) == action_id), None)
        if candidate is None:
            return
        source_key = _candidate_sources_key(candidate)
        if (
            source_key
            and source_key in seen_sources
            and len(selected) < int(top_k_per_set)
            and not bypass_source_diversity
        ):
            return
        selected.append(action_id)
        seen_ids.add(action_id)
        if source_key:
            seen_sources.add(source_key)

    # Keep a mechanical anchor in every future manifest so the one-step forced
    # diagnostics can distinguish "candidate is bad" from "forcing broke parity".
    if include_heuristic_default:
        maybe_add(
            str(heuristic_default_action_id),
            allow_heuristic_default=True,
            bypass_source_diversity=True,
        )

    scan_limit = max(1, int(top_rank_scan_limit))
    priority_scan = ordered[:scan_limit]
    pair_groups: dict[str, list[dict[str, Any]]] = {}
    for candidate in priority_scan:
        pair_id = _candidate_f9_pair_id(candidate)
        if pair_id:
            pair_groups.setdefault(pair_id, []).append(candidate)
    complete_pairs = [
        rows
        for _pair_id, rows in sorted(pair_groups.items())
        if len({str(row.get("action_id", "")) for row in rows}) >= 2
    ]
    if complete_pairs:
        # The detector only defines an oracle-sampling stratum.  Prefer one
        # complete pair after the heuristic anchor, but never change candidate
        # membership or candidate_set_hash.
        role_priority = {
            "higher_proxy_risk_member": 0,
            "lower_proxy_risk_member": 1,
        }
        for candidate in sorted(
            complete_pairs[0],
            key=lambda row: (
                role_priority.get(_candidate_f9_pair_role(row), 2),
                str(row.get("action_id", "")),
            ),
        ):
            maybe_add(str(candidate.get("action_id", "")), bypass_source_diversity=True)
            if len(selected) >= int(top_k_per_set):
                break

    if include_actor_on_selected:
        maybe_add(str(actor_on_selected_action_id), bypass_source_diversity=True)

    mixed_scan = [candidate for candidate in priority_scan if _candidate_is_mixed(candidate)]
    opportunity_scan = [candidate for candidate in priority_scan if _candidate_is_opportunity(candidate)]
    hard_negative_scan = [candidate for candidate in priority_scan if _candidate_is_hard_negative(candidate)]
    non_conservative_scan = [candidate for candidate in priority_scan if not _candidate_is_pure_conservative(candidate)]

    # Oracle jobs are expensive. After the parity anchor(s), prioritize actions
    # most likely to expose runtime headroom rather than repeating conservative
    # near-default candidates first.
    seeded_buckets = (
        mixed_scan[:1],
        opportunity_scan[:1],
        hard_negative_scan[:1],
        non_conservative_scan[:1],
    )
    for bucket in seeded_buckets:
        for candidate in bucket:
            maybe_add(str(candidate.get("action_id", "")))
            if len(selected) >= int(top_k_per_set):
                break
        if len(selected) >= int(top_k_per_set):
            break

    for candidate in opportunity_scan[1:]:
        maybe_add(str(candidate.get("action_id", "")))
        if len(selected) >= int(top_k_per_set):
            break
    for candidate in mixed_scan[1:]:
        maybe_add(str(candidate.get("action_id", "")))
        if len(selected) >= int(top_k_per_set):
            break
    for candidate in hard_negative_scan[1:]:
        maybe_add(str(candidate.get("action_id", "")))
        if len(selected) >= int(top_k_per_set):
            break
    for candidate in non_conservative_scan[1:]:
        maybe_add(str(candidate.get("action_id", "")))
        if len(selected) >= int(top_k_per_set):
            break

    for candidate in priority_scan:
        maybe_add(str(candidate.get("action_id", "")))
        if len(selected) >= int(top_k_per_set):
            break

    if len(selected) < int(top_k_per_set):
        for candidate in ordered_by_rank:
            maybe_add(str(candidate.get("action_id", "")))
            if len(selected) >= int(top_k_per_set):
                break
    return selected[: int(top_k_per_set)]


def _matched_public_state_replay_binding(
    *,
    top_row: dict[str, Any],
    report: dict[str, Any],
    baseline_path: Path,
    seed: int,
    candidate_set_hash: str,
    decision_update_index: int,
) -> dict[str, Any]:
    """Bind deterministic replay inputs without claiming a simulator snapshot clone."""

    public_state_hash = str(report.get("public_state_hash", "") or "")
    if not public_state_hash:
        raise ValueError("forced replay source report lacks public_state_hash")
    public_manifest_text = str(top_row.get("public_manifest", "") or "")
    public_manifest_sha256 = str(top_row.get("public_manifest_hash_sha256", "") or "")
    public_manifest_path = _resolve(public_manifest_text) if public_manifest_text else None
    if public_manifest_path is not None and public_manifest_path.is_file():
        public_manifest_sha256 = _sha256_file(public_manifest_path)
    configuration_payload = {
        "change_id": str(top_row.get("change_id", "") or ""),
        "public_manifest": public_manifest_text,
        "public_manifest_sha256": public_manifest_sha256,
        "descriptor_pool_hash": str(
            report.get("descriptor_pool_hash", top_row.get("descriptor_pool_hash", "")) or ""
        ),
        "target_count": _safe_int(top_row.get("target_count", 0), 0),
        "agent_count": _safe_int(top_row.get("agent_count", 0), 0),
        "policy_updates": _safe_int(top_row.get("policy_updates", 0), 0),
        "steps_per_update": _safe_int(top_row.get("steps_per_update", 0), 0),
        "candidate_feature_dim": _report_candidate_feature_dim(report),
        "candidate_feature_names": list(
            report.get(
                "candidate_actor_candidate_feature_names",
                top_row.get("candidate_actor_candidate_feature_names", []),
            )
            or []
        ),
        "runtime_period_updates": _safe_int(
            report.get("t32_candidate_action_runtime_period_updates", 0), 0
        ),
        "runtime_min_age_updates": _safe_int(
            report.get("t32_candidate_action_runtime_min_age_updates", 0), 0
        ),
        "runtime_age_source": str(
            report.get("t32_candidate_action_runtime_age_source", "") or ""
        ),
        "runtime_max_decisions": _safe_int(
            report.get("t32_candidate_action_runtime_max_decisions", 0), 0
        ),
    }
    activation_identity = {
        "seed": int(seed),
        "public_state_hash": public_state_hash,
        "candidate_set_hash": str(candidate_set_hash),
        "decision_update_index": int(decision_update_index),
        "decision_context": str(
            report.get("t32_candidate_action_decision_context", report.get("decision_context", ""))
            or ""
        ),
    }
    action_lineage = {
        "actor_action_hash": str(report.get("actor_action_hash", "") or ""),
        "route_hash": str(report.get("route_hash", "") or ""),
        "executed_route_hash": str(report.get("executed_route_hash", "") or ""),
        "heuristic_default_action_id": str(report.get("heuristic_default_action_id", "") or ""),
    }
    return {
        "protocol": "matched_public_state_replay_forced_candidate_oracle",
        "true_snapshot_clone_implemented": False,
        "seed": int(seed),
        "configuration_sha256": _canonical_sha256(configuration_payload),
        "configuration_hash_payload": configuration_payload,
        "public_state_hash": public_state_hash,
        "candidate_set_hash": str(candidate_set_hash),
        "decision_update_index": int(decision_update_index),
        "activation_hashes": {
            "expected_activation_identity_sha256": _canonical_sha256(activation_identity),
            "baseline_action_lineage_sha256": _canonical_sha256(action_lineage),
        },
        "baseline_gate_decision_sha256": _sha256_file(baseline_path),
        "claim_boundary": (
            "The wrapper replays the same seed/configuration from episode start and gates on the "
            "recorded public state/candidate set/decision activation. It does not restore a cloned "
            "simulator snapshot."
        ),
    }


def build_manifest(args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    actor_off_root = _resolve(args.actor_off_root)
    actor_on_root = _resolve(args.actor_on_root) if str(args.actor_on_root or "").strip() else None
    oracle_failures = _read_oracle_failures(_resolve(args.oracle_report)) if str(args.oracle_report or "").strip() else set()
    excluded_decision_keys = _read_excluded_decision_keys(list(args.exclude_manifest or []))
    allowed_decision_contexts = {
        str(value).strip()
        for value in list(args.decision_context_allow or [])
        if str(value).strip()
    }

    actor_on_by_key: dict[str, dict[str, Any]] = {}
    if actor_on_root is not None:
        for path in _iter_gate_paths(actor_on_root, require_subdir_token="runtime_actor_on"):
            row = _read_json(path)
            for report in list(row.get("candidate_action_decision_reports") or []):
                heuristic_action_id = str(report.get("heuristic_default_action_id", ""))
                normalized_key = _normalized_decision_key(
                    top_row=row,
                    report=report,
                    heuristic_action_id=heuristic_action_id,
                )
                if normalized_key:
                    actor_on_by_key[normalized_key] = {
                        "artifact_path": str(path),
                        "actor_selected_action_id": str(report.get("actor_selected_action_id", "")),
                        "raw_candidate_set_hash": str(report.get("candidate_set_hash", "")),
                    }

    candidate_jobs: list[dict[str, Any]] = []
    skipped_legacy_candidate_contract_count = 0
    skipped_empty_candidate_count = 0
    skipped_missing_replay_binding_count = 0
    for path in _iter_gate_paths(actor_off_root, require_subdir_token="runtime_actor_off"):
        row = _read_json(path)
        seed = int(row.get("seed", row.get("smoke_seed", -1)) or -1)
        for report in list(row.get("candidate_action_decision_reports") or []):
            candidate_set_hash = str(report.get("candidate_set_hash", ""))
            if not candidate_set_hash:
                continue
            heuristic_default_action_id = str(report.get("heuristic_default_action_id", ""))
            decision_context = str(
                report.get("t32_candidate_action_decision_context", report.get("decision_context", "")) or ""
            )
            decision_update_index = _safe_int(
                report.get("t32_candidate_action_decision_policy_update_index", -1),
                -1,
            )
            if allowed_decision_contexts and decision_context not in allowed_decision_contexts:
                continue
            if int(decision_update_index) < int(args.min_decision_update_index):
                continue
            if int(args.max_decision_update_index) >= 0 and int(decision_update_index) > int(args.max_decision_update_index):
                continue
            normalized_key = _normalized_decision_key(
                top_row=row,
                report=report,
                heuristic_action_id=heuristic_default_action_id,
            )
            if normalized_key in excluded_decision_keys:
                continue
            actor_on_info = actor_on_by_key.get(normalized_key, {})
            actor_on_evidence_present = bool(actor_on_info)
            actor_on_selected_action_id = str(actor_on_info.get("actor_selected_action_id", ""))
            actor_on_raw_candidate_set_hash = str(actor_on_info.get("raw_candidate_set_hash", ""))
            actor_on_candidate_set_hash_match = bool(
                actor_on_raw_candidate_set_hash
                and candidate_set_hash
                and actor_on_raw_candidate_set_hash == candidate_set_hash
            )
            if bool(args.require_actor_on_evidence) and not actor_on_evidence_present:
                continue
            if bool(args.require_actor_on_hash_match) and not actor_on_candidate_set_hash_match:
                continue
            if oracle_failures and candidate_set_hash not in oracle_failures:
                continue
            if not oracle_failures and actor_on_selected_action_id == heuristic_default_action_id:
                continue
            if oracle_failures:
                selection_reason = "oracle_failure"
            elif actor_on_evidence_present and actor_on_selected_action_id and actor_on_selected_action_id != heuristic_default_action_id:
                selection_reason = "actor_on_mismatch"
            else:
                selection_reason = "actor_on_missing_paired_hash"
            contract = dict(report.get("candidate_set_contract") or {})
            candidates = list(contract.get("candidate_actions") or [])
            candidate_pool_v2_contract_passed, candidate_pool_v2_contract = _report_meets_candidate_pool_v2_contract(
                report,
                required_feature_dim=int(args.required_candidate_feature_dim),
            )
            if not bool(args.allow_legacy_candidate_contract) and not candidate_pool_v2_contract_passed:
                skipped_legacy_candidate_contract_count += 1
                continue
            if not candidates:
                skipped_empty_candidate_count += 1
                continue
            try:
                replay_binding = _matched_public_state_replay_binding(
                    top_row=row,
                    report=report,
                    baseline_path=path,
                    seed=seed,
                    candidate_set_hash=candidate_set_hash,
                    decision_update_index=decision_update_index,
                )
            except (OSError, ValueError):
                skipped_missing_replay_binding_count += 1
                continue
            forced_action_ids = _select_forced_actions(
                candidates=candidates,
                heuristic_default_action_id=heuristic_default_action_id,
                actor_on_selected_action_id=actor_on_selected_action_id,
                include_heuristic_default=not bool(args.skip_heuristic_default),
                include_actor_on_selected=not bool(args.skip_actor_on_selected),
                top_k_per_set=int(args.top_k_per_set),
                top_rank_scan_limit=int(args.top_rank_scan_limit),
            )
            if not forced_action_ids:
                continue
            ranked_candidates = sorted(candidates, key=_candidate_rank)
            ordered_preview = ranked_candidates[: int(args.preview_count)]
            priority_ordered_candidates = sorted(candidates, key=_candidate_priority_key, reverse=True)
            priority_window = priority_ordered_candidates[: max(int(args.preview_count), int(args.top_rank_scan_limit))]
            best_hard_negative_rank = _best_candidate_rank(
                priority_window,
                predicate=_candidate_is_hard_negative,
            )
            best_opportunity_rank = _best_candidate_rank(
                priority_window,
                predicate=_candidate_is_opportunity,
            )
            best_mixed_rank = _best_candidate_rank(
                priority_window,
                predicate=_candidate_is_mixed,
            )
            best_hard_negative_position = _best_candidate_position(
                priority_window,
                predicate=_candidate_is_hard_negative,
            )
            best_opportunity_position = _best_candidate_position(
                priority_window,
                predicate=_candidate_is_opportunity,
            )
            best_mixed_position = _best_candidate_position(
                priority_window,
                predicate=_candidate_is_mixed,
            )
            mixed_count = sum(1 for candidate in candidates if _candidate_is_mixed(candidate))
            hard_negative_count = sum(1 for candidate in candidates if _candidate_is_hard_negative(candidate))
            opportunity_count = sum(1 for candidate in candidates if _candidate_is_opportunity(candidate))
            max_hard_negative_pressure = max(
                (_candidate_hard_negative_pressure(candidate) for candidate in candidates if _candidate_is_hard_negative(candidate)),
                default=0.0,
            )
            f9_records = _f9_annotation_records(candidates)
            f9_pair_records = [item for item in f9_records if bool(item.get("pair_candidate"))]
            f9_pair_ids = sorted(
                {str(item.get("pair_id")) for item in f9_pair_records if item.get("pair_id")}
            )
            f9_selected_action_ids = [
                action_id
                for action_id in forced_action_ids
                if any(str(item.get("action_id")) == action_id for item in f9_pair_records)
            ]
            pair_action_ids: dict[str, set[str]] = {}
            for item in f9_pair_records:
                pair_id = str(item.get("pair_id") or "")
                if pair_id:
                    pair_action_ids.setdefault(pair_id, set()).add(str(item.get("action_id") or ""))
            complete_pair_ids = sorted(
                pair_id for pair_id, action_ids in pair_action_ids.items() if len(action_ids) >= 2
            )
            selected_complete_pair_ids = sorted(
                pair_id
                for pair_id in complete_pair_ids
                if pair_action_ids[pair_id].issubset(set(f9_selected_action_ids))
            )
            candidate_jobs.append(
                {
                    "schema": "md_qd_swarm_t32_forced_candidate_rollout_job_v1",
                    "seed": int(seed),
                    "baseline_gate_decision": str(path),
                    "candidate_set_hash": candidate_set_hash,
                    "normalized_decision_key": normalized_key,
                    "decision_update_index": int(decision_update_index),
                    "decision_context": decision_context,
                    "heuristic_default_action_id": heuristic_default_action_id,
                    "actor_on_evidence_present": bool(actor_on_evidence_present),
                    "actor_on_artifact_path": str(actor_on_info.get("artifact_path", "")),
                    "actor_on_raw_candidate_set_hash": actor_on_raw_candidate_set_hash,
                    "actor_on_candidate_set_hash_match": bool(actor_on_candidate_set_hash_match),
                    "actor_on_selected_action_id": actor_on_selected_action_id,
                    "selection_reason": selection_reason,
                    "forced_candidate_action_ids": forced_action_ids,
                    "oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
                    "true_snapshot_clone_implemented": False,
                    "matched_public_state_replay_binding": replay_binding,
                    "contract_candidate_count": int(len(candidates)),
                    "candidate_pool_v2_contract_passed": bool(candidate_pool_v2_contract_passed),
                    "candidate_pool_v2_contract": candidate_pool_v2_contract,
                    "source_ranked_preview": [
                        {
                            "action_id": str(candidate.get("action_id", "")),
                            "candidate_rank": int(_candidate_rank(candidate)),
                            "candidate_sources": list(candidate.get("candidate_sources") or []),
                            "heuristic_score": float(candidate.get("heuristic_score", 0.0) or 0.0),
                            "heuristic_default_score_gap": float(
                                candidate.get("heuristic_default_score_gap", 0.0) or 0.0
                            ),
                            "candidate_mixed_opportunity_conservative": bool(_candidate_is_mixed(candidate)),
                            "rl_opportunity_candidate": bool(_candidate_is_opportunity(candidate)),
                            "hard_negative_candidate": bool(_candidate_is_hard_negative(candidate)),
                            "hard_negative_pressure": float(_candidate_hard_negative_pressure(candidate)),
                            "f9_ambiguity_pair_candidate": bool(_candidate_is_f9_pair(candidate)),
                            "f9_ambiguity_pair_id": _candidate_f9_pair_id(candidate) or None,
                            "f9_ambiguity_pair_role": _candidate_f9_pair_role(candidate),
                            "f9_ambiguity_pair_peer_action_id": (
                                _candidate_f9_peer_action_id(candidate) or None
                            ),
                        }
                        for candidate in ordered_preview
                    ],
                    "priority_best_mixed_rank": int(best_mixed_rank),
                    "priority_best_hard_negative_rank": int(best_hard_negative_rank),
                    "priority_best_opportunity_rank": int(best_opportunity_rank),
                    "priority_best_mixed_position": int(best_mixed_position),
                    "priority_best_hard_negative_position": int(best_hard_negative_position),
                    "priority_best_opportunity_position": int(best_opportunity_position),
                    "priority_mixed_count": int(mixed_count),
                    "priority_hard_negative_count": int(hard_negative_count),
                    "priority_opportunity_count": int(opportunity_count),
                    "priority_max_hard_negative_pressure": float(max_hard_negative_pressure),
                    "f9_oracle_sampling_stratum": {
                        "role": "post_build_public_state_annotation_only",
                        "detector_version": F9_PUBLIC_STATE_DETECTOR_VERSION,
                        "legacy_artifact_versions_accepted": sorted(F9_LEGACY_ARTIFACT_VERSIONS),
                        "candidate_membership_changed": False,
                        "actor_feature_included": False,
                        "annotation_sha256": _canonical_sha256(f9_records),
                        "annotation_record_count": len(f9_records),
                        "pair_candidate_count": len(f9_pair_records),
                        "pair_ids": f9_pair_ids,
                        "complete_pair_ids": complete_pair_ids,
                        "forced_pair_action_ids": f9_selected_action_ids,
                        "forced_complete_pair_ids": selected_complete_pair_ids,
                        "target_coordinates_used": any(
                            bool(item.get("target_coordinates_used")) for item in f9_records
                        ),
                    },
                    "claim_boundary": [
                        "This job manifest proposes forced-candidate data collection only.",
                        "It does not claim the listed forced actions are good until live closed-loop labels are collected.",
                        "F9 only prioritizes an annotated pair sampling stratum; it does not add candidates, change Actor features, or change candidate_set_hash.",
                        "This is matched public-state replay from episode start, not a cloned simulator-state snapshot.",
                    ],
                    "_selection_reason_priority": int(_selection_reason_priority(selection_reason)),
                    "_f9_complete_pair_available": int(bool(complete_pair_ids)),
                    "_f9_pair_candidate_count": int(len(f9_pair_records)),
                    "_mixed_in_preview": int(best_mixed_rank < 10**9),
                    "_hard_negative_in_preview": int(best_hard_negative_rank < 10**9),
                    "_opportunity_in_preview": int(best_opportunity_rank < 10**9),
                    "_best_mixed_rank": int(best_mixed_rank),
                    "_best_hard_negative_rank": int(best_hard_negative_rank),
                    "_best_opportunity_rank": int(best_opportunity_rank),
                    "_best_mixed_position": int(best_mixed_position),
                    "_best_hard_negative_position": int(best_hard_negative_position),
                    "_best_opportunity_position": int(best_opportunity_position),
                    "_mixed_count": int(mixed_count),
                    "_hard_negative_count": int(hard_negative_count),
                    "_opportunity_count": int(opportunity_count),
                    "_max_hard_negative_pressure": float(max_hard_negative_pressure),
                }
            )

    candidate_jobs.sort(key=_job_priority_key, reverse=True)
    jobs: list[dict[str, Any]] = []
    per_seed_counts: dict[int, int] = {}
    for job in candidate_jobs:
        seed = int(job.get("seed", -1))
        current_seed_count = int(per_seed_counts.get(seed, 0))
        if int(args.max_jobs_per_seed) > 0 and current_seed_count >= int(args.max_jobs_per_seed):
            continue
        jobs.append({key: value for key, value in job.items() if not str(key).startswith("_")})
        per_seed_counts[seed] = current_seed_count + 1
        if int(args.max_jobs) > 0 and len(jobs) >= int(args.max_jobs):
            break

    return jobs, {
        "required_candidate_feature_dim": int(args.required_candidate_feature_dim),
        "allow_legacy_candidate_contract": bool(args.allow_legacy_candidate_contract),
        "skipped_legacy_candidate_contract_count": int(skipped_legacy_candidate_contract_count),
        "skipped_empty_candidate_count": int(skipped_empty_candidate_count),
        "skipped_missing_replay_binding_count": int(skipped_missing_replay_binding_count),
        "oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
        "true_snapshot_clone_implemented": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-off-root", required=True)
    parser.add_argument("--actor-on-root", default="")
    parser.add_argument("--oracle-report", default="")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k-per-set", type=int, default=4)
    parser.add_argument("--top-rank-scan-limit", type=int, default=16)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--skip-heuristic-default", action="store_true")
    parser.add_argument("--skip-actor-on-selected", action="store_true")
    parser.add_argument("--require-actor-on-evidence", action="store_true")
    parser.add_argument("--require-actor-on-hash-match", action="store_true")
    parser.add_argument("--exclude-manifest", action="append", default=[])
    parser.add_argument("--max-jobs", type=int, default=0)
    parser.add_argument("--max-jobs-per-seed", type=int, default=0)
    parser.add_argument(
        "--decision-context-allow",
        action="append",
        default=[],
        help="Repeatable allowlist, e.g. --decision-context-allow runtime_retask . Empty means no filter.",
    )
    parser.add_argument(
        "--min-decision-update-index",
        type=int,
        default=-1,
        help="Keep only decisions with update_index >= this value. Use 1 to exclude initial route-start (-1).",
    )
    parser.add_argument(
        "--max-decision-update-index",
        type=int,
        default=-1,
        help="Keep only decisions with update_index <= this value. Use -1 for no upper bound.",
    )
    parser.add_argument("--required-candidate-feature-dim", type=int, default=106)
    parser.add_argument(
        "--allow-legacy-candidate-contract",
        action="store_true",
        help=(
            "Debug only. Allow old candidate roots that do not satisfy the Phase03 fixed_strong_default + "
            "myopic-confusable candidate-pool v2 contract."
        ),
    )
    args = parser.parse_args()

    jobs, summary = build_manifest(args)
    output_path = _resolve(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_t32_forced_candidate_rollout_job_manifest_v1",
        "oracle_protocol": "matched_public_state_replay_forced_candidate_oracle",
        "true_snapshot_clone_implemented": False,
        "job_count": int(len(jobs)),
        "candidate_pool_contract_summary": summary,
        "filters": {
            "decision_context_allow": [str(value) for value in list(args.decision_context_allow or []) if str(value).strip()],
            "min_decision_update_index": int(args.min_decision_update_index),
            "max_decision_update_index": int(args.max_decision_update_index),
        },
        "jobs": jobs,
        "claim_boundary": [
            "Jobs replay the same seed and bound configuration from episode start and match the recorded public-state activation.",
            "No simulator-state snapshot restore is implemented; this artifact must not be described as cloned-state oracle evidence.",
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "job_count": payload["job_count"],
                "output": str(output_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
