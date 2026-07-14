"""Train a desc_prime-conditioned high-level policy over T32 candidates.

By default this is C1 / L1 warm-start for the rewritten Phase03 contract.  With
--closed-loop-return-labels-jsonl it becomes L2 return-supervised ranking over
forced candidates.  With --training-mode offline_critic_diagnostic it becomes
an explicitly non-C4 offline critic diagnostic over closed-loop candidate
returns.

Only the offline_critic_diagnostic mode contains a critic / Q target /
advantage update, and it remains offline candidate-level diagnostics rather
than paper-grade live online success evidence.

The model does not output free-space coordinates and does not directly plan
paths.  It scores actions from a logged candidate pool; actor-off can use the
same pool with the heuristic default action.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from build_t32_c3_training_evidence_manifest import (  # noqa: E402
    SCHEMA as C3_TRAINING_EVIDENCE_SCHEMA,
    _validate_manifest as _validate_c3_training_evidence_manifest,
)
from build_t32_candidate_action_dataset import ACTION_TYPES, SOURCES  # noqa: E402
from train_t32_descriptor_cell_ranker import _resolve, _write_json  # noqa: E402


DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_descriptor_candidate_actor_20260708"
SHUFFLE_PERM = [2, 0, 1, 4, 3, 7, 5, 6]


@dataclass(frozen=True)
class CandidateActorConfig:
    desc_dim: int = 8
    candidate_feature_dim: int = 106
    hidden_dim: int = 384
    use_pool_context: bool = False


@dataclass(frozen=True)
class ActorCriticLossConfig:
    q_temperature: float = 0.20
    value_loss_weight: float = 1.0
    q_loss_weight: float = 1.0
    actor_loss_weight: float = 1.0
    heuristic_prior_kl_weight: float = 0.10
    entropy_bonus_weight: float = 0.005


class T32DescriptorCandidateActor(nn.Module):
    def __init__(self, config: CandidateActorConfig) -> None:
        super().__init__()
        self.config = config
        hidden = int(config.hidden_dim)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(int(config.candidate_feature_dim), hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.desc_film = nn.Sequential(
            nn.Linear(int(config.desc_dim), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
        )
        score_input_dim = hidden * 3 if bool(config.use_pool_context) else hidden
        self.score_head = nn.Sequential(
            nn.Linear(score_input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, desc: torch.Tensor, candidate_features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.candidate_encoder(candidate_features)
        gamma_beta = self.desc_film(desc)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)
        if bool(self.config.use_pool_context):
            mask_f = mask.bool().unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp_min(1).to(dtype=h.dtype)
            h_mean = (h.masked_fill(~mask_f, 0.0).sum(dim=1) / denom).unsqueeze(1)
            h_max = h.masked_fill(~mask_f, -1.0e9).amax(dim=1).unsqueeze(1)
            h = torch.cat([h, h_mean.expand_as(h), h_max.expand_as(h)], dim=-1)
        logits = self.score_head(h).squeeze(-1)
        return logits.masked_fill(~mask.bool(), -1.0e9)

    def contract(
        self,
        *,
        feature_names: list[str],
        training_stage: str = "C1_heuristic_warm_start",
        closed_loop_return_dataset_used: bool = False,
        critic_present: bool = False,
        advantage_or_q_target_present: bool = False,
        true_rl_actor_critic: bool = False,
        offline_critic_diagnostic: bool = False,
    ) -> dict[str, Any]:
        if bool(true_rl_actor_critic):
            raise ValueError("C4 live actor-critic is not implemented by this offline training module")
        if bool(offline_critic_diagnostic):
            allowed_final_use = "offline_critic_diagnostic_pending_live_c4_implementation"
            allowed_claim = "offline_critic_diagnostic_only"
        elif bool(closed_loop_return_dataset_used):
            allowed_final_use = "return_supervised_candidate_selector_pending_actor_critic"
            allowed_claim = "return_supervised_high_level_policy_only"
        else:
            allowed_final_use = "candidate_action_selector_warm_start_pending_live_validation"
            allowed_claim = "warm_start_candidate_selector_only"
        return {
            "schema": "md_qd_swarm_t32_descriptor_candidate_actor_v1",
            "config": asdict(self.config),
            "training_stage": str(training_stage),
            "desc_prime_enters_policy": True,
            "policy_output": "candidate_action_logits",
            "selects_from_same_candidate_pool_as_actor_off": True,
            "hidden_target_coordinates_at_inference": False,
            "free_space_coordinate_output": False,
            "closed_loop_return_dataset_used": bool(closed_loop_return_dataset_used),
            "true_rl_actor_critic": False,
            "offline_critic_diagnostic": bool(offline_critic_diagnostic),
            "critic_present": bool(critic_present),
            "advantage_or_q_target_present": bool(advantage_or_q_target_present),
            "final_phase03_live_contract": False,
            "allowed_final_use": allowed_final_use,
            "allowed_claim": allowed_claim,
            "blocked_claims": [
                "true_RL_actor_critic",
                "C4_live_actor_critic",
                "online_RL_main_contribution",
                "online_QD_archive_emitter",
                "paper_grade_actor_on_success",
            ],
            "requires_closed_loop_actor_critic_before_rl_claim": True,
            "requires_qd_archive_emitter_before_qd_claim": True,
            "action_types": ACTION_TYPES,
            "candidate_sources": SOURCES,
            "candidate_feature_names": feature_names,
        }


class T32DescriptorCandidateCritic(nn.Module):
    def __init__(self, config: CandidateActorConfig) -> None:
        super().__init__()
        self.config = config
        hidden = int(config.hidden_dim)
        self.candidate_encoder = nn.Sequential(
            nn.Linear(int(config.candidate_feature_dim), hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.desc_film = nn.Sequential(
            nn.Linear(int(config.desc_dim), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden * 2),
        )
        score_input_dim = hidden * 3 if bool(config.use_pool_context) else hidden
        value_input_dim = hidden * 2
        self.q_head = nn.Sequential(
            nn.Linear(score_input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(value_input_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        desc: torch.Tensor,
        candidate_features: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.candidate_encoder(candidate_features)
        gamma_beta = self.desc_film(desc)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)
        mask_f = mask.bool().unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp_min(1).to(dtype=h.dtype)
        h_mean = (h.masked_fill(~mask_f, 0.0).sum(dim=1) / denom)
        h_max = h.masked_fill(~mask_f, -1.0e9).amax(dim=1)
        q_input = h
        if bool(self.config.use_pool_context):
            q_input = torch.cat([h, h_mean.unsqueeze(1).expand_as(h), h_max.unsqueeze(1).expand_as(h)], dim=-1)
        q_values = self.q_head(q_input).squeeze(-1).masked_fill(~mask.bool(), 0.0)
        state_value = self.value_head(torch.cat([h_mean, h_max], dim=-1)).squeeze(-1)
        return q_values, state_value


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_init_checkpoint(
    *,
    model: T32DescriptorCandidateActor,
    checkpoint_path: Path,
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    contract = dict(payload.get("contract") or {})
    config = dict(contract.get("config") or {})
    checkpoint_feature_dim = int(config.get("candidate_feature_dim", -1) or -1)
    checkpoint_desc_dim = int(config.get("desc_dim", -1) or -1)
    checkpoint_hidden_dim = int(config.get("hidden_dim", -1) or -1)
    checkpoint_use_pool_context = bool(config.get("use_pool_context", False))
    expected_config = model.config
    mismatches: list[str] = []
    if checkpoint_feature_dim != int(expected_config.candidate_feature_dim):
        mismatches.append(
            f"candidate_feature_dim={checkpoint_feature_dim} expected {int(expected_config.candidate_feature_dim)}"
        )
    if checkpoint_desc_dim != int(expected_config.desc_dim):
        mismatches.append(f"desc_dim={checkpoint_desc_dim} expected {int(expected_config.desc_dim)}")
    if checkpoint_hidden_dim != int(expected_config.hidden_dim):
        mismatches.append(f"hidden_dim={checkpoint_hidden_dim} expected {int(expected_config.hidden_dim)}")
    if checkpoint_use_pool_context != bool(expected_config.use_pool_context):
        mismatches.append(
            f"use_pool_context={checkpoint_use_pool_context} expected {bool(expected_config.use_pool_context)}"
        )
    if mismatches:
        raise ValueError(
            "Init checkpoint contract mismatch: "
            + "; ".join(mismatches)
            + f". checkpoint={checkpoint_path}"
        )
    state_dict = payload.get("model_state_dict")
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError(f"Init checkpoint has no model_state_dict: {checkpoint_path}")
    model.load_state_dict(state_dict, strict=True)
    return {
        "checkpoint_path": _rel(checkpoint_path),
        "checkpoint_training_stage": contract.get("training_stage"),
        "checkpoint_allowed_claim": contract.get("allowed_claim"),
        "checkpoint_feature_dim": int(checkpoint_feature_dim),
        "checkpoint_hidden_dim": int(checkpoint_hidden_dim),
        "checkpoint_use_pool_context": bool(checkpoint_use_pool_context),
    }


def _read_decisions(path: Path, *, max_decisions: int, seed: int, shuffle: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            if bool(row.get("policy_may_load_this_sample")) or bool(row.get("planner_may_load_this_sample")):
                raise ValueError(f"Decision row is incorrectly policy/planner-loadable at {line_no}")
            if not bool(row.get("hidden_target_coordinates_redacted")):
                raise ValueError(f"Decision row leaks hidden target coordinates at {line_no}")
            candidates = row.get("candidate_actions")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"Decision row has no candidate actions at {line_no}")
            label = int(row.get("label_action_index", -1))
            heuristic = int(row.get("heuristic_default_action_index", -1))
            if not (0 <= label < len(candidates)) or not (0 <= heuristic < len(candidates)):
                raise ValueError(f"Decision row has invalid label/default index at {line_no}")
            rows.append(row)
    rng = random.Random(int(seed))
    if shuffle:
        rng.shuffle(rows)
    if int(max_decisions) > 0:
        rows = rows[: int(max_decisions)]
    return rows


def _read_closed_loop_return_labels(
    path: Path,
    *,
    allow_diagnostic_closed_loop_labels: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return {}
    if text.startswith("["):
        payload = json.loads(text)
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in closed-loop label file: {path}")
        raw_rows = payload
    else:
        raw_rows = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            raw_rows.append(row)
    def legacy_forced_hash_gate_disabled(label_row: dict[str, Any]) -> bool:
        for key in ("artifact_path", "baseline_artifact_path"):
            value = str(label_row.get(key, "") or "")
            if not value:
                continue
            artifact_path = Path(value)
            for parent in [artifact_path.parent, *artifact_path.parents]:
                config_path = parent / "forced_rollout_config.json"
                if not config_path.exists():
                    continue
                try:
                    payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
                except (OSError, json.JSONDecodeError):
                    continue
                if bool(payload.get("disable_forced_candidate_set_hash_gate", False)):
                    return True
        return False

    labels: dict[tuple[str, str], dict[str, Any]] = {}
    diagnostic_count = 0
    for row in raw_rows:
        candidate_set_hash = str(row.get("candidate_set_hash", ""))
        action_id = str(row.get("candidate_action_id", row.get("action_id", "")))
        if not candidate_set_hash or not action_id:
            continue
        if bool(row.get("hidden_leakage", False)):
            continue
        training_eligible = bool(row.get("closed_loop_label_training_eligible", True))
        join_status = str(row.get("closed_loop_label_join_contract_status", "") or "")
        diagnostic = (not training_eligible) or join_status.startswith("diagnostic") or (
            "|diagnostic" in join_status
        ) or legacy_forced_hash_gate_disabled(row)
        if diagnostic:
            diagnostic_count += 1
            if not bool(allow_diagnostic_closed_loop_labels):
                raise ValueError(
                    "Refusing diagnostic closed-loop labels for training. "
                    f"First diagnostic label: action_id={action_id}, candidate_set_hash={candidate_set_hash}, "
                    f"join_status={join_status!r}. Rebuild strict same-candidate-set forced labels, or pass "
                    "--allow-diagnostic-closed-loop-labels only for debugging."
                )
        labels[(candidate_set_hash, action_id)] = dict(row)
    if diagnostic_count and not bool(allow_diagnostic_closed_loop_labels):
        raise ValueError(f"Refusing {diagnostic_count} diagnostic closed-loop labels for training.")
    return labels


def _attach_closed_loop_return_labels(
    rows: list[dict[str, Any]],
    labels: dict[tuple[str, str], dict[str, Any]],
    *,
    min_labels_per_decision: int,
    require_heuristic_default_label: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter each candidate set to forced candidates with closed-loop labels."""

    filtered_rows: list[dict[str, Any]] = []
    dropped_missing_default = 0
    dropped_too_few = 0
    label_counts: list[int] = []
    for row in rows:
        candidate_set_hash = str(row.get("candidate_set_hash", ""))
        candidates = list(row.get("candidate_actions") or [])
        heuristic_action_id = ""
        heuristic_index = int(row.get("heuristic_default_action_index", -1))
        if 0 <= heuristic_index < len(candidates):
            heuristic_action_id = str(candidates[heuristic_index].get("action_id", ""))
        labeled_candidates: list[dict[str, Any]] = []
        heuristic_filtered_index = -1
        for candidate in candidates:
            action_id = str(candidate.get("action_id", ""))
            label = labels.get((candidate_set_hash, action_id))
            if label is None:
                continue
            enriched = dict(candidate)
            enriched["closed_loop_return_score"] = float(label.get("score", 0.0))
            enriched["closed_loop_label_level"] = str(label.get("label_level", "L2_topk_closed_loop"))
            enriched["closed_loop_route_executed"] = bool(label.get("route_executed", False))
            enriched["closed_loop_safety_fail"] = bool(label.get("safety_fail", False))
            enriched["closed_loop_hidden_leakage"] = bool(label.get("hidden_leakage", False))
            enriched["closed_loop_delta_confirmed_by_budget"] = dict(label.get("delta_confirmed_by_budget", {}))
            if action_id == heuristic_action_id:
                heuristic_filtered_index = len(labeled_candidates)
            labeled_candidates.append(enriched)
        if require_heuristic_default_label and heuristic_filtered_index < 0:
            dropped_missing_default += 1
            continue
        if len(labeled_candidates) < int(min_labels_per_decision):
            dropped_too_few += 1
            continue
        label_index, label_candidate = max(
            enumerate(labeled_candidates),
            key=lambda item: (float(item[1].get("closed_loop_return_score", 0.0)), -int(item[0])),
        )
        if heuristic_filtered_index < 0:
            heuristic_filtered_index = 0
        updated = dict(row)
        updated["candidate_actions"] = labeled_candidates
        updated["candidate_action_count"] = int(len(labeled_candidates))
        updated["candidate_action_sources"] = sorted(
            {
                str(source)
                for candidate in labeled_candidates
                for source in candidate.get("candidate_sources", [])
            }
        )
        updated["label_action_index"] = int(label_index)
        updated["label_action_id"] = str(label_candidate.get("action_id", ""))
        updated["heuristic_default_action_index"] = int(heuristic_filtered_index)
        updated["closed_loop_return_labels_used"] = True
        updated["closed_loop_return_label_count"] = int(len(labeled_candidates))
        updated["policy_may_load_this_sample"] = False
        updated["planner_may_load_this_sample"] = False
        label_counts.append(len(labeled_candidates))
        filtered_rows.append(updated)
    summary = {
        "input_decision_count": int(len(rows)),
        "output_decision_count": int(len(filtered_rows)),
        "closed_loop_label_key_count": int(len(labels)),
        "dropped_missing_heuristic_default_label": int(dropped_missing_default),
        "dropped_too_few_closed_loop_labels": int(dropped_too_few),
        "min_labels_per_decision": int(min_labels_per_decision),
        "label_count_min": int(min(label_counts) if label_counts else 0),
        "label_count_max": int(max(label_counts) if label_counts else 0),
    }
    return filtered_rows, summary


def _split_by_manifest(
    rows: list[dict[str, Any]],
    *,
    validation_fraction: float,
    seed: int,
    allow_debug_overlap: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_manifest: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_manifest[str(row["public_manifest"])].append(row)
    manifests = sorted(by_manifest)
    if len(manifests) < 2 and not bool(allow_debug_overlap):
        raise ValueError(
            "Train/validation group split requires at least two distinct public manifests. "
            "The historical fallback copied train rows into validation and produced a false-safe gate. "
            "Use --allow-debug-train-validation-overlap only for a non-scientific plumbing smoke."
        )
    rng = random.Random(int(seed))
    rng.shuffle(manifests)
    val_count = max(1, int(round(len(manifests) * float(validation_fraction)))) if len(manifests) > 1 else 0
    val_manifests = set(manifests[:val_count])
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for manifest, manifest_rows in by_manifest.items():
        if manifest in val_manifests:
            val_rows.extend(manifest_rows)
        else:
            train_rows.extend(manifest_rows)
    if not train_rows and val_rows:
        train_rows, val_rows = val_rows, []
    if not val_rows:
        if not bool(allow_debug_overlap):
            raise ValueError("Grouped validation split is empty; refusing train/validation overlap")
        val_rows = list(train_rows[: max(1, min(len(train_rows), 256))])
    return train_rows, val_rows


def _load_c3_training_evidence(
    path: Path,
    *,
    decision_path: Path,
    label_path: Path,
) -> dict[str, Any]:
    """Validate the C3 input contract before any rows are loaded into training."""

    errors = _validate_c3_training_evidence_manifest(path)
    if errors:
        raise ValueError("C3 training evidence manifest rejected: " + "; ".join(errors))
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if str(payload.get("schema", "")) != C3_TRAINING_EVIDENCE_SCHEMA:
        raise ValueError("C3 training evidence manifest schema changed after validation")
    decisions = dict(payload.get("candidate_action_decisions") or {})
    labels = dict(payload.get("closed_loop_labels") or {})
    bound_decision_path = _resolve(str(decisions.get("path", "")))
    bound_label_path = _resolve(str(labels.get("path", "")))
    if bound_decision_path != decision_path.resolve():
        raise ValueError("C3 evidence manifest is bound to a different CandidateActionDecisionsJsonl")
    if bound_label_path != label_path.resolve():
        raise ValueError("C3 evidence manifest is bound to a different ClosedLoopLabelsJsonl")
    return payload


def _split_by_c3_training_evidence(
    rows: list[dict[str, Any]],
    *,
    evidence: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Use the frozen episode-group split rather than a row/manifest heuristic."""

    split = dict(evidence.get("split") or {})
    assignments = list(split.get("candidate_set_assignments") or [])
    assignment_by_hash: dict[str, str] = {}
    for assignment in assignments:
        candidate_set_hash = str(assignment.get("candidate_set_hash", ""))
        partition = str(assignment.get("partition", ""))
        if not candidate_set_hash or partition not in {"train_fit", "inner_dev"}:
            raise ValueError("C3 evidence manifest contains an invalid candidate-set assignment")
        if candidate_set_hash in assignment_by_hash:
            raise ValueError("C3 evidence manifest assigns a candidate set more than once")
        assignment_by_hash[candidate_set_hash] = partition
    actual_hashes = [str(row.get("candidate_set_hash", "")) for row in rows]
    if len(actual_hashes) != len(set(actual_hashes)):
        raise ValueError("C3 training rows contain duplicate candidate_set_hash values after label attachment")
    if set(actual_hashes) != set(assignment_by_hash):
        missing = sorted(set(assignment_by_hash).difference(actual_hashes))
        unexpected = sorted(set(actual_hashes).difference(assignment_by_hash))
        raise ValueError(
            "C3 evidence/input candidate-set mismatch; "
            f"missing={len(missing)} unexpected={len(unexpected)}"
        )
    train_rows = [row for row in rows if assignment_by_hash[str(row["candidate_set_hash"])] == "train_fit"]
    inner_dev_rows = [row for row in rows if assignment_by_hash[str(row["candidate_set_hash"])] == "inner_dev"]
    if not train_rows or not inner_dev_rows:
        raise ValueError("C3 evidence split leaves train-fit or inner-dev empty")
    report = {
        "schema": "md_qd_swarm_t32_c3_grouped_split_consumption_v1",
        "grouping_rule": split.get("grouping_rule"),
        "assignment_sha256": split.get("assignment_sha256"),
        "train_fit_decision_count": len(train_rows),
        "inner_dev_decision_count": len(inner_dev_rows),
        "validation64_used": False,
        "blind128_used": False,
    }
    return train_rows, inner_dev_rows, report


def _assert_no_forbidden_split_inputs(
    rows: list[dict[str, Any]],
    *,
    input_path: Path,
    allow_validation_split_input: bool,
    allow_blind_split_input: bool,
) -> None:
    """Prevent validation/blind manifests from being used as training samples."""

    haystacks = [str(input_path).lower()]
    split_keys = (
        "split",
        "dataset_split",
        "target_split",
        "manifest_split",
        "public_manifest",
        "public_manifest_path",
        "manifest",
    )
    for row in rows:
        for key in split_keys:
            if key in row:
                haystacks.append(str(row.get(key, "")).lower())
    validation_hit = any("validation64" in value or "validation" in value for value in haystacks)
    blind_hit = any("blind128" in value or "blind64" in value or "blind" in value for value in haystacks)
    if validation_hit and not bool(allow_validation_split_input):
        raise ValueError(
            "Refusing to train on validation split inputs. Use train256 for training; "
            "validation64 is a gate only."
        )
    if blind_hit and not bool(allow_blind_split_input):
        raise ValueError(
            "Refusing to train on blind split inputs. blind64/blind128 are final frozen tests only."
        )


def _distribution_shift_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize whether closed-loop labels cover enough runtime states."""

    candidate_set_hashes = {str(row.get("candidate_set_hash", "")) for row in rows if row.get("candidate_set_hash")}
    manifests = {str(row.get("public_manifest", "")) for row in rows if row.get("public_manifest")}
    update_indices = {
        int(row.get("decision_update_index", row.get("update_index", -1)))
        for row in rows
        if int(row.get("decision_update_index", row.get("update_index", -1))) >= 0
    }
    decision_contexts = {str(row.get("decision_context", "")) for row in rows if row.get("decision_context")}
    source_counts: dict[str, int] = defaultdict(int)
    action_type_counts: dict[str, int] = defaultdict(int)
    route_age_values: list[float] = []
    coverage_debt_values: list[float] = []
    for row in rows:
        for candidate in row.get("candidate_actions", []) or []:
            action_type_counts[str(candidate.get("action_type", ""))] += 1
            for source in candidate.get("candidate_sources", []) or []:
                source_counts[str(source)] += 1
            metadata = candidate.get("metadata", {}) if isinstance(candidate.get("metadata", {}), dict) else {}
            for key in ("route_age", "route_age_updates", "current_route_age"):
                if key in candidate:
                    route_age_values.append(float(candidate[key]))
                elif key in metadata:
                    route_age_values.append(float(metadata[key]))
            for key in ("coverage_debt", "frontier_debt", "semantic_volume_debt"):
                if key in candidate:
                    coverage_debt_values.append(float(candidate[key]))
                elif key in metadata:
                    coverage_debt_values.append(float(metadata[key]))

    def _span(values: list[float]) -> dict[str, float | int]:
        if not values:
            return {"count": 0, "min": 0.0, "max": 0.0}
        return {"count": len(values), "min": float(min(values)), "max": float(max(values))}

    return {
        "schema": "md_qd_swarm_t32_training_distribution_coverage_v1",
        "decision_count": int(len(rows)),
        "candidate_set_count": int(len(candidate_set_hashes)),
        "manifest_count": int(len(manifests)),
        "runtime_update_index_count": int(len(update_indices)),
        "runtime_update_indices": sorted(update_indices),
        "decision_context_count": int(len(decision_contexts)),
        "candidate_source_count": int(len(source_counts)),
        "candidate_source_counts": dict(sorted(source_counts.items())),
        "action_type_counts": dict(sorted(action_type_counts.items())),
        "route_age_span": _span(route_age_values),
        "coverage_debt_span": _span(coverage_debt_values),
        "claim_boundary": [
            "Small closed-loop label sets are allowed for debugging only.",
            "Actor-critic training needs enough candidate sets and runtime update coverage to avoid distribution-shift failures.",
        ],
    }


def _semantic_action_id(value: Any) -> str:
    """Remove descriptor-token labels without changing the physical action identity."""

    parts = str(value or "").split("|")
    return "|".join("d*" if re.fullmatch(r"d-?\d+", part) else part for part in parts)


def _fixed_slate_counterfactual_coverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure descriptor variation on truly identical public candidate slates.

    A repeated public state is not sufficient: candidate identities, order and
    feature tensors must also be identical.  This prevents descriptor-aware
    proposal generation from masquerading as descriptor-conditioned Actor
    learning.
    """

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        state_payload = {
            "public_state_hash": str(row.get("public_state_hash", "")),
            "public_manifest": str(row.get("public_manifest", "")),
            "layout_seed": int(row.get("layout_seed", -1)),
            "decision_context": str(row.get("decision_context", "")),
            "decision_update_index": int(
                row.get("decision_update_index", row.get("update_index", -1))
            ),
            "runtime_observed_cell_count": int(row.get("runtime_observed_cell_count", -1)),
        }
        candidates = list(row.get("candidate_actions") or [])
        slate_payload = [
            {
                "action_id": _semantic_action_id(candidate.get("action_id", "")),
                "candidate_feature": [
                    round(float(value), 8)
                    for value in list(
                        candidate.get("candidate_feature", candidate.get("features", [])) or []
                    )
                ],
            }
            for candidate in candidates
        ]
        key = hashlib.sha256(
            json.dumps(
                {"state": state_payload, "slate": slate_payload},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        grouped[key].append(row)

    blocks: list[dict[str, Any]] = []
    for slate_hash, block_rows in sorted(grouped.items()):
        descriptors = {
            tuple(round(float(value), 8) for value in list(row.get("desc_prime") or []))
            for row in block_rows
        }
        if len(descriptors) < 2:
            continue
        first_candidates = list(block_rows[0].get("candidate_actions") or [])
        semantic_slate_hash = hashlib.sha256(
            json.dumps(
                [
                    {
                        "action_id": _semantic_action_id(candidate.get("action_id", "")),
                        "candidate_feature": [
                            round(float(value), 8)
                            for value in list(
                                candidate.get("candidate_feature", candidate.get("features", [])) or []
                            )
                        ],
                    }
                    for candidate in first_candidates
                ],
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        labels: set[str] = set()
        for row in block_rows:
            candidates = list(row.get("candidate_actions") or [])
            label_index = int(row.get("label_action_index", -1))
            if 0 <= label_index < len(candidates):
                labels.add(_semantic_action_id(candidates[label_index].get("action_id", "")))
        blocks.append(
            {
                "slate_hash": slate_hash,
                "semantic_slate_hash": semantic_slate_hash,
                "row_count": len(block_rows),
                "distinct_descriptor_count": len(descriptors),
                "distinct_label_count": len(labels),
                "label_changes_with_descriptor": len(labels) > 1,
                "public_manifest": str(block_rows[0].get("public_manifest", "")),
                "decision_context": str(block_rows[0].get("decision_context", "")),
            }
        )
    changing = sum(1 for block in blocks if bool(block["label_changes_with_descriptor"]))
    distinct_slate_hashes = {str(block["semantic_slate_hash"]) for block in blocks}
    return {
        "schema": "md_qd_swarm_t32_fixed_slate_counterfactual_coverage_v1",
        "fixed_slate_counterfactual_block_count": len(blocks),
        "label_changing_fixed_slate_block_count": changing,
        "distinct_fixed_slate_hash_count": len(distinct_slate_hashes),
        "max_descriptors_per_fixed_slate": max(
            [int(block["distinct_descriptor_count"]) for block in blocks],
            default=0,
        ),
        "blocks": blocks,
        "claim_boundary": [
            "Candidate identities, order and 106-D features are identical within each block.",
            "Descriptor-token text is canonicalized out of action identity.",
            "Warm-start proxy labels remain non-RL; closed-loop returns are still required for C3.",
        ],
    }


def _feature_names(rows: list[dict[str, Any]]) -> list[str]:
    for row in rows:
        names = row.get("candidate_feature_names")
        if isinstance(names, list) and names:
            return [str(value) for value in names]
    raise ValueError("No candidate_feature_names found")


def _batch_tensors(
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
]:
    max_candidates = max(len(row["candidate_actions"]) for row in rows)
    feature_dim = int(rows[0].get("candidate_feature_dim", 0))
    if feature_dim <= 0:
        feature_dim = len(rows[0]["candidate_actions"][0]["candidate_feature"])
    desc = torch.zeros((len(rows), 8), dtype=torch.float32)
    features = torch.zeros((len(rows), max_candidates, feature_dim), dtype=torch.float32)
    mask = torch.zeros((len(rows), max_candidates), dtype=torch.bool)
    labels = torch.zeros((len(rows),), dtype=torch.long)
    heuristic = torch.zeros((len(rows),), dtype=torch.long)
    score_targets = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    heuristic_prior_targets = torch.zeros((len(rows), max_candidates), dtype=torch.float32)
    candidate_counts: list[int] = []
    for row_index, row in enumerate(rows):
        desc[row_index] = torch.tensor([float(value) for value in row["desc_prime"]], dtype=torch.float32)
        candidates = row["candidate_actions"]
        candidate_counts.append(len(candidates))
        labels[row_index] = int(row["label_action_index"])
        heuristic[row_index] = int(row["heuristic_default_action_index"])
        for candidate_index, candidate in enumerate(candidates):
            candidate_feature = [float(value) for value in candidate["candidate_feature"]]
            if len(candidate_feature) != feature_dim:
                raise ValueError("Inconsistent candidate feature dimension")
            features[row_index, candidate_index] = torch.tensor(candidate_feature, dtype=torch.float32)
            mask[row_index, candidate_index] = True
            score_targets[row_index, candidate_index] = float(
                candidate.get(
                    "closed_loop_return_score",
                    candidate.get("proxy_teacher_score", candidate.get("teacher_score", 0.0)),
                )
            )
            heuristic_prior_targets[row_index, candidate_index] = float(
                candidate.get("heuristic_default_score", candidate.get("heuristic_score", 0.0))
            )
    return (
        desc.to(device),
        features.to(device),
        mask.to(device),
        labels.to(device),
        heuristic.to(device),
        score_targets.to(device),
        heuristic_prior_targets.to(device),
        candidate_counts,
    )


def _iter_batches(rows: list[dict[str, Any]], *, batch_size: int, seed: int, shuffle: bool) -> list[list[dict[str, Any]]]:
    order = list(rows)
    if shuffle:
        rng = random.Random(int(seed))
        rng.shuffle(order)
    return [order[start : start + int(batch_size)] for start in range(0, len(order), int(batch_size))]


def _metrics(
    model: T32DescriptorCandidateActor,
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int,
    max_metric_batches: int = 0,
) -> dict[str, float]:
    model.eval()
    total = 0
    top1 = 0
    top3 = 0
    actor_score_sum = 0.0
    heuristic_score_sum = 0.0
    label_score_sum = 0.0
    actor_gt_heuristic = 0
    actor_ge_heuristic = 0
    differs = 0
    descriptor_top1_changes_vs_zero = 0
    descriptor_top1_changes_vs_shuffle = 0
    desc_effect_values: list[float] = []
    batches = _iter_batches(rows, batch_size=batch_size, seed=0, shuffle=False)
    if int(max_metric_batches) > 0:
        batches = batches[: int(max_metric_batches)]
    with torch.no_grad():
        for batch in batches:
            desc, features, mask, labels, heuristic, score_targets, _heuristic_prior, _counts = _batch_tensors(
                batch, device=device
            )
            logits = model(desc, features, mask)
            pred = torch.argmax(logits, dim=-1)
            k = min(3, int(logits.shape[-1]))
            top = torch.topk(logits, k=k, dim=-1).indices
            row_index = torch.arange(int(pred.numel()), device=device)
            actor_scores = score_targets[row_index, pred]
            heuristic_scores = score_targets[row_index, heuristic]
            label_scores = score_targets[row_index, labels]
            total += int(pred.numel())
            top1 += int((pred == labels).sum().detach().cpu())
            top3 += int((top == labels.unsqueeze(-1)).any(dim=-1).sum().detach().cpu())
            actor_score_sum += float(actor_scores.sum().detach().cpu())
            heuristic_score_sum += float(heuristic_scores.sum().detach().cpu())
            label_score_sum += float(label_scores.sum().detach().cpu())
            actor_gt_heuristic += int((actor_scores > heuristic_scores).sum().detach().cpu())
            actor_ge_heuristic += int((actor_scores >= heuristic_scores).sum().detach().cpu())
            differs += int((pred != heuristic).sum().detach().cpu())
            zero_logits = model(torch.zeros_like(desc), features, mask)
            shuffled_logits = model(desc[:, SHUFFLE_PERM], features, mask)
            zero_pred = torch.argmax(zero_logits, dim=-1)
            shuffled_pred = torch.argmax(shuffled_logits, dim=-1)
            descriptor_top1_changes_vs_zero += int((pred != zero_pred).sum().detach().cpu())
            descriptor_top1_changes_vs_shuffle += int((pred != shuffled_pred).sum().detach().cpu())
            desc_effect = (
                torch.softmax(logits, dim=-1) - torch.softmax(zero_logits, dim=-1)
            ).abs().mean() + (
                torch.softmax(logits, dim=-1) - torch.softmax(shuffled_logits, dim=-1)
            ).abs().mean()
            desc_effect_values.append(float(desc_effect.detach().cpu()))
    denom = max(1, total)
    return {
        "decision_count": float(total),
        "top1": float(top1 / denom),
        "top3": float(top3 / denom),
        "actor_proxy_teacher_score_mean": float(actor_score_sum / denom),
        "heuristic_proxy_teacher_score_mean": float(heuristic_score_sum / denom),
        "label_proxy_teacher_score_mean": float(label_score_sum / denom),
        "actor_minus_heuristic_proxy_teacher_score_mean": float((actor_score_sum - heuristic_score_sum) / denom),
        "actor_training_score_mean": float(actor_score_sum / denom),
        "heuristic_training_score_mean": float(heuristic_score_sum / denom),
        "label_training_score_mean": float(label_score_sum / denom),
        "actor_minus_heuristic_training_score_mean": float((actor_score_sum - heuristic_score_sum) / denom),
        "actor_teacher_score_mean": float(actor_score_sum / denom),
        "heuristic_teacher_score_mean": float(heuristic_score_sum / denom),
        "label_teacher_score_mean": float(label_score_sum / denom),
        "actor_minus_heuristic_teacher_score_mean": float((actor_score_sum - heuristic_score_sum) / denom),
        "actor_gt_heuristic_rate": float(actor_gt_heuristic / denom),
        "actor_ge_heuristic_rate": float(actor_ge_heuristic / denom),
        "actor_differs_from_heuristic_rate": float(differs / denom),
        "descriptor_effect_l1": float(sum(desc_effect_values) / max(1, len(desc_effect_values))),
        "descriptor_top1_change_vs_zero_rate": float(descriptor_top1_changes_vs_zero / denom),
        "descriptor_top1_change_vs_shuffle_rate": float(descriptor_top1_changes_vs_shuffle / denom),
    }


def _candidate_actor_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    score_targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    soft_label_weight: float,
    soft_label_temperature: float,
    expected_score_weight: float,
    row_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    hard_per_row = F.cross_entropy(logits, labels, reduction="none")
    weights = (
        torch.ones_like(hard_per_row)
        if row_weights is None
        else row_weights.to(device=hard_per_row.device, dtype=hard_per_row.dtype).clamp_min(0.0)
    )
    weight_denom = weights.sum().clamp_min(1.0e-6)
    hard_loss = (hard_per_row * weights).sum() / weight_denom
    weight = max(0.0, min(1.0, float(soft_label_weight)))
    expected_weight = max(0.0, float(expected_score_weight))
    if weight <= 0.0:
        base_loss = hard_loss
    else:
        temperature = max(1.0e-6, float(soft_label_temperature))
        masked_teacher_logits = (score_targets / temperature).masked_fill(~mask.bool(), -1.0e9)
        soft_targets = torch.softmax(masked_teacher_logits, dim=-1)
        one_hot = torch.zeros_like(soft_targets)
        one_hot.scatter_(1, labels.unsqueeze(-1), 1.0)
        has_positive_teacher = (score_targets.masked_fill(~mask.bool(), 0.0).sum(dim=-1) > 0.0).unsqueeze(-1)
        targets = torch.where(has_positive_teacher, soft_targets, one_hot)
        soft_per_row = -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1)
        soft_loss = (soft_per_row * weights).sum() / weight_denom
        base_loss = (1.0 - weight) * hard_loss + weight * soft_loss
    if expected_weight <= 0.0:
        return base_loss
    policy = torch.softmax(logits.masked_fill(~mask.bool(), -1.0e9), dim=-1)
    max_score = score_targets.masked_fill(~mask.bool(), 0.0).amax(dim=-1).clamp_min(1.0e-6)
    normalized_scores = score_targets.masked_fill(~mask.bool(), 0.0) / max_score.unsqueeze(-1)
    expected_score_per_row = (policy * normalized_scores).sum(dim=-1)
    expected_score = (expected_score_per_row * weights).sum() / weight_denom
    return base_loss - expected_weight * expected_score


def _fixed_slate_label_balance_weights(
    rows: list[dict[str, Any]], *, strength: float
) -> dict[int, float]:
    """Inverse-frequency balance labels within each frozen CandidateSet block.

    Descriptor-changing labels are often a minority inside a block.  Plain
    row-wise cross entropy can therefore minimize loss by ignoring desc_prime
    and predicting the block-majority action.  This weighting changes neither
    labels nor data; it gives each distinct semantic label equal mass inside a
    fixed slate when explicitly enabled.
    """

    alpha = max(0.0, min(1.0, float(strength)))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("candidate_set_hash") or "")].append(row)
    result: dict[int, float] = {}
    for block_rows in grouped.values():
        counts: dict[str, int] = defaultdict(int)
        for row in block_rows:
            candidates = list(row.get("candidate_actions") or [])
            label_index = int(row.get("label_action_index", -1))
            label = (
                _semantic_action_id(candidates[label_index].get("action_id", ""))
                if 0 <= label_index < len(candidates)
                else ""
            )
            counts[label] += 1
        label_count = max(1, len(counts))
        block_size = max(1, len(block_rows))
        for row in block_rows:
            candidates = list(row.get("candidate_actions") or [])
            label_index = int(row.get("label_action_index", -1))
            label = (
                _semantic_action_id(candidates[label_index].get("action_id", ""))
                if 0 <= label_index < len(candidates)
                else ""
            )
            balanced = block_size / max(1.0, float(label_count * counts[label]))
            result[id(row)] = (1.0 - alpha) + alpha * balanced
    return result


def _masked_policy_entropy(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask.bool(), -1.0e9)
    log_probs = F.log_softmax(masked_logits, dim=-1)
    probs = torch.softmax(masked_logits, dim=-1)
    return -(probs * log_probs).masked_fill(~mask.bool(), 0.0).sum(dim=-1).mean()


def _normalize_q_targets(score_targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_scores = score_targets.masked_fill(~mask.bool(), 0.0)
    scale = masked_scores.abs().amax(dim=-1).clamp_min(1.0)
    return masked_scores / scale.unsqueeze(-1)


def _heuristic_prior_distribution(
    heuristic_prior_targets: torch.Tensor,
    mask: torch.Tensor,
    heuristic: torch.Tensor,
) -> torch.Tensor:
    masked_logits = heuristic_prior_targets.masked_fill(~mask.bool(), -1.0e9)
    prior = torch.softmax(masked_logits, dim=-1)
    has_signal = (heuristic_prior_targets.masked_fill(~mask.bool(), 0.0).sum(dim=-1) > 0.0).unsqueeze(-1)
    fallback = torch.zeros_like(prior)
    fallback.scatter_(1, heuristic.unsqueeze(-1), 1.0)
    return torch.where(has_signal, prior, fallback)


def _candidate_actor_critic_loss(
    *,
    actor_logits: torch.Tensor,
    critic_q_values: torch.Tensor,
    critic_state_value: torch.Tensor,
    labels: torch.Tensor,
    heuristic: torch.Tensor,
    score_targets: torch.Tensor,
    heuristic_prior_targets: torch.Tensor,
    mask: torch.Tensor,
    config: ActorCriticLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    q_target = _normalize_q_targets(score_targets, mask)
    masked_q_target_logits = (q_target / max(1.0e-6, float(config.q_temperature))).masked_fill(~mask.bool(), -1.0e9)
    q_target_policy = torch.softmax(masked_q_target_logits, dim=-1)
    target_state_value = (q_target_policy * q_target.masked_fill(~mask.bool(), 0.0)).sum(dim=-1)
    q_prediction = critic_q_values.masked_fill(~mask.bool(), 0.0)
    q_loss = F.mse_loss(q_prediction[mask.bool()], q_target[mask.bool()])
    value_loss = F.mse_loss(critic_state_value, target_state_value.detach())

    advantage_targets = q_target - critic_state_value.detach().unsqueeze(-1)
    positive_advantage = torch.relu(advantage_targets).masked_fill(~mask.bool(), 0.0)
    actor_log_probs = F.log_softmax(actor_logits.masked_fill(~mask.bool(), -1.0e9), dim=-1)
    normalized_advantage = positive_advantage / positive_advantage.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
    has_positive_advantage = (positive_advantage.sum(dim=-1) > 0.0).float().unsqueeze(-1)
    label_targets = torch.zeros_like(normalized_advantage)
    label_targets.scatter_(1, labels.unsqueeze(-1), 1.0)
    actor_targets = torch.where(has_positive_advantage.bool(), normalized_advantage, label_targets)
    actor_loss = -(actor_targets.detach() * actor_log_probs).masked_fill(~mask.bool(), 0.0).sum(dim=-1).mean()

    heuristic_prior = _heuristic_prior_distribution(heuristic_prior_targets, mask, heuristic)
    heuristic_kl = -(heuristic_prior.detach() * actor_log_probs).masked_fill(~mask.bool(), 0.0).sum(dim=-1).mean()
    entropy = _masked_policy_entropy(actor_logits, mask)

    total_loss = (
        float(config.actor_loss_weight) * actor_loss
        + float(config.q_loss_weight) * q_loss
        + float(config.value_loss_weight) * value_loss
        + float(config.heuristic_prior_kl_weight) * heuristic_kl
        - float(config.entropy_bonus_weight) * entropy
    )
    diagnostics = {
        "actor_loss": float(actor_loss.detach().cpu()),
        "q_loss": float(q_loss.detach().cpu()),
        "value_loss": float(value_loss.detach().cpu()),
        "heuristic_prior_kl": float(heuristic_kl.detach().cpu()),
        "entropy_bonus": float(entropy.detach().cpu()),
        "positive_advantage_rate": float((positive_advantage > 0.0).float().masked_fill(~mask.bool(), 0.0).sum().detach().cpu())
        / float(mask.bool().sum().detach().cpu().clamp_min(1)),
        "q_target_mean": float(q_target.masked_fill(~mask.bool(), 0.0).sum().detach().cpu())
        / float(mask.bool().sum().detach().cpu().clamp_min(1)),
    }
    return total_loss, diagnostics


def _select_actions(
    model: T32DescriptorCandidateActor,
    rows: list[dict[str, Any]],
    *,
    device: torch.device,
    batch_size: int,
) -> list[tuple[dict[str, Any], int]]:
    selections: list[tuple[dict[str, Any], int]] = []
    model.eval()
    with torch.no_grad():
        for batch in _iter_batches(rows, batch_size=batch_size, seed=0, shuffle=False):
            desc, features, mask, _labels, _heuristic, _scores, _heuristic_prior, _counts = _batch_tensors(
                batch, device=device
            )
            logits = model(desc, features, mask)
            pred = torch.argmax(logits, dim=-1).detach().cpu().tolist()
            for row, index in zip(batch, pred):
                selections.append((row, int(index)))
    return selections


def _write_dryrun_row(
    *,
    output_dir: Path,
    model: T32DescriptorCandidateActor,
    rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    checkpoint_path: Path,
    feature_names: list[str],
    training_stage: str,
    critic_present: bool,
) -> dict[str, Any]:
    row_dir = output_dir / "row_000_candidate_actor_authority_dryrun"
    row_dir.mkdir(parents=True, exist_ok=True)
    selections = _select_actions(model, rows, device=device, batch_size=batch_size)
    selected_actions: list[dict[str, Any]] = []
    heuristic_actions: list[dict[str, Any]] = []
    candidate_hashes: list[str] = []
    desc_hashes: list[str] = []
    for row, actor_index in selections:
        candidates = row["candidate_actions"]
        actor_action = candidates[int(actor_index)]
        heuristic_action = candidates[int(row["heuristic_default_action_index"])]
        selected_actions.append(actor_action)
        heuristic_actions.append(heuristic_action)
        candidate_hashes.append(str(row["candidate_set_hash"]))
        desc_hashes.append(str(row["desc_prime_hash"]))
    first_action = selected_actions[0] if selected_actions else {}
    selected_cells = [int(action.get("public_cell_list_position", -1)) for action in selected_actions]
    selected_types = [str(action.get("action_type", "")) for action in selected_actions]
    selected_sources = sorted({source for action in selected_actions for source in action.get("candidate_sources", [])})
    all_sources = sorted(
        {
            source
            for row, _actor_index in selections
            for source in (row.get("candidate_action_sources") or [])
        }
    )
    actor_differs = sum(
        int(str(selected.get("action_id")) != str(default.get("action_id")))
        for selected, default in zip(selected_actions, heuristic_actions)
    )
    realized_descriptor = {
        "selected_action_type_rates": {
            action_type: float(selected_types.count(action_type) / max(1, len(selected_types)))
            for action_type in ACTION_TYPES
        },
        "selected_source_count": int(len(selected_sources)),
        "selected_unique_public_cell_count": int(len(set(selected_cells))),
        "selected_mean_altitude_m": float(
            sum(float(action.get("altitude_m", 0.0)) for action in selected_actions) / max(1, len(selected_actions))
        ),
    }
    authority = {
        "candidate_action_count": int(sum(int(row.get("candidate_action_count", 0)) for row, _index in selections)),
        "candidate_action_sources": all_sources,
        "candidate_set_hash": _sha256_text(json.dumps(candidate_hashes, sort_keys=True, separators=(",", ":")))[:16],
        "actor_selected_action_id": str(first_action.get("action_id", "")),
        "actor_selected_action_type": str(first_action.get("action_type", "")),
        "actor_selected_agent_id": int(first_action.get("agent_id", -1)),
        "actor_selected_public_cell_index": int(first_action.get("public_cell_index", -1)),
        "actor_selected_altitude_m": float(first_action.get("altitude_m", 0.0)),
        "actor_action_hash": _sha256_text(json.dumps(selected_cells, separators=(",", ":")))[:16],
        "actor_decision_active": True,
        "actor_decision_count": int(len(selections)),
        "heuristic_default_action_id": str(heuristic_actions[0].get("action_id", "")) if heuristic_actions else "",
        "actor_differs_from_heuristic_default_count": int(actor_differs),
        "heuristic_direct_override_count": 0,
        "fallback_to_heuristic_count": 0,
        "route_planner_name": "dryrun_no_live_route_planner",
        "route_planner_version": "not_applicable",
        "route_hash": "dryrun_no_route_" + _sha256_text(json.dumps(selected_cells, separators=(",", ":")))[:8],
        "executed_route_hash": "dryrun_no_executed_route",
        "dijkstra_path_hash": "dryrun_legacy_alias_" + _sha256_text(json.dumps(selected_cells, separators=(",", ":")))[:8],
        "trajectory_guard_intervention_count": 0,
        "selected_route_goal_hash": _sha256_text(json.dumps(selected_cells, separators=(",", ":")))[:16],
        "post_confirm_actor_decision_count": int(sum(1 for value in selected_types if value == "retask")),
        "retask_actor_decision_count": int(sum(1 for value in selected_types if value == "retask")),
        "confirm_actor_decision_count": int(sum(1 for value in selected_types if value == "confirm")),
        "desc_prime_hash": _sha256_text(json.dumps(desc_hashes, sort_keys=True, separators=(",", ":")))[:16],
        "descriptor_pool_hash": _sha256_text(json.dumps(sorted(set(desc_hashes)), separators=(",", ":")))[:16],
        "realized_descriptor": realized_descriptor,
    }
    payload = {
        "schema": "md_qd_swarm_t32_candidate_actor_authority_dryrun_row_v1",
        "gate_status": "diagnostic_candidate_actor_dryrun_pass",
        "method": "proposed_descriptor_conditioned_qd_rl",
        "seed": rows[0].get("layout_seed") if rows else None,
        "row_completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_authority_report": authority,
        **authority,
        "candidate_actor_checkpoint": _rel(checkpoint_path),
        "candidate_feature_dim": int(model.config.candidate_feature_dim),
        "candidate_feature_names": feature_names,
        "live_descriptor_mode_effective": "adaptive_pool",
        "live_descriptor_pool_unique_count": int(len(set(desc_hashes))),
        "online_qd_archive_emitter_active": False,
        "adaptive_pool_is_not_online_qd": True,
        "hidden_target_coordinates_used_by_policy": False,
        "policy_may_load_candidate_teacher_scores": False,
        "candidate_action_policy_may_load_teacher_scores": False,
        "claim_boundary": [
            "Dry-run authority row only; no Isaac live performance is claimed.",
            "This row tests H2 selector telemetry and audit schema.",
            (
                "It is offline heuristic-prior actor-critic telemetry only; live Isaac paired validation is still required."
                if bool(critic_present)
                else "It is C1/C3 selector telemetry only, not true RL actor-critic evidence."
            ),
            "adaptive_pool is a descriptor pool for dry-run coverage, not an online QD archive/emitter.",
            "Live Phase03 remains blocked until the live runner emits the same fields.",
        ],
        "training_stage": str(training_stage),
        "critic_present": bool(critic_present),
    }
    _write_json(row_dir / "row_summary.json", payload)
    _write_json(row_dir / "gate_decision.json", payload)
    (row_dir / "live_runner_args.txt").write_text(
        "\n".join(
            [
                "--candidate-action-actor-dryrun",
                "--candidate-actor-checkpoint",
                _rel(checkpoint_path),
                "--live-descriptor-mode",
                "adaptive_pool",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return {"row_dir": _rel(row_dir), **authority}


def _resolve_effective_training_mode(
    requested_training_mode: str,
    *,
    closed_loop_return_labels_requested: bool,
) -> str:
    """Resolve the CLI mode before any data load or output-directory creation."""

    requested = str(requested_training_mode)
    if requested == "auto":
        return "return_supervised" if bool(closed_loop_return_labels_requested) else "warm_start"
    if requested not in {"warm_start", "return_supervised", "offline_critic_diagnostic"}:
        raise ValueError(f"unsupported training mode: {requested}")
    return requested


def _assert_training_entry_authorized(
    *,
    effective_training_mode: str,
    closed_loop_return_labels_requested: bool,
    training_evidence_manifest: str,
    init_checkpoint: str,
) -> None:
    """Fail before a C3/C3.5 path can load data, allocate a model, or write output."""

    manifest_requested = bool(str(training_evidence_manifest or "").strip())
    if effective_training_mode in {"return_supervised", "offline_critic_diagnostic"} and not closed_loop_return_labels_requested:
        raise ValueError(
            f"training_mode={effective_training_mode} requires --closed-loop-return-labels-jsonl; "
            "proxy warm-start labels are not enough."
        )
    if manifest_requested and not closed_loop_return_labels_requested:
        raise ValueError("--training-evidence-manifest requires --closed-loop-return-labels-jsonl")
    if closed_loop_return_labels_requested and not manifest_requested:
        raise ValueError(
            "Closed-loop return labels are C3 inputs and require a current "
            "C3-development-bound --training-evidence-manifest before training can start."
        )
    if manifest_requested and not str(init_checkpoint or "").strip():
        raise ValueError(
            "C3 evidence-bound training requires --init-checkpoint. "
            "The primary C3 run may not start from random initialization."
        )
    if closed_loop_return_labels_requested and effective_training_mode != "return_supervised":
        if effective_training_mode == "offline_critic_diagnostic":
            raise ValueError(
                "offline_critic_diagnostic is not an authorized C3 launch mode; the registered C3 evidence "
                "contract authorizes return-supervised selector training only, and C4 live actor-critic is unimplemented."
            )
        raise ValueError(
            "Closed-loop return labels cannot be relabeled as warm-start training; use the registered "
            "return_supervised C3 mode."
        )


def _assert_c3_evidence_launch_options(args: argparse.Namespace) -> None:
    """Formal C3 consumes its frozen evidence exactly, without debug bypasses."""

    disallowed = {
        "--allow-diagnostic-closed-loop-labels": bool(args.allow_diagnostic_closed_loop_labels),
        "--allow-missing-heuristic-default-closed-loop-label": bool(
            args.allow_missing_heuristic_default_closed_loop_label
        ),
        "--allow-validation-split-input": bool(args.allow_validation_split_input),
        "--allow-blind-split-input": bool(args.allow_blind_split_input),
    }
    enabled = [flag for flag, value in disallowed.items() if value]
    if enabled:
        raise ValueError(
            "C3 evidence-bound training refuses debug split/label overrides: " + ", ".join(enabled)
        )


def train(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = _resolve(args.output_dir)
    decision_path = _resolve(args.candidate_action_decisions_jsonl)
    closed_loop_return_dataset_used = bool(str(args.closed_loop_return_labels_jsonl or "").strip())
    label_path = _resolve(args.closed_loop_return_labels_jsonl) if closed_loop_return_dataset_used else None
    effective_training_mode = _resolve_effective_training_mode(
        str(args.training_mode),
        closed_loop_return_labels_requested=closed_loop_return_dataset_used,
    )
    _assert_training_entry_authorized(
        effective_training_mode=effective_training_mode,
        closed_loop_return_labels_requested=closed_loop_return_dataset_used,
        training_evidence_manifest=str(args.training_evidence_manifest or ""),
        init_checkpoint=str(args.init_checkpoint or ""),
    )
    c3_training_evidence: dict[str, Any] | None = None
    c3_split_report: dict[str, Any] = {}
    if str(args.training_evidence_manifest or "").strip():
        assert label_path is not None
        if int(args.max_decisions) > 0:
            raise ValueError("C3 evidence-bound training refuses --max-decisions because it would alter the frozen grouped split")
        if bool(args.shuffle_rows):
            raise ValueError("C3 evidence-bound training refuses --shuffle-rows; split membership is frozen by candidate set")
        _assert_c3_evidence_launch_options(args)
        evidence_path = _resolve(args.training_evidence_manifest)
        c3_training_evidence = _load_c3_training_evidence(
            evidence_path,
            decision_path=decision_path,
            label_path=label_path,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_decisions(
        decision_path,
        max_decisions=int(args.max_decisions),
        seed=int(args.seed),
        shuffle=bool(args.shuffle_rows),
    )
    _assert_no_forbidden_split_inputs(
        rows,
        input_path=decision_path,
        allow_validation_split_input=bool(args.allow_validation_split_input),
        allow_blind_split_input=bool(args.allow_blind_split_input),
    )
    closed_loop_label_summary: dict[str, Any] = {}
    if closed_loop_return_dataset_used:
        assert label_path is not None
        closed_loop_labels = _read_closed_loop_return_labels(
            label_path,
            allow_diagnostic_closed_loop_labels=bool(args.allow_diagnostic_closed_loop_labels),
        )
        rows, closed_loop_label_summary = _attach_closed_loop_return_labels(
            rows,
            closed_loop_labels,
            min_labels_per_decision=int(args.min_closed_loop_labels_per_decision),
            require_heuristic_default_label=not bool(args.allow_missing_heuristic_default_closed_loop_label),
        )
        if not rows:
            raise ValueError(
                "No candidate decisions remain after attaching closed-loop return labels; "
                "run C2 forced-candidate rollouts or lower --min-closed-loop-labels-per-decision only for debugging."
            )
        if int(closed_loop_label_summary.get("closed_loop_label_key_count", 0)) < int(args.min_closed_loop_labels_total):
            raise ValueError(
                f"Need at least {args.min_closed_loop_labels_total} closed-loop labels for return-supervised training, "
                f"got {closed_loop_label_summary.get('closed_loop_label_key_count', 0)}."
            )
        if int(closed_loop_label_summary.get("output_decision_count", 0)) < int(args.min_closed_loop_candidate_sets):
            raise ValueError(
                f"Need at least {args.min_closed_loop_candidate_sets} labeled candidate sets for return-supervised training, "
                f"got {closed_loop_label_summary.get('output_decision_count', 0)}."
            )
    if len(rows) < int(args.min_decisions):
        raise ValueError(f"Need at least {args.min_decisions} decisions, got {len(rows)}")
    if c3_training_evidence is not None and effective_training_mode != "return_supervised":
        raise ValueError("C3 training evidence may authorize only return-supervised C3, never an offline critic diagnostic or warm-start")
    if c3_training_evidence is not None:
        minimums = dict(c3_training_evidence.get("minimums") or {})
        if int(args.min_closed_loop_labels_per_decision) != int(minimums.get("min_labels_per_decision", -1)):
            raise ValueError("--min-closed-loop-labels-per-decision differs from frozen C3 evidence")
        if int(args.min_closed_loop_candidate_sets) != int(minimums.get("min_joined_decisions", -1)):
            raise ValueError("--min-closed-loop-candidate-sets differs from frozen C3 evidence")
        if int(args.min_closed_loop_labels_total) != int(minimums.get("min_joined_labels", -1)):
            raise ValueError("--min-closed-loop-labels-total differs from frozen C3 evidence")
    distribution_coverage = _distribution_shift_coverage(rows)
    fixed_slate_coverage = _fixed_slate_counterfactual_coverage(rows)
    if effective_training_mode == "offline_critic_diagnostic":
        if int(closed_loop_label_summary.get("closed_loop_label_key_count", 0)) < int(args.min_actor_critic_labels_total):
            raise ValueError(
                f"Offline critic diagnostic is blocked: need at least {args.min_actor_critic_labels_total} closed-loop labels, "
                f"got {closed_loop_label_summary.get('closed_loop_label_key_count', 0)}."
            )
        if int(distribution_coverage["candidate_set_count"]) < int(args.min_actor_critic_candidate_sets):
            raise ValueError(
                f"Offline critic diagnostic is blocked: need at least {args.min_actor_critic_candidate_sets} labeled candidate sets, "
                f"got {distribution_coverage['candidate_set_count']}."
            )
        if int(distribution_coverage["runtime_update_index_count"]) < int(args.min_actor_critic_runtime_update_indices):
            raise ValueError(
                f"Offline critic diagnostic is blocked: need at least {args.min_actor_critic_runtime_update_indices} runtime update indices, "
                f"got {distribution_coverage['runtime_update_index_count']}."
            )
    feature_names = _feature_names(rows)
    feature_dim = int(rows[0].get("candidate_feature_dim", len(rows[0]["candidate_actions"][0]["candidate_feature"])))
    if c3_training_evidence is not None:
        train_rows, val_rows, c3_split_report = _split_by_c3_training_evidence(rows, evidence=c3_training_evidence)
    else:
        train_rows, val_rows = _split_by_manifest(
            rows,
            validation_fraction=float(args.validation_fraction),
            seed=int(args.seed),
            allow_debug_overlap=bool(args.allow_debug_train_validation_overlap),
        )
    fixed_slate_row_weights = _fixed_slate_label_balance_weights(
        train_rows, strength=float(args.fixed_slate_label_balance_weight)
    )
    torch.manual_seed(int(args.seed))
    random.seed(int(args.seed))
    device = torch.device("cuda" if str(args.device) == "cuda" or (str(args.device) == "auto" and torch.cuda.is_available()) else "cpu")
    model = T32DescriptorCandidateActor(
        CandidateActorConfig(
            desc_dim=8,
            candidate_feature_dim=feature_dim,
            hidden_dim=int(args.hidden_dim),
            use_pool_context=bool(args.enable_pool_context),
        )
    ).to(device)
    init_checkpoint_info: dict[str, Any] = {}
    if str(args.init_checkpoint or "").strip():
        init_checkpoint_path = _resolve(args.init_checkpoint)
        if c3_training_evidence is not None:
            bound_init = dict(c3_training_evidence.get("init_checkpoint") or {})
            bound_path = _resolve(str(bound_init.get("path", "")))
            if bound_path != init_checkpoint_path.resolve():
                raise ValueError("C3 evidence is bound to a different init checkpoint")
            actual_hash = hashlib.sha256(init_checkpoint_path.read_bytes()).hexdigest()
            if str(bound_init.get("sha256", "")) != actual_hash:
                raise ValueError("C3 init checkpoint hash differs from the frozen evidence binding")
        init_checkpoint_info = _load_init_checkpoint(model=model, checkpoint_path=init_checkpoint_path)
    critic: T32DescriptorCandidateCritic | None = None
    training_is_actor_critic = effective_training_mode == "offline_critic_diagnostic"
    staged_c3_finetune = bool(c3_training_evidence is not None and int(args.freeze_trunk_epochs) > 0)
    if int(args.freeze_trunk_epochs) < 0 or int(args.freeze_trunk_epochs) >= int(args.epochs):
        raise ValueError("--freeze-trunk-epochs must be in [0, epochs) for staged C3 finetuning")
    if not 0.0 < float(args.unfrozen_trunk_lr_scale) <= 1.0:
        raise ValueError("--unfrozen-trunk-lr-scale must be in (0, 1]")
    if training_is_actor_critic:
        critic = T32DescriptorCandidateCritic(model.config).to(device)
        trainable_parameters = list(model.parameters()) + list(critic.parameters())
        opt = torch.optim.AdamW(trainable_parameters, lr=float(args.lr), weight_decay=float(args.weight_decay))
    elif staged_c3_finetune:
        trunk_parameters = list(model.candidate_encoder.parameters()) + list(model.desc_film.parameters())
        head_parameters = list(model.score_head.parameters())
        for parameter in trunk_parameters:
            parameter.requires_grad_(False)
        opt = torch.optim.AdamW(
            [
                {"params": head_parameters, "lr": float(args.lr), "group_name": "return_ranking_head"},
                {"params": trunk_parameters, "lr": 0.0, "group_name": "warm_start_trunk"},
            ],
            weight_decay=float(args.weight_decay),
        )
    else:
        trainable_parameters = list(model.parameters())
        opt = torch.optim.AdamW(trainable_parameters, lr=float(args.lr), weight_decay=float(args.weight_decay))
    actor_critic_loss_config = ActorCriticLossConfig(
        q_temperature=float(args.actor_critic_q_temperature),
        value_loss_weight=float(args.actor_critic_value_loss_weight),
        q_loss_weight=float(args.actor_critic_q_loss_weight),
        actor_loss_weight=float(args.actor_critic_actor_loss_weight),
        heuristic_prior_kl_weight=float(args.actor_critic_heuristic_prior_kl_weight),
        entropy_bonus_weight=float(args.actor_critic_entropy_bonus_weight),
    )
    history: list[dict[str, Any]] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_critic_state: dict[str, torch.Tensor] | None = None
    best_validation: dict[str, float] | None = None
    best_epoch = 0
    best_score = -1.0e18
    for epoch in range(1, int(args.epochs) + 1):
        if staged_c3_finetune and epoch == int(args.freeze_trunk_epochs) + 1:
            for parameter in list(model.candidate_encoder.parameters()) + list(model.desc_film.parameters()):
                parameter.requires_grad_(True)
            for group in opt.param_groups:
                if group.get("group_name") == "warm_start_trunk":
                    group["lr"] = float(args.lr) * float(args.unfrozen_trunk_lr_scale)
        model.train()
        if critic is not None:
            critic.train()
        losses: list[float] = []
        loss_diagnostics: list[dict[str, float]] = []
        for batch_id, batch in enumerate(
            _iter_batches(train_rows, batch_size=int(args.batch_size), seed=int(args.seed) + epoch, shuffle=True)
        ):
            desc, features, mask, labels, heuristic, score_targets, heuristic_prior_targets, _counts = _batch_tensors(
                batch, device=device
            )
            logits = model(desc, features, mask)
            if training_is_actor_critic:
                assert critic is not None
                critic_q_values, critic_state_value = critic(desc, features, mask)
                loss, diagnostics = _candidate_actor_critic_loss(
                    actor_logits=logits,
                    critic_q_values=critic_q_values,
                    critic_state_value=critic_state_value,
                    labels=labels,
                    heuristic=heuristic,
                    score_targets=score_targets,
                    heuristic_prior_targets=heuristic_prior_targets,
                    mask=mask,
                    config=actor_critic_loss_config,
                )
                loss_diagnostics.append(diagnostics)
            else:
                row_weights = torch.tensor(
                    [float(fixed_slate_row_weights.get(id(row), 1.0)) for row in batch],
                    dtype=torch.float32,
                    device=device,
                )
                loss = _candidate_actor_loss(
                    logits,
                    labels,
                    score_targets,
                    mask,
                    soft_label_weight=float(args.soft_label_weight),
                    soft_label_temperature=float(args.soft_label_temperature),
                    expected_score_weight=float(args.expected_score_weight),
                    row_weights=row_weights,
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip_norm))
            if critic is not None:
                torch.nn.utils.clip_grad_norm_(critic.parameters(), float(args.grad_clip_norm))
            opt.step()
            losses.append(float(loss.detach().cpu()))
            if int(args.max_train_batches_per_epoch) > 0 and batch_id + 1 >= int(args.max_train_batches_per_epoch):
                break
        if epoch == 1 or epoch % int(args.eval_every) == 0 or epoch == int(args.epochs):
            train_eval = _metrics(
                model,
                train_rows,
                device=device,
                batch_size=int(args.batch_size),
                max_metric_batches=int(args.max_metric_batches),
            )
            val_eval = _metrics(
                model,
                val_rows,
                device=device,
                batch_size=int(args.batch_size),
                max_metric_batches=int(args.max_metric_batches),
            )
            epoch_report = {
                "epoch": int(epoch),
                "finetune_stage": (
                    "frozen_trunk_return_head"
                    if staged_c3_finetune and epoch <= int(args.freeze_trunk_epochs)
                    else "partial_lr_full_model"
                    if staged_c3_finetune
                    else "single_stage"
                ),
                "mean_train_loss_step": float(sum(losses) / max(1, len(losses))),
                "train": train_eval,
                "validation": val_eval,
            }
            if loss_diagnostics:
                keys = sorted(loss_diagnostics[0].keys())
                epoch_report["actor_critic"] = {
                    key: float(sum(item[key] for item in loss_diagnostics) / max(1, len(loss_diagnostics)))
                    for key in keys
                }
            history.append(epoch_report)
            if str(args.checkpoint_selection) == "top1":
                current_score = (
                    float(val_eval["top1"])
                    + 0.10 * float(val_eval["top3"])
                    + 0.01 * float(val_eval["actor_minus_heuristic_teacher_score_mean"])
                    + 0.0001 * float(val_eval["descriptor_effect_l1"])
                )
            elif str(args.checkpoint_selection) == "fixed_slate":
                current_score = (
                    0.55
                    * max(
                        float(val_eval["descriptor_top1_change_vs_zero_rate"]),
                        float(val_eval["descriptor_top1_change_vs_shuffle_rate"]),
                    )
                    + 0.20 * float(val_eval["top1"])
                    + 0.15 * float(val_eval["actor_minus_heuristic_teacher_score_mean"])
                    + 0.10 * float(val_eval["top3"])
                    + 0.001 * float(val_eval["descriptor_effect_l1"])
                )
            elif str(args.checkpoint_selection) == "balanced":
                current_score = (
                    float(val_eval["actor_minus_heuristic_training_score_mean"])
                    + 0.10 * float(val_eval["top1"])
                    + 0.02 * float(val_eval["top3"])
                    + 0.0001 * float(val_eval["descriptor_effect_l1"])
                )
            elif str(args.checkpoint_selection) == "offline_critic_diagnostic":
                current_score = (
                    float(val_eval["actor_minus_heuristic_teacher_score_mean"])
                    + 0.08 * float(val_eval["top1"])
                    + 0.02 * float(val_eval["top3"])
                    + 0.02 * float(val_eval["actor_gt_heuristic_rate"])
                    + 0.0001 * float(val_eval["descriptor_effect_l1"])
                )
            else:
                current_score = (
                    float(val_eval["actor_minus_heuristic_teacher_score_mean"])
                    + 0.001 * float(val_eval["top1"])
                    + 0.0001 * float(val_eval["descriptor_effect_l1"])
                )
            if current_score > best_score:
                best_score = float(current_score)
                best_epoch = int(epoch)
                best_validation = dict(val_eval)
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                if critic is not None:
                    best_critic_state = {key: value.detach().cpu().clone() for key, value in critic.state_dict().items()}
            print(json.dumps(epoch_report, sort_keys=True), flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    if critic is not None and best_critic_state is not None:
        critic.load_state_dict(best_critic_state)
        critic.to(device)
    final_train = _metrics(model, train_rows, device=device, batch_size=int(args.batch_size), max_metric_batches=0)
    final_val = _metrics(model, val_rows, device=device, batch_size=int(args.batch_size), max_metric_batches=0)
    checkpoint_path = output_dir / "t32_descriptor_candidate_actor.pt"
    torch.save(
        {
            "schema": "md_qd_swarm_t32_descriptor_candidate_actor_checkpoint_v1",
            "model_state_dict": model.cpu().state_dict(),
            "critic_state_dict": None if critic is None else critic.cpu().state_dict(),
            "contract": model.contract(
                feature_names=feature_names,
                training_stage=(
                    "C3_5_offline_critic_diagnostic"
                    if training_is_actor_critic
                    else (
                        "L2_closed_loop_return_supervised_ranking"
                        if closed_loop_return_dataset_used
                        else "C1_heuristic_warm_start"
                    )
                ),
                closed_loop_return_dataset_used=closed_loop_return_dataset_used,
                critic_present=bool(critic is not None),
                advantage_or_q_target_present=bool(training_is_actor_critic),
                true_rl_actor_critic=False,
                offline_critic_diagnostic=bool(training_is_actor_critic),
            ),
        },
        checkpoint_path,
    )
    model.to(device)
    dryrun_rows = val_rows[: max(1, int(args.dryrun_decisions))]
    dryrun_report = _write_dryrun_row(
        output_dir=output_dir,
        model=model,
        rows=dryrun_rows,
        device=device,
        batch_size=int(args.batch_size),
        checkpoint_path=checkpoint_path,
        feature_names=feature_names,
        training_stage=(
            "C3_5_offline_critic_diagnostic"
            if training_is_actor_critic
            else (
                "L2_closed_loop_return_supervised_ranking"
                if closed_loop_return_dataset_used
                else "C1_heuristic_warm_start"
            )
        ),
        critic_present=bool(critic is not None),
    )
    gate_checks = {
        "checkpoint_written": checkpoint_path.is_file(),
        "formal_c3_authorization_validated_or_not_required": (
            not closed_loop_return_dataset_used or c3_training_evidence is not None
        ),
        "decision_count_ge_min": len(rows) >= int(args.min_decisions),
        "closed_loop_label_count_ge_min": (
            True
            if not closed_loop_return_dataset_used
            else int(closed_loop_label_summary.get("closed_loop_label_key_count", 0))
            >= int(args.min_closed_loop_labels_total)
        ),
        "closed_loop_candidate_set_count_ge_min": (
            True
            if not closed_loop_return_dataset_used
            else int(distribution_coverage["candidate_set_count"]) >= int(args.min_closed_loop_candidate_sets)
        ),
        "actor_critic_label_coverage_ge_min": (
            True
            if not training_is_actor_critic
            else int(closed_loop_label_summary.get("closed_loop_label_key_count", 0))
            >= int(args.min_actor_critic_labels_total)
        ),
        "actor_critic_runtime_update_coverage_ge_min": (
            True
            if not training_is_actor_critic
            else int(distribution_coverage["runtime_update_index_count"])
            >= int(args.min_actor_critic_runtime_update_indices)
        ),
        "validation_top1_ge_min": final_val["top1"] >= float(args.min_validation_top1),
        "validation_actor_minus_heuristic_ge_min": final_val["actor_minus_heuristic_training_score_mean"]
        >= float(args.min_actor_minus_heuristic_teacher_score),
        "descriptor_effect_ge_min": final_val["descriptor_effect_l1"] >= float(args.min_descriptor_effect_l1),
        "descriptor_top1_change_rate_ge_min": max(
            float(final_val["descriptor_top1_change_vs_zero_rate"]),
            float(final_val["descriptor_top1_change_vs_shuffle_rate"]),
        )
        >= float(args.min_descriptor_top1_change_rate),
        "fixed_slate_counterfactual_blocks_ge_min": int(
            fixed_slate_coverage["fixed_slate_counterfactual_block_count"]
        )
        >= int(args.min_fixed_slate_counterfactual_blocks) or c3_training_evidence is not None,
        "fixed_slate_label_change_blocks_ge_min": int(
            fixed_slate_coverage["label_changing_fixed_slate_block_count"]
        )
        >= int(args.min_fixed_slate_label_change_blocks) or c3_training_evidence is not None,
        "distinct_fixed_slate_hashes_ge_min": int(
            fixed_slate_coverage["distinct_fixed_slate_hash_count"]
        )
        >= int(args.min_distinct_fixed_slate_hashes) or c3_training_evidence is not None,
        "train_validation_groups_disjoint": bool(
            c3_training_evidence is not None
            or not ({str(row.get("public_manifest")) for row in train_rows}
                    & {str(row.get("public_manifest")) for row in val_rows})
        ),
        "dryrun_actor_decision_count_gt_zero": dryrun_report["actor_decision_count"] > 0,
    }
    report = {
        "schema": "md_qd_swarm_t32_descriptor_candidate_actor_training_report_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "gate_checks": gate_checks,
        "training_stage": (
            "C3_5_offline_critic_diagnostic"
            if training_is_actor_critic
            else (
                "L2_closed_loop_return_supervised_ranking"
                if closed_loop_return_dataset_used
                else "C1_heuristic_warm_start"
            )
        ),
        "training_mode": str(effective_training_mode),
        "c3_development_authorization": {
            "required": bool(closed_loop_return_dataset_used),
            "c3_training_evidence_manifest_validated": bool(c3_training_evidence is not None),
            "mandatory_warm_start_binding_validated": bool(c3_training_evidence is not None),
            "map_disjoint_inner_dev_binding_validated": bool(c3_training_evidence is not None),
            "c4_live_actor_critic_launch_allowed": False,
        },
        "is_true_rl_actor_critic": False,
        "is_offline_critic_diagnostic": bool(training_is_actor_critic),
        "critic_present": bool(critic is not None),
        "advantage_or_q_target_present": bool(training_is_actor_critic),
        "closed_loop_return_dataset_used": bool(closed_loop_return_dataset_used),
        "closed_loop_return_labels_jsonl": (
            _rel(_resolve(args.closed_loop_return_labels_jsonl))
            if closed_loop_return_dataset_used
            else ""
        ),
        "closed_loop_label_summary": closed_loop_label_summary,
        "distribution_shift_coverage": distribution_coverage,
        "fixed_slate_counterfactual_coverage": fixed_slate_coverage,
        "init_checkpoint": init_checkpoint_info,
        "finetune_schedule": {
            "mode": "staged_warm_start" if staged_c3_finetune else "single_stage",
            "freeze_trunk_epochs": int(args.freeze_trunk_epochs),
            "return_head_learning_rate": float(args.lr),
            "unfrozen_trunk_learning_rate_scale": float(args.unfrozen_trunk_lr_scale),
            "unfrozen_trunk_learning_rate": float(args.lr) * float(args.unfrozen_trunk_lr_scale),
        },
        "online_qd_archive_emitter_used": False,
        "allowed_claim": (
            "offline_critic_diagnostic_only"
            if training_is_actor_critic
            else (
                "return_supervised_high_level_policy_only"
                if closed_loop_return_dataset_used
                else "warm_start_candidate_selector_only"
            )
        ),
        "blocked_claims": [
            "true_RL_actor_critic",
            "C4_live_actor_critic",
            "online_RL_main_contribution",
            "online_QD_archive_emitter",
            "paper_grade_actor_on_success",
        ],
        "bounded_runtime_headroom_accepted_for_development": bool(c3_training_evidence is not None),
        "requires_closed_loop_actor_critic_before_rl_claim": True,
        "requires_qd_archive_emitter_before_qd_claim": True,
        "candidate_action_decisions_jsonl": _rel(_resolve(args.candidate_action_decisions_jsonl)),
        "training_evidence_manifest": (
            _rel(_resolve(args.training_evidence_manifest)) if c3_training_evidence is not None else ""
        ),
        "training_evidence_manifest_sha256": (
            hashlib.sha256(_resolve(args.training_evidence_manifest).read_bytes()).hexdigest()
            if c3_training_evidence is not None
            else ""
        ),
        "grouped_train_fit_inner_dev_split": c3_split_report,
        "trained_checkpoint": _rel(checkpoint_path),
        "dryrun_row_dir": dryrun_report["row_dir"],
        "device": str(device),
        "decision_count": int(len(rows)),
        "train_decision_count": int(len(train_rows)),
        "validation_decision_count": int(len(val_rows)),
        "inner_dev_decision_count": int(len(val_rows)) if c3_training_evidence is not None else 0,
        "evaluation_split_role": "inner_dev" if c3_training_evidence is not None else "train_side_manifest_holdout",
        "validation64_used": False,
        "blind128_used": False,
        "feature_dim": int(feature_dim),
        "hidden_dim": int(args.hidden_dim),
        "use_pool_context": bool(args.enable_pool_context),
        "epochs": int(args.epochs),
        "best_epoch": int(best_epoch),
        "best_validation": best_validation or {},
        "batch_size": int(args.batch_size),
        "actor_critic_loss_config": asdict(actor_critic_loss_config) if training_is_actor_critic else {},
        "soft_label_weight": float(args.soft_label_weight),
        "soft_label_temperature": float(args.soft_label_temperature),
        "expected_score_weight": float(args.expected_score_weight),
        "fixed_slate_label_balance_weight": float(args.fixed_slate_label_balance_weight),
        "checkpoint_selection": str(args.checkpoint_selection),
        "score_field_preferred": "closed_loop_return_score" if closed_loop_return_dataset_used else "proxy_teacher_score",
        "training_score_field": "closed_loop_return_score" if closed_loop_return_dataset_used else "proxy_teacher_score",
        "legacy_teacher_score_is_proxy_only": True,
        "final_train": final_train,
        "final_validation": final_val,
        "final_inner_dev": final_val if c3_training_evidence is not None else {},
        "history": history,
        "dryrun_report": dryrun_report,
        "claim_boundary": [
            (
                "This is a C3.5 offline critic diagnostic over closed-loop candidate returns; it is not C4 live actor-critic."
                if training_is_actor_critic
                else (
                    "This is offline L2 return-supervised candidate ranking, not actor-critic RL."
                    if closed_loop_return_dataset_used
                    else "This is offline C1/L1 warm-start selector training and authority telemetry dry-run."
                )
            ),
            "Scores are closed_loop_return_score only when --closed-loop-return-labels-jsonl is provided; otherwise they are proxy_teacher_score warm-start labels.",
            (
                "Critic, Q target, and advantage-weighted policy update are present, but this remains an offline diagnostic and cannot satisfy C4."
                if training_is_actor_critic
                else "No critic, advantage, Q target, online RL update, or QD archive/emitter is used here."
            ),
            "It does not prove Isaac live search performance.",
            "It does not prove paper-grade RL success without multi-seed paired validation.",
            "Next step is live runner rewiring so actor-off and actor-on share candidate_set_hash.",
        ],
    }
    _write_json(output_dir / "training_report.json", report)
    _write_json(output_dir / "gate_decision.json", report)
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "trained_checkpoint": report["trained_checkpoint"],
                "dryrun_row_dir": report["dryrun_row_dir"],
                "final_validation": report["final_validation"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-action-decisions-jsonl", required=True)
    parser.add_argument(
        "--closed-loop-return-labels-jsonl",
        default="",
        help="C3 realized-return labels. Their use requires a current C3-development-bound evidence manifest.",
    )
    parser.add_argument("--min-closed-loop-labels-per-decision", type=int, default=2)
    parser.add_argument("--min-closed-loop-labels-total", type=int, default=8)
    parser.add_argument("--min-closed-loop-candidate-sets", type=int, default=3)
    parser.add_argument("--min-actor-critic-labels-total", type=int, default=32)
    parser.add_argument("--min-actor-critic-candidate-sets", type=int, default=8)
    parser.add_argument("--min-actor-critic-runtime-update-indices", type=int, default=3)
    parser.add_argument("--allow-missing-heuristic-default-closed-loop-label", action="store_true")
    parser.add_argument(
        "--allow-diagnostic-closed-loop-labels",
        action="store_true",
        help=(
            "Debug only. Allows labels from disabled forced-candidate hash gates or hash-mismatch joins; "
            "formal C3 and C3.5 diagnostics must not use this."
        ),
    )
    parser.add_argument(
        "--allow-validation-split-input",
        action="store_true",
        help="Debug only. validation64 is normally a gate and must not be used for training.",
    )
    parser.add_argument(
        "--allow-blind-split-input",
        action="store_true",
        help="Debug only. blind64/blind128 are final frozen tests and must not be used for training.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--training-mode",
        choices=["auto", "warm_start", "return_supervised", "offline_critic_diagnostic"],
        default="auto",
        help="auto keeps legacy behavior: proxy warm-start without closed-loop labels, return-supervised with closed-loop labels.",
    )
    parser.add_argument("--max-decisions", type=int, default=0)
    parser.add_argument("--shuffle-rows", action="store_true")
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument(
        "--allow-debug-train-validation-overlap",
        action="store_true",
        help="Debug only. Allows the old one-manifest train=validation plumbing smoke; never a scientific gate.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--enable-pool-context", action="store_true")
    parser.add_argument(
        "--init-checkpoint",
        default="",
        help="Compatible Actor checkpoint. Mandatory for evidence-bound primary C3 training.",
    )
    parser.add_argument(
        "--freeze-trunk-epochs",
        type=int,
        default=0,
        help="Freeze candidate_encoder and descriptor FiLM while fitting the realized-return ranking head.",
    )
    parser.add_argument(
        "--unfrozen-trunk-lr-scale",
        type=float,
        default=0.25,
        help="Learning-rate multiplier for the warm-start trunk after staged unfreezing.",
    )
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=5.0)
    parser.add_argument("--soft-label-weight", type=float, default=0.50)
    parser.add_argument("--soft-label-temperature", type=float, default=0.02)
    parser.add_argument("--expected-score-weight", type=float, default=0.0)
    parser.add_argument(
        "--fixed-slate-label-balance-weight",
        type=float,
        default=0.0,
        help=(
            "Blend inverse within-slate semantic-label frequency weights into warm-start loss. "
            "Use 1.0 for fully balanced fixed-slate counterfactual C1b training; default 0 preserves legacy behavior."
        ),
    )
    parser.add_argument("--actor-critic-q-temperature", type=float, default=0.20)
    parser.add_argument("--actor-critic-q-loss-weight", type=float, default=1.0)
    parser.add_argument("--actor-critic-value-loss-weight", type=float, default=1.0)
    parser.add_argument("--actor-critic-actor-loss-weight", type=float, default=1.0)
    parser.add_argument("--actor-critic-heuristic-prior-kl-weight", type=float, default=0.10)
    parser.add_argument("--actor-critic-entropy-bonus-weight", type=float, default=0.005)
    parser.add_argument(
        "--checkpoint-selection",
        choices=["teacher_score", "top1", "balanced", "fixed_slate", "offline_critic_diagnostic"],
        default="teacher_score",
        help="teacher_score means proxy_teacher_score warm-start selection; it is not closed-loop RL return.",
    )
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument(
        "--training-evidence-manifest",
        default="",
        help="Required with C3 labels; freezes C3 authorization, sources, warm start, and map-disjoint split.",
    )
    parser.add_argument("--max-train-batches-per-epoch", type=int, default=0)
    parser.add_argument("--max-metric-batches", type=int, default=0)
    parser.add_argument("--dryrun-decisions", type=int, default=128)
    parser.add_argument("--min-decisions", type=int, default=32)
    parser.add_argument("--min-validation-top1", type=float, default=0.20)
    parser.add_argument("--min-actor-minus-heuristic-teacher-score", type=float, default=0.0)
    parser.add_argument("--min-descriptor-effect-l1", type=float, default=1.0e-6)
    parser.add_argument("--min-descriptor-top1-change-rate", type=float, default=0.10)
    parser.add_argument(
        "--min-fixed-slate-counterfactual-blocks",
        type=int,
        default=4,
        help=(
            "Minimum public-state blocks containing at least two descriptors over exactly the same "
            "candidate identities, order and features. Prevents proposal-path changes from satisfying "
            "the Actor descriptor-learning gate."
        ),
    )
    parser.add_argument(
        "--min-fixed-slate-label-change-blocks",
        type=int,
        default=2,
        help="Minimum fixed-slate blocks whose best training action changes across descriptors.",
    )
    parser.add_argument(
        "--min-distinct-fixed-slate-hashes",
        type=int,
        default=4,
        help="Minimum genuinely different public CandidateSet feature slates; repeated manifest names do not count.",
    )
    return parser


def main() -> int:
    report = train(build_argparser().parse_args())
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
