"""Run a minimum official MARVEL no-degrade smoke for O/P/Q-lite wrappers.

This is a tiny execution smoke, not a MARVEL weak gate.  It checks whether the
trained lite adapters can be inserted into the unmodified official TestWorker
path without invalid actions or immediate explored/safety collapse on a very
small map set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping, Sequence


CANDIDATE_FEATURE_ORDER = (
    "predicted_compactness_delta",
    "predicted_dispersion_delta",
    "predicted_communication_margin_delta",
    "predicted_aggressiveness_delta",
    "frontier_cluster_id",
    "relative_agent_centroid_offset",
    "relative_neighbor_connectivity",
    "candidate_step_length",
    "candidate_heading_change",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--o-checkpoint", default="paper_notes/marvel_opq_20260626_o_lite_descriptor_affinity_m3_retention/marvel_o_lite_descriptor_affinity_adapter.pt")
    parser.add_argument("--p-checkpoint", default="paper_notes/marvel_opq_20260626_p_lite_descriptor_sequence_affinity_m3_affinity_patch/marvel_p_lite_descriptor_sequence_affinity.pt")
    parser.add_argument("--q-checkpoint", default="paper_notes/marvel_opq_20260626_q_lite_role_retention_m3/marvel_q_lite_role_retention.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_lite_no_degrade_smoke")
    parser.add_argument("--map-indices", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-episode-step", type=int, default=8)
    parser.add_argument("--num-sim-steps", type=int, default=1)
    parser.add_argument("--n-agent", type=int, default=6)
    parser.add_argument("--fov", type=int, default=120)
    parser.add_argument("--sensor-range", type=float, default=10.0)
    parser.add_argument("--utility-range", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--include-zero-desc", action="store_true", help="Add a zero-descriptor ablation variant for descriptor-causality audits.")
    parser.add_argument("--o-logit-delta-scale", type=float, default=1.0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_mean(values: Sequence[Any]) -> float:
    rows: list[float] = []
    for value in values:
        try:
            number = float(value)
        except Exception:
            continue
        if math.isfinite(number):
            rows.append(number)
    return float(sum(rows) / len(rows)) if rows else 0.0


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_grounding(path: Path) -> dict[str, Any]:
    payload = json.loads((path / "descriptor_distribution_report.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"grounding report is not an object: {path}")
    if not bool(payload.get("g0_pass", False) or payload.get("g0_redesign_pass", False)):
        raise RuntimeError(f"G0 descriptor grounding did not pass: {path}")
    return payload


def _clip_desc(values: Sequence[Any]) -> list[float]:
    out: list[float] = []
    for value in list(values)[:4]:
        try:
            number = float(value)
        except Exception:
            number = 0.0
        out.append(max(0.0, min(1.0, number)))
    while len(out) < 4:
        out.append(0.0)
    return out


def _feasible_bounds(grounding: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    envelope = grounding.get("feasible_envelope")
    if not isinstance(envelope, Mapping):
        envelope = grounding.get("descriptor_feasible_envelope")
    if isinstance(envelope, Mapping):
        lo = _clip_desc(envelope.get("minimum") or [0.0, 0.0, 0.0, 0.0])
        hi = _clip_desc(envelope.get("maximum") or [1.0, 1.0, 1.0, 1.0])
        return lo, hi
    return [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]


def _clamp_to_feasible(values: Sequence[Any], grounding: Mapping[str, Any]) -> list[float]:
    clipped = _clip_desc(values)
    lo, hi = _feasible_bounds(grounding)
    return [max(float(lo[i]), min(float(hi[i]), float(clipped[i]))) for i in range(4)]


def _desc_variants(grounding: Mapping[str, Any], delta: Sequence[float]) -> dict[str, list[float]]:
    neutral = _clip_desc(grounding.get("neutral_desc") or [0.0, 0.0, 0.0, 0.0])
    nonneutral = _clamp_to_feasible([neutral[i] + float(delta[i]) for i in range(4)], grounding)
    axes = grounding.get("descriptor_axes") or []
    if any(str(axis) == "agent_spread_on_graph" for axis in axes):
        shuffled = [nonneutral[0], nonneutral[3], nonneutral[1], nonneutral[2]]
    else:
        shuffled = [nonneutral[2], nonneutral[1], nonneutral[0], nonneutral[3]]
    return {
        "zero": [0.0, 0.0, 0.0, 0.0],
        "neutral": neutral,
        "nonneutral": nonneutral,
        "shuffled": _clip_desc(shuffled),
    }


def _metric_payload_from_worker(worker: Any, metrics: Mapping[str, Any], *, sensor_range: float, previous_explored_rate: float) -> dict[str, Any]:
    from scripts.collect_marvel_opq_lite_replay import _episode_metric_payload

    return _episode_metric_payload(
        metrics,
        selected_locations=_jsonable(worker.env.robot_locations),
        candidate_feature_samples=[],
        sensor_range=float(sensor_range),
        previous_explored_rate=float(previous_explored_rate),
    )


def _realized_descriptor_from_payload(grounding: Mapping[str, Any], payload: Mapping[str, Any]) -> tuple[float, float, float, float]:
    axes = grounding.get("descriptor_axes") or []
    if any(str(axis) == "agent_spread_on_graph" for axis in axes):
        from method.marvel_descriptor_redesign import redesigned_descriptor_from_episode

        return redesigned_descriptor_from_episode({"episode": payload})
    from method.marvel_descriptor_grounding import realized_descriptor_from_episode

    return realized_descriptor_from_episode({"episode": payload})


def _candidate_feature_tensor(torch: Any, observation: Sequence[Any], valid_mask: Any, *, action_count: int, device: Any) -> Any:
    from method.marvel_descriptor_replay import action_semantics_contract
    from scripts.collect_marvel_opq_lite_replay import _candidate_feature_matrix, _transition_feature_rows

    valid = [bool(value) for value in valid_mask.detach().cpu().reshape(-1).tolist()]
    semantics = action_semantics_contract(observation, valid)
    actions = semantics.get("actions", []) if isinstance(semantics, dict) else []
    rows = _transition_feature_rows(actions if isinstance(actions, list) else [])
    tensor = _candidate_feature_matrix(torch, rows, device=device)
    if int(tensor.shape[0]) < int(action_count):
        pad = torch.zeros(
            int(action_count) - int(tensor.shape[0]),
            int(tensor.shape[1]),
            dtype=tensor.dtype,
            device=device,
        )
        tensor = torch.cat((tensor, pad), dim=0)
    if int(tensor.shape[0]) > int(action_count):
        tensor = tensor[: int(action_count)]
    return tensor.unsqueeze(0)


def _pad_actions(torch: Any, value: Any, width: int, *, pad_value: float = -1.0e8) -> Any:
    if int(value.shape[0]) >= int(width):
        return value[: int(width)]
    pad = torch.full((int(width) - int(value.shape[0]),), float(pad_value), dtype=value.dtype, device=value.device)
    return torch.cat((value, pad), dim=0)


def _pad_matrix(torch: Any, value: Any, width: int) -> Any:
    if int(value.shape[0]) >= int(width):
        return value[: int(width)]
    pad = torch.zeros(int(width) - int(value.shape[0]), int(value.shape[1]), dtype=value.dtype, device=value.device)
    return torch.cat((value, pad), dim=0)


def _current_mask_from_logp(logp: Any) -> Any:
    return logp > -1.0e7


def _append_feature_delta(extra_stats: dict[str, list[float]], features: Any, selected_action: int, official_action: int) -> None:
    if hasattr(features, "detach"):
        tensor = features.detach()
    else:
        return
    if tensor.dim() == 3:
        tensor = tensor[0]
    if tensor.dim() != 2:
        return
    if not (0 <= int(selected_action) < int(tensor.shape[0]) and 0 <= int(official_action) < int(tensor.shape[0])):
        return
    selected = tensor[int(selected_action)].float()
    official = tensor[int(official_action)].float()
    delta = selected - official
    for index, name in enumerate(CANDIDATE_FEATURE_ORDER[: int(tensor.shape[1])]):
        extra_stats.setdefault(f"selected_feature_{name}", []).append(float(selected[index].detach().cpu().item()))
        extra_stats.setdefault(f"official_feature_{name}", []).append(float(official[index].detach().cpu().item()))
        extra_stats.setdefault(f"selected_minus_official_{name}", []).append(float(delta[index].detach().cpu().item()))


class OfficialPolicyWrapper:
    def __init__(self, *, base_policy: Any, torch: Any) -> None:
        self.base_policy = base_policy
        self.torch = torch
        self.call_count = 0
        self.mask_violation_count = 0
        self.action_change_count = 0
        self.action_count = 0
        self.extra_stats: dict[str, list[float]] = {}

    def eval(self) -> "OfficialPolicyWrapper":
        self.base_policy.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        with self.torch.no_grad():
            logp = self.base_policy(*observation)
            valid = _current_mask_from_logp(logp)
            selected = logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_count += int(logp.shape[0])
            self.call_count += int(logp.shape[0])
            return logp


class OLiteExecutionWrapper(OfficialPolicyWrapper):
    def __init__(
        self,
        *,
        base_policy: Any,
        adapter: Any,
        desc_prime: Sequence[float],
        logit_delta_scale: float,
        torch: Any,
        device: Any,
    ) -> None:
        super().__init__(base_policy=base_policy, torch=torch)
        self.adapter = adapter
        self.desc_prime = [float(x) for x in desc_prime[:4]]
        self.logit_delta_scale = float(logit_delta_scale)
        self.device = device
        self.extra_stats = {"mean_abs_logp_delta": [], "candidate_delta_norm": [], "query_delta_norm": []}

    def eval(self) -> "OLiteExecutionWrapper":
        super().eval()
        self.adapter.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        from scripts.collect_marvel_opq_lite_replay import _official_policy_with_pointer_features

        with self.torch.no_grad():
            base_logp, current, keys = _official_policy_with_pointer_features(self.base_policy, observation)
            valid = _current_mask_from_logp(base_logp)
            action_count = int(base_logp.shape[1])
            features = _candidate_feature_tensor(
                self.torch,
                observation,
                valid[0],
                action_count=action_count,
                device=base_logp.device,
            )
            desc = self.torch.tensor(self.desc_prime, dtype=self.torch.float32, device=base_logp.device).reshape(1, -1)
            out = self.adapter(
                current,
                keys,
                desc,
                features,
                valid,
                base_logp,
            )
            if abs(self.logit_delta_scale - 1.0) > 1.0e-12:
                logits = base_logp + float(self.logit_delta_scale) * (out.logits - base_logp)
                logits = logits.masked_fill(~valid, -1.0e8)
                logp = self.torch.nn.functional.log_softmax(logits, dim=-1)
            else:
                logp = out.logp
            selected = logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_change_count += int((logp.argmax(dim=-1) != base_logp.argmax(dim=-1)).sum().detach().cpu().item())
            _append_feature_delta(
                self.extra_stats,
                features,
                int(logp.argmax(dim=-1).detach().cpu().item()),
                int(base_logp.argmax(dim=-1).detach().cpu().item()),
            )
            self.action_count += int(base_logp.shape[0])
            self.call_count += int(base_logp.shape[0])
            delta = (logp - base_logp).masked_select(valid)
            self.extra_stats["mean_abs_logp_delta"].append(float(delta.abs().mean().detach().cpu().item()) if delta.numel() else 0.0)
            self.extra_stats["candidate_delta_norm"].append(float(out.candidate_delta_norm))
            self.extra_stats["query_delta_norm"].append(float(out.query_delta_norm))
            return logp


class PLiteExecutionWrapper(OfficialPolicyWrapper):
    def __init__(self, *, base_policy: Any, model: Any, desc_prime: Sequence[float], max_actions: int, horizon: int, torch: Any, device: Any) -> None:
        super().__init__(base_policy=base_policy, torch=torch)
        self.model = model
        self.desc_prime = [float(x) for x in desc_prime[:4]]
        self.max_actions = int(max_actions)
        self.horizon = int(horizon)
        self.device = device
        self.previous_action = self.max_actions
        self.extra_stats = {"mean_abs_logp_delta": []}

    def eval(self) -> "PLiteExecutionWrapper":
        super().eval()
        self.model.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        from scripts.collect_marvel_opq_lite_replay import _official_policy_with_pointer_features

        with self.torch.no_grad():
            base_logp, current, keys = _official_policy_with_pointer_features(self.base_policy, observation)
            valid = _current_mask_from_logp(base_logp)
            action_count = int(base_logp.shape[1])
            features = _candidate_feature_tensor(
                self.torch,
                observation,
                valid[0],
                action_count=action_count,
                device=base_logp.device,
            ).squeeze(0)
            padded_features = _pad_matrix(self.torch, features, self.max_actions)
            padded_keys = _pad_matrix(self.torch, keys[0], self.max_actions)
            padded_mask = _pad_actions(self.torch, valid[0].bool(), self.max_actions, pad_value=0.0).bool()
            desc = self.torch.tensor(self.desc_prime, dtype=self.torch.float32, device=base_logp.device).reshape(1, -1)
            batch = {
                "graph_context": current.reshape(1, -1),
                "previous_actions": self.torch.full((1, self.horizon), int(self.previous_action), dtype=self.torch.long, device=base_logp.device),
                "desc_prime": desc,
                "valid_action_masks": padded_mask.reshape(1, 1, self.max_actions).expand(1, self.horizon, self.max_actions),
                "candidate_descriptor_features": padded_features.reshape(1, 1, self.max_actions, -1).expand(1, self.horizon, self.max_actions, -1),
                "candidate_action_embeddings": padded_keys.reshape(1, 1, self.max_actions, -1).expand(1, self.horizon, self.max_actions, -1),
            }
            out = self.model(**batch)
            logp = out.logp[:, 0, :action_count]
            logp = logp.masked_fill(~valid, -1.0e8)
            logp = self.torch.nn.functional.log_softmax(logp, dim=-1)
            selected = logp.argmax(dim=-1, keepdim=True)
            selected_index = int(selected.detach().cpu().item())
            self.previous_action = selected_index if selected_index < self.max_actions else self.max_actions
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_change_count += int((logp.argmax(dim=-1) != base_logp.argmax(dim=-1)).sum().detach().cpu().item())
            _append_feature_delta(
                self.extra_stats,
                features,
                int(logp.argmax(dim=-1).detach().cpu().item()),
                int(base_logp.argmax(dim=-1).detach().cpu().item()),
            )
            self.action_count += int(base_logp.shape[0])
            self.call_count += int(base_logp.shape[0])
            delta = (logp - base_logp).masked_select(valid)
            self.extra_stats["mean_abs_logp_delta"].append(float(delta.abs().mean().detach().cpu().item()) if delta.numel() else 0.0)
            return logp


class QLiteExecutionWrapper(OfficialPolicyWrapper):
    def __init__(self, *, base_policy: Any, model: Any, desc_prime: Sequence[float], torch: Any, device: Any) -> None:
        super().__init__(base_policy=base_policy, torch=torch)
        self.model = model
        self.desc_prime = [float(x) for x in desc_prime[:4]]
        self.device = device
        self.extra_stats = {"role_entropy": [], "role_delta_norm": [], "role_effect_l1": []}

    def eval(self) -> "QLiteExecutionWrapper":
        super().eval()
        self.model.eval()
        return self

    def __call__(self, *observation: Any) -> Any:
        from scripts.collect_marvel_opq_lite_replay import _official_policy_with_pointer_features

        with self.torch.no_grad():
            base_logp, current, _keys = _official_policy_with_pointer_features(self.base_policy, observation)
            valid = _current_mask_from_logp(base_logp)
            action_count = int(base_logp.shape[1])
            q_action_count = int(self.model.action_adapter.scorer.out_features)
            if action_count > q_action_count:
                selected = base_logp.argmax(dim=-1, keepdim=True)
                self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
                self.action_count += int(base_logp.shape[0])
                self.call_count += int(base_logp.shape[0])
                self.extra_stats.setdefault("fallback_to_official_rate", []).append(1.0)
                return base_logp
            features = _candidate_feature_tensor(
                self.torch,
                observation,
                valid[0],
                action_count=action_count,
                device=base_logp.device,
            ).squeeze(0)
            candidate_mean = features.mean(dim=0)
            desc = self.torch.tensor(self.desc_prime, dtype=self.torch.float32, device=base_logp.device).reshape(1, -1)
            current_flat = current.reshape(1, -1)
            agent_state = self.torch.cat(
                (
                    current_flat,
                    self.torch.zeros(1, 1, dtype=self.torch.float32, device=base_logp.device),
                    self.torch.tensor([[float(self.call_count) / 32.0]], dtype=self.torch.float32, device=base_logp.device),
                    self.torch.tensor([[float(action_count) / max(1.0, float(action_count))]], dtype=self.torch.float32, device=base_logp.device),
                    self.torch.tensor([[float(valid.sum().item()) / max(1.0, float(action_count))]], dtype=self.torch.float32, device=base_logp.device),
                ),
                dim=-1,
            ).reshape(1, 1, -1)
            padded_valid = _pad_actions(self.torch, valid[0].bool(), q_action_count, pad_value=0.0).reshape(1, 1, -1).bool()
            padded_base_logp = _pad_actions(self.torch, base_logp[0], q_action_count, pad_value=-1.0e8).reshape(1, 1, -1)
            out = self.model(
                desc_prime=desc,
                node_features=current_flat.reshape(1, 1, -1),
                frontier_distribution=candidate_mean.reshape(1, 1, -1),
                agent_state=agent_state,
                base_agent_feature=current_flat.reshape(1, 1, -1),
                valid_action_mask=padded_valid,
                base_logits=padded_base_logp,
            )
            neutral_out = self.model(
                desc_prime=self.torch.zeros_like(desc),
                node_features=current_flat.reshape(1, 1, -1),
                frontier_distribution=candidate_mean.reshape(1, 1, -1),
                agent_state=agent_state,
                base_agent_feature=current_flat.reshape(1, 1, -1),
                valid_action_mask=padded_valid,
                base_logits=padded_base_logp,
            )
            logp = out.logp.reshape(1, -1)[:, :action_count]
            selected = logp.argmax(dim=-1, keepdim=True)
            self.mask_violation_count += int((~valid).gather(1, selected).sum().detach().cpu().item())
            self.action_change_count += int((logp.argmax(dim=-1) != base_logp.argmax(dim=-1)).sum().detach().cpu().item())
            _append_feature_delta(
                self.extra_stats,
                features,
                int(logp.argmax(dim=-1).detach().cpu().item()),
                int(base_logp.argmax(dim=-1).detach().cpu().item()),
            )
            self.action_count += int(base_logp.shape[0])
            self.call_count += int(base_logp.shape[0])
            self.extra_stats["role_entropy"].append(float(out.role_entropy))
            self.extra_stats["role_delta_norm"].append(float(out.role_delta_norm))
            self.extra_stats["role_effect_l1"].append(float((out.role_weights - neutral_out.role_weights).abs().mean().detach().cpu().item()))
            self.extra_stats.setdefault("fallback_to_official_rate", []).append(0.0)
            return logp


def _wrapper_stats(wrapper: OfficialPolicyWrapper) -> dict[str, Any]:
    out = {
        "policy_call_count": int(wrapper.call_count),
        "action_count": int(wrapper.action_count),
        "action_change_rate_vs_official": float(wrapper.action_change_count / max(1, wrapper.action_count)),
        "mask_violation_count": int(wrapper.mask_violation_count),
        "mask_violation_rate": float(wrapper.mask_violation_count / max(1, wrapper.action_count)),
    }
    for key, values in wrapper.extra_stats.items():
        out[key] = _safe_mean(values)
    return out


def _compact_metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    overlap_hist = metrics.get("overlap_ratio_history", [])
    return {
        "explored_rate": float(metrics.get("explored_rate", 0.0)),
        "success_rate": 1.0 if bool(metrics.get("success_rate", False)) else 0.0,
        "travel_dist": float(metrics.get("travel_dist", 0.0)),
        "mean_overlap_ratio": _safe_mean(overlap_hist if isinstance(overlap_hist, list) else []),
    }


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    compact = [row.get("compact_metrics", {}) for row in rows]
    return {
        "episode_count": float(len(rows)),
        "mean_explored_rate": _safe_mean([row.get("explored_rate", 0.0) for row in compact if isinstance(row, Mapping)]),
        "mean_success_rate": _safe_mean([row.get("success_rate", 0.0) for row in compact if isinstance(row, Mapping)]),
        "mean_travel_dist": _safe_mean([row.get("travel_dist", 0.0) for row in compact if isinstance(row, Mapping)]),
        "mean_overlap_ratio": _safe_mean([row.get("mean_overlap_ratio", 0.0) for row in compact if isinstance(row, Mapping)]),
        "mean_mask_violation_rate": _safe_mean([row.get("wrapper_stats", {}).get("mask_violation_rate", 1.0) for row in rows if isinstance(row.get("wrapper_stats"), Mapping)]),
        "mean_action_change_rate_vs_official": _safe_mean([row.get("wrapper_stats", {}).get("action_change_rate_vs_official", 0.0) for row in rows if isinstance(row.get("wrapper_stats"), Mapping)]),
        "mean_realized_landing_l2": _safe_mean([row.get("landing_error", 0.0) for row in rows]),
    }


def _build_policy_factory(
    *,
    route: str,
    desc_prime: Sequence[float],
    torch: Any,
    device: Any,
    official_checkpoint: Mapping[str, Any],
    policy_cls: Any,
    tp: Any,
    o_payload: Mapping[str, Any],
    p_payload: Mapping[str, Any],
    q_payload: Mapping[str, Any],
    o_logit_delta_scale: float,
) -> Any:
    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter
    from method.marvel_p_lite_sequence_recovery import MarvelPLiteSequenceRecovery
    from method.marvel_q_lite_role_adapter import MarvelQLiteRoleAdapter

    def fresh_base_policy() -> Any:
        policy = policy_cls(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        policy.load_state_dict(official_checkpoint["policy_model"])
        policy.eval()
        return policy

    if route == "official":
        return lambda: OfficialPolicyWrapper(base_policy=fresh_base_policy(), torch=torch).eval()

    if route == "O":
        o_report = o_payload.get("report", {})
        cache_meta = o_payload.get("cache_metadata", {})
        embedding_dim = int(cache_meta.get("embedding_dim", tp.EMBEDDING_DIM)) if "embedding_dim" in cache_meta else int(tp.EMBEDDING_DIM)
        candidate_dim = len(cache_meta.get("candidate_feature_order", [])) or 9
        adapter = MarvelOLitePointerAdapter(embedding_dim=embedding_dim, candidate_feature_dim=candidate_dim).to(device)
        adapter.load_state_dict(o_payload["adapter_state_dict"])
        adapter.eval()
        return lambda: OLiteExecutionWrapper(
            base_policy=fresh_base_policy(),
            adapter=adapter,
            desc_prime=desc_prime,
            logit_delta_scale=float(o_logit_delta_scale),
            torch=torch,
            device=device,
        ).eval()

    if route == "P":
        p_report = dict(p_payload.get("report", {}))
        if "embedding_dim" not in p_report and p_report.get("base_p_checkpoint"):
            base_p = torch.load(Path(str(p_report["base_p_checkpoint"])), map_location="cpu")
            merged = dict(base_p.get("report", {}))
            merged.update(p_report)
            p_report = merged
        model = MarvelPLiteSequenceRecovery(
            embedding_dim=int(p_report["embedding_dim"]),
            action_count=int(p_report["max_actions"]),
            horizon=int(p_report["horizon"]),
            candidate_feature_dim=int(p_report["candidate_feature_dim"]),
            hidden_dim=int(p_report.get("hidden_dim", 192)),
        ).to(device)
        model.load_state_dict(p_payload["model_state_dict"], strict=False)
        model.eval()
        return lambda: PLiteExecutionWrapper(
            base_policy=fresh_base_policy(),
            model=model,
            desc_prime=desc_prime,
            max_actions=int(p_report["max_actions"]),
            horizon=int(p_report["horizon"]),
            torch=torch,
            device=device,
        ).eval()

    if route == "Q":
        q_report = q_payload["report"]
        model = MarvelQLiteRoleAdapter(
            node_dim=int(q_report["embedding_dim"]),
            frontier_dim=int(q_report["candidate_feature_dim"]),
            agent_state_dim=int(q_report["agent_state_dim"]),
            action_count=int(q_report["max_actions"]),
            embedding_dim=int(q_report["embedding_dim"]),
            num_roles=int(q_report["num_roles"]),
        ).to(device)
        model.load_state_dict(q_payload["model_state_dict"])
        model.eval()
        return lambda: QLiteExecutionWrapper(
            base_policy=fresh_base_policy(),
            model=model,
            desc_prime=desc_prime,
            torch=torch,
            device=device,
        ).eval()

    raise ValueError(f"unknown route {route}")


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ-Lite No-Degrade Smoke",
        "",
        f"OK: `{report.get('ok')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"weak_gate_started: `{report.get('weak_gate_started')}`",
        f"paper_table_eligible: `{report.get('paper_table_eligible')}`",
        "",
        "| Route | Desc | Episodes | Explored | Success | Overlap | Action Change | Mask Violation | No-Degrade Smoke |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, aggregate in sorted((report.get("aggregates") or {}).items()):
        route, desc_name = str(key).split(":", 1)
        lines.append(
            "| "
            f"`{route}` | `{desc_name}` | "
            f"{float(aggregate.get('episode_count', 0.0)):.0f} | "
            f"{float(aggregate.get('mean_explored_rate', 0.0)):.4f} | "
            f"{float(aggregate.get('mean_success_rate', 0.0)):.4f} | "
            f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.4f} | "
            f"{float(aggregate.get('mean_action_change_rate_vs_official', 0.0)):.4f} | "
            f"{float(aggregate.get('mean_mask_violation_rate', 1.0)):.4f} | "
            f"`{aggregate.get('no_degrade_smoke_pass')}` |"
        )
    lines.extend(
        [
            "",
            "Boundary: this is a tiny official TestWorker execution smoke for adapter insertion only. It is not a weak gate, not a baseline comparison, and not paper-table evidence.",
        ]
    )
    if report.get("notes"):
        lines.extend(["", "## Notes", ""])
        for note in report.get("notes", []):
            lines.append(f"- {note}")
    if report.get("error"):
        lines.extend(["", f"Error: `{report.get('error')}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()

    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = _resolve(args.marvel_root)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    desc_variants = _desc_variants(grounding, args.desc_delta)
    descriptor_axes = [str(axis) for axis in grounding.get("descriptor_axes", [])] or [
        "compactness",
        "dispersion",
        "communication",
        "aggressiveness",
    ]
    accepted_dims = [
        str(row.get("name"))
        for row in grounding.get("dimensions", [])
        if isinstance(row, Mapping) and bool(row.get("accepted", False))
    ]
    diagnostic_dims = [
        str(row.get("name"))
        for row in grounding.get("dimensions", [])
        if isinstance(row, Mapping) and not bool(row.get("accepted", False))
    ]

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_opq_lite_no_degrade_smoke_v1",
        "purpose": "minimum_official_testworker_adapter_execution_smoke_only",
        "official_rollouts_started": True,
        "training_started": False,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "paper_table_eligible": False,
        "b80_b120_b160_allowed": False,
        "marvel_root": str(marvel_root),
        "descriptor_grounding_dir": str(_resolve(args.descriptor_grounding_dir)),
        "descriptor_axes": descriptor_axes,
        "accepted_descriptor_dimensions": accepted_dims,
        "diagnostic_descriptor_dimensions": diagnostic_dims,
        "desc_variants": desc_variants,
        "config": vars(args),
        "ok": False,
    }

    old_cwd = Path.cwd()
    try:
        os.environ.setdefault("MPLBACKEND", "Agg")
        os.chdir(marvel_root)
        sys.path.insert(0, str(marvel_root))

        import numpy as np
        import torch
        import test_parameter as tp
        import utils.test_worker as tw
        from utils.model import PolicyNet

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        device = torch.device(args.device)
        checkpoint_path = marvel_root / tp.load_path / "checkpoint.pth"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        o_payload = torch.load(_resolve(args.o_checkpoint), map_location="cpu")
        p_payload = torch.load(_resolve(args.p_checkpoint), map_location="cpu")
        q_payload = torch.load(_resolve(args.q_checkpoint), map_location="cpu")

        map_order = list(os.listdir("maps_test"))
        for map_index in args.map_indices:
            if int(map_index) < 0 or int(map_index) >= len(map_order):
                raise ValueError(f"map index {map_index} outside maps_test size {len(map_order)}")

        tw.SAVE_GIFS = bool(args.save_gifs)
        tp.SAVE_GIFS = bool(args.save_gifs)
        tw.MAX_EPISODE_STEP = int(args.max_episode_step)
        tw.NUM_SIM_STEPS = int(args.num_sim_steps)
        tp.MAX_EPISODE_STEP = int(args.max_episode_step)
        tp.NUM_SIM_STEPS = int(args.num_sim_steps)

        routes: list[tuple[str, str, list[float]]] = [("official", "neutral", desc_variants["neutral"])]
        desc_names = ["neutral", "nonneutral", "shuffled"]
        if bool(args.include_zero_desc):
            desc_names.append("zero")
        for route in ("O", "P", "Q"):
            for desc_name in desc_names:
                routes.append((route, desc_name, desc_variants[desc_name]))

        rows: list[dict[str, Any]] = []
        start_time = time.time()
        for route, desc_name, desc_prime in routes:
            factory = _build_policy_factory(
                route=route,
                desc_prime=desc_prime,
                torch=torch,
                device=device,
                official_checkpoint=checkpoint,
                policy_cls=PolicyNet,
                tp=tp,
                o_payload=o_payload,
                p_payload=p_payload,
                q_payload=q_payload,
                o_logit_delta_scale=float(args.o_logit_delta_scale),
            )
            for map_index in args.map_indices:
                for repeat in range(int(args.repeats)):
                    episode_seed = (
                        int(args.seed)
                        + 1009 * int(map_index)
                        + 97 * int(repeat)
                    )
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    torch.manual_seed(episode_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(episode_seed)

                    policy = factory()
                    worker = tw.TestWorker(
                        meta_agent_id=0,
                        policy_net=policy,
                        global_step=int(map_index),
                        n_agent=int(args.n_agent),
                        fov=int(args.fov),
                        sensor_range=float(args.sensor_range),
                        utility_range=float(args.utility_range),
                        device=device,
                        save_image=bool(args.save_gifs),
                        greedy=True,
                    )
                    initial_explored_rate = float(worker.env.explored_rate)
                    worker.run_episode()
                    raw_metrics = _jsonable(worker.perf_metrics)
                    compact_metrics = _compact_metrics(raw_metrics if isinstance(raw_metrics, Mapping) else {})
                    descriptor_payload = _metric_payload_from_worker(
                        worker,
                        raw_metrics if isinstance(raw_metrics, Mapping) else {},
                        sensor_range=float(args.sensor_range),
                        previous_explored_rate=initial_explored_rate,
                    )
                    realized = _realized_descriptor_from_payload(grounding, descriptor_payload)
                    landing = math.sqrt(
                        sum((float(desc_prime[i]) - float(realized[i])) ** 2 for i in range(4)) / 4.0
                    )
                    rows.append(
                        {
                            "route": route,
                            "desc_name": desc_name,
                            "desc_prime": list(desc_prime),
                            "map_index": int(map_index),
                            "map_file": str(map_order[int(map_index)]),
                            "repeat": int(repeat),
                            "seed": int(episode_seed),
                            "raw_metrics": raw_metrics,
                            "compact_metrics": compact_metrics,
                            "descriptor_metric_payload": descriptor_payload,
                            "realized_descriptor_episode": list(realized),
                            "landing_error": float(landing),
                            "wrapper_stats": _wrapper_stats(policy),
                        }
                    )

        official_key = "official:neutral"
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(f"{row['route']}:{row['desc_name']}", []).append(row)
        aggregates = {key: _aggregate(value) for key, value in grouped.items()}
        official_explored = float(aggregates.get(official_key, {}).get("mean_explored_rate", 0.0))
        official_success = float(aggregates.get(official_key, {}).get("mean_success_rate", 0.0))
        for key, aggregate in aggregates.items():
            if key == official_key:
                aggregate["no_degrade_smoke_pass"] = bool(
                    aggregate.get("mean_mask_violation_rate", 1.0) == 0.0
                    and aggregate.get("mean_explored_rate", 0.0) >= max(0.0, official_explored * 0.90)
                )
            else:
                aggregate["delta_explored_vs_official"] = float(aggregate.get("mean_explored_rate", 0.0) - official_explored)
                aggregate["delta_success_vs_official"] = float(aggregate.get("mean_success_rate", 0.0) - official_success)
                aggregate["no_degrade_smoke_pass"] = bool(
                    aggregate.get("mean_mask_violation_rate", 1.0) == 0.0
                    and aggregate.get("mean_explored_rate", 0.0) >= max(0.0, official_explored * 0.90)
                )
        route_ready = {
            key: bool(value.get("no_degrade_smoke_pass", False))
            for key, value in aggregates.items()
            if key != official_key
        }
        report.update(
            {
                "ok": bool(aggregates.get(official_key, {}).get("no_degrade_smoke_pass", False))
                and all(route_ready.values()),
                "elapsed_s": time.time() - start_time,
                "checkpoint_path": str(checkpoint_path),
                "checkpoint_hash": _sha256(checkpoint_path),
                "checkpoint_episode": int(checkpoint.get("episode", -1)),
                "policy_checkpoints": {
                    "O": str(_resolve(args.o_checkpoint)),
                    "P": str(_resolve(args.p_checkpoint)),
                    "Q": str(_resolve(args.q_checkpoint)),
                },
                "map_order_sample": [str(map_order[int(idx)]) for idx in args.map_indices],
                "episodes": rows,
                "aggregates": aggregates,
                "route_ready_for_next_minimum_gate": route_ready,
                "claim_boundary": (
                    "Minimum official TestWorker no-degrade smoke only. "
                    "This is not a weak gate, not a strong baseline comparison, "
                    "not paper-table evidence, and not a route winner decision."
                ),
                "notes": [
                    "Dispersion remains diagnostic and is not accepted as a main descriptor dimension.",
                    "P-lite online wrapper executes only the first token of its recovery head; no diffusion or free segment generation is started.",
                    "Q-lite has role-level descriptor effect only; action-level descriptor control is not claimed here.",
                ],
            }
        )
    except Exception as exc:
        report.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        )
    finally:
        os.chdir(old_cwd)

    json_path = output_dir / "marvel_opq_lite_no_degrade_smoke.json"
    md_path = output_dir / "marvel_opq_lite_no_degrade_smoke.md"
    json_path.write_text(json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(md_path, _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": bool(report.get("ok", False)), "episodes": len(report.get("episodes", []))}, indent=2, ensure_ascii=False))
    return 0 if bool(report.get("ok", False)) or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
