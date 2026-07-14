"""Constrained safe-action-set helpers for MARVEL residual selectors."""

from __future__ import annotations

from typing import Any


SAFE_ACTION_SET_CONTRACT = (
    "official_topk_margin constrains selector logits to actions that are valid "
    "under the official MARVEL policy and within top_k plus log-probability "
    "margin of the official top action. This is a smoke/guard mechanism; it is "
    "not an official safety proof without rollout gates."
)


def official_topk_safe_action_mask(
    torch: Any,
    official_logp: Any,
    *,
    top_k: int = 5,
    logp_margin: float = 6.0,
) -> Any:
    """Return a boolean mask for official valid top-k actions within margin."""

    if int(top_k) <= 0:
        raise ValueError("top_k must be positive")
    valid = official_logp > -1.0e7
    action_count = int(official_logp.shape[1])
    k = max(1, min(int(top_k), action_count))
    masked_official = official_logp.masked_fill(~valid, -1.0e9)
    top_values, top_indices = torch.topk(masked_official, k=k, dim=1)
    best = top_values[:, 0:1]
    within_margin = top_values >= (best - float(logp_margin))
    safe_mask = torch.zeros_like(valid, dtype=torch.bool)
    safe_mask.scatter_(1, top_indices, within_margin)
    safe_mask.scatter_(1, top_indices[:, 0:1], torch.ones_like(top_indices[:, 0:1], dtype=torch.bool))
    return safe_mask & valid


def constrain_logp_to_official_safe_action_set(
    torch: Any,
    *,
    official_logp: Any,
    selector_logp: Any,
    top_k: int = 5,
    logp_margin: float = 6.0,
) -> Any:
    """Project selector distribution onto the official safe-action set."""

    safe_mask = official_topk_safe_action_mask(
        torch,
        official_logp,
        top_k=int(top_k),
        logp_margin=float(logp_margin),
    )
    constrained_logits = selector_logp.masked_fill(~safe_mask, -1.0e9)
    return torch.nn.functional.log_softmax(constrained_logits, dim=1)


def official_top1_gap(torch: Any, official_logp: Any) -> Any:
    """Return the valid-action log-probability gap between official top-1/top-2."""

    valid = official_logp > -1.0e7
    action_count = int(official_logp.shape[1])
    if action_count <= 1:
        return torch.zeros((int(official_logp.shape[0]),), device=official_logp.device, dtype=official_logp.dtype)
    masked_official = official_logp.masked_fill(~valid, -1.0e9)
    top_values, _ = torch.topk(masked_official, k=min(2, action_count), dim=1)
    if int(top_values.shape[1]) < 2:
        return torch.zeros((int(official_logp.shape[0]),), device=official_logp.device, dtype=official_logp.dtype)
    return top_values[:, 0] - top_values[:, 1]


def apply_official_gap_fallback(
    torch: Any,
    *,
    official_logp: Any,
    selector_logp: Any,
    gap_threshold: float | None,
) -> Any:
    """Force official top-1 when the official policy is above a confidence gap."""

    if gap_threshold is None or float(gap_threshold) <= 0.0:
        return selector_logp
    gap = official_top1_gap(torch, official_logp)
    fallback_rows = gap >= float(gap_threshold)
    if not bool(fallback_rows.any().detach().cpu().item()):
        return selector_logp
    official_action = official_logp.argmax(dim=1, keepdim=True)
    official_one_hot = torch.full_like(selector_logp, -1.0e9)
    official_one_hot.scatter_(1, official_action, 0.0)
    return torch.where(fallback_rows.view(-1, 1), official_one_hot, selector_logp)


def safe_action_set_stats(torch: Any, official_logp: Any, *, top_k: int, logp_margin: float) -> dict[str, float]:
    safe_mask = official_topk_safe_action_mask(
        torch,
        official_logp,
        top_k=int(top_k),
        logp_margin=float(logp_margin),
    )
    counts = safe_mask.float().sum(dim=1)
    return {
        "mean_safe_action_count": float(counts.mean().detach().cpu().item()),
        "min_safe_action_count": float(counts.min().detach().cpu().item()),
        "max_safe_action_count": float(counts.max().detach().cpu().item()),
    }
