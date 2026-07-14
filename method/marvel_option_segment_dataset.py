"""Offline dataset contract for MARVEL option-segment OPQ continuation.

The dataset is intentionally small and audit-first.  It converts official
option-segment smoke/telemetry JSON into target-conditioned rows that can later
support a tiny schedule/router warmstart, but this module does not train.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from method.marvel_option_segment_interface import FROZEN_DESCRIPTOR_AXES


@dataclass(frozen=True)
class OptionSegmentDatasetRow:
    source: str
    probe_name: str
    schedule_name: str
    map_index: int
    repeat: int
    target_axis: str | None
    target_delta: dict[str, float]
    realized_delta: dict[str, float]
    action_change_rate_vs_official: float
    mask_violation_rate: float
    explored_rate: float
    direction_hit: bool | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, _safe_float(value)))


def _payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("descriptor_metric_payload", "episode", "official_metrics_episode", "metrics", "compact_metrics"):
        payload = row.get(key)
        if isinstance(payload, Mapping):
            return payload
    return row


def axis_values(row: Mapping[str, Any]) -> dict[str, float]:
    """Return the frozen option-segment descriptor axes from one episode row."""

    payload = _payload(row)
    compact = row.get("compact_metrics")
    if not isinstance(compact, Mapping):
        compact = {}
    mean_overlap = _clip01(
        payload.get(
            "mean_overlap_ratio",
            payload.get(
                "overlap_ratio_mean",
                compact.get("mean_overlap_ratio", compact.get("overlap_ratio_mean", 0.0)),
            ),
        )
    )
    return {
        "communication_density": _clip01(
            payload.get("communication_graph_density", compact.get("communication_graph_density", 0.0))
        ),
        "final_overlap_ratio": _clip01(payload.get("final_overlap_ratio", compact.get("final_overlap_ratio", mean_overlap))),
        "revisit_overlap_ratio": mean_overlap,
    }


def _episode_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _target_axis(delta: Mapping[str, Any]) -> str | None:
    nonzero = [axis for axis in FROZEN_DESCRIPTOR_AXES if abs(_safe_float(delta.get(axis))) > 1.0e-9]
    return nonzero[0] if len(nonzero) == 1 else None


def rows_from_interface_payload(payload: Mapping[str, Any], *, source: str) -> list[OptionSegmentDatasetRow]:
    """Build target-conditioned rows from one interface smoke JSON payload."""

    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        return []
    neutral_by_key = {
        _episode_key(row): row
        for row in episodes
        if isinstance(row, Mapping) and str(row.get("probe_name", row.get("variant", ""))) == "neutral"
    }
    out: list[OptionSegmentDatasetRow] = []
    for episode in episodes:
        if not isinstance(episode, Mapping):
            continue
        probe_name = str(episode.get("probe_name", episode.get("variant", "")))
        if probe_name == "":
            continue
        neutral = neutral_by_key.get(_episode_key(episode))
        current_axes = axis_values(episode)
        neutral_axes = axis_values(neutral) if isinstance(neutral, Mapping) else current_axes
        target_delta = {
            axis: _safe_float((episode.get("target_delta") or {}).get(axis))
            for axis in FROZEN_DESCRIPTOR_AXES
        }
        realized_delta = {axis: current_axes[axis] - neutral_axes[axis] for axis in FROZEN_DESCRIPTOR_AXES}
        target_axis = _target_axis(target_delta)
        hit: bool | None
        if target_axis is None:
            hit = None
        else:
            target = target_delta[target_axis]
            realized = realized_delta[target_axis]
            hit = None if abs(target) <= 1.0e-9 or abs(realized) <= 1.0e-9 else bool(target * realized > 0.0)
        stats = episode.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            stats = {}
        compact = episode.get("compact_metrics")
        if not isinstance(compact, Mapping):
            compact = {}
        out.append(
            OptionSegmentDatasetRow(
                source=source,
                probe_name=probe_name,
                schedule_name=str(episode.get("schedule_name", episode.get("feature_name", ""))),
                map_index=int(episode.get("map_index", 0)),
                repeat=int(episode.get("repeat", 0)),
                target_axis=target_axis,
                target_delta=target_delta,
                realized_delta=realized_delta,
                action_change_rate_vs_official=_safe_float(stats.get("action_change_rate_vs_official")),
                mask_violation_rate=_safe_float(stats.get("mask_violation_rate"), 1.0),
                explored_rate=_safe_float(compact.get("explored_rate")),
                direction_hit=hit,
            )
        )
    return out


def audit_option_segment_dataset(
    rows: Sequence[OptionSegmentDatasetRow],
    *,
    min_rows_per_schedule: int = 2,
    min_action_change_rate: float = 1.0e-6,
    min_target_axis_hit_rate: float = 0.5,
) -> dict[str, Any]:
    """Audit whether rows are sufficient to unlock a tiny warmstart."""

    neutral = [row for row in rows if row.probe_name == "neutral" or row.schedule_name == "official"]
    nonneutral = [row for row in rows if row not in neutral]
    mask_max = max((row.mask_violation_rate for row in rows), default=1.0)
    neutral_change_max = max((row.action_change_rate_vs_official for row in neutral), default=1.0)
    by_schedule: dict[str, list[OptionSegmentDatasetRow]] = defaultdict(list)
    by_axis: dict[str, list[OptionSegmentDatasetRow]] = defaultdict(list)
    for row in nonneutral:
        by_schedule[row.schedule_name].append(row)
        if row.target_axis is not None:
            by_axis[row.target_axis].append(row)
    schedule_rows = []
    for schedule, schedule_rows_raw in sorted(by_schedule.items()):
        mean_change = sum(row.action_change_rate_vs_official for row in schedule_rows_raw) / max(1, len(schedule_rows_raw))
        schedule_rows.append(
            {
                "schedule_name": schedule,
                "rows": len(schedule_rows_raw),
                "mean_action_change_rate_vs_official": mean_change,
                "coverage_ok": len(schedule_rows_raw) >= int(min_rows_per_schedule),
                "action_change_ok": mean_change >= float(min_action_change_rate),
            }
        )
    axis_rows = []
    for axis in FROZEN_DESCRIPTOR_AXES:
        local = by_axis.get(axis, [])
        observed = [row for row in local if row.direction_hit is not None]
        hits = [row for row in observed if bool(row.direction_hit)]
        hit_rate = len(hits) / max(1, len(observed))
        axis_rows.append(
            {
                "axis": axis,
                "rows": len(local),
                "direction_observed": len(observed),
                "direction_hits": len(hits),
                "direction_hit_rate": hit_rate,
                "landing_ok": bool(observed) and hit_rate >= float(min_target_axis_hit_rate),
            }
        )
    neutral_ok = bool(neutral) and neutral_change_max == 0.0
    mask_ok = bool(rows) and mask_max == 0.0
    coverage_ok = bool(schedule_rows) and all(bool(row["coverage_ok"]) for row in schedule_rows)
    action_change_ok = bool(schedule_rows) and all(bool(row["action_change_ok"]) for row in schedule_rows)
    target_axis_coverage_ok = all(row["rows"] >= int(min_rows_per_schedule) for row in axis_rows)
    landing_ok = all(bool(row["landing_ok"]) for row in axis_rows)
    dataset_audit_pass = bool(neutral_ok and mask_ok and coverage_ok and action_change_ok and target_axis_coverage_ok)
    minimal_warmstart_allowed = bool(dataset_audit_pass and landing_ok)
    return {
        "row_count": len(rows),
        "neutral_row_count": len(neutral),
        "nonneutral_row_count": len(nonneutral),
        "neutral_ok": neutral_ok,
        "neutral_action_change_max": neutral_change_max,
        "mask_ok": mask_ok,
        "mask_violation_max": mask_max,
        "schedule_summary": schedule_rows,
        "axis_summary": axis_rows,
        "coverage_ok": coverage_ok,
        "action_change_ok": action_change_ok,
        "target_axis_coverage_ok": target_axis_coverage_ok,
        "landing_ok": landing_ok,
        "dataset_audit_pass": dataset_audit_pass,
        "minimal_warmstart_allowed": minimal_warmstart_allowed,
        "opq_lite_training_allowed": minimal_warmstart_allowed,
        "weak_gate_allowed": False,
    }
