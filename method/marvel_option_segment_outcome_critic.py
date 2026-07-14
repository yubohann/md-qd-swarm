"""Offline schedule-outcome critic utilities for MARVEL option segments.

This module deliberately stays offline: it trains a tiny ridge-regression
outcome model from existing all-schedule telemetry and audits schedule
selection before any official rollout is considered.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from method.marvel_option_segment_dataset import axis_values
from method.marvel_option_segment_interface import (
    FROZEN_DESCRIPTOR_AXES,
    OPTION_SEGMENT_SCHEDULES,
    OptionSegmentSchedule,
    schedule_names,
)


OUTCOME_TARGET_SPECS: tuple[dict[str, Any], ...] = (
    {"probe_name": "higher_comm", "axis": "communication_density", "sign": 1},
    {"probe_name": "lower_final_overlap", "axis": "final_overlap_ratio", "sign": -1},
    {"probe_name": "lower_revisit", "axis": "revisit_overlap_ratio", "sign": -1},
)

OFFICIAL_SCHEDULE_NAME = "official"
OUTCOME_SCHEDULE_CLASSES: tuple[str, ...] = (OFFICIAL_SCHEDULE_NAME,) + schedule_names()

WRAPPER_FEATURE_PREFIXES: tuple[str, ...] = (
    "selected_feature_",
    "official_feature_",
    "selected_minus_official_",
    "active_objective_",
)

WRAPPER_SCALAR_KEYS: tuple[str, ...] = (
    "action_change_rate_vs_official",
    "axis_score_delta_selected_vs_official",
    "policy_call_count",
)


@dataclass(frozen=True)
class OptionSegmentOutcomeRow:
    source: str
    source_index: int
    map_index: int
    repeat: int
    schedule_name: str
    features: dict[str, float]
    descriptor_delta: dict[str, float]
    official_metric_delta: dict[str, float]
    mask_violation_rate: float
    action_change_rate_vs_official: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def compact_metrics(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("compact_metrics")
    return value if isinstance(value, Mapping) else {}


def wrapper_stats(row: Mapping[str, Any]) -> Mapping[str, Any]:
    value = row.get("wrapper_stats")
    return value if isinstance(value, Mapping) else {}


def schedule_structural_features(schedule_name: str) -> dict[str, float]:
    out = {f"schedule_{name}": 0.0 for name in OUTCOME_SCHEDULE_CLASSES}
    out[f"schedule_{schedule_name}"] = 1.0
    schedule_by_name: dict[str, OptionSegmentSchedule] = {
        schedule.name: schedule for schedule in OPTION_SEGMENT_SCHEDULES
    }
    schedule = schedule_by_name.get(schedule_name)
    if schedule is None:
        return out
    for index, segment in enumerate(schedule.segments):
        out[f"segment_{index}_feature_{segment.feature_name}"] = 1.0
        out[f"segment_{index}_sign"] = float(segment.sign)
        out[f"segment_any_{segment.feature_name}"] = 1.0
        out[f"segment_sum_sign_{segment.feature_name}"] = out.get(
            f"segment_sum_sign_{segment.feature_name}", 0.0
        ) + float(segment.sign)
    out["segment_count"] = float(len(schedule.segments))
    return out


def outcome_feature_dict(row: Mapping[str, Any], official_row: Mapping[str, Any]) -> dict[str, float]:
    """Build schedule-outcome features without using realized descriptor labels."""

    schedule_name = str(row.get("variant", row.get("schedule_name", OFFICIAL_SCHEDULE_NAME)))
    features = schedule_structural_features(schedule_name)
    official_axes = axis_values(official_row)
    for axis in FROZEN_DESCRIPTOR_AXES:
        features[f"neutral_axis_{axis}"] = safe_float(official_axes.get(axis))
    for key, value in compact_metrics(official_row).items():
        features[f"neutral_metric_{key}"] = safe_float(value)
    stats = wrapper_stats(row)
    for key, value in stats.items():
        if key.startswith(WRAPPER_FEATURE_PREFIXES) or key in WRAPPER_SCALAR_KEYS:
            features[f"wrapper_{key}"] = safe_float(value)
    return features


def outcome_row_from_episode(
    row: Mapping[str, Any],
    official_row: Mapping[str, Any],
    *,
    source: str,
    source_index: int,
) -> OptionSegmentOutcomeRow:
    row_axes = axis_values(row)
    official_axes = axis_values(official_row)
    row_compact = compact_metrics(row)
    official_compact = compact_metrics(official_row)
    metric_keys = sorted(set(row_compact) | set(official_compact))
    stats = wrapper_stats(row)
    return OptionSegmentOutcomeRow(
        source=source,
        source_index=int(source_index),
        map_index=int(row.get("map_index", official_row.get("map_index", 0))),
        repeat=int(row.get("repeat", official_row.get("repeat", 0))),
        schedule_name=str(row.get("variant", row.get("schedule_name", OFFICIAL_SCHEDULE_NAME))),
        features=outcome_feature_dict(row, official_row),
        descriptor_delta={
            axis: safe_float(row_axes.get(axis)) - safe_float(official_axes.get(axis))
            for axis in FROZEN_DESCRIPTOR_AXES
        },
        official_metric_delta={
            key: safe_float(row_compact.get(key)) - safe_float(official_compact.get(key))
            for key in metric_keys
        },
        mask_violation_rate=safe_float(stats.get("mask_violation_rate")),
        action_change_rate_vs_official=safe_float(stats.get("action_change_rate_vs_official")),
    )


def feature_names_from_rows(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    names = sorted(
        {
            str(name)
            for row in rows
            for name in (row.get("features") or {}).keys()
            if isinstance(row.get("features"), Mapping)
        }
    )
    return names


def matrix_from_rows(
    rows: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []
    for row in rows:
        features = row.get("features")
        label = row.get("descriptor_delta")
        if not isinstance(features, Mapping) or not isinstance(label, Mapping):
            continue
        xs.append([safe_float(features.get(name)) for name in feature_names])
        ys.append([safe_float(label.get(axis)) for axis in FROZEN_DESCRIPTOR_AXES])
    if not xs:
        raise ValueError("no outcome rows available for matrix conversion")
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def fit_ridge_outcome_model(
    train_rows: Sequence[Mapping[str, Any]],
    *,
    feature_names: Sequence[str],
    ridge_lambda: float = 10.0,
) -> dict[str, Any]:
    x_train, y_train = matrix_from_rows(train_rows, feature_names)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1.0e-8] = 1.0
    x_norm = (x_train - mean) / std
    x_aug = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float64)], axis=1)
    reg = float(ridge_lambda) * np.eye(x_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    weights = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_train)
    pred = x_aug @ weights
    return {
        "feature_names": list(feature_names),
        "axes": list(FROZEN_DESCRIPTOR_AXES),
        "ridge_lambda": float(ridge_lambda),
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "weights": weights.tolist(),
        "train_mse_by_axis": {
            axis: float(((pred[:, index] - y_train[:, index]) ** 2).mean())
            for index, axis in enumerate(FROZEN_DESCRIPTOR_AXES)
        },
    }


def predict_descriptor_delta(
    model: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    feature_names = [str(name) for name in model.get("feature_names", [])]
    x_values, _labels = matrix_from_rows(rows, feature_names)
    mean = np.asarray(model.get("feature_mean"), dtype=np.float64)
    std = np.asarray(model.get("feature_std"), dtype=np.float64)
    weights = np.asarray(model.get("weights"), dtype=np.float64)
    x_norm = (x_values - mean) / std
    x_aug = np.concatenate([x_norm, np.ones((x_norm.shape[0], 1), dtype=np.float64)], axis=1)
    return x_aug @ weights


def split_rows_by_map(
    rows: Sequence[Mapping[str, Any]], train_map_max: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [dict(row) for row in rows if int(row.get("map_index", 0)) <= int(train_map_max)]
    val = [dict(row) for row in rows if int(row.get("map_index", 0)) > int(train_map_max)]
    return train, val


def group_rows_by_state(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, int, int], list[dict[str, Any]]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            int(row.get("source_index", 0)),
            int(row.get("map_index", 0)),
            int(row.get("repeat", 0)),
        )
        groups.setdefault(key, []).append(dict(row))
    return groups


def evaluate_outcome_selection(
    rows: Sequence[Mapping[str, Any]],
    predictions: np.ndarray,
    *,
    min_oracle_score: float = 0.005,
    noharm_epsilon: float = 1.0e-9,
    prediction_margin_threshold: float = 0.0,
) -> dict[str, Any]:
    rows_list = [dict(row) for row in rows]
    if len(rows_list) != int(predictions.shape[0]):
        raise ValueError("prediction count does not match row count")
    for index, row in enumerate(rows_list):
        row["predicted_descriptor_delta"] = {
            axis: float(predictions[index, axis_index])
            for axis_index, axis in enumerate(FROZEN_DESCRIPTOR_AXES)
        }
    groups = group_rows_by_state(rows_list)
    target_summaries = []
    selections = []
    for spec in OUTCOME_TARGET_SPECS:
        axis = str(spec["axis"])
        sign = int(spec["sign"])
        axis_index = list(FROZEN_DESCRIPTOR_AXES).index(axis)
        actionable = 0
        hits = 0
        nonactionable = 0
        nonharm = 0
        oracle_ratios = []
        exact_oracle = 0
        for key, local_rows in sorted(groups.items()):
            valid_rows = [
                row for row in local_rows
                if safe_float(row.get("mask_violation_rate")) <= 0.0
            ]
            if not valid_rows:
                continue
            official = next(
                (row for row in valid_rows if str(row.get("schedule_name")) == OFFICIAL_SCHEDULE_NAME),
                None,
            )
            if official is None:
                valid_rows.append(
                    {
                        **valid_rows[0],
                        "schedule_name": OFFICIAL_SCHEDULE_NAME,
                        "descriptor_delta": {axis_name: 0.0 for axis_name in FROZEN_DESCRIPTOR_AXES},
                        "predicted_descriptor_delta": {
                            axis_name: 0.0 for axis_name in FROZEN_DESCRIPTOR_AXES
                        },
                    }
                )
            def predicted_score(candidate: Mapping[str, Any]) -> float:
                pred = candidate.get("predicted_descriptor_delta")
                return float(sign) * safe_float(pred.get(axis) if isinstance(pred, Mapping) else 0.0)

            best = max(valid_rows, key=predicted_score)
            if predicted_score(best) < float(prediction_margin_threshold):
                best = next(
                    row for row in valid_rows if str(row.get("schedule_name")) == OFFICIAL_SCHEDULE_NAME
                )
            true_scores = []
            for row in valid_rows:
                label = row.get("descriptor_delta")
                if isinstance(label, Mapping):
                    true_scores.append(float(sign) * safe_float(label.get(axis)))
            oracle_score = max(true_scores) if true_scores else 0.0
            selected_label = best.get("descriptor_delta")
            selected_score = float(sign) * safe_float(
                selected_label.get(axis) if isinstance(selected_label, Mapping) else 0.0
            )
            is_actionable = oracle_score > float(min_oracle_score)
            if is_actionable:
                actionable += 1
                if selected_score > float(min_oracle_score):
                    hits += 1
                oracle_ratios.append(selected_score / max(float(min_oracle_score), oracle_score))
                if abs(selected_score - oracle_score) <= float(min_oracle_score):
                    exact_oracle += 1
            else:
                nonactionable += 1
                if selected_score >= -float(noharm_epsilon):
                    nonharm += 1
            selections.append(
                {
                    "source_index": key[0],
                    "map_index": key[1],
                    "repeat": key[2],
                    "probe_name": str(spec["probe_name"]),
                    "axis": axis,
                    "sign": sign,
                    "selected_schedule": str(best.get("schedule_name")),
                    "selected_true_score": selected_score,
                    "oracle_score": oracle_score,
                    "predicted_score": predicted_score(best),
                    "actionable": is_actionable,
                }
            )
        target_summaries.append(
            {
                "probe_name": str(spec["probe_name"]),
                "axis": axis,
                "sign": sign,
                "groups": actionable + nonactionable,
                "actionable_groups": actionable,
                "actionable_hit_rate": hits / max(1, actionable),
                "nonactionable_groups": nonactionable,
                "nonactionable_nonharm_rate": nonharm / max(1, nonactionable),
                "mean_oracle_ratio": float(sum(oracle_ratios) / max(1, len(oracle_ratios))),
                "exact_oracle_rate": exact_oracle / max(1, actionable),
            }
        )
    return {
        "target_summaries": target_summaries,
        "selections": selections,
    }
