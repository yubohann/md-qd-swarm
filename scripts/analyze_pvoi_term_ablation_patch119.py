"""Patch119 bank-level PVOI term-ablation audit.

Patch117 turns the promotion rule into an archive-aware PVOI expression, but
reviewers can still ask whether its terms are just hand-weighted decoration.
This script audits the cheap pre-screen banks saved by the Patch100/Patch103
official-driver continuation runs. It recomputes a PVOI-style score for every
cheap variant in each saved bank, then removes one term at a time and measures
how the selected variant changes.

Important boundary: only the actually selected variant was evaluated by the
official driver. Therefore this is a bank-level mechanism audit, not a
high-fidelity performance ablation.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


DEFAULT_INPUT_GLOBS = [
    "results/patch100_official_response_surrogate_b72_20260620_"
    "mdqdage2adaptiveportfoliolearnedofficialresponseacquisition_b72_s*/evaluations.jsonl",
    "results/patch103_pvoi_response_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch104_lcb_response_b36_20260620_*_b36_s*/evaluations.jsonl",
]
DEFAULT_OUTPUT_DIR = "paper_notes/patch119_pvoi_term_ablation"

POLICIES = [
    "pvoi_full",
    "no_archive_gain",
    "no_uncertainty_reduction",
    "no_descriptor_novelty",
    "no_ranking_regret",
    "no_point_quality",
    "no_official_response",
    "archive_gain_only",
    "point_quality_only",
    "official_response_only",
    "uncertainty_only",
    "novelty_target_only",
]

CORE_TERMS = [
    "archive_gain",
    "uncertainty_reduction",
    "descriptor_novelty",
    "ranking_regret",
    "point_quality",
    "official_response",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--include-non-pvoi-banks",
        action="store_true",
        help="Also include Patch100/Patch104 banks in the term-activation summary.",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _expand(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        path_pattern = Path(pattern)
        if path_pattern.is_absolute():
            paths.extend(Path(item) for item in glob.glob(str(path_pattern), recursive=True))
        else:
            paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    return sorted(set(path for path in paths if path.exists() and "__" not in path.parent.name))


def _seed_from_path(path: Path) -> int | None:
    match = re.search(r"_s(\d+)(?:__|\\|/|$)", str(path.parent))
    return int(match.group(1)) if match else None


def _algorithm_from_path(path: Path) -> str:
    summary_path = path.parent / "run_summary.json"
    if summary_path.exists():
        payload = read_json(summary_path)
        if payload.get("algorithm"):
            return str(payload["algorithm"])
    config_path = path.parent / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        algorithm = config.get("algorithm") or {}
        if isinstance(algorithm, dict) and algorithm.get("name"):
            return str(algorithm["name"])
    return path.parent.name


def _float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        result = float(value)
        if math.isnan(result) or math.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"true", "1", "yes"}
    return bool(value)


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((item - mean) ** 2 for item in values) / (len(values) - 1))


def _is_new_cell(row: dict[str, Any]) -> bool:
    if not _bool(row.get("predicted_archive_update")):
        return False
    quality = _float(row.get("archive_quality_proxy"), _float(row.get("predicted_quality")))
    gain = _float(row.get("predicted_archive_gain"))
    return abs(gain - quality) <= 1e-8 and quality > 0.0


def _components(row: dict[str, Any]) -> dict[str, float]:
    predicted_update = _bool(row.get("predicted_archive_update"))
    new_cell = _is_new_cell(row)
    distance = max(0.0, _float(row.get("predicted_cell_distance")))
    point_quality = max(0.0, min(1.0, _float(row.get("point_quality_proxy"), _float(row.get("predicted_quality")))))
    likelihood = max(0.0, min(1.0, _float(row.get("predicted_likelihood_norm"))))
    descriptor_uncertainty = max(0.0, min(1.0, _float(row.get("descriptor_uncertainty"))))
    response_uncertainty = max(0.0, min(1.0, _float(row.get("response_uncertainty"))))
    disagreement = max(0.0, min(1.0, _float(row.get("prior_response_disagreement"))))
    archive_relevance = 1.0 if predicted_update or new_cell else 0.45
    target_hit = str(row.get("predicted_cell_id")) == str(row.get("target_cell_id"))
    low_quality_penalty = max(0.0, 0.45 - point_quality) * 0.10
    distance_cost = min(0.32, 0.05 * distance)
    return {
        "archive_gain": 1.08 * max(0.0, _float(row.get("predicted_archive_gain"))),
        "archive_update_bonus": 0.32 if predicted_update else 0.0,
        "descriptor_novelty": 0.52 if new_cell else 0.0,
        "point_quality": 0.17 * point_quality,
        "official_response": 0.20 * likelihood,
        "frontier_support": 0.10 * max(0.0, min(1.0, _float(row.get("frontier_support_norm")))),
        "uncertainty_reduction": archive_relevance
        * (0.12 * descriptor_uncertainty + 0.10 * response_uncertainty + 0.08 * disagreement),
        "target_exact": 0.08 if target_hit else 0.0,
        "ranking_regret": -(distance_cost + low_quality_penalty),
        "evaluation_cost": 0.0,
    }


def _score(row: dict[str, Any], policy: str) -> float:
    c = _components(row)
    if policy == "pvoi_full":
        return sum(c.values())
    if policy == "no_archive_gain":
        return sum(value for key, value in c.items() if key not in {"archive_gain", "archive_update_bonus"})
    if policy == "no_uncertainty_reduction":
        return sum(value for key, value in c.items() if key != "uncertainty_reduction")
    if policy == "no_descriptor_novelty":
        return sum(value for key, value in c.items() if key != "descriptor_novelty")
    if policy == "no_ranking_regret":
        return sum(value for key, value in c.items() if key != "ranking_regret")
    if policy == "no_point_quality":
        return sum(value for key, value in c.items() if key != "point_quality")
    if policy == "no_official_response":
        return sum(value for key, value in c.items() if key != "official_response")
    if policy == "archive_gain_only":
        return c["archive_gain"] + c["archive_update_bonus"]
    if policy == "point_quality_only":
        return c["point_quality"]
    if policy == "official_response_only":
        return c["official_response"]
    if policy == "uncertainty_only":
        return c["uncertainty_reduction"]
    if policy == "novelty_target_only":
        return c["descriptor_novelty"] + c["target_exact"] + c["ranking_regret"]
    raise KeyError(policy)


def _selected_index(rows: list[dict[str, Any]], policy: str) -> int:
    scores = [_score(row, policy) for row in rows]
    best_score = max(scores)
    for index, score in enumerate(scores):
        if score == best_score:
            return index
    return 0


def _stored_selected_index(rows: list[dict[str, Any]], prescreen: dict[str, Any]) -> int:
    selected = int(prescreen.get("selected_variant_index") or 0)
    selected = max(0, min(selected, len(rows) - 1))
    stored_scores = [_float(row.get("prescreen_score"), -1e9) for row in rows]
    if any(score > -1e8 for score in stored_scores):
        best = max(stored_scores)
        for index, score in enumerate(stored_scores):
            if score == best:
                return index
    return selected


def _selection_features(row: dict[str, Any]) -> dict[str, Any]:
    components = _components(row)
    return {
        "candidate_id": row.get("candidate_id"),
        "variant_index": row.get("variant_index"),
        "predicted_cell_id": row.get("predicted_cell_id"),
        "target_cell_id": row.get("target_cell_id"),
        "predicted_archive_gain": _float(row.get("predicted_archive_gain")),
        "predicted_archive_update": _bool(row.get("predicted_archive_update")),
        "predicted_new_cell": _is_new_cell(row),
        "predicted_target_hit": _bool(row.get("predicted_target_hit"))
        or str(row.get("predicted_cell_id")) == str(row.get("target_cell_id")),
        "predicted_cell_distance": _float(row.get("predicted_cell_distance")),
        "point_quality_proxy": _float(row.get("point_quality_proxy"), _float(row.get("predicted_quality"))),
        "predicted_likelihood_norm": _float(row.get("predicted_likelihood_norm")),
        "predicted_official_likelihood": _float(row.get("predicted_official_likelihood")),
        "descriptor_uncertainty": _float(row.get("descriptor_uncertainty")),
        "response_uncertainty": _float(row.get("response_uncertainty")),
        "prior_response_disagreement": _float(row.get("prior_response_disagreement")),
        "frontier_support_norm": _float(row.get("frontier_support_norm")),
        "archive_component": components["archive_gain"] + components["archive_update_bonus"],
        "novelty_component": components["descriptor_novelty"],
        "uncertainty_component": components["uncertainty_reduction"],
        "ranking_regret_component": components["ranking_regret"],
        "point_quality_component": components["point_quality"],
        "official_response_component": components["official_response"],
    }


def _load_banks(paths: list[Path]) -> list[dict[str, Any]]:
    banks: list[dict[str, Any]] = []
    for path in paths:
        algorithm = _algorithm_from_path(path)
        seed = _seed_from_path(path)
        for step, record in enumerate(_read_jsonl(path)):
            region = record.get("region_gain_continuation") or {}
            prescreen = region.get("descriptor_prescreen") or {}
            rows = prescreen.get("candidate_rows") or []
            if not rows:
                continue
            proposal_mode = str(prescreen.get("proposal_mode") or "")
            selected = _stored_selected_index(rows, prescreen)
            banks.append(
                {
                    "algorithm": algorithm,
                    "seed": seed,
                    "run_dir": str(path.parent),
                    "step": step,
                    "candidate_id": record.get("candidate_id"),
                    "proposal_mode": proposal_mode,
                    "variant_count": len(rows),
                    "selected_variant_index": selected,
                    "stored_selected_variant_index": int(prescreen.get("selected_variant_index") or 0),
                    "rows": rows,
                    "actual_quality": _float(record.get("quality")),
                    "actual_official_likelihood": _float((record.get("metrics") or {}).get("official_likelihood")),
                    "actual_archive_updated": _bool(record.get("archive_updated")),
                    "realized_cell_id": region.get("realized_cell_id"),
                    "selected_target_cell_id": region.get("selected_target_cell_id") or region.get("target_cell_id"),
                }
            )
    return banks


def _policy_rows(banks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    selected_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for bank in banks:
        rows = bank["rows"]
        full_index = _selected_index(rows, "pvoi_full")
        stored_index = int(bank["selected_variant_index"])
        for policy in POLICIES:
            index = _selected_index(rows, policy)
            item = {
                "algorithm": bank["algorithm"],
                "seed": bank["seed"],
                "run_dir": bank["run_dir"],
                "step": bank["step"],
                "proposal_mode": bank["proposal_mode"],
                "policy": policy,
                "variant_count": bank["variant_count"],
                "selected_index": index,
                "stored_selected_index": stored_index,
                "full_selected_index": full_index,
                "same_as_full": index == full_index,
                "same_as_stored": index == stored_index,
                "official_outcome_known": index == stored_index,
                **_selection_features(rows[index]),
            }
            if index == stored_index:
                item.update(
                    {
                        "known_actual_quality": bank["actual_quality"],
                        "known_actual_official_likelihood": bank["actual_official_likelihood"],
                        "known_actual_archive_updated": bank["actual_archive_updated"],
                    }
                )
            selected_rows.append(item)
        full_features = _selection_features(rows[full_index])
        for policy in POLICIES:
            if policy == "pvoi_full":
                continue
            index = _selected_index(rows, policy)
            features = _selection_features(rows[index])
            comparison_rows.append(
                {
                    "algorithm": bank["algorithm"],
                    "seed": bank["seed"],
                    "run_dir": bank["run_dir"],
                    "step": bank["step"],
                    "proposal_mode": bank["proposal_mode"],
                    "ablation_policy": policy,
                    "same_as_full": index == full_index,
                    "same_as_stored": index == stored_index,
                    "official_outcome_known": index == stored_index,
                    "delta_predicted_archive_gain": features["predicted_archive_gain"]
                    - full_features["predicted_archive_gain"],
                    "delta_predicted_archive_update": float(features["predicted_archive_update"])
                    - float(full_features["predicted_archive_update"]),
                    "delta_predicted_new_cell": float(features["predicted_new_cell"])
                    - float(full_features["predicted_new_cell"]),
                    "delta_predicted_target_hit": float(features["predicted_target_hit"])
                    - float(full_features["predicted_target_hit"]),
                    "delta_predicted_cell_distance": features["predicted_cell_distance"]
                    - full_features["predicted_cell_distance"],
                    "delta_point_quality_proxy": features["point_quality_proxy"]
                    - full_features["point_quality_proxy"],
                    "delta_predicted_likelihood_norm": features["predicted_likelihood_norm"]
                    - full_features["predicted_likelihood_norm"],
                    "delta_descriptor_uncertainty": features["descriptor_uncertainty"]
                    - full_features["descriptor_uncertainty"],
                    "delta_response_uncertainty": features["response_uncertainty"]
                    - full_features["response_uncertainty"],
                    "delta_prior_response_disagreement": features["prior_response_disagreement"]
                    - full_features["prior_response_disagreement"],
                }
            )
    return selected_rows, comparison_rows


def _aggregate_selected(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["proposal_mode"]), str(row["policy"]))].append(row)
    out: list[dict[str, Any]] = []
    for (proposal_mode, policy), items in sorted(grouped.items()):
        out.append(
            {
                "proposal_mode": proposal_mode,
                "policy": policy,
                "bank_count": len(items),
                "same_as_full_rate": _mean([float(row["same_as_full"]) for row in items]),
                "same_as_stored_rate": _mean([float(row["same_as_stored"]) for row in items]),
                "official_outcome_known_rate": _mean([float(row["official_outcome_known"]) for row in items]),
                "predicted_archive_gain_mean": _mean([_float(row["predicted_archive_gain"]) for row in items]),
                "predicted_archive_update_rate": _mean([float(row["predicted_archive_update"]) for row in items]),
                "predicted_new_cell_rate": _mean([float(row["predicted_new_cell"]) for row in items]),
                "predicted_target_hit_rate": _mean([float(row["predicted_target_hit"]) for row in items]),
                "predicted_cell_distance_mean": _mean([_float(row["predicted_cell_distance"]) for row in items]),
                "point_quality_proxy_mean": _mean([_float(row["point_quality_proxy"]) for row in items]),
                "predicted_likelihood_norm_mean": _mean(
                    [_float(row["predicted_likelihood_norm"]) for row in items]
                ),
                "descriptor_uncertainty_mean": _mean([_float(row["descriptor_uncertainty"]) for row in items]),
                "response_uncertainty_mean": _mean([_float(row["response_uncertainty"]) for row in items]),
                "prior_response_disagreement_mean": _mean(
                    [_float(row["prior_response_disagreement"]) for row in items]
                ),
                "archive_component_mean": _mean([_float(row["archive_component"]) for row in items]),
                "novelty_component_mean": _mean([_float(row["novelty_component"]) for row in items]),
                "uncertainty_component_mean": _mean([_float(row["uncertainty_component"]) for row in items]),
                "ranking_regret_component_mean": _mean(
                    [_float(row["ranking_regret_component"]) for row in items]
                ),
                "known_actual_quality_mean": _mean(
                    [_float(row.get("known_actual_quality")) for row in items if row.get("official_outcome_known")]
                ),
                "known_actual_official_likelihood_mean": _mean(
                    [
                        _float(row.get("known_actual_official_likelihood"))
                        for row in items
                        if row.get("official_outcome_known")
                    ]
                ),
                "known_actual_archive_update_rate": _mean(
                    [
                        float(row.get("known_actual_archive_updated", False))
                        for row in items
                        if row.get("official_outcome_known")
                    ]
                ),
            }
        )
    return out


def _aggregate_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["proposal_mode"]), str(row["ablation_policy"]))].append(row)
    out: list[dict[str, Any]] = []
    for (proposal_mode, policy), items in sorted(grouped.items()):
        out.append(
            {
                "proposal_mode": proposal_mode,
                "ablation_policy": policy,
                "bank_count": len(items),
                "selection_changed_rate": 1.0 - _mean([float(row["same_as_full"]) for row in items]),
                "official_outcome_known_rate": _mean([float(row["official_outcome_known"]) for row in items]),
                "delta_predicted_archive_gain_mean": _mean(
                    [_float(row["delta_predicted_archive_gain"]) for row in items]
                ),
                "delta_predicted_archive_gain_std": _stdev(
                    [_float(row["delta_predicted_archive_gain"]) for row in items]
                ),
                "delta_predicted_archive_update_mean": _mean(
                    [_float(row["delta_predicted_archive_update"]) for row in items]
                ),
                "delta_predicted_new_cell_mean": _mean([_float(row["delta_predicted_new_cell"]) for row in items]),
                "delta_predicted_target_hit_mean": _mean(
                    [_float(row["delta_predicted_target_hit"]) for row in items]
                ),
                "delta_predicted_cell_distance_mean": _mean(
                    [_float(row["delta_predicted_cell_distance"]) for row in items]
                ),
                "delta_point_quality_proxy_mean": _mean(
                    [_float(row["delta_point_quality_proxy"]) for row in items]
                ),
                "delta_predicted_likelihood_norm_mean": _mean(
                    [_float(row["delta_predicted_likelihood_norm"]) for row in items]
                ),
                "delta_descriptor_uncertainty_mean": _mean(
                    [_float(row["delta_descriptor_uncertainty"]) for row in items]
                ),
                "delta_response_uncertainty_mean": _mean(
                    [_float(row["delta_response_uncertainty"]) for row in items]
                ),
                "delta_prior_response_disagreement_mean": _mean(
                    [_float(row["delta_prior_response_disagreement"]) for row in items]
                ),
            }
        )
    return out


def _term_diagnostics(comparisons: list[dict[str, Any]], proposal_mode: str) -> list[dict[str, Any]]:
    by_policy = {
        str(row["ablation_policy"]): row
        for row in comparisons
        if str(row.get("proposal_mode")) == proposal_mode
    }
    mapping = {
        "archive_gain": "no_archive_gain",
        "uncertainty_reduction": "no_uncertainty_reduction",
        "descriptor_novelty": "no_descriptor_novelty",
        "ranking_regret": "no_ranking_regret",
        "point_quality": "no_point_quality",
        "official_response": "no_official_response",
    }
    out: list[dict[str, Any]] = []
    for term in CORE_TERMS:
        policy = mapping[term]
        row = by_policy.get(policy, {})
        changed = _float(row.get("selection_changed_rate"))
        if term == "archive_gain":
            expected_direction_ok = _float(row.get("delta_predicted_archive_gain_mean")) <= 0.0
            evidence_metric = -_float(row.get("delta_predicted_archive_gain_mean"))
        elif term == "uncertainty_reduction":
            expected_direction_ok = _float(row.get("delta_descriptor_uncertainty_mean")) <= 0.0 or _float(
                row.get("delta_response_uncertainty_mean")
            ) <= 0.0
            evidence_metric = -(
                _float(row.get("delta_descriptor_uncertainty_mean"))
                + _float(row.get("delta_response_uncertainty_mean"))
            )
        elif term == "descriptor_novelty":
            expected_direction_ok = _float(row.get("delta_predicted_new_cell_mean")) <= 0.0
            evidence_metric = -_float(row.get("delta_predicted_new_cell_mean"))
        elif term == "ranking_regret":
            expected_direction_ok = _float(row.get("delta_predicted_cell_distance_mean")) >= 0.0
            evidence_metric = _float(row.get("delta_predicted_cell_distance_mean"))
        elif term == "point_quality":
            expected_direction_ok = _float(row.get("delta_point_quality_proxy_mean")) <= 0.0
            evidence_metric = -_float(row.get("delta_point_quality_proxy_mean"))
        else:
            expected_direction_ok = _float(row.get("delta_predicted_likelihood_norm_mean")) <= 0.0
            evidence_metric = -_float(row.get("delta_predicted_likelihood_norm_mean"))
        out.append(
            {
                "term": term,
                "ablation_policy": policy,
                "proposal_mode": proposal_mode,
                "selection_changed_rate": changed,
                "official_outcome_known_rate": _float(row.get("official_outcome_known_rate")),
                "selection_active": changed >= 0.05,
                "directional_proxy_support": bool(expected_direction_ok and abs(evidence_metric) > 1e-6),
                "evidence_metric": evidence_metric,
                "status": "active_supported"
                if changed >= 0.05 and expected_direction_ok and abs(evidence_metric) > 1e-6
                else "active_mixed"
                if changed >= 0.05
                else "weak_or_redundant_in_saved_banks",
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch119 PVOI Term-Ablation Audit",
        "",
        "This is a saved-bank mechanism audit. It recomputes PVOI-style scores over cheap pre-screen variants that were already stored during official-driver continuation runs.",
        "",
        "## Data",
        "",
        f"- Input files: `{report['dataset']['input_path_count']}`",
        f"- Banks: `{report['dataset']['bank_count']}`",
        f"- Variants: `{report['dataset']['variant_count']}`",
        f"- PVOI banks with uncertainty fields: `{report['dataset']['pvoi_bank_count']}`",
        f"- Seeds: `{', '.join(str(item) for item in report['dataset']['seeds'])}`",
        "",
        "## PVOI Term Diagnostics",
        "",
        "| Term | Selection changed | Directional proxy support | Known official outcomes | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report.get("term_diagnostics", []):
        lines.append(
            f"| {row['term']} | {float(row['selection_changed_rate']):.4f} | "
            f"`{row['directional_proxy_support']}` | "
            f"{float(row['official_outcome_known_rate']):.4f} | {row['status']} |"
        )
    lines.extend(
        [
            "",
            "## PVOI Ablation Summary",
            "",
            "| Ablation | Changed | dGain | dUpdate | dNewCell | dDist | dQuality | dLikelihood | dUncDesc | dUncResp |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report.get("pvoi_comparison_summary", []):
        lines.append(
            f"| {row['ablation_policy']} | {float(row['selection_changed_rate']):.4f} | "
            f"{float(row['delta_predicted_archive_gain_mean']):.4f} | "
            f"{float(row['delta_predicted_archive_update_mean']):.4f} | "
            f"{float(row['delta_predicted_new_cell_mean']):.4f} | "
            f"{float(row['delta_predicted_cell_distance_mean']):.4f} | "
            f"{float(row['delta_point_quality_proxy_mean']):.4f} | "
            f"{float(row['delta_predicted_likelihood_norm_mean']):.4f} | "
            f"{float(row['delta_descriptor_uncertainty_mean']):.4f} | "
            f"{float(row['delta_response_uncertainty_mean']):.4f} |"
        )
    lines.extend(["", "## Existing Online Checks", ""])
    online = report.get("existing_online_checks") or {}
    for key, item in online.items():
        if not item:
            continue
        lines.append(f"- `{key}`: decision `{item.get('decision') or item.get('status')}`.")
        core = item.get("core_regret_comparison") or {}
        if core:
            parts = ", ".join(f"{name} `{value}`" for name, value in core.items())
            lines.append(f"  Regret comparison: {parts}.")
    lines.extend(["", "## Decision", ""])
    decision = report.get("decision") or {}
    lines.append(f"- Status: `{decision.get('status')}`")
    lines.append(f"- Audit complete: `{decision.get('audit_complete')}`")
    lines.append(f"- Active supported terms: `{decision.get('active_supported_terms')}` / `{len(CORE_TERMS)}`")
    lines.extend(["", "## Limits", ""])
    for item in report.get("limits", []):
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_decision(path_json: Path, path_md: Path, report: dict[str, Any]) -> None:
    decision = report["decision"]
    payload = {
        "schema": "md_qd_swarm_patch119_pvoi_term_ablation_decision_v1",
        "status": decision["status"],
        "audit_complete": decision["audit_complete"],
        "active_supported_terms": decision["active_supported_terms"],
        "active_terms": decision["active_terms"],
        "claim_boundary": [
            "Patch119 is a bank-level PVOI mechanism audit, not a high-fidelity performance ablation.",
            "Only selected variants have official-driver outcomes; non-selected ablation choices remain counterfactual predictions.",
            "Existing Patch103/Patch104 online diagnostics show that uncertainty reward/penalty alone did not lower archive regret.",
            "A final reviewer claim still requires a bounded online same-budget term-ablation matrix.",
        ],
        "next_actions": [
            "Implement online b36 term ablations only for terms with active saved-bank influence.",
            "Prefer structural archive-gap acquisition if PVOI terms remain active but fail official regret.",
            "Report fixed official-evaluation cost explicitly because saved banks cannot audit cost-sensitive fidelity choice.",
        ],
    }
    write_json(path_json, payload)
    lines = [
        "# Patch119 Decision",
        "",
        f"- Status: `{payload['status']}`",
        f"- Audit complete: `{payload['audit_complete']}`",
        f"- Active supported terms: `{payload['active_supported_terms']}` / `{len(CORE_TERMS)}`",
        f"- Active terms: `{', '.join(payload['active_terms'])}`",
        "",
        "Claim boundary:",
        "",
    ]
    for item in payload["claim_boundary"]:
        lines.append(f"- {item}")
    lines.extend(["", "Next actions:", ""])
    for item in payload["next_actions"]:
        lines.append(f"- {item}")
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    paths = _expand(root, patterns)
    banks_all = _load_banks(paths)
    if not banks_all:
        raise SystemExit("No saved pre-screen banks found.")

    pvoi_banks = [bank for bank in banks_all if bank["proposal_mode"] == "learned_pvoi_response_ranker"]
    analysis_banks = banks_all if args.include_non_pvoi_banks else pvoi_banks
    if len(analysis_banks) < 10:
        raise SystemExit(f"Need at least 10 analyzable PVOI banks, found {len(analysis_banks)}.")

    selected_rows, comparison_rows = _policy_rows(analysis_banks)
    selected_summary = _aggregate_selected(selected_rows)
    comparison_summary = _aggregate_comparisons(comparison_rows)
    pvoi_comparison_summary = [
        row for row in comparison_summary if row["proposal_mode"] == "learned_pvoi_response_ranker"
    ]
    term_diagnostics = _term_diagnostics(comparison_summary, "learned_pvoi_response_ranker")
    active_supported = [row["term"] for row in term_diagnostics if row["status"] == "active_supported"]
    active_mixed = [row["term"] for row in term_diagnostics if row["status"] == "active_mixed"]
    pvoi_seeds = {int(bank["seed"]) for bank in pvoi_banks if bank["seed"] is not None}
    audit_complete = (
        len(paths) >= 3
        and len(pvoi_banks) >= 12
        and len(pvoi_seeds) >= 3
        and len(term_diagnostics) == len(CORE_TERMS)
        and all(int(bank["variant_count"]) >= 8 for bank in pvoi_banks)
    )
    if len(active_supported) >= 4:
        status = "keep_as_bank_level_pvoi_mechanism_evidence_requires_online_ablation"
    elif len(active_supported) + len(active_mixed) >= 4:
        status = "keep_as_mixed_pvoi_mechanism_evidence_requires_score_redesign"
    else:
        status = "keep_as_negative_pvoi_term_audit_replace_hand_weighting"

    online_checks = {
        "patch103_uncertainty_reward": read_json(
            root / "paper_notes/patch103_pvoi_response_b36/patch103_decision.json"
        )
        if (root / "paper_notes/patch103_pvoi_response_b36/patch103_decision.json").exists()
        else {},
        "patch104_uncertainty_lcb": read_json(root / "paper_notes/patch104_lcb_response_b36/patch104_decision.json")
        if (root / "paper_notes/patch104_lcb_response_b36/patch104_decision.json").exists()
        else {},
    }

    report = {
        "schema": "md_qd_swarm_patch119_pvoi_term_ablation_v1",
        "config": {
            "input_glob": patterns,
            "include_non_pvoi_banks": args.include_non_pvoi_banks,
        },
        "dataset": {
            "input_path_count": len(paths),
            "bank_count": len(analysis_banks),
            "all_bank_count": len(banks_all),
            "pvoi_bank_count": len(pvoi_banks),
            "variant_count": sum(int(bank["variant_count"]) for bank in analysis_banks),
            "seeds": sorted({int(bank["seed"]) for bank in analysis_banks if bank["seed"] is not None}),
            "proposal_modes": sorted({str(bank["proposal_mode"]) for bank in analysis_banks}),
        },
        "inputs": [str(path) for path in paths],
        "selected_policy_summary": selected_summary,
        "comparison_summary": comparison_summary,
        "pvoi_comparison_summary": pvoi_comparison_summary,
        "term_diagnostics": term_diagnostics,
        "existing_online_checks": online_checks,
        "decision": {
            "audit_complete": audit_complete,
            "status": status,
            "active_supported_terms": len(active_supported),
            "active_terms": active_supported,
            "active_mixed_terms": active_mixed,
        },
        "limits": [
            "This audit reuses saved cheap pre-screen banks; it does not spend new official-driver evaluations.",
            "Only the actually selected variant has official outcome labels, so counterfactual ablation choices are evaluated by predicted archive/response proxies only.",
            "The evaluation-cost term is constant within the saved official-driver continuation banks and therefore cannot be audited here.",
            "Patch103 and Patch104 remain the online evidence that simple uncertainty reward/penalty variants did not lower observable archive regret.",
        ],
    }

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "pvoi_term_ablation_patch119.json", report)
    _write_csv(output_dir / "pvoi_term_ablation_selected_policy_summary.csv", selected_summary)
    _write_csv(output_dir / "pvoi_term_ablation_comparison_summary.csv", comparison_summary)
    _write_csv(output_dir / "pvoi_term_ablation_selected_rows.csv", selected_rows)
    _write_csv(output_dir / "pvoi_term_ablation_comparison_rows.csv", comparison_rows)
    _write_markdown(output_dir / "pvoi_term_ablation_patch119.md", report)
    _write_decision(output_dir / "patch119_decision.json", output_dir / "patch119_decision.md", report)
    print(
        {
            "output_dir": str(output_dir),
            "pvoi_banks": len(pvoi_banks),
            "status": status,
            "audit_complete": audit_complete,
            "active_supported_terms": len(active_supported),
        }
    )
    return 0 if audit_complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
