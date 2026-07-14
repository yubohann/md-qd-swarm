"""Audit original-vs-rotated MARVEL A8 diagnostic pairs.

This audit is deliberately conservative. It checks whether rotated-map replay
contains explicit A8 metadata, then compares official metrics, official-QD
descriptors, and raw same-index action/logit traces between an original smoke
and a rotated smoke. A true MARVEL action-equivariance claim still requires a
validated heading/action permutation; this script reports that boundary rather
than hiding it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES, official_descriptor, official_metric_quality


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a8_equivariance_audit_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _l2(xs: list[float], ys: list[float]) -> float:
    if not xs or not ys:
        return 0.0
    n = min(len(xs), len(ys))
    return math.sqrt(sum((float(xs[i]) - float(ys[i])) ** 2 for i in range(n)))


def _l1(xs: list[float], ys: list[float]) -> float:
    if not xs or not ys:
        return 0.0
    n = min(len(xs), len(ys))
    return sum(abs(float(xs[i]) - float(ys[i])) for i in range(n)) / max(1, n)


def _metric_payload(row: dict[str, Any]) -> dict[str, Any]:
    metrics = dict(row.get("compact_metrics") or {})
    return {
        "travel_dist": _float(metrics.get("travel_dist")),
        "explored_rate": _float(metrics.get("explored_rate")),
        "success_rate": bool(metrics.get("success_rate", False)),
        "overlap_ratio_mean": _float(metrics.get("mean_overlap_ratio", metrics.get("overlap_ratio_mean", 0.0))),
        "dist_to_0_90": metrics.get("dist_to_0_90"),
    }


def _policy_rows(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    candidate_reports = report.get("candidate_reports") if isinstance(report.get("candidate_reports"), list) else []
    if not candidate_reports:
        return {}
    rows_by_policy = candidate_reports[0].get("policy_rows")
    if not isinstance(rows_by_policy, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for label, rows in rows_by_policy.items():
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            out[str(label)] = rows[0]
    return out


def _metric_gap(original_row: dict[str, Any], rotated_row: dict[str, Any]) -> dict[str, Any]:
    om = _metric_payload(original_row)
    rm = _metric_payload(rotated_row)
    original_descriptor = list(official_descriptor(om))
    rotated_descriptor = list(official_descriptor(rm))
    return {
        "original_metrics": om,
        "rotated_metrics": rm,
        "metric_deltas_rotated_minus_original": {
            "explored_rate": rm["explored_rate"] - om["explored_rate"],
            "success_rate": float(rm["success_rate"]) - float(om["success_rate"]),
            "travel_dist": rm["travel_dist"] - om["travel_dist"],
            "overlap_ratio_mean": rm["overlap_ratio_mean"] - om["overlap_ratio_mean"],
        },
        "original_quality": official_metric_quality(om),
        "rotated_quality": official_metric_quality(rm),
        "quality_delta_rotated_minus_original": official_metric_quality(rm) - official_metric_quality(om),
        "descriptor_names": list(OFFICIAL_DESCRIPTOR_NAMES),
        "original_descriptor": original_descriptor,
        "rotated_descriptor_after_inverse_transform": rotated_descriptor,
        "descriptor_l2_gap": _l2(original_descriptor, rotated_descriptor),
    }


def _logit_stats(original_rows: list[dict[str, Any]], rotated_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_key_rot = {
        (
            int(row.get("step_index", -1)),
            int(row.get("agent_id", -1)),
            int(row.get("call_index", -1)),
        ): row
        for row in rotated_rows
    }
    matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in original_rows:
        key = (
            int(row.get("step_index", -1)),
            int(row.get("agent_id", -1)),
            int(row.get("call_index", -1)),
        )
        if key in by_key_rot:
            matched.append((row, by_key_rot[key]))

    def values(name: str) -> list[float]:
        out: list[float] = []
        for orig, rot in matched:
            o = ((orig.get("logit_contract") or {}).get(name)) or []
            r = ((rot.get("logit_contract") or {}).get(name)) or []
            if isinstance(o, list) and isinstance(r, list) and o and r:
                out.append(_l1([_float(x) for x in o], [_float(x) for x in r]))
        return out

    def values_valid_intersection(name: str) -> list[float]:
        out: list[float] = []
        for orig, rot in matched:
            o = ((orig.get("logit_contract") or {}).get(name)) or []
            r = ((rot.get("logit_contract") or {}).get(name)) or []
            oa = orig.get("action_contract") or {}
            ra = rot.get("action_contract") or {}
            ov = oa.get("valid_action_mask") if isinstance(oa.get("valid_action_mask"), list) else []
            rv = ra.get("valid_action_mask") if isinstance(ra.get("valid_action_mask"), list) else []
            if not (isinstance(o, list) and isinstance(r, list) and o and r and ov and rv):
                continue
            n = min(len(o), len(r), len(ov), len(rv))
            keep = [i for i in range(n) if bool(ov[i]) and bool(rv[i])]
            if keep:
                out.append(
                    sum(abs(_float(o[i]) - _float(r[i])) for i in keep) / max(1, len(keep))
                )
        return out

    official_l1 = values("official_logp_prefix")
    candidate_l1 = values("candidate_logp_prefix")
    target_l1 = values("target_prob_prefix")
    official_valid_l1 = values_valid_intersection("official_logp_prefix")
    candidate_valid_l1 = values_valid_intersection("candidate_logp_prefix")
    action_agreement = []
    valid_mask_hamming = []
    semantic_heading_errors = []
    semantic_records = 0
    semantic_permutation_records = 0
    semantic_permutation_mean_iou = []
    semantic_permuted_exec_agreement = []
    official_semantic_permuted_l1 = []
    candidate_semantic_permuted_l1 = []
    waypoint_heading_stats: dict[str, dict[str, Any]] = {}

    def _heading_bin_set(action: dict[str, Any], shift: int = 0, n_bins: int = 0) -> set[int]:
        bins = action.get("heading_bins") if isinstance(action.get("heading_bins"), list) else []
        if n_bins <= 0:
            return {int(item) for item in bins}
        return {int((int(item) + int(shift)) % int(n_bins)) for item in bins}

    def _xy(action: dict[str, Any]) -> tuple[float, float] | None:
        xy = action.get("neighbor_relative_xy_norm")
        if not (isinstance(xy, list) and len(xy) >= 2):
            return None
        return (_float(xy[0]), _float(xy[1]))

    def _rotate_xy(xy: tuple[float, float], degrees: float, convention: str) -> tuple[float, float]:
        # Two conventions are audited because PIL image rotation and MARVEL
        # world coordinates may disagree in handedness. This is a diagnostic,
        # not a claim.
        theta = math.radians(float(degrees) if convention == "ccw" else -float(degrees))
        c = math.cos(theta)
        s = math.sin(theta)
        x, y = xy
        return (c * x - s * y, s * x + c * y)

    def _xy_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2)

    def _infer_heading_permutation(
        orig_sem: dict[str, Any],
        rot_sem: dict[str, Any],
        metadata: dict[str, Any],
        *,
        use_waypoint_geometry: bool = False,
        waypoint_convention: str = "ccw",
    ) -> tuple[dict[int, int], list[float], list[float]]:
        orig_actions = orig_sem.get("actions") if isinstance(orig_sem.get("actions"), list) else []
        rot_actions = rot_sem.get("actions") if isinstance(rot_sem.get("actions"), list) else []
        n_bins = int(rot_sem.get("num_heading_bins") or orig_sem.get("num_heading_bins") or 0)
        if not orig_actions or not rot_actions or n_bins <= 0:
            return {}, [], []
        degrees = _float(metadata.get("rotation_degrees"), 0.0)
        shift = int(round(degrees / 360.0 * n_bins)) % n_bins
        mapping: dict[int, int] = {}
        ious: list[float] = []
        xy_distances: list[float] = []
        for orig_action in orig_actions:
            if not bool(orig_action.get("valid")):
                continue
            orig_index = int(orig_action.get("action_index", -1))
            shifted_bins = _heading_bin_set(orig_action, shift=shift, n_bins=n_bins)
            if not shifted_bins:
                continue
            best: tuple[float, int, int] | None = None
            for rot_action in rot_actions:
                if not bool(rot_action.get("valid")):
                    continue
                rot_bins = _heading_bin_set(rot_action, shift=0, n_bins=n_bins)
                if not rot_bins:
                    continue
                union = shifted_bins | rot_bins
                iou = len(shifted_bins & rot_bins) / max(1, len(union))
                orig_rank = int(orig_action.get("heading_candidate_rank", 0))
                rot_rank = int(rot_action.get("heading_candidate_rank", 0))
                rank_penalty = abs(orig_rank - rot_rank)
                xy_distance = 0.0
                xy_available = False
                if use_waypoint_geometry:
                    orig_xy = _xy(orig_action)
                    rot_xy = _xy(rot_action)
                    if orig_xy is not None and rot_xy is not None:
                        transformed = _rotate_xy(orig_xy, degrees, waypoint_convention)
                        xy_distance = _xy_dist(transformed, rot_xy)
                        xy_available = True
                    else:
                        xy_distance = 999.0
                candidate = (
                    float(iou),
                    -float(xy_distance),
                    1.0 if xy_available else 0.0,
                    -rank_penalty,
                    -int(rot_action.get("action_index", -1)),
                )
                if best is None or candidate > best:
                    best = candidate
            if best is None:
                continue
            mapped_index = int(-best[4])
            mapping[orig_index] = mapped_index
            ious.append(float(best[0]))
            if use_waypoint_geometry:
                xy_distances.append(float(-best[1]))
        return mapping, ious, xy_distances

    def _permuted_l1(name: str, orig: dict[str, Any], rot: dict[str, Any], mapping: dict[int, int]) -> float | None:
        o = ((orig.get("logit_contract") or {}).get(name)) or []
        r = ((rot.get("logit_contract") or {}).get(name)) or []
        if not (isinstance(o, list) and isinstance(r, list) and o and r and mapping):
            return None
        values = []
        for i, j in mapping.items():
            if 0 <= i < len(o) and 0 <= j < len(r):
                values.append(abs(_float(o[i]) - _float(r[j])))
        return sum(values) / len(values) if values else None

    for orig, rot in matched:
        oa = orig.get("action_contract") or {}
        ra = rot.get("action_contract") or {}
        action_agreement.append(
            1.0
            if int(oa.get("executed_action_index", -999)) == int(ra.get("executed_action_index", -998))
            else 0.0
        )
        ov = oa.get("valid_action_mask") if isinstance(oa.get("valid_action_mask"), list) else []
        rv = ra.get("valid_action_mask") if isinstance(ra.get("valid_action_mask"), list) else []
        if ov and rv:
            n = min(len(ov), len(rv))
            valid_mask_hamming.append(sum(1.0 for i in range(n) if bool(ov[i]) != bool(rv[i])) / max(1, n))

        orig_sem = orig.get("action_semantics_contract") if isinstance(orig.get("action_semantics_contract"), dict) else {}
        rot_sem = rot.get("action_semantics_contract") if isinstance(rot.get("action_semantics_contract"), dict) else {}
        metadata = rot.get("map_metadata") if isinstance(rot.get("map_metadata"), dict) else {}
        if orig_sem.get("available") and rot_sem.get("available"):
            orig_actions = orig_sem.get("actions") if isinstance(orig_sem.get("actions"), list) else []
            rot_actions = rot_sem.get("actions") if isinstance(rot_sem.get("actions"), list) else []
            orig_idx = int(oa.get("executed_action_index", -1))
            rot_idx = int(ra.get("executed_action_index", -1))
            if 0 <= orig_idx < len(orig_actions) and 0 <= rot_idx < len(rot_actions):
                orig_action = orig_actions[orig_idx]
                rot_action = rot_actions[rot_idx]
                orig_center = orig_action.get("heading_center_bin_proxy")
                rot_center = rot_action.get("heading_center_bin_proxy")
                n_bins = int(rot_sem.get("num_heading_bins") or orig_sem.get("num_heading_bins") or 0)
                degrees = _float(metadata.get("rotation_degrees"), 0.0)
                if orig_center is not None and rot_center is not None and n_bins > 0:
                    semantic_records += 1
                    expected = (int(orig_center) + round(degrees / 360.0 * n_bins)) % n_bins
                    raw_error = abs(int(rot_center) - int(expected)) % n_bins
                    semantic_heading_errors.append(float(min(raw_error, n_bins - raw_error)))
            mapping, ious, _xy_distances = _infer_heading_permutation(orig_sem, rot_sem, metadata)
            if mapping:
                semantic_permutation_records += 1
                if ious:
                    semantic_permutation_mean_iou.append(sum(ious) / len(ious))
                orig_idx = int(oa.get("executed_action_index", -1))
                rot_idx = int(ra.get("executed_action_index", -1))
                if orig_idx in mapping:
                    semantic_permuted_exec_agreement.append(1.0 if int(mapping[orig_idx]) == rot_idx else 0.0)
                official_perm = _permuted_l1("official_logp_prefix", orig, rot, mapping)
                candidate_perm = _permuted_l1("candidate_logp_prefix", orig, rot, mapping)
                if official_perm is not None:
                    official_semantic_permuted_l1.append(float(official_perm))
                if candidate_perm is not None:
                    candidate_semantic_permuted_l1.append(float(candidate_perm))

            for convention in ("ccw", "cw"):
                wp_mapping, wp_ious, wp_xy = _infer_heading_permutation(
                    orig_sem,
                    rot_sem,
                    metadata,
                    use_waypoint_geometry=True,
                    waypoint_convention=convention,
                )
                if wp_mapping:
                    key_prefix = f"waypoint_heading_{convention}"
                    official_wp = _permuted_l1("official_logp_prefix", orig, rot, wp_mapping)
                    candidate_wp = _permuted_l1("candidate_logp_prefix", orig, rot, wp_mapping)
                    if key_prefix not in waypoint_heading_stats:
                        waypoint_heading_stats[key_prefix] = {
                            "records": 0,
                            "mean_iou": [],
                            "mean_xy_distance": [],
                            "exec_agreement": [],
                            "official_l1": [],
                            "candidate_l1": [],
                        }
                    stats = waypoint_heading_stats[key_prefix]
                    stats["records"] += 1
                    if wp_ious:
                        stats["mean_iou"].append(sum(wp_ious) / len(wp_ious))
                    if wp_xy:
                        stats["mean_xy_distance"].append(sum(wp_xy) / len(wp_xy))
                    orig_idx = int(oa.get("executed_action_index", -1))
                    rot_idx = int(ra.get("executed_action_index", -1))
                    if orig_idx in wp_mapping:
                        stats["exec_agreement"].append(1.0 if int(wp_mapping[orig_idx]) == rot_idx else 0.0)
                    if official_wp is not None:
                        stats["official_l1"].append(float(official_wp))
                    if candidate_wp is not None:
                        stats["candidate_l1"].append(float(candidate_wp))

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    waypoint_heading_summary = {}
    for key, stats in waypoint_heading_stats.items():
        waypoint_heading_summary[key] = {
            "candidate_count": int(stats["records"]),
            "mean_heading_iou": mean(stats["mean_iou"]),
            "mean_waypoint_xy_distance": mean(stats["mean_xy_distance"]),
            "executed_action_permuted_agreement": mean(stats["exec_agreement"]),
            "mean_official_logp_l1_permuted": mean(stats["official_l1"]),
            "mean_candidate_logp_l1_permuted": mean(stats["candidate_l1"]),
        }

    return {
        "matched_transition_count": len(matched),
        "raw_same_index_boundary": (
            "These same-index action/logit comparisons are diagnostics only. "
            "A true equivariance score requires a validated MARVEL heading/action permutation."
        ),
        "mean_official_logp_l1_same_index": mean(official_l1),
        "mean_candidate_logp_l1_same_index": mean(candidate_l1),
        "mean_official_logp_l1_valid_intersection_same_index": mean(official_valid_l1),
        "mean_candidate_logp_l1_valid_intersection_same_index": mean(candidate_valid_l1),
        "mean_target_prob_l1_same_index": mean(target_l1),
        "executed_action_same_index_agreement": mean(action_agreement),
        "valid_action_mask_hamming_same_index": mean(valid_mask_hamming),
        "action_semantics_available_count": semantic_records,
        "mean_executed_action_heading_rotation_error_bins": mean(semantic_heading_errors),
        "heading_bin_permutation_candidate_count": semantic_permutation_records,
        "heading_bin_permutation_mean_iou": mean(semantic_permutation_mean_iou),
        "executed_action_heading_bin_permuted_agreement": mean(semantic_permuted_exec_agreement),
        "mean_official_logp_l1_heading_bin_permuted": mean(official_semantic_permuted_l1),
        "mean_candidate_logp_l1_heading_bin_permuted": mean(candidate_semantic_permuted_l1),
        "heading_bin_permutation_boundary": (
            "This candidate permutation only aligns action heading-bin semantics. "
            "It does not validate waypoint/node correspondence under map rotation."
        ),
        "waypoint_heading_permutation_candidates": waypoint_heading_summary,
        "waypoint_heading_permutation_boundary": (
            "These candidates combine replay-relative waypoint coordinates with "
            "heading-bin overlap under two possible rotation handedness conventions. "
            "They still do not prove official MARVEL action equivariance without "
            "whole-source validation."
        ),
        "action_semantics_boundary": (
            "This uses heading_center_bin_proxy from replay semantics. It is a "
            "contract audit for heading/action permutation work, not a final "
            "equivariance proof."
        ),
    }


def build_report(original_dir: Path, rotated_dir: Path) -> dict[str, Any]:
    original_report = _read_json(original_dir / "marvel_descriptor_residual_policy_smoke.json")
    rotated_report = _read_json(rotated_dir / "marvel_descriptor_residual_policy_smoke.json")
    original_rows = _policy_rows(original_report)
    rotated_rows = _policy_rows(rotated_report)

    policy_gaps = {}
    for label in sorted(set(original_rows) & set(rotated_rows)):
        policy_gaps[label] = _metric_gap(original_rows[label], rotated_rows[label])

    original_transitions = _read_jsonl(original_dir / "marvel_abc_replay_transitions.jsonl")
    rotated_transitions = _read_jsonl(rotated_dir / "marvel_abc_replay_transitions.jsonl")
    rotated_metadata = {}
    for row in rotated_transitions:
        metadata = row.get("map_metadata")
        if isinstance(metadata, dict) and metadata:
            rotated_metadata = metadata
            break

    descriptor_gaps = [
        float(item.get("descriptor_l2_gap", 0.0))
        for item in policy_gaps.values()
        if isinstance(item, dict)
    ]
    official_gap = policy_gaps.get("official_checkpoint", {})
    official_descriptor_gap = _float(official_gap.get("descriptor_l2_gap"), default=1.0) if isinstance(official_gap, dict) else 1.0
    logit_stats = _logit_stats(original_transitions, rotated_transitions)
    metadata_passed = bool(
        rotated_metadata.get("rotation_id")
        and rotated_metadata.get("heading_transform")
        and rotated_metadata.get("inverse_descriptor_transform")
    )
    action_permutation_available = False
    ready_for_equivariance_claim = bool(
        metadata_passed
        and action_permutation_available
        and official_descriptor_gap <= 0.10
        and (logit_stats.get("matched_transition_count") or 0) > 0
    )
    return {
        "schema": SCHEMA,
        "original_dir": str(original_dir),
        "rotated_dir": str(rotated_dir),
        "original_ok": bool(original_report.get("ok")),
        "rotated_ok": bool(rotated_report.get("ok")),
        "rotated_map_metadata": rotated_metadata,
        "a8_rotation_metadata_passed": metadata_passed,
        "policy_metric_gaps": policy_gaps,
        "max_descriptor_l2_gap": max(descriptor_gaps) if descriptor_gaps else None,
        "official_descriptor_l2_gap": official_descriptor_gap,
        "action_logit_diagnostics": logit_stats,
        "action_permutation_available": action_permutation_available,
        "ready_for_equivariance_claim": ready_for_equivariance_claim,
        "ready_for_official_scaleup": False,
        "decision": "a8_equivariance_not_ready_for_claim"
        if not ready_for_equivariance_claim
        else "a8_equivariance_tiny_smoke_passed_not_scaleup",
        "blockers": [
            "No validated MARVEL heading/action permutation is implemented."
            if not action_permutation_available
            else "",
            "This is a one-map tiny smoke, not a whole rotated source holdout.",
            "P0 official alignment and P0 selected_count gates are still separate blockers.",
        ],
        "boundary": (
            "A8 compares original and rotated smoke outputs. It does not pass P0, "
            "does not authorize b80/b120/b160, and does not support a paper claim "
            "until whole-source rotated holdout and action-permutation equivariance "
            "are implemented."
        ),
    }


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_a8_equivariance_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    lines = [
        "# MARVEL A8 Equivariance / Source-Shift Audit",
        "",
        f"Decision: `{report['decision']}`",
        f"Original OK: `{report['original_ok']}`",
        f"Rotated OK: `{report['rotated_ok']}`",
        f"A8 rotation metadata passed: `{report['a8_rotation_metadata_passed']}`",
        f"Ready for equivariance claim: `{report['ready_for_equivariance_claim']}`",
        f"Ready for official scale-up: `{report['ready_for_official_scaleup']}`",
        f"Official descriptor L2 gap: `{report['official_descriptor_l2_gap']}`",
        f"Max descriptor L2 gap: `{report['max_descriptor_l2_gap']}`",
        "",
        "## Action/Logit Diagnostics",
        "",
    ]
    for key, value in (report.get("action_logit_diagnostics") or {}).items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Blockers", ""])
    for blocker in report.get("blockers") or []:
        if blocker:
            lines.append(f"- {blocker}")
    lines.extend(["", "## Boundary", "", str(report.get("boundary", ""))])
    (output_dir / "marvel_a8_equivariance_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", required=True)
    parser.add_argument("--rotated-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    original_dir = _resolve(args.original_dir)
    rotated_dir = _resolve(args.rotated_dir)
    output_dir = _resolve(args.output_dir)
    report = build_report(original_dir, rotated_dir)
    write_outputs(report, output_dir)
    print(json.dumps({
        "output_dir": str(output_dir),
        "decision": report["decision"],
        "a8_rotation_metadata_passed": report["a8_rotation_metadata_passed"],
        "ready_for_equivariance_claim": report["ready_for_equivariance_claim"],
        "official_descriptor_l2_gap": report["official_descriptor_l2_gap"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
