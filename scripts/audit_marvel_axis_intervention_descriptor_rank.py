"""Audit behavioral rank of safe redesigned axis interventions.

Consumes an existing axis-intervention smoke report.  It checks whether safe
interventions span the accepted descriptor axes or collapse to a low-rank
generic behavior mode.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--axis-smoke-json",
        default="paper_notes/marvel_opq_20260627_axis_intervention_smoke_m3_blend1_combined/marvel_redesigned_axis_intervention_smoke.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_axis_intervention_descriptor_rank_audit")
    parser.add_argument("--min-action-change-rate", type=float, default=0.02)
    parser.add_argument("--relative-rank-threshold", type=float, default=0.20)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    an = math.sqrt(sum(float(x) * float(x) for x in a))
    bn = math.sqrt(sum(float(x) * float(x) for x in b))
    if an <= 1.0e-12 or bn <= 1.0e-12:
        return 0.0
    return float(sum(float(x) * float(y) for x, y in zip(a, b)) / (an * bn))


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Axis-Intervention Descriptor Rank Audit",
        "",
        f"Rank pass: `{report.get('descriptor_rank_pass')}`",
        f"effective rank: `{report.get('effective_rank')}` / required `{report.get('required_rank')}`",
        f"safe vectors: `{report.get('safe_vector_count')}`",
        "",
        "| Variant | Vector | Norm |",
        "|---|---|---:|",
    ]
    for row in report.get("safe_vectors", []):
        lines.append(
            "| "
            f"`{row.get('variant')}` | "
            f"`{[round(float(x), 4) for x in row.get('vector', [])]}` | "
            f"{float(row.get('norm', 0.0)):.4f} |"
        )
    lines.extend(
        [
            "",
            f"Singular values: `{[round(float(x), 6) for x in report.get('singular_values', [])]}`",
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: offline audit over existing diagnostic rollouts only. No new rollout, no training, no weak gate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    import numpy as np

    args = build_argparser().parse_args()
    smoke_path = _resolve(args.axis_smoke_json)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    axes = [str(axis) for axis in smoke.get("descriptor_axes", [])]
    accepted = [str(axis) for axis in smoke.get("accepted_descriptor_dimensions", [])]
    accepted_indices = [axes.index(axis) for axis in accepted if axis in axes]
    safe_vectors = []
    for variant, row in sorted((smoke.get("intervention_summary") or {}).items()):
        if not bool(row.get("no_degrade_smoke_pass", False)):
            continue
        if _safe_float(row.get("mean_action_change_rate_vs_official", 0.0)) < float(args.min_action_change_rate):
            continue
        full_vector = [float(value) for value in row.get("mean_realized_delta", [0, 0, 0, 0])]
        vector = [full_vector[index] for index in accepted_indices]
        norm = math.sqrt(sum(value * value for value in vector))
        safe_vectors.append(
            {
                "variant": variant,
                "axis_name": row.get("axis_name"),
                "sign": row.get("sign"),
                "vector": vector,
                "norm": norm,
                "action_change_rate": row.get("mean_action_change_rate_vs_official"),
                "directional_cosine": row.get("mean_directional_cosine"),
                "axis_hit": row.get("axis_direction_hit_rate"),
            }
        )
    matrix = np.asarray([row["vector"] for row in safe_vectors], dtype=float)
    if matrix.size == 0:
        singular = np.asarray([], dtype=float)
        effective_rank = 0
    else:
        centered = matrix - matrix.mean(axis=0, keepdims=True)
        singular = np.linalg.svd(centered, compute_uv=False)
        threshold = float(args.relative_rank_threshold) * float(singular[0]) if singular.size else 0.0
        effective_rank = int(sum(float(value) > max(1.0e-9, threshold) for value in singular))
    required_rank = min(3, len(accepted))
    descriptor_rank_pass = bool(effective_rank >= required_rank)
    pairwise = []
    for i, left in enumerate(safe_vectors):
        for right in safe_vectors[i + 1:]:
            pairwise.append(
                {
                    "left": left["variant"],
                    "right": right["variant"],
                    "cosine": _cosine(left["vector"], right["vector"]),
                }
            )
    report = {
        "schema": "md_qd_swarm_marvel_axis_intervention_descriptor_rank_audit_v1",
        "purpose": "diagnose_safe_behavioral_rank_after_opq_lite_and_p_mid_failures",
        "axis_smoke_json": str(smoke_path),
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "descriptor_axes": axes,
        "accepted_descriptor_dimensions": accepted,
        "safe_vectors": safe_vectors,
        "safe_vector_count": len(safe_vectors),
        "singular_values": list(singular),
        "effective_rank": effective_rank,
        "required_rank": required_rank,
        "descriptor_rank_pass": descriptor_rank_pass,
        "pairwise_cosines": pairwise,
        "decision": (
            "Safe interventions span the accepted descriptor axes enough to justify another tiny descriptor-specific route test."
            if descriptor_rank_pass
            else "Safe interventions do not span the accepted descriptor axes. Return to descriptor/telemetry redesign before more OPQ head training."
        ),
    }
    json_report = _jsonable(report)
    (output_dir / "marvel_axis_intervention_descriptor_rank_audit.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_axis_intervention_descriptor_rank_audit.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "descriptor_rank_pass": descriptor_rank_pass, "effective_rank": effective_rank}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
