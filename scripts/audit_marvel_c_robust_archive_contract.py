"""Audit C-route robust/modal-cell archive semantics for official MARVEL gates.

The official alignment gate records repeated official descriptors for each
candidate. This script recomputes archive variants from the raw candidate rows:

* mean-cell archive: place a candidate in the cell of the repeated-mean descriptor;
* modal-cell archive: place it in the most frequent repeated-eval cell;
* stability-weighted modal archive: penalize candidates whose repeated cells are
  unstable even if their mean quality is high.

This is an audit/reporting tool. It does not run MARVEL rollouts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alignment-json",
        nargs="+",
        required=True,
        help="One or more marvel_official_alignment_gate.json files.",
    )
    parser.add_argument("--output-dir", default=str(root / "paper_notes" / "abc_exec_20260626_C_robust_archive_contract_audit"))
    parser.add_argument("--uncertainty-penalty", type=float, default=0.05)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _archive_qd(rows: list[dict[str, Any]], *, cell_key: str, quality_key: str) -> dict[str, Any]:
    cells: dict[str, float] = {}
    for row in rows:
        cell = row.get(cell_key)
        if not cell:
            continue
        cell = str(cell)
        quality = _safe_float(row.get(quality_key), 0.0)
        cells[cell] = max(cells.get(cell, -1.0e9), quality)
    return {
        "cells": len(cells),
        "qd": float(sum(max(0.0, value) for value in cells.values())),
        "cell_values": cells,
    }


def _candidate_audit(row: dict[str, Any], *, uncertainty_penalty: float) -> dict[str, Any]:
    episode_cell_ids = [str(item) for item in row.get("episode_cell_ids", [])]
    modal_cell_id = row.get("official_modal_cell_id")
    modal_fraction = _safe_float(row.get("official_modal_cell_fraction"), 0.0)
    if not modal_cell_id and episode_cell_ids:
        modal_cell_id, count = Counter(episode_cell_ids).most_common(1)[0]
        modal_fraction = count / max(1, len(episode_cell_ids))
    official_quality = _safe_float(row.get("official_quality"), 0.0)
    uncertainty = _safe_float(row.get("official_descriptor_std_mean"), 0.0)
    robust_quality = max(0.0, official_quality - float(uncertainty_penalty) * uncertainty)
    mean_cell_id = str(row.get("official_cell_id", ""))
    modal_cell_id = str(modal_cell_id) if modal_cell_id else ""
    stability = _safe_float(row.get("official_cell_stability"), 0.0)
    return {
        "policy_id": row.get("policy_id"),
        "algorithm": row.get("algorithm"),
        "mean_cell_id": mean_cell_id,
        "modal_cell_id": modal_cell_id,
        "episode_cell_ids": episode_cell_ids,
        "episode_count": len(episode_cell_ids),
        "mean_cell_stability": stability,
        "modal_cell_fraction": modal_fraction,
        "mean_cell_unseen": bool(stability <= 0.0),
        "mean_vs_modal_disagree": bool(modal_cell_id and modal_cell_id != mean_cell_id),
        "official_quality": official_quality,
        "official_quality_robust": robust_quality,
        "stability_weighted_modal_quality": robust_quality * modal_fraction,
        "descriptor_uncertainty": uncertainty,
    }


def _algorithm_audit(name: str, summary: dict[str, Any], *, uncertainty_penalty: float) -> dict[str, Any]:
    rows = [
        _candidate_audit(row, uncertainty_penalty=uncertainty_penalty)
        for row in summary.get("candidate_rows", [])
    ]
    mean_archive = _archive_qd(rows, cell_key="mean_cell_id", quality_key="official_quality")
    mean_robust_archive = _archive_qd(rows, cell_key="mean_cell_id", quality_key="official_quality_robust")
    modal_archive = _archive_qd(rows, cell_key="modal_cell_id", quality_key="official_quality")
    modal_robust_archive = _archive_qd(rows, cell_key="modal_cell_id", quality_key="official_quality_robust")
    stability_weighted_modal_archive = _archive_qd(
        rows,
        cell_key="modal_cell_id",
        quality_key="stability_weighted_modal_quality",
    )
    return {
        "algorithm": name,
        "candidate_count": len(rows),
        "mean_cell_archive": mean_archive,
        "mean_cell_robust_archive": mean_robust_archive,
        "modal_cell_archive": modal_archive,
        "modal_cell_robust_archive": modal_robust_archive,
        "stability_weighted_modal_archive": stability_weighted_modal_archive,
        "mean_cell_stability_mean": _mean([_safe_float(row.get("mean_cell_stability")) for row in rows]),
        "modal_cell_fraction_mean": _mean([_safe_float(row.get("modal_cell_fraction")) for row in rows]),
        "mean_cell_unseen_rate": _mean([1.0 if row.get("mean_cell_unseen") else 0.0 for row in rows]),
        "mean_vs_modal_disagreement_rate": _mean([1.0 if row.get("mean_vs_modal_disagree") else 0.0 for row in rows]),
        "descriptor_uncertainty_mean": _mean([_safe_float(row.get("descriptor_uncertainty")) for row in rows]),
        "candidate_rows": rows,
        "contract_decision": (
            "unstable_mean_cell"
            if any(row.get("mean_cell_unseen") for row in rows)
            else "mean_cell_observed"
        ),
    }


def _audit_file(path: Path, *, uncertainty_penalty: float) -> dict[str, Any]:
    payload = _read_json(path)
    algorithms = {
        name: _algorithm_audit(name, summary, uncertainty_penalty=uncertainty_penalty)
        for name, summary in (payload.get("algorithm_summaries") or {}).items()
    }
    return {
        "alignment_json": str(path),
        "gate": payload.get("gate"),
        "episode_indices": payload.get("episode_indices"),
        "selection_mode": payload.get("selection_mode"),
        "candidate_pool_multiplier": payload.get("candidate_pool_multiplier"),
        "algorithm_audits": algorithms,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL C Robust Archive Contract Audit",
        "",
        f"Uncertainty penalty: `{payload.get('uncertainty_penalty')}`",
        "",
    ]
    for file_audit in payload.get("file_audits", []):
        lines.extend(
            [
                f"## {Path(file_audit['alignment_json']).parent.name}",
                "",
                f"Gate: `{file_audit.get('gate')}`",
                "",
                "| Algorithm | Candidates | Mean cells/QD | Modal cells/QD | Modal robust QD | Stability-weighted modal QD | Mean-cell stability | Modal fraction | Mean-cell unseen | Mean/modal disagree |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, audit in sorted(file_audit.get("algorithm_audits", {}).items()):
            lines.append(
                "| "
                f"{name} | "
                f"{audit['candidate_count']} | "
                f"{audit['mean_cell_archive']['cells']}/{audit['mean_cell_archive']['qd']:.4f} | "
                f"{audit['modal_cell_archive']['cells']}/{audit['modal_cell_archive']['qd']:.4f} | "
                f"{audit['modal_cell_robust_archive']['qd']:.4f} | "
                f"{audit['stability_weighted_modal_archive']['qd']:.4f} | "
                f"{audit['mean_cell_stability_mean']:.4f} | "
                f"{audit['modal_cell_fraction_mean']:.4f} | "
                f"{audit['mean_cell_unseen_rate']:.4f} | "
                f"{audit['mean_vs_modal_disagreement_rate']:.4f} |"
            )
        lines.extend(
            [
                "",
                "Decision guard:",
                "",
                "- If mean-cell unseen is high, paper tables must not rely only on repeated-mean cell archive.",
                "- Modal-cell and stability-weighted modal-cell archives should be reported for C-route robustness.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    file_audits = [
        _audit_file(Path(path).resolve(), uncertainty_penalty=float(args.uncertainty_penalty))
        for path in args.alignment_json
    ]
    payload = {
        "schema": "md_qd_swarm_marvel_c_robust_archive_contract_audit_v1",
        "uncertainty_penalty": float(args.uncertainty_penalty),
        "file_audits": file_audits,
    }
    write_json(output_dir / "marvel_c_robust_archive_contract_audit.json", payload)
    _write_markdown(output_dir / "marvel_c_robust_archive_contract_audit.md", payload)
    print(json.dumps({"output_dir": str(output_dir), "files": len(file_audits)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
