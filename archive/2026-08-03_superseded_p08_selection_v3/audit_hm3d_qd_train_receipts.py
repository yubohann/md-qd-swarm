"""Build immutable train-only evidence for realised-QD admission.

This is deliberately narrower than P08: it verifies whether a training
receipt archive is meaningful enough to *allow* realised-QD selection later.
It does not compare task quality and cannot support a QD result claim.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import canonical_sha256  # noqa: E402
from aerocity_method.evaluation.hm3d_p08_qd_selection import (  # noqa: E402
    TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS,
    TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE,
    TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES,
    TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES,
    TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES,
    ReceiptHistoryRow,
    receipt_history_from_p07,
)
from aerocity_method.runtime.hm3d_realised_qd import (  # noqa: E402
    HM3D_CANDIDATE_INTENT_SPEC,
    HM3D_REALISED_QD_SCHEMA_VERSION,
    audit_cross_scene_intent_realised_alignment,
    audit_intent_realised_alignment,
    audit_realised_qd_footprint_separation,
    audit_realised_qd_richness,
)

SCHEMA_VERSION = "hm3d-receipt-grounded-qd-train-admission-v1"


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable QD admission: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-history",
        type=Path,
        action="append",
        required=True,
        help="Completed immutable P07 train execution record. Repeat for every receipt.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_paths = tuple(path.expanduser().resolve() for path in args.train_history)
    rows = tuple(receipt_history_from_p07(_read(path)) for path in source_paths)
    hashes = tuple(row.source_record_sha256 for row in rows)
    if len(set(hashes)) != len(hashes):
        raise ValueError("QD train admission requires independent runtime records")
    descriptors = tuple(row.realised for row in rows)
    descriptor_audit = audit_realised_qd_richness(
        descriptors,
        minimum_samples=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES,
    )
    by_scene: dict[str, list[ReceiptHistoryRow]] = {}
    for row in rows:
        by_scene.setdefault(row.scene_id, []).append(row)
    scene_counts = {scene_id: len(scene_rows) for scene_id, scene_rows in by_scene.items()}
    calibration_scene_id = (
        min(scene_counts, key=lambda scene_id: (-scene_counts[scene_id], scene_id))
        if scene_counts
        else None
    )
    calibration_rows = (
        () if calibration_scene_id is None else tuple(by_scene[calibration_scene_id])
    )
    footprint_audit = audit_realised_qd_footprint_separation(
        tuple(row.realised for row in calibration_rows),
        tuple(row.public_new_free_voxel_keys for row in calibration_rows),
    )
    alignment_audit = audit_intent_realised_alignment(
        tuple(row.intent for row in rows),
        descriptors,
        minimum_samples=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES,
    )
    cross_scene_alignment = audit_cross_scene_intent_realised_alignment(
        tuple(row.intent for row in rows),
        descriptors,
        tuple(row.scene_id for row in rows),
        minimum_scenes=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES,
        minimum_samples_per_scene=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE,
    )
    intent_counts = Counter(HM3D_CANDIDATE_INTENT_SPEC.cell(row.intent) for row in rows)
    reasons: list[str] = []
    if descriptor_audit.status != "QD_DESCRIPTOR_ADMITTED":
        reasons.append("QD_DESCRIPTOR_NOT_ADMITTED")
    if footprint_audit.status != "QD_FOOTPRINT_SEPARATION_ADMITTED":
        reasons.append("QD_FOOTPRINT_SEPARATION_NOT_ADMITTED")
    if alignment_audit.status != "QD_INTENT_RECEIPT_ALIGNMENT_ADMITTED":
        reasons.append("QD_INTENT_RECEIPT_ALIGNMENT_NOT_ADMITTED")
    if len(scene_counts) < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES:
        reasons.append("QD_TRAIN_SCENE_DIVERSITY_NOT_ADMITTED")
    if any(
        count < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE
        for count in scene_counts.values()
    ):
        reasons.append("QD_TRAIN_SCENE_RECEIPT_FLOOR_NOT_MET")
    if len(calibration_rows) < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS:
        reasons.append("QD_DENSE_FOOTPRINT_CALIBRATION_SCENE_MISSING")
    if cross_scene_alignment.status != "QD_CROSS_SCENE_ALIGNMENT_ADMITTED":
        reasons.append("QD_CROSS_SCENE_ALIGNMENT_NOT_ADMITTED")
    unique_candidate_ids = len({row.candidate_id for row in rows})
    unique_candidate_manifests = len({row.candidate_manifest_hash for row in rows})
    if (
        unique_candidate_ids < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
        or unique_candidate_manifests < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
    ):
        reasons.append("QD_TRAIN_RECEIPTS_NOT_INDEPENDENT")
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "status": "QD_TRAIN_RECEIPT_ADMITTED" if not reasons else "QD_TRAIN_RECEIPT_NOT_ADMITTED",
        "synthetic": False,
        "formal_result": False,
        "claim_limit": (
            "Train-only realised-QD admission. It neither selects on validation nor proves a "
            "task-quality advantage over no-QD or planned-QD."
        ),
        "descriptor_schema_version": HM3D_REALISED_QD_SCHEMA_VERSION,
        "receipt_count": len(rows),
        "candidate_independence": {
            "unique_candidate_id_count": unique_candidate_ids,
            "unique_candidate_manifest_count": unique_candidate_manifests,
            "minimum_unique_candidate_count": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES,
            "status": (
                "QD_TRAIN_CANDIDATES_INDEPENDENT"
                if (
                    unique_candidate_ids
                    >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
                    and unique_candidate_manifests
                    >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
                )
                else "QD_TRAIN_CANDIDATES_NOT_INDEPENDENT"
            ),
        },
        "scene_admission": {
            "scene_count": len(scene_counts),
            "minimum_scene_count": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES,
            "minimum_receipts_per_scene": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE,
            "minimum_dense_scene_receipts": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS,
            "scene_receipt_counts": [
                {"scene_id": scene_id, "receipt_count": scene_counts[scene_id]}
                for scene_id in sorted(scene_counts)
            ],
            "footprint_calibration_scene_id": calibration_scene_id,
            "footprint_calibration_receipt_count": len(calibration_rows),
            "status": (
                "QD_TRAIN_SCENE_ADMITTED"
                if (
                    len(scene_counts) >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES
                    and all(
                        count >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE
                        for count in scene_counts.values()
                    )
                    and len(calibration_rows)
                    >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS
                    and footprint_audit.status == "QD_FOOTPRINT_SEPARATION_ADMITTED"
                    and cross_scene_alignment.status == "QD_CROSS_SCENE_ALIGNMENT_ADMITTED"
                )
                else "QD_TRAIN_SCENE_NOT_ADMITTED"
            ),
        },
        "source_runtime_record_sha256": list(hashes),
        "selected_candidate_ids": [row.candidate_id for row in rows],
        "intent_cell_counts": [
            {"cell": list(cell), "receipt_count": count}
            for cell, count in sorted(intent_counts.items())
        ],
        "realised_descriptor_admission": descriptor_audit.to_dict(),
        "public_footprint_separation": footprint_audit.to_dict(),
        "intent_receipt_alignment": alignment_audit.to_dict(),
        "cross_scene_intent_receipt_alignment": cross_scene_alignment.to_dict(),
        "reasons": reasons,
    }
    payload["train_admission_sha256"] = canonical_sha256(payload)
    output = args.output.expanduser().resolve()
    _write_new(output, payload)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "receipt_count": len(rows),
                "reasons": reasons,
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
