"""Fail-closed smoke checks for the non-formal C3 development JobManifest."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import build_t32_c3_development_job_manifest as c3_manifest


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT
    / "paper_notes"
    / "t32_plan19_c3_development_collection_20260712"
    / "c3_development_job_manifest_v5.json"
)
DEFAULT_OUTPUT = DEFAULT_MANIFEST.parent / "c3_development_manifest_contract_smoke_v5.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _expect_contract_error(action: Callable[[], object], expected_text: str) -> str:
    try:
        action()
    except c3_manifest.ContractError as exc:
        message = str(exc)
        if expected_text not in message:
            raise AssertionError(f"wrong failure: expected {expected_text!r}, got {message!r}") from exc
        return message
    raise AssertionError(f"expected ContractError containing {expected_text!r}")


def run(manifest_path: Path) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = c3_manifest.validate(manifest_path, require_phase1_pass=False)
    phase1_path = Path(str(dict(manifest["phase1_live_guard"])["path"])).resolve()
    phase1 = json.loads(phase1_path.read_text(encoding="utf-8-sig"))
    extension_path = Path(
        str(dict(manifest["phase1_extension_live_guard"])["path"])
    ).resolve()
    extension = json.loads(extension_path.read_text(encoding="utf-8-sig"))

    with tempfile.TemporaryDirectory(prefix="t32_c3_manifest_smoke_") as temporary:
        temporary_root = Path(temporary)

        c3_manifest.validate(manifest_path, require_phase1_pass=True)

        tampered_trace = copy.deepcopy(phase1)
        tampered_trace["physical_jobs"][0]["trace"]["sha256"] = "0" * 64
        tampered_trace_path = temporary_root / "tampered_trace_summary.json"
        _write(tampered_trace_path, tampered_trace)
        tampered_trace_message = _expect_contract_error(
            lambda: c3_manifest._validate_phase1_summary(tampered_trace_path),
            "trace binding is stale",
        )

        missing_segment = copy.deepcopy(phase1)
        missing_segment["physical_jobs"][0]["segments"] = []
        missing_segment_path = temporary_root / "missing_segment_summary.json"
        _write(missing_segment_path, missing_segment)
        missing_segment_message = _expect_contract_error(
            lambda: c3_manifest._validate_phase1_summary(missing_segment_path),
            "segment reports are incomplete",
        )

        tampered_extension = copy.deepcopy(extension)
        tampered_extension["physical_jobs"][0]["trace"]["sha256"] = "0" * 64
        tampered_extension_path = temporary_root / "tampered_extension_summary.json"
        _write(tampered_extension_path, tampered_extension)
        tampered_extension_message = _expect_contract_error(
            lambda: c3_manifest._validate_phase1_summary(
                tampered_extension_path,
                c3_manifest.PHASE1_EXTENSION_CERTIFIED_CELLS,
                label="Phase-1 extension",
            ),
            "trace binding is stale",
        )

        altered_manifest = copy.deepcopy(manifest)
        altered_manifest["unguarded_required_layout_ids"] = ["L1"]
        altered_manifest["payload_sha256"] = c3_manifest._canonical_sha256(
            {key: value for key, value in altered_manifest.items() if key != "payload_sha256"}
        )
        altered_manifest_path = temporary_root / "altered_manifest.json"
        _write(altered_manifest_path, altered_manifest)
        unguarded_layout_message = _expect_contract_error(
            lambda: c3_manifest.validate(altered_manifest_path, require_phase1_pass=False),
            "unresolved development-layout live guards",
        )

        overwrite_target = temporary_root / "manifest.json"
        c3_manifest.build(overwrite_target, int(manifest["fresh_seed_start"]))
        overwrite_message = _expect_contract_error(
            lambda: c3_manifest.build(overwrite_target, int(manifest["fresh_seed_start"]) + 100),
            "refusing to overwrite existing C3 JobManifest",
        )

    return {
        "schema": "md_qd_swarm_t32_c3_development_manifest_contract_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_development_manifest_contract_smoke",
        "passed": True,
        "manifest": {
            "path": str(manifest_path),
            "sha256": _sha256(manifest_path),
            "payload_sha256": str(manifest["payload_sha256"]),
        },
        "phase1_summary": {
            "path": str(phase1_path),
            "sha256": _sha256(phase1_path),
            "certified_layout_ids": ["L0", "L3", "L4"],
        },
        "phase1_extension_summary": {
            "path": str(extension_path),
            "sha256": _sha256(extension_path),
            "certified_layout_ids": ["L1", "L2", "L5"],
        },
        "positive_checks": {
            "all_l0_l5_scene_guards_admit_bounded_collection": True,
            "manifest_hash_and_source_bindings": True,
            "phase1_physical_jobs_not_static_jobs": True,
            "paired_target_generation_groups": True,
            "isolated_target_output_directories": True,
            "nonformal_permissions_preserved": True,
        },
        "negative_checks": {
            "tampered_trace_hash_rejected": tampered_trace_message,
            "tampered_extension_trace_hash_rejected": tampered_extension_message,
            "missing_segment_report_rejected": missing_segment_message,
            "unguarded_layout_block_removal_rejected": unguarded_layout_message,
            "manifest_overwrite_rejected": overwrite_message,
        },
        "claim_boundary": (
            "This is a CPU-only C3 development contract smoke. It creates no Isaac rollout, return label, "
            "C3 training, C4 RL, C5 archive, validation64, blind128, or formal claim."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run(args.job_manifest)
    _write(args.output.resolve(), result)
    print(json.dumps({
        "gate_status": result["gate_status"],
        "manifest_sha256": result["manifest"]["sha256"],
        "output": str(args.output.resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
