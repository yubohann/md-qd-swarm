#!/usr/bin/env python3
"""Positive and fail-closed smoke for the L1/L2/L5 Phase-0 manifest."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_t32_rivermark_layout_live_target_guard_manifest as manifest_module


DEFAULT_PAIR_INDEX = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_target_pair_smoke_20260712"
    / "phase1_command_smoke"
    / "target_pair_smoke_index.json"
)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def rehash(value: dict[str, Any]) -> None:
    value["static_contract_sha256"] = manifest_module._static_contract_sha256(value)
    value["payload_sha256"] = manifest_module._payload_sha256(value)


def expect_rejection(name: str, mutate: Callable[[dict[str, Any]], None], source: Path, root: Path) -> dict[str, Any]:
    payload = json.loads(source.read_text(encoding="utf-8"))
    mutate(payload)
    rehash(payload)
    path = root / f"negative_{name}.json"
    write_json(path, payload)
    try:
        manifest_module.validate(path)
    except manifest_module.ManifestError as exc:
        return {"case": name, "passed": True, "rejection": str(exc), "path": str(path)}
    return {"case": name, "passed": False, "rejection": "validator accepted tampered manifest", "path": str(path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-pair-index", type=Path, default=DEFAULT_PAIR_INDEX)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite smoke artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    workspace = Path(tempfile.mkdtemp(prefix="phase0_l1_l2_l5_manifest_", dir=output.parent))
    manifest_path = workspace / "target_live_guard_job_manifest.json"
    manifest_module.build(
        args.target_pair_index.resolve(),
        manifest_path,
        manifest_module.REQUIRED_EXTENSION_LAYOUT_IDS,
    )
    manifest = manifest_module.validate(manifest_path)
    jobs = list(manifest.get("jobs") or [])
    positive_checks = {
        "exact_layouts": {str(row.get("layout_id")) for row in jobs} == {"L1", "L2", "L5"},
        "six_g0_g1_jobs": len(jobs) == 6
        and {(str(row.get("layout_id")), str(row.get("geometry_owner"))) for row in jobs}
        == {(layout, owner) for layout in ("L1", "L2", "L5") for owner in ("G0", "G1")},
        "split_roles": all(
            str(row.get("layout_split_role")) == ("inner_dev" if str(row.get("layout_id")) == "L5" else "train")
            for row in jobs
        ),
        "target_contract": all(int(dict(row.get("target") or {}).get("target_count", 0)) == 32 for row in jobs),
        "same_g_target_for_t0_t1": all(
            list(row.get("scenario_cells") or [])
            == [f"{row.get('geometry_owner')}T0", f"{row.get('geometry_owner')}T1"]
            and row.get("runtime_overlay_applied") is False
            for row in jobs
        ),
        "builder_source_bound": dict(manifest.get("manifest_builder") or {})
        == manifest_module._binding(manifest_module.MANIFEST_BUILDER),
        "sealed_splits_forbidden": not bool(dict(manifest.get("permissions") or {}).get("validation64"))
        and not bool(dict(manifest.get("permissions") or {}).get("blind128")),
        "c3_not_authorized_by_scene_manifest": not bool(dict(manifest.get("permissions") or {}).get("c3_data_collection")),
        "isolated_output_dirs": len({str(row.get("output_dir")) for row in jobs}) == len(jobs)
        and all(str(row.get("output_dir")).startswith(str(workspace / "jobs")) for row in jobs),
    }

    negative = [
        expect_rejection(
            "builder_hash_tamper",
            lambda value: value["manifest_builder"].__setitem__("sha256", "0" * 64),
            manifest_path,
            workspace,
        ),
        expect_rejection(
            "missing_l5_jobs",
            lambda value: value.__setitem__(
                "jobs", [row for row in list(value.get("jobs") or []) if row.get("layout_id") != "L5"]
            ),
            manifest_path,
            workspace,
        ),
        expect_rejection(
            "validation_permission",
            lambda value: value["permissions"].__setitem__("validation64", True),
            manifest_path,
            workspace,
        ),
        expect_rejection(
            "unsupported_layout_scope",
            lambda value: value.__setitem__("scope", "phase0_arbitrary_layouts"),
            manifest_path,
            workspace,
        ),
    ]

    # The lambdas above must mutate the nested dictionaries in place. Assert
    # that the intended fields changed; otherwise the negative smoke is invalid.
    builder_tamper = json.loads((workspace / "negative_builder_hash_tamper.json").read_text(encoding="utf-8"))
    permission_tamper = json.loads((workspace / "negative_validation_permission.json").read_text(encoding="utf-8"))
    mutation_effective = (
        str(dict(builder_tamper.get("manifest_builder") or {}).get("sha256")) == "0" * 64
        and dict(permission_tamper.get("permissions") or {}).get("validation64") is True
    )
    passed = all(positive_checks.values()) and all(row["passed"] for row in negative) and mutation_effective
    result = {
        "schema": "md_qd_swarm_t32_phase0_required_layout_manifest_smoke_v1",
        "manifest": manifest_module._binding(manifest_path),
        "manifest_payload_sha256": str(manifest.get("payload_sha256")),
        "positive_checks": positive_checks,
        "negative_checks": negative,
        "negative_mutations_effective": mutation_effective,
        "gate_status": "pass_phase0_required_layout_manifest_smoke" if passed else "fail_phase0_required_layout_manifest_smoke",
        "claim_boundary": "Manifest/schema smoke only; no Isaac scene, flight, replay, C3, RL or QD execution occurred.",
    }
    write_json(output, result)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(output)}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
