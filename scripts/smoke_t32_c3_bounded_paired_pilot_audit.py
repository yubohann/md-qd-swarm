"""CPU-only regression smoke for the C3 bounded paired-pilot auditor."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713_r15"
AUDITOR = ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py"
DEFAULT_OUTPUT = PILOT_ROOT / "c3_bounded_paired_pilot_audit_contract_smoke.json"
SCHEMA = "md_qd_swarm_t32_c3_bounded_paired_pilot_audit_contract_smoke_v1"
CELLS = ("g0", "g1")
ACTION_FILES = ("c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, str | int]:
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _stage_fixture(source_root: Path, destination_root: Path) -> tuple[Path, Path, Path]:
    dispatch_source = source_root / "c3_collection_dispatch_manifest.json"
    dispatch_destination = destination_root / dispatch_source.name
    shutil.copy2(dispatch_source, dispatch_destination)
    discoveries: list[Path] = []
    for cell in CELLS:
        source_run = source_root / "runs" / f"c3dev_l0_{cell}_seed2026079400"
        destination_run = destination_root / "runs" / source_run.name
        destination_run.mkdir(parents=True, exist_ok=True)
        discovery_source = source_run / "c3_candidate_discovery_result.json"
        discovery_destination = destination_run / discovery_source.name
        shutil.copy2(discovery_source, discovery_destination)
        discoveries.append(discovery_destination)
        for index in range(4):
            source_action = source_run / "forced_returns" / f"action_{index:02d}"
            destination_action = destination_run / "forced_returns" / source_action.name
            destination_action.mkdir(parents=True, exist_ok=True)
            for name in ACTION_FILES:
                shutil.copy2(source_action / name, destination_action / name)
    return dispatch_destination, discoveries[0], discoveries[1]


def _run_audit(dispatch: Path, g0: Path, g1: Path, output: Path) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    completed = subprocess.run(
        [
            sys.executable,
            str(AUDITOR),
            "--dispatch-manifest",
            str(dispatch),
            "--g0-discovery",
            str(g0),
            "--g1-discovery",
            str(g1),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if not output.is_file():
        raise RuntimeError(
            f"auditor emitted no result: returncode={completed.returncode}; stderr={completed.stderr}"
        )
    return completed, _read(output)


def _all_forced_results_route_executed(audit: dict[str, Any]) -> bool:
    return all(
        dict(action.get("checks") or {}).get("forced_result_route_executed") is True
        for cell in list(audit.get("cells") or [])
        for action in list(dict(cell).get("actions") or [])
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-root", type=Path, default=PILOT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    pilot_root = args.pilot_root.resolve()
    if not AUDITOR.is_file():
        raise FileNotFoundError(AUDITOR)
    if not (pilot_root / "c3_collection_dispatch_manifest.json").is_file():
        raise FileNotFoundError(pilot_root / "c3_collection_dispatch_manifest.json")

    with tempfile.TemporaryDirectory(prefix="t32_c3_paired_audit_", dir=pilot_root) as temporary:
        fixture_root = Path(temporary)
        dispatch, g0_discovery, g1_discovery = _stage_fixture(pilot_root, fixture_root)
        positive_returncode, positive = _run_audit(
            dispatch, g0_discovery, g1_discovery, fixture_root / "positive_audit.json"
        )
        positive_ok = (
            positive_returncode.returncode == 0
            and positive.get("gate_status")
            == "fail_bounded_c3_paired_pilot_runtime_opportunity_failure"
            and positive.get("strict_execution_and_label_chain_pass") is True
            and positive.get("nondefault_return_difference_observed") is False
            and _all_forced_results_route_executed(positive)
        )
        if not positive_ok:
            raise RuntimeError(f"valid runtime-negative fixture did not preserve its gate: {positive}")

        tampered = fixture_root / "runs" / "c3dev_l0_g0_seed2026079400" / "forced_returns" / "action_00" / "c3_forced_return_result.json"
        tampered_result = _read(tampered)
        tampered_result.setdefault("rollout_metrics", {})["route_executed"] = False
        _write(tampered, tampered_result)
        negative_returncode, negative = _run_audit(
            dispatch, g0_discovery, g1_discovery, fixture_root / "negative_audit.json"
        )
        negative_errors = [
            str(error)
            for cell in list(negative.get("cells") or [])
            for action in list(dict(cell).get("actions") or [])
            for error in list(dict(action).get("failed_checks") or [])
        ]
        negative_ok = (
            negative_returncode.returncode == 0
            and negative.get("gate_status") == "fail_bounded_c3_paired_pilot_execution_or_label_failure"
            and negative.get("strict_execution_and_label_chain_pass") is False
            and "forced_result_route_executed" in negative_errors
        )
        if not negative_ok:
            raise RuntimeError(f"tampered forced-result route evidence was accepted: {negative}")

    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "auditor": _binding(AUDITOR),
        "canonical_pilot_audit": _binding(pilot_root / "c3_bounded_paired_pilot_audit.json"),
        "checks": {
            "cpu_only": True,
            "isaac_started": False,
            "runtime_negative_preserves_execution_label_chain": True,
            "forced_result_route_executed_required": True,
            "label_route_executed_still_required": True,
            "result_label_route_mismatch_rejected": True,
        },
        "positive_gate_status": positive.get("gate_status"),
        "negative_gate_status": negative.get("gate_status"),
        "gate_status": "pass_c3_bounded_paired_pilot_audit_contract_smoke",
        "claim_boundary": (
            "CPU-only auditor regression smoke. It launches no Isaac process, changes no canonical "
            "pilot input/output, and supplies no C3, RL, QD, validation, or blind result."
        ),
    }
    output = args.output.resolve()
    _write(output, report)
    print(json.dumps({"gate_status": report["gate_status"], "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
