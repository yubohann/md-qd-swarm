"""MARVEL O/P/Q official-alignment contract gate.

This OPQ wrapper is intentionally conservative.  By default it performs only
static contract checks and writes a gate report; it does not import torch,
instantiate TestWorker, run Ray, or evaluate any episode.

When future prerequisites are met, this wrapper can be extended to call the
official rollout script behind an explicit flag.  Until then, a pass here means
the contract is ready, not that official rollout metrics have been measured.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_official_alignment_contract")
    parser.add_argument("--manifest-dir", default="paper_notes/marvel_opq_20260626_manifest")
    parser.add_argument("--split-dir", default="paper_notes/marvel_opq_20260626_splits")
    parser.add_argument("--metric-schema-dir", default="paper_notes/marvel_opq_20260626_metric_schema")
    parser.add_argument("--baseline-leakage-dir", default="paper_notes/marvel_opq_20260626_baseline_leakage")
    parser.add_argument("--interface-audit-dir", default="paper_notes/marvel_opq_20260626_interface_audit_static3")
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_grounding")
    parser.add_argument("--rollout-timeout-sec", type=int, default=300)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--start-official-rollouts", action="store_true", help="Blocked until prerequisites pass.")
    return parser


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _constant_assignments(path: Path, names: set[str]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    if not path.is_file():
        return values
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    except SyntaxError:
        return values
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = ast.literal_eval(node.value)
        except Exception:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                values[target.id] = value
    return values


def _package_available(name: str) -> bool:
    try:
        __import__(name)
    except Exception:
        return False
    return True


def _run(cmd: list[str], cwd: Path, *, timeout: int = 20) -> dict[str, Any]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True, timeout=int(timeout))
    except Exception as exc:
        return {"cmd": cmd, "ok": False, "error": str(exc)}
    return {
        "cmd": cmd,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def _official_file_contract(marvel_root: Path) -> dict[str, Any]:
    files = {
        "model_py": marvel_root / "utils" / "model.py",
        "test_worker_py": marvel_root / "utils" / "test_worker.py",
        "driver_py": marvel_root / "driver.py",
        "test_driver_py": marvel_root / "test_driver.py",
        "parameter_py": marvel_root / "parameter.py",
        "test_parameter_py": marvel_root / "test_parameter.py",
        "checkpoint": marvel_root / "load_model" / "MARVEL" / "checkpoint.pth",
        "maps_test": marvel_root / "maps_test",
    }
    signals = {
        key: path.is_dir() if key == "maps_test" else path.is_file()
        for key, path in files.items()
    }
    maps_test_count = len(list(files["maps_test"].glob("*.png"))) if files["maps_test"].is_dir() else 0
    params = {}
    names = {
        "N_AGENTS",
        "NODE_INPUT_DIM",
        "NODE_DIM",
        "EMBEDDING_DIM",
        "NUM_ANGLES_BIN",
        "NUM_HEADING_CANDIDATES",
        "USE_GPU",
        "USE_GPU_GLOBAL",
        "NUM_META_AGENT",
    }
    params.update(_constant_assignments(files["parameter_py"], names))
    params.update({f"test_{k}": v for k, v in _constant_assignments(files["test_parameter_py"], names).items()})
    return {
        "marvel_root": str(marvel_root),
        "signals": signals,
        "maps_test_count": maps_test_count,
        "checkpoint_sha256": _sha256(files["checkpoint"]),
        "parameters": params,
        "ok": all(signals.values()) and maps_test_count >= 100,
    }


def _split_contract(split_dir: Path) -> dict[str, Any]:
    payload = _json(split_dir / "marvel_opq_frozen_splits.json")
    manifest = payload.get("manifest", {}) if isinstance(payload.get("manifest"), dict) else {}
    rows = payload.get("rows", []) if isinstance(payload.get("rows"), list) else []
    return {
        "path": str(split_dir / "marvel_opq_frozen_splits.json"),
        "exists": bool(payload),
        "counts": manifest.get("counts", {}),
        "split_by_original_map_id": bool(manifest.get("split_by_original_map_id", False)),
        "no_original_id_cross_split_leakage": bool(manifest.get("no_original_id_cross_split_leakage", False)),
        "row_count": len(rows),
        "ok": bool(payload)
        and bool(manifest.get("split_by_original_map_id", False))
        and bool(manifest.get("no_original_id_cross_split_leakage", False))
        and int((manifest.get("counts") or {}).get("official_test", 0)) >= 100,
    }


def _metric_contract(metric_schema_dir: Path) -> dict[str, Any]:
    payload = _json(metric_schema_dir / "marvel_opq_metric_schema.json")
    validation = payload.get("validation", {}) if isinstance(payload.get("validation"), dict) else {}
    schema = payload.get("metric_schema", {}) if isinstance(payload.get("metric_schema"), dict) else {}
    return {
        "path": str(metric_schema_dir / "marvel_opq_metric_schema.json"),
        "exists": bool(payload),
        "schema": schema.get("schema", ""),
        "validation": validation,
        "ok": bool(validation.get("ok", False)),
    }


def _baseline_contract(baseline_dir: Path) -> dict[str, Any]:
    payload = _json(baseline_dir / "marvel_opq_baseline_leakage_audit.json")
    return {
        "path": str(baseline_dir / "marvel_opq_baseline_leakage_audit.json"),
        "exists": bool(payload),
        "error_count": int(payload.get("error_count", 0)) if payload else None,
        "ok": bool(payload.get("ok", False)) if payload else False,
    }


def _interface_contract(interface_dir: Path) -> dict[str, Any]:
    payload = _json(interface_dir / "marvel_opq_interface_audit.json")
    official = payload.get("official_contract", {}) if isinstance(payload.get("official_contract"), dict) else {}
    classes = payload.get("class_contract", {}) if isinstance(payload.get("class_contract"), dict) else {}
    lite_smokes = payload.get("lite_smokes", {}) if isinstance(payload.get("lite_smokes"), dict) else {}
    tensor_smoke_ok = bool(payload.get("ok", False))
    return {
        "path": str(interface_dir / "marvel_opq_interface_audit.json"),
        "exists": bool(payload),
        "official_contract_ok": bool(official.get("ok", False)),
        "class_contract_ok": bool(classes.get("ok", False)),
        "torch_available": bool(payload.get("torch_available", False)),
        "tensor_smoke_ok": tensor_smoke_ok,
        "lite_smokes": lite_smokes,
        "ok_for_static_alignment": bool(official.get("ok", False)) and bool(classes.get("ok", False)),
        "ok_for_training": tensor_smoke_ok,
    }


def _descriptor_contract(descriptor_dir: Path) -> dict[str, Any]:
    payload = _json(descriptor_dir / "descriptor_distribution_report.json")
    return {
        "path": str(descriptor_dir / "descriptor_distribution_report.json"),
        "exists": bool(payload),
        "record_count": int(payload.get("record_count", 0)) if payload else 0,
        "accepted_count": int(payload.get("accepted_count", 0)) if payload else 0,
        "g0_pass": bool(payload.get("g0_pass", False)) if payload else False,
        "ok_for_training": bool(payload.get("g0_pass", False)) if payload else False,
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ Official Alignment Contract",
        "",
        f"contract ok: `{report['contract_ok']}`",
        f"ready for official rollout: `{report['ready_for_official_rollout']}`",
        f"official rollouts started: `{report['official_rollouts_started']}`",
        f"training started: `{report['training_started']}`",
        "",
        "## Checks",
        "",
        "| Check | OK | Notes |",
        "|---|---:|---|",
    ]
    for name, item in report["checks"].items():
        notes = item.get("path") or item.get("marvel_root") or ""
        if name == "descriptor_grounding":
            notes = f"records={item.get('record_count')} accepted={item.get('accepted_count')}"
        if name == "interface":
            notes = f"torch={item.get('torch_available')} tensor_smoke={item.get('tensor_smoke_ok')}"
        lines.append(f"| `{name}` | `{item.get('ok', item.get('ok_for_training', False))}` | {notes} |")
    lines.extend(["", "## Blockers", ""])
    if report["blockers"]:
        for blocker in report["blockers"]:
            lines.append(f"- `{blocker}`")
    else:
        lines.append("No static blockers.")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "This report is a contract gate unless `official_rollouts_started=true`. It does not contain measured official TestWorker performance.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_dir = Path(args.manifest_dir)
    split_dir = Path(args.split_dir)
    metric_schema_dir = Path(args.metric_schema_dir)
    baseline_dir = Path(args.baseline_leakage_dir)
    interface_dir = Path(args.interface_audit_dir)
    descriptor_dir = Path(args.descriptor_grounding_dir)
    dirs = [manifest_dir, split_dir, metric_schema_dir, baseline_dir, interface_dir, descriptor_dir]
    manifest_dir, split_dir, metric_schema_dir, baseline_dir, interface_dir, descriptor_dir = [
        path if path.is_absolute() else root / path for path in dirs
    ]

    official = _official_file_contract(marvel_root)
    split = _split_contract(split_dir)
    metric = _metric_contract(metric_schema_dir)
    baseline = _baseline_contract(baseline_dir)
    interface = _interface_contract(interface_dir)
    descriptor = _descriptor_contract(descriptor_dir)
    env_manifest = _json(manifest_dir / "environment_manifest.json")

    checks = {
        "official_files": official,
        "frozen_splits": split,
        "metric_schema": metric,
        "baseline_leakage": baseline,
        "interface": interface,
        "descriptor_grounding": descriptor,
    }
    blockers: list[str] = []
    if not official["ok"]:
        blockers.append("official_files_or_maps_test_incomplete")
    if not split["ok"]:
        blockers.append("frozen_split_contract_not_passed")
    if not metric["ok"]:
        blockers.append("metric_schema_not_frozen_or_invalid")
    if not baseline["ok"]:
        blockers.append("baseline_leakage_audit_not_passed")
    if not interface["ok_for_static_alignment"]:
        blockers.append("opq_interface_static_contract_not_passed")
    if not interface["ok_for_training"]:
        blockers.append("opq_tensor_interface_smoke_not_passed")
    if not descriptor["ok_for_training"]:
        blockers.append("g0_descriptor_grounding_not_passed")

    contract_ok = all(item.get("ok", item.get("ok_for_static_alignment", False)) for item in (official, split, metric, baseline)) and interface["ok_for_static_alignment"]
    ready_for_official_rollout = contract_ok and interface["ok_for_training"] and descriptor["ok_for_training"] and _package_available("torch")
    rollout_run: dict[str, Any] | None = None
    official_rollouts_started = False
    if args.start_official_rollouts:
        if not ready_for_official_rollout:
            rollout_run = {
                "blocked": True,
                "reason": "official rollout requested but prerequisites are not satisfied",
                "blockers": blockers,
            }
        else:
            # Kept explicit and narrow for future use.  This path is not expected
            # to run until G0 and tensor smokes pass.
            official_rollouts_started = True
            rollout_run = _run(
                [
                    sys.executable,
                    "-m",
                    "scripts.run_marvel_official_alignment_gate",
                    "--marvel-root",
                    str(marvel_root),
                    "--skip-candidates",
                    "--episodes",
                    "1",
                    "--output-dir",
                    str(output_dir / "official_rollout_smoke"),
                ],
                root,
                timeout=int(args.rollout_timeout_sec),
            )

    report = {
        "schema": "md_qd_swarm_marvel_opq_official_alignment_contract_v1",
        "experiments_started": official_rollouts_started,
        "training_started": False,
        "official_rollouts_started": official_rollouts_started,
        "start_official_rollouts_requested": bool(args.start_official_rollouts),
        "python_executable": sys.executable,
        "torch_available": _package_available("torch"),
        "manifest_environment": {
            "path": str(manifest_dir / "environment_manifest.json"),
            "exists": bool(env_manifest),
            "torch_available": env_manifest.get("torch_available") if env_manifest else None,
            "ray_available": env_manifest.get("ray_available") if env_manifest else None,
        },
        "checks": checks,
        "blockers": blockers,
        "contract_ok": bool(contract_ok),
        "ready_for_official_rollout": bool(ready_for_official_rollout),
        "rollout_run": rollout_run,
        "official_rollout_smoke_ok": None if rollout_run is None else bool(rollout_run.get("ok", False)),
        "next_action": (
            "Official rollout can start with --start-official-rollouts."
            if ready_for_official_rollout
            else "Resolve blockers before official rollout or training."
        ),
    }
    json_path = output_dir / "marvel_opq_official_alignment_contract.json"
    md_path = output_dir / "marvel_opq_official_alignment_contract.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(md_path, report)
    print(json.dumps({"output_dir": str(output_dir), "contract_ok": contract_ok, "ready_for_official_rollout": ready_for_official_rollout}, indent=2, ensure_ascii=False))
    if args.strict and (not ready_for_official_rollout or (args.start_official_rollouts and not bool((rollout_run or {}).get("ok", False)))):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
