"""Run the non-experimental MARVEL O/P/Q-lite gate checks.

Default behavior is dry-run only:
- no training
- no official TestWorker rollout
- no MARVEL environment workers
- no b80/b120/b160 scale-up
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_lite_gate")
    parser.add_argument("--descriptor-records", default="", help="Existing JSONL records for G0; no collection is performed.")
    parser.add_argument("--allow-empty-g0", action="store_true", help="For CI only; still records G0 as not passed.")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--start-training", action="store_true", help="Blocked by design in this script.")
    parser.add_argument("--start-official-rollouts", action="store_true", help="Blocked by design in this script.")
    return parser


def _run(cmd: list[str], cwd: Path) -> dict[str, object]:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    args = build_argparser().parse_args()
    if args.start_training or args.start_official_rollouts:
        raise SystemExit("This lite gate script is dry-run only. Training/rollouts require a separate explicit experiment script.")

    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    descriptor_dir = output_dir / "descriptor_grounding"
    interface_dir = output_dir / "interface"

    descriptor_cmd = [
        sys.executable,
        str(root / "scripts" / "audit_marvel_descriptor_grounding.py"),
        "--output-dir",
        str(descriptor_dir),
    ]
    if args.descriptor_records:
        descriptor_cmd.extend(["--input-jsonl", args.descriptor_records])
    if args.allow_empty_g0:
        descriptor_cmd.append("--allow-empty")
    interface_cmd = [
        sys.executable,
        str(root / "scripts" / "audit_marvel_opq_interface.py"),
        "--output-dir",
        str(interface_dir),
    ]
    if args.strict:
        interface_cmd.append("--strict")

    descriptor_run = _run(descriptor_cmd, root)
    interface_run = _run(interface_cmd, root)
    descriptor_report = _load_json(descriptor_dir / "descriptor_distribution_report.json")
    interface_report = _load_json(interface_dir / "marvel_opq_interface_audit.json")

    report = {
        "schema": "md_qd_swarm_marvel_opq_lite_gate_v1",
        "experiments_started": False,
        "training_started": False,
        "official_rollouts_started": False,
        "b80_b120_b160_allowed": False,
        "descriptor_run": descriptor_run,
        "interface_run": interface_run,
        "g0_pass": bool(descriptor_report.get("g0_pass", False)),
        "interface_pass": bool(interface_report.get("ok", False)),
        "lite_gate_pass": bool(descriptor_report.get("g0_pass", False)) and bool(interface_report.get("ok", False)),
        "next_action": "G0 must pass on existing/authorized records before O/P/Q-lite training." if not descriptor_report.get("g0_pass", False) else "Interface dry-run passed; next step still requires explicit experiment authorization.",
    }
    (output_dir / "marvel_opq_lite_gate_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# MARVEL OPQ Lite Gate Dry-Run",
        "",
        f"G0 pass: `{report['g0_pass']}`",
        f"Interface pass: `{report['interface_pass']}`",
        f"Lite gate pass: `{report['lite_gate_pass']}`",
        f"Training started: `{report['training_started']}`",
        f"Official rollouts started: `{report['official_rollouts_started']}`",
        "",
        "## Next Action",
        "",
        str(report["next_action"]),
    ]
    (output_dir / "marvel_opq_lite_gate_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "lite_gate_pass": report["lite_gate_pass"]}, indent=2, ensure_ascii=False))
    return 0 if report["lite_gate_pass"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
