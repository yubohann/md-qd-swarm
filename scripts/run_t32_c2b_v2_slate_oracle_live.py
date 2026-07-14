"""C2b-v2 live forced-slate wrapper with external-contact and visual checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_t32_c2b_slate_oracle_live as parent  # noqa: E402


BUILDER = ROOT / "scripts" / "build_t32_c2b_v2_slate_job_manifest.py"
PARENT_PATH = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    wrapper_path = Path(__file__).resolve()
    parent.BUILDER = BUILDER
    # The parent implementation records Path(__file__) in its result.  Bind it
    # to this versioned wrapper and explicitly preserve the implementation
    # parent hash below.
    parent.__file__ = str(wrapper_path)
    returncode = int(parent.main())
    if "--command-only" in sys.argv:
        # The parent has already emitted and validated the fully bound command.
        # Command-only mode intentionally creates no live artifacts, so the
        # C2b-v2 provenance checks below are not applicable yet.
        return returncode

    output_dir = None
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--output-dir":
            output_dir = Path(sys.argv[index + 1]).resolve()
            break
    if output_dir is None:
        return 1
    result_path = output_dir / "c2b_slate_live_result.json"
    provenance_path = output_dir / "external_contact_provenance_v2.json"
    visual_path = output_dir / "visual_integrity_gate.json"
    if not result_path.is_file():
        return 1
    result = json.loads(result_path.read_text(encoding="utf-8-sig"))
    provenance = json.loads(provenance_path.read_text(encoding="utf-8-sig")) if provenance_path.is_file() else {}
    visual = json.loads(visual_path.read_text(encoding="utf-8-sig")) if visual_path.is_file() else {}
    checks = dict(result.get("activation_checks") or {})
    checks.update(
        {
            "external_contact_provenance_exists": provenance_path.is_file(),
            "external_contact_gate_pass": bool(provenance.get("external_contact_gate_pass")),
            "external_contact_threshold_unchanged": float(provenance.get("hard_contact_threshold_n", -1.0)) == 0.20
            and provenance.get("threshold_changed") is False,
            "visual_integrity_gate_exists": visual_path.is_file(),
            "visual_integrity_gate_pass": bool(visual.get("video_export_allowed")),
        }
    )
    result["activation_checks"] = checks
    result["runner_sha256"] = sha(wrapper_path)
    result["c2b_v2_wrapper_path"] = str(wrapper_path)
    result["c2b_v2_wrapper_sha256"] = sha(wrapper_path)
    result["implementation_parent_path"] = str(PARENT_PATH)
    result["implementation_parent_sha256"] = sha(PARENT_PATH)
    result["external_contact_provenance_path"] = str(provenance_path)
    result["external_contact_provenance_sha256"] = sha(provenance_path) if provenance_path.is_file() else None
    result["visual_integrity_gate_path"] = str(visual_path)
    result["visual_integrity_gate_sha256"] = sha(visual_path) if visual_path.is_file() else None
    result["external_collider_max_force_n"] = provenance.get("authoritative_external_collider_max_force_n")
    result["aggregate_contact_force_max_n_telemetry"] = provenance.get("aggregate_contact_force_max_n_telemetry")
    execution_ok = bool(returncode == 0 and checks and all(value is True for value in checks.values()))
    result["execution_ok"] = execution_ok
    result["activation_gate_status"] = "pass_c2b_slate_activation" if execution_ok else "fail_c2b_slate_activation"
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if execution_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
