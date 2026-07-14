"""C2b execution shell v3 with a 0.02 m method-neutral visual guard buffer."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_t32_c2b_v2_external_contact_live as parent  # noqa: E402


VISUAL_SAFE_RUNNER = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"
VISUAL_SAFE_RUNNER_SHA256 = "e7b1f6f68a2ca8c147da503699214778865bf75ca2341525f35ea03bebcac64e"
MIN_GUARD_BUFFER_M = 0.02


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def output_dir_from_argv() -> Path | None:
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--output-dir":
            path = Path(sys.argv[index + 1])
            return path.resolve() if path.is_absolute() else (ROOT / path).resolve()
    return None


def main() -> int:
    wrapper = Path(__file__).resolve()
    if sha(VISUAL_SAFE_RUNNER) != VISUAL_SAFE_RUNNER_SHA256:
        raise RuntimeError("visual-safe v2 runner hash changed")
    parent.VISUAL_SAFE_RUNNER = VISUAL_SAFE_RUNNER
    parent.VISUAL_SAFE_RUNNER_SHA256 = VISUAL_SAFE_RUNNER_SHA256
    parent.SCHEMA = "md_qd_swarm_t32_c2b_v3_external_contact_provenance_v3"
    returncode = int(parent.main())
    output = output_dir_from_argv()
    if output is None:
        return 1
    gate_path = output / "gate_decision.json"
    provenance_path = output / "external_contact_provenance_v2.json"
    if not gate_path.is_file() or not provenance_path.is_file():
        return returncode or 1
    gate, provenance = read(gate_path), read(provenance_path)
    buffer_m = float(gate.get("visual_agent_guard_buffer_m", -1.0) or -1.0)
    effective_m = float(gate.get("visual_guard_effective_clearance_m", -1.0) or -1.0)
    threshold_m = float(gate.get("visual_agent_clearance_m", -1.0) or -1.0)
    buffer_ok = bool(
        buffer_m + 1.0e-12 >= MIN_GUARD_BUFFER_M
        and threshold_m + 1.0e-12 >= parent.MIN_VISUAL_SEPARATION_M
        and effective_m + 1.0e-12 >= threshold_m + MIN_GUARD_BUFFER_M
    )
    provenance.update(
        {
            "schema": "md_qd_swarm_t32_c2b_v3_external_contact_provenance_v3",
            "execution_wrapper": str(wrapper),
            "execution_wrapper_sha256": sha(wrapper),
            "implementation_parent": str(Path(parent.__file__).resolve()),
            "implementation_parent_sha256": sha(Path(parent.__file__).resolve()),
            "visual_guard_threshold_m": threshold_m,
            "visual_guard_buffer_m": buffer_m,
            "visual_guard_effective_clearance_m": effective_m,
            "visual_guard_buffer_gate_pass": buffer_ok,
            "visual_guard_amendment_reason": "v1 restore-to-boundary showed sub-centimeter PhysX writeback drift during U440 execution",
            "scientific_parameters_changed": False,
            "created_v3_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    dump(provenance_path, provenance)
    gate["external_contact_provenance_sha256"] = sha(provenance_path)
    gate["c2b_v3_execution_wrapper"] = str(wrapper)
    gate["c2b_v3_execution_wrapper_sha256"] = sha(wrapper)
    gate["visual_guard_buffer_gate_pass"] = buffer_ok
    if not buffer_ok:
        gate["matrix_row_execution_ok"] = False
        gate["live_bridge_ok"] = False
        gate["gate_status"] = "fail"
    dump(gate_path, gate)
    return 0 if returncode == 0 and buffer_ok and bool(gate.get("matrix_row_execution_ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
