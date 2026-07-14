"""Execute one C2d U440 confirmation row."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import run_t32_c2c_value_race_live as parent

ROOT = Path(__file__).resolve().parents[1]
parent.VALIDATOR = ROOT / "scripts/build_t32_c2d_u440_manifest.py"

def arg(name: str) -> str | None:
    try: return sys.argv[sys.argv.index(name) + 1]
    except (ValueError, IndexError): return None

def main() -> int:
    manifest_value = arg("--job-manifest"); index_value = arg("--job-index"); role = arg("--action-role"); code = parent.main(); output_value = arg("--output-dir")
    if output_value:
        output = Path(output_value).resolve(); source = output / "c2c_value_race_live_result.json"
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8-sig")); manifest = json.loads(Path(manifest_value).resolve().read_text(encoding="utf-8-sig")); action = next(value for value in manifest["jobs"][int(index_value)]["actions"] if value["role"] == role)
            payload["schema"] = "md_qd_swarm_t32_c2d_u440_live_result_v1"; payload["study_role"] = "fresh_forced_oracle_confirmation"; payload["screening"] = {"delta_u120": action["development_delta_u120"], "delta_u220": action["development_delta_u220"], "selection_role": role}; payload["training_permission"] = False
            (output / "c2d_u440_live_result.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return code

if __name__ == "__main__": raise SystemExit(main())
