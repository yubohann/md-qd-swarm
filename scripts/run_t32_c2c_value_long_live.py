"""Execute one C2c development U440 row using the frozen race executor."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import run_t32_c2c_value_race_live as parent

ROOT=Path(__file__).resolve().parents[1]
parent.VALIDATOR=ROOT/"scripts/build_t32_c2c_development_u440_manifest.py"

def arg(name:str)->str|None:
    try:return sys.argv[sys.argv.index(name)+1]
    except (ValueError,IndexError):return None

def main()->int:
    manifest_value=arg("--job-manifest");job_index_value=arg("--job-index");action_role=arg("--action-role")
    code=parent.main();output_value=arg("--output-dir")
    if output_value:
        output=Path(output_value).resolve();source=output/"c2c_value_race_live_result.json"
        if source.is_file():
            payload=json.loads(source.read_text(encoding="utf-8-sig"))
            if manifest_value is None or job_index_value is None or action_role is None:
                raise SystemExit("missing manifest-bound long-horizon arguments")
            manifest=json.loads(Path(manifest_value).resolve().read_text(encoding="utf-8-sig"))
            job=manifest["jobs"][int(job_index_value)]
            action=next((dict(value) for value in job["actions"] if value.get("role")==action_role),None)
            if action is None:
                raise SystemExit("long-horizon action binding disappeared")
            payload["schema"]="md_qd_swarm_t32_c2c_value_long_live_result_v1"
            payload["study_role"]="development_u440_value_label_only"
            payload["development_selection"]={
                "development_delta_u120":action.get("development_delta_u120"),
                "development_delta_u220":action.get("development_delta_u220"),
                "selection_role":action_role,
            }
            payload["confirmation_permission"]=False
            payload["training_permission"]=False
            (output/"c2c_value_long_live_result.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return code

if __name__=="__main__":raise SystemExit(main())
