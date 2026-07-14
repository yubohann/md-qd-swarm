"""Construct the fixed 8-row C2c development U440 subset after U220 racing."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/"T32_SPLIT_PLANS_2026-07-07"
AMENDMENT=PLAN/"T32_C2C_VALUE_STUDY_PREREGISTRATION_AMENDMENT01_2026-07-11.json"
U220_ROOT=ROOT/"paper_notes/t32_c2c_development_race_u220_9264_9265_20260711"
U220_SUMMARY=U220_ROOT/"runs/c2c_value_race_parallel_summary.json"
U220_MANIFEST=U220_ROOT/"c2c_development_race_manifest.json"
RUNNER=ROOT/"scripts/run_t32_c2c_value_long_live.py"
PARALLEL=ROOT/"scripts/run_t32_c2c_value_long_parallel.py"
OUTPUT_DIR=ROOT/"paper_notes/t32_c2c_development_u440_9264_9265_20260711"
OUTPUT=OUTPUT_DIR/"c2c_development_u440_manifest.json"
SCHEMA="md_qd_swarm_t32_c2c_development_u440_manifest_v1"


def read(path:Path)->dict[str,Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value:Any)->str: return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
def features(row:dict[str,Any])->list[float]:
    values=[float(v) for v in row.get("public_candidate_features") or []]
    if len(values)!=106 or not all(math.isfinite(v) for v in values): raise ValueError("invalid 106D public features")
    return values
def distance(a:list[float],b:list[float])->float: return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a))


def build()->dict[str,Any]:
    amendment=read(AMENDMENT); summary=read(U220_SUMMARY); source=read(U220_MANIFEST)
    if amendment.get("schema")!="md_qd_swarm_t32_c2c_value_study_preregistration_amendment_v1": raise ValueError("wrong amendment")
    if summary.get("gate_status")!="pass_c2c_development_u220_execution" or int(summary.get("completed_execution_ok_rows",0))!=14: raise ValueError("U220 execution did not pass")
    source_jobs={int(job["seed"]):dict(job) for job in source["jobs"]}; by_seed:dict[int,list[dict[str,Any]]]={}
    for value in summary["results"]:
        row=dict(value)
        if row.get("execution_ok") is not True: raise ValueError("U220 result includes failed row")
        by_seed.setdefault(int(row["seed"]),[]).append(row)
    jobs=[]; selection_rows=[]
    for seed in [2026079264,2026079265]:
        rows=by_seed.get(seed,[]); default=next((r for r in rows if r["action_role"]=="default_anchor"),None)
        if default is None or len(rows)!=7: raise ValueError(f"seed {seed}: incomplete U220 slate")
        default_u220=float(default["quality_telemetry"]["confirmed_by_budget"]["U220"]); default_u120=float(default["quality_telemetry"]["confirmed_by_budget"]["U120"])
        candidates=[]
        for row in rows:
            if row is default: continue
            item=dict(row); item["delta_u220"]=float(row["quality_telemetry"]["confirmed_by_budget"]["U220"])-default_u220; item["delta_u120"]=float(row["quality_telemetry"]["confirmed_by_budget"]["U120"])-default_u120; candidates.append(item)
        ordered=sorted(candidates,key=lambda r:(-r["delta_u220"],-r["delta_u120"],str(r["forced_action_id"])))
        exploit=[r for r in ordered if r["delta_u220"]>0][:2]
        if len(exploit)<2: exploit += [r for r in ordered if r["delta_u220"]==0 and r not in exploit][:2-len(exploit)]
        if len(exploit)!=2: raise ValueError(f"seed {seed}: fewer than two nonnegative exploit candidates")
        remaining=[r for r in candidates if r not in exploit]; used_sources={s for r in [default,*exploit] for s in r.get("candidate_sources") or []}; anchors=[features(r) for r in [default,*exploit]]
        scored=[]
        for row in remaining:
            new_sources=len(set(row.get("candidate_sources") or [])-used_sources); min_dist=min(distance(features(row),a) for a in anchors)
            scored.append(((-new_sources,-min_dist,str(row["forced_action_id"])),row,new_sources,min_dist))
        scored.sort(key=lambda v:v[0]); _,probe,new_sources,min_dist=scored[0]
        chosen=[("default_anchor",default),("exploit_01",exploit[0]),("exploit_02",exploit[1]),("uncertainty_probe",probe)]
        source_job=source_jobs[seed]; actions=[]
        for role,row in chosen:
            actions.append({"role":role,"action_id":row["forced_action_id"],"candidate_sources":list(row.get("candidate_sources") or []),"public_candidate_features":features(row),"candidate_rank_ignored":row.get("candidate_rank_ignored"),"f9_proxy_role_ignored":row.get("f9_proxy_role_ignored"),"development_delta_u120":float(row["quality_telemetry"]["confirmed_by_budget"]["U120"])-default_u120,"development_delta_u220":float(row["quality_telemetry"]["confirmed_by_budget"]["U220"])-default_u220})
        jobs.append({"job_id":f"c2c_dev_u440_g0t1_seed_{seed}","seed":seed,"scenario_cell_id":"G0T1","decision_context":source_job["decision_context"],"decision_update_index":source_job["decision_update_index"],"episode_input":source_job["episode_input"],"replay_binding":source_job["replay_binding"],"actions":actions,"evaluation":{"policy_updates":440,"primary_outcome":"confirmed_by_budget.U440","early_stop_disabled":True,"row_timeout_sec":7200}})
        selection_rows.append({"seed":seed,"default_u220":default_u220,"exploit_action_ids":[r["forced_action_id"] for r in exploit],"exploit_delta_u220":[r["delta_u220"] for r in exploit],"uncertainty_probe_action_id":probe["forced_action_id"],"uncertainty_probe_new_source_count":new_sources,"uncertainty_probe_min_public_feature_distance":min_dist})
    payload={"schema":SCHEMA,"created_utc":datetime.now(timezone.utc).isoformat(),"study_id":"t32_c2c_development_u440_9264_9265_20260711","amendment":{"path":str(AMENDMENT),"sha256":sha(AMENDMENT),"payload_sha256":amendment["payload_sha256"]},"u220_execution":{"path":str(U220_SUMMARY),"sha256":sha(U220_SUMMARY)},"u220_manifest":{"path":str(U220_MANIFEST),"sha256":sha(U220_MANIFEST),"payload_sha256":source["payload_sha256"]},"selection_rows":selection_rows,"jobs":jobs,"expected_action_rows":8,"runtime":{"live_runner":{"path":str(RUNNER),"sha256":sha(RUNNER)},"parallel_runner":{"path":str(PARALLEL),"sha256":sha(PARALLEL)},"maximum_parallel":4,"maximum_retries_per_row":1},"selection_gate_status":"pass_c2c_development_u440_subset_construction","permissions":{"development_u440_execution":True,"confirmation_live":False,"training":False,"validation64":False,"blind128":False},"claim_boundary":"Eight train-innerdev development U440 labels only; no confirmation, C3, C4, C5 or paper claim."}
    payload["payload_sha256"]=canonical(payload); return payload


def validate(path:Path)->list[str]:
    errors=[]
    try: p=read(path)
    except Exception as exc:return [str(exc)]
    if p.get("schema")!=SCHEMA:errors.append("wrong schema")
    copy=dict(p);stored=str(copy.pop("payload_sha256",""))
    if stored!=canonical(copy):errors.append("payload sha mismatch")
    if p.get("selection_gate_status")!="pass_c2c_development_u440_subset_construction" or int(p.get("expected_action_rows",0))!=8:errors.append("selection gate/row count mismatch")
    if len(p.get("jobs") or [])!=2 or any(len(j.get("actions") or [])!=4 for j in p.get("jobs") or []):errors.append("job/action cardinality mismatch")
    for key,expected in (("amendment",AMENDMENT),("u220_execution",U220_SUMMARY),("u220_manifest",U220_MANIFEST)):
        item=dict(p.get(key) or {});
        if not expected.is_file() or item.get("sha256")!=sha(expected):errors.append(f"stale {key}")
    for key,expected in (("live_runner",RUNNER),("parallel_runner",PARALLEL)):
        item=dict(dict(p.get("runtime") or {}).get(key) or {});
        if not expected.is_file() or item.get("sha256")!=sha(expected):errors.append(f"stale {key}")
    return errors


def main()->int:
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True);b=sub.add_parser("build");b.add_argument("--output",default=str(OUTPUT));v=sub.add_parser("validate");v.add_argument("--job-manifest",default=str(OUTPUT));args=parser.parse_args()
    try:
        if args.command=="build":
            output=Path(args.output).resolve()
            if output.exists() or (output.parent.exists() and any(output.parent.iterdir())):raise ValueError("refusing to reuse U440 output directory")
            payload=build();output.parent.mkdir(parents=True,exist_ok=False);output.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8");print(json.dumps({"status":"pass_c2c_development_u440_manifest","path":str(output),"payload_sha256":payload["payload_sha256"],"rows":8},sort_keys=True));return 0
        errors=validate(Path(args.job_manifest).resolve());print(json.dumps({"status":"pass" if not errors else "fail","errors":errors},sort_keys=True));return 0 if not errors else 1
    except (OSError,ValueError,KeyError) as exc:print(f"[c2c-development-u440] ERROR: {exc}",file=sys.stderr);return 2


if __name__=="__main__":raise SystemExit(main())
