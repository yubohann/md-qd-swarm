"""Publish one preflight-passed City non-default action as the active authority."""
from __future__ import annotations
import argparse, hashlib, json, os, tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/"T32_SPLIT_PLANS_2026-07-07"
REGISTRY=PLAN/"EXPERIMENT_REGISTRY.yaml"; STATUS=PLAN/"CURRENT_STATUS.json"; STATUS_MD=PLAN/"CURRENT_STATUS.md"

def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p:Path)->dict[str,Any]:
    v=json.loads(p.read_text(encoding="utf-8-sig"));
    if not isinstance(v,dict):raise ValueError(f"not object: {p}")
    return v
def bind(p:Path)->dict[str,Any]:
    p=p.resolve()
    if not p.is_file():raise ValueError(f"missing: {p}")
    return {"path":str(p),"sha256":sha(p),"size_bytes":p.stat().st_size}
def atom(p:Path,v:dict[str,Any])->None:
    tmp=None
    try:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8",newline="\n",delete=False,dir=p.parent) as f:
            tmp=Path(f.name);json.dump(v,f,ensure_ascii=True,indent=2,sort_keys=True);f.write("\n");f.flush();os.fsync(f.fileno())
        os.replace(tmp,p);tmp=None
    finally:
        if tmp:tmp.unlink(missing_ok=True)
def main()->int:
    q=argparse.ArgumentParser();q.add_argument("--authorization",required=True,type=Path);q.add_argument("--dispatch",required=True,type=Path);q.add_argument("--discovery-audit",required=True,type=Path);q.add_argument("--baseline-result",required=True,type=Path);q.add_argument("--baseline-audit",required=True,type=Path);q.add_argument("--forced-plan",required=True,type=Path);q.add_argument("--smoke",required=True,type=Path);q.add_argument("--preflight",required=True,type=Path);q.add_argument("--action-index",required=True,type=int);a=q.parse_args()
    auth=read(a.authorization.resolve());pre=read(a.preflight.resolve());base_audit=read(a.baseline_audit.resolve());plan=read(a.forced_plan.resolve())
    if auth.get("schema")!="md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1":raise ValueError("wrong V9 schema")
    if pre.get("gate_status")!="pass_city_only_c3_g0t1_nondefault_forced_long_budget_preflight":raise ValueError("V9 preflight not pass")
    if base_audit.get("gate_status")!="pass_city_only_c3_g0t1_default_forced_return":raise ValueError("V8 default audit not pass")
    idx=int(a.action_index)
    if idx not in (1,2,3) or int(plan.get("action_index",-1))!=idx or plan.get("command_only") is not True:raise ValueError("authorization must bind one selected non-default command-only plan")
    allowed=dict(auth.get("allowed_after_all_required_prelaunch_gates") or {})
    if int(allowed.get("action_index",-1))!=idx:raise ValueError("authorization action index differs from command plan")
    tag=f"action{idx:02d}"; role=str(allowed.get("action_role") or "")
    reg=read(REGISTRY);status=read(STATUS)
    old=dict(reg.get("city_only_clean_episode_g0t1_default_forced") or {});old.update({"status":f"default_forced_completed_{tag}_authorized","default_forced_result":bind(a.baseline_result.resolve()),"default_forced_strict_audit":bind(a.baseline_audit.resolve()),"permissions":{"default_forced_return":False,"non_default_forced_returns":False,"g1":False,"second_seed":False,"collection":False,"training":False,"c4":False,"c5":False,"validation64":False,"blind128":False}});reg["city_only_clean_episode_g0t1_default_forced"]=old
    permissions={f"action_{n:02d}":n==idx for n in (1,2,3)}|{"g1":False,"second_seed":False,"collection":False,"training":False,"c4":False,"c5":False,"validation64":False,"blind128":False}
    active={"status":f"preflight_passed_one_{tag}_authorized","within_city_only":True,"map_disjoint":False,"authorization":bind(a.authorization.resolve()),"dispatch":bind(a.dispatch.resolve()),"discovery_lineage_audit":bind(a.discovery_audit.resolve()),"baseline_result":bind(a.baseline_result.resolve()),"baseline_audit":bind(a.baseline_audit.resolve()),"forced_command_only_plan":bind(a.forced_plan.resolve()),"smoke_field_audit":bind(a.smoke.resolve()),"long_budget_preflight":bind(a.preflight.resolve()),"action_index":idx,"action_role":role,"permissions":permissions,"claim_boundary":f"One within-city {tag} forced replay only; not C3 training, RL, QD, map-disjoint, validation or blind evidence."};reg["city_only_clean_episode_g0t1_active_nondefault_forced"]=active
    perm=dict(reg.get("current_permission") or {});perm.update({"city_only_clean_episode_g0t1_default_forced_allowed_after_long_budget_preflight":False,**{f"city_only_clean_episode_g0t1_action{n:02d}_forced_allowed_after_long_budget_preflight":n==idx for n in (1,2,3)},"c3_collection_allowed":False,"formal_training_allowed":False,"validation64_allowed":False,"blind128_allowed":False,"c3_reason":f"Default strict label passed. This authorization permits only {tag} {role} replay under the same City dispatch/CandidateSet/public-state baseline; all later actions, G1, second seed, collection, training, C4/C5, validation and blind remain closed."});reg["current_permission"]=perm;reg.setdefault("authority",{})["city_only_clean_episode_c3_nondefault_forced_authorization"]=bind(a.authorization.resolve());atom(REGISTRY,reg)
    src=dict(status.get("sources") or {});src.update({"experiment_registry":bind(REGISTRY),"city_only_clean_episode_c3_nondefault_forced_authorization":bind(a.authorization.resolve()),f"city_only_clean_episode_{tag}_command_only_plan":bind(a.forced_plan.resolve()),f"city_only_clean_episode_{tag}_smoke_field_audit":bind(a.smoke.resolve()),f"city_only_clean_episode_{tag}_long_budget_preflight":bind(a.preflight.resolve()),"city_only_clean_episode_default_forced_strict_audit":bind(a.baseline_audit.resolve())});status["sources"]=src;status.setdefault("c3_source_binding",{})["registry_sha256"]=sha(REGISTRY);st=dict(status.get("stage_status") or {});st["return_supervised_training"]={"status":f"city_only_clean_episode_g0t1_{tag}_forced_authorized","reason":f"Default action passed strict label audit. Only paired {tag} {role} replay is authorized; no C3 training, RL or QD claim."};st["city_only_clean_episode_g0t1"]={"status":f"default_completed_{tag}_authorized","reason":f"Action_00 default passed strict label audit; {tag} is the only authorized next replay."};status["stage_status"]=st;status["current_permission"]=perm;status["one_sentence_status"]=f"Default City strict label passed; only {tag} {role} replay is authorized.";status["next_actions"]=[f"Run only {tag}, then strict-audit its label before any later authorization."];status["updated_utc"]=datetime.now(timezone.utc).isoformat();atom(STATUS,status)
    STATUS_MD.write_text(f"# T32 Current Status\n\nThe City default forced replay passed strict lineage and label audit. This authority permits only G0T1 {tag} {role} replay from a clean episode start with the same fixed dispatch, CandidateSet and public-state baseline. No later action, G1, second seed, collection, training, C4/C5, validation or blind is authorized.\n",encoding="utf-8")
    print(json.dumps({"registry":bind(REGISTRY),"status":bind(STATUS),"authorization":bind(a.authorization.resolve())},indent=2));return 0
if __name__=="__main__":raise SystemExit(main())
