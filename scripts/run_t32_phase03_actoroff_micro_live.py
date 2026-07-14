"""Non-legacy, JobManifest-bound Phase03 actor-off micro rollout.

This deliberately bypasses the retired E9 *matrix* orchestration layer, not
the current E8g simulator.  It is a single train-side mechanism row runner:
its only claims are execution/activation/lineage readiness and it emits no
formal QD score or paper-table permission.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

from t32_actoroff_lineage_contract import (
    normalize_trace_item,
    replay_binding_complete,
    trace_lineage_complete,
)

ROOT = Path(__file__).resolve().parents[1]
E8G = "scripts/run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"

def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True)+"\n", encoding="utf-8")


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-manifest', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--output-dir', required=True); p.add_argument('--command-only', action='store_true')
    a=p.parse_args(); runner_sha256=sha(Path(__file__).resolve()); job_path=Path(a.job_manifest).resolve(); job=json.loads(job_path.read_text(encoding='utf-8'))
    validator = ROOT / 'scripts' / 'build_t32_actoroff_micro_job_manifest.py'
    validation = subprocess.run(
        [sys.executable, str(validator), 'validate', '--job-manifest', str(job_path)],
        cwd=ROOT, text=True, capture_output=True,
    )
    if validation.returncode != 0:
        raise SystemExit(
            'JobManifest failed full validation before micro execution: ' + validation.stderr.strip()
        )
    try:
        validated_job = json.loads(validation.stdout)
    except json.JSONDecodeError as exc:
        raise SystemExit(f'JobManifest validator emitted invalid JSON: {exc}') from exc
    if str(validated_job.get('payload_sha256', '')) != str(job.get('payload_sha256', '')):
        raise SystemExit('JobManifest payload changed during validation')
    if job.get('schema')!='md_qd_swarm_t32_actoroff_micro_job_v1': raise SystemExit('invalid JobManifest schema')
    if a.seed not in job['train_side']['seeds']: raise SystemExit('seed not bound by JobManifest')
    d=job['decision_policy']; required={'route_start','runtime_retask','post_confirm'}
    if set(d['decision_contexts'])!=required or any(d['selectors'].get(k)!='actor_off' for k in required): raise SystemExit('actor-off decision policy violated')
    root=Path(job['target_manifest']['root']); index_path=root/'manifest_index.json'; index=json.loads(index_path.read_text(encoding='utf-8'))
    rows=index.get('manifests') or index.get('items') or index.get('rows') or []
    row=next((x for x in rows if int(x.get('seed',x.get('layout_seed',-1)))==a.seed and int(x.get('target_count',0))==int(job['budget']['target_count'])),None)
    if not row: raise SystemExit('bound seed/target count missing from manifest index')
    public=(ROOT/row['public_manifest']).resolve(); hidden=(ROOT/row['hidden_manifest']).resolve()
    if not public.is_file() or not hidden.is_file(): raise SystemExit('bound public/hidden manifest missing')
    out=Path(a.output_dir).resolve(); b=job['budget']; cp=job['candidate_pool']; desc=job['descriptor']; ck=job['checkpoints']
    runtime_python=Path(str(job.get('runtime', {}).get('isaac_python', {}).get('path', ''))).resolve()
    runtime_python_sha=str(job.get('runtime', {}).get('isaac_python', {}).get('sha256', ''))
    if not runtime_python.is_file() or sha(runtime_python)!=runtime_python_sha: raise SystemExit('bound Isaac interpreter is absent or stale')
    e8g_runner=Path(str(job.get('runtime', {}).get('e8g_runner', {}).get('path', ''))).resolve()
    e8g_runner_sha=str(job.get('runtime', {}).get('e8g_runner', {}).get('sha256', ''))
    if e8g_runner != (ROOT/E8G).resolve() or not e8g_runner.is_file() or sha(e8g_runner)!=e8g_runner_sha: raise SystemExit('bound E8g runner is absent, stale, or noncanonical')
    args=['-p',E8G,'--matrix-row-mode','--live-method','proposed_descriptor_conditioned_qd_rl','--public-manifest',str(public),'--hidden-manifest',str(hidden),'--e8g-gate',ck['e8g_gate']['path'],'--output-dir',str(out),'--smoke-seed',str(a.seed),'--policy-updates',str(b['policy_updates']),'--steps-per-update',str(b['steps_per_update']),'--settle-steps','80','--telemetry-stride-updates','1','--enable-proposed-neutral-public-sweep-base','--enable-t32-candidate-action-actor-route-starts','--t32-candidate-action-selector','actor_off','--t32-candidate-action-runtime-selector','actor_off','--enable-t32-candidate-action-actor-post-confirm','--t32-candidate-action-post-confirm-selector','actor_off','--t32-candidate-action-post-confirm-missing-actor-policy','fail_closed','--enable-t32-candidate-action-actor-runtime-retask','--t32-candidate-action-runtime-period-updates',str(b['runtime_period_updates']),'--t32-candidate-action-runtime-min-age-updates',str(b['runtime_min_age_updates']),'--t32-candidate-action-runtime-age-source',b['runtime_age_source'],'--t32-candidate-action-runtime-max-decisions',str(b['runtime_max_decisions']),'--t32-candidate-action-runtime-agent-cooldown-decisions',str(b['runtime_agent_cooldown_decisions']),'--t32-candidate-action-control-response-max-updates',str(b['control_response_max_updates']),'--t32-descriptor-cell-ranker-checkpoint',ck['descriptor_cell_ranker']['path'],'--t32-candidate-action-top-k-per-source',str(cp['top_k_per_source']),'--t32-candidate-action-max-candidates',str(cp['max_candidates']),'--t32-candidate-action-ranker-top-k-per-agent',str(cp['ranker_top_k_per_agent'])]
    e8g_python_command=[str(runtime_python),str(e8g_runner),*args[2:]]
    plan={'schema':'md_qd_swarm_t32_phase03_actoroff_micro_live_plan_v2','job_manifest':str(job_path),'job_sha256':sha(job_path),'job_manifest_full_validation_passed':True,'runner_sha256':runner_sha256,'seed':a.seed,'public_manifest':str(public),'hidden_manifest_evaluator_only':str(hidden),'runtime_interpreter':{'path':str(runtime_python),'sha256':runtime_python_sha},'runtime_e8g_runner':{'path':str(e8g_runner),'sha256':e8g_runner_sha},'launcher_mode':'direct_manifest_bound_isaac_python_argv','e8g_command':e8g_python_command,'command_only':a.command_only,'formal_qd_score_allowed':False,'paper_main_table_permission':False}
    dump(out/'actoroff_micro_live_plan.json',plan)
    if a.command_only: print(json.dumps(plan)); return 0
    out.mkdir(parents=True,exist_ok=True)
    result=subprocess.run(e8g_python_command,cwd=ROOT)
    gate=out/'gate_decision.json'; payload=json.loads(gate.read_text(encoding='utf-8')) if gate.is_file() else {}
    reports=list(payload.get('candidate_action_decision_reports') or [])
    trace=[normalize_trace_item(report) for report in reports if isinstance(report, dict)]
    full_replay_binding_complete=replay_binding_complete(trace)
    lineage_ok=trace_lineage_complete(trace)
    contexts={item.get("context") for item in trace}
    artifact={'schema':'md_qd_swarm_t32_phase03_actoroff_micro_live_result_v1','trace_schema_version':'per_decision_full_replay_binding_v2','created_utc':datetime.now(timezone.utc).isoformat(),'runner_sha256':runner_sha256,'job_manifest_full_validation_passed':True,'execution_returncode':result.returncode,'e8g_gate_exists':gate.is_file(),'e8g_gate_status':payload.get('gate_status'),'decision_trace':trace,'full_replay_binding_complete':full_replay_binding_complete,'c2b_replay_binding_ready':full_replay_binding_complete and 'runtime_retask' in contexts,'lineage_gate_status':'pass_actoroff_execution_lineage' if lineage_ok else 'fail_actoroff_execution_lineage','observed_contexts':sorted(str(x) for x in contexts if x),'runtime_retask_observed':'runtime_retask' in contexts,'post_confirm_observed':'post_confirm' in contexts,'evidence_scope':'train_side_actoroff_micro_execution_only','formal_qd_score_allowed':False,'paper_main_table_permission':False,'execution_ok':result.returncode==0 and gate.is_file() and lineage_ok}
    dump(out/'actoroff_micro_live_result.json',artifact); return 0 if artifact['execution_ok'] else 1
if __name__=='__main__': raise SystemExit(main())
