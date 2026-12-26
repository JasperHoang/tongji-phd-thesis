"""Original v67 terminal audit plus GPU lifecycle/source evidence; no solver imports."""
from pathlib import Path
import argparse,importlib.util,json,sys
from formal_contract import OUT,A,read,sha

def gpu_checks(run,manifest,runtime):
    session=runtime['gpu_session'];ops=session['operators']
    checks={
        'GPU_formal_returned_cleanly':runtime['status']=='formal_returned' and runtime['native_return_code']==0,
        'GPU_wrapper_frozen_sources_unchanged':runtime['frozen_sources_unchanged'] is True,
        'GPU_callback_lifecycle_clean':session['closed'] is True and not session['lifecycle_errors'],
        'GPU_recent_attempt_history_bounded':session['retained_attempt_limit']==50 and len(session['actual_attempts'])<=50,
        'GPU_live_reporting_bounded':session['stats_interval_s']>=60 and len(session['recent_stats_errors'])<=50,
        'GPU_exactly_one_original_operator':len(ops)==1,
        'GPU_no_additional_solver_calls':session['extra_PDE_or_linear_solve_calls']==0,
        'GPU_CPU_direct_solver_retained':manifest['linear_solver']=='native_direct' and manifest['fluid_linear_solver_backend']=='unchanged CPU direct Ax=b',
        'GPU_not_full_GPU_claim':manifest['full_GPU_solver'] is False and runtime['full_GPU_solver'] is False,
        'GPU_metadata_scope_frozen':manifest['GPU_runtime_sources_frozen'] is True,
        'GPU_approved_plan_bound':runtime['plan_sha256']==sha(A/'handoff_plan.json'),
        'GPU_exact_run_bound':runtime['output']==str(run),
    }
    if len(ops)==1:
        op=ops[0];adapter=op['adapter'];counts=adapter['counts']
        checks.update(GPU_real_FP64_R0_calls=adapter['backend']=='cupy_fp64_cached_r0_subblocks' and adapter['dtype']=='float64' and counts.get('gpu_calls',0)>0,
            GPU_callback_restored=op['callback_restored'] is True and adapter['uninstalled'] is True,
            GPU_runtime_call_counts_agree=op['callback_routes'].get('gpu',0)==counts.get('gpu_calls',0) and op['callback_routes'].get('cpu',0)==counts.get('cpu_calls',0),
            GPU_no_numeric_callback_errors=not counts.get('gpu_errors',0) and not op['callback_routes'].get('error',0))
    return checks

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--require-terminal',action='store_true');args=parser.parse_args()
    run=args.run.resolve();assert run==A/'runs/z2025' and args.require_terminal
    original=OUT/'code/accelerated_volume_v67/authorized_audit_full_continuation.py'
    sys.path[:0]=[str(original.parent),str(OUT/'code')]
    spec=importlib.util.spec_from_file_location('gpu115_unchanged_v67_audit',original)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    native=module.audit(run,True)
    (run/'native_continuation_audit_preserved.json').write_text(json.dumps(native,ensure_ascii=False,indent=2),'utf-8')
    result=json.loads(json.dumps(native));checks={}
    try:
        manifest=read(run/'continuation_manifest.json');runtime=read(A/'gpu_session.json')
        checks=gpu_checks(run,manifest,runtime)
        result['GPU_observation_warnings']={
            'sidecar_write_error_count':runtime['gpu_session']['stats_error_count'],
            'recent_sidecar_errors':runtime['gpu_session']['recent_stats_errors'],
            'transient_sidecar_error_is_not_a_physical_acceptance_gate':True}
        result['GPU_runtime_report_sha256']=sha(A/'gpu_session.json')
        result['GPU_formal_wrapper_source_sha256']={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')}
        assert all(manifest['sources_sha256'].get(p)==h for p,h in result['GPU_formal_wrapper_source_sha256'].items()),'Wrapper source not frozen in original audit'
    except Exception as exc:
        checks['GPU_runtime_evidence_readable_and_bound']=False
        result['errors'].append('GPU evidence: '+type(exc).__name__+': '+str(exc))
    result['GPU_additional_checks']=checks
    result['errors'].extend(k for k,v in checks.items() if v is not True)
    result['check_count']+=len(checks)
    result['passed']=bool(native['passed'] and checks and all(v is True for v in checks.values()) and not result['errors'])
    result['native_v67_checks_preserved']=True
    result['CPU_direct_plus_GPU_R0_only']=True
    result['terminal_audit_required']=True
    (run/'independent_continuation_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf-8')
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())

