"""Read-only launch/evidence contract for one root-approved GPU continuation."""
from pathlib import Path
import hashlib,json
OUT=Path(__file__).resolve().parents[2]
A=OUT/'a115'
DT=1.2207031261368684e-6
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify(mapping):
    for p,h in mapping.items():
        assert sha(p)==h,('Changed protected dependency',p)

def three_passed(report):
    assert report['accepted_steps']==3 and report['all_steps_passed'] is True and report['sources_unchanged'] is True
    steps=report['step_reports'];assert len(steps)==3
    assert all(s['returned_status']==1 and s['passed_one_step'] is True and len(s['checks'])==9 and all(v is True for v in s['checks'].values()) for s in steps)

def gpu_passed(report):
    assert report['status']=='diagnostic_returned' and report['diagnostic_return_code']==0
    session=report['gpu_session']
    assert session['closed'] is True and not session['lifecycle_errors']
    assert session['extra_PDE_or_linear_solve_calls']==0 and len(session['operators'])==1
    op=session['operators'][0];adapter=op['adapter']
    assert op['callback_restored'] is True and adapter['uninstalled'] is True
    assert adapter['backend']=='cupy_fp64_cached_r0_subblocks' and adapter['dtype']=='float64'
    assert adapter['counts'].get('gpu_calls',0)>0
    assert op['callback_routes'].get('gpu',0)==adapter['counts']['gpu_calls']
    assert not adapter['counts'].get('gpu_errors',0)

def comparison_passed(report):
    assert report['comparison_passed'] is True and report['original_27_checks_each_passed'] is True
    assert report['same_source_schedule_and_controls'] is True and report['comparison_limits_are_not_solver_acceptance'] is True
    assert len(report['all_fields'])==3444 and all(r['within_comparison_limit'] is True for r in report['all_fields'])

def validate(plan,require_approval=True,check_hashes=True):
    assert plan['case_id']=='z2025' and plan['rate_m3_min']==768
    assert plan['initial_dt_s']==plan['max_dt_s']==DT
    assert plan['source']==str(OUT/'a113/source_z2025_after_three_validated_steps')
    assert plan['output']==str(A/'runs/z2025') and plan['prefix_rows']==2159
    assert plan['terminal_audit_required'] is True and plan['automatic_formal_approval'] is False
    command=plan['command'];audit=plan['audit_command']
    assert command[3]==str(Path(__file__).with_name('formal_entry.py'))
    for key,value in [('--source',plan['source']),('--checkpoint','capture/checkpoint.npz'),('--output',plan['output']),
                      ('--initial-dt',str(DT)),('--max-dt',str(DT)),('--tail-rate','768')]:
        assert command.count(key)==1 and command[command.index(key)+1]==value
    assert audit[2]==str(Path(__file__).with_name('audit_gpu_continuation.py'))
    assert '--require-terminal' in audit and audit[audit.index('--run')+1]==plan['output']
    assert plan['gpu_settings']==dict(min_entries=262144,cache_bytes=268435456,device_reserve_bytes=268435456)
    if require_approval:
        human=read(A/'human_authorization.json');approval=read(A/'handoff_approval.json')
        assert human.get('explicit_human_approval_for_new_bounded_diagnostics') is True and human.get('verbatim_user_reply')
        assert approval.get('approved') is True and 'z2025' in approval['approved_cases']
        assert approval['plan_sha256']==sha(A/'handoff_plan.json')
        assert approval['human_authorization_sha256']==sha(A/'human_authorization.json')
    if check_hashes:verify(plan['required_sha256'])
    cpu,gpu=read(plan['preflight_report']),read(plan['gpu_preflight_report'])
    three_passed(cpu);three_passed(gpu)
    for key in ('source','checkpoint','old_time_s','requested_dt_s','actual_continuation_rate_m3_s','injection_schedule',
                'planned_target_time_s','linear_solver','wet_face_discretization','front_iterations_limit',
                'relaxation','residual_decrease_line_search','native_control','source_sha256'):
        assert cpu[key]==gpu[key],key
    assert cpu['requested_dt_s']==DT and cpu['actual_continuation_rate_m3_s']==12.8 and cpu['linear_solver']=='direct'
    gpu_passed(read(plan['gpu_preflight_lifecycle']))
    comparison=read(plan['comparison_report']);comparison_passed(comparison)
    if check_hashes:verify(comparison['bound_input_files'])
    prefix=read(plan['prefix_validation']);independent=read(plan['independent_cpu_audit'])
    assert prefix['passed'] is True and prefix['prefix_rows']==2159 and prefix['original_prefix_rows']==2156
    assert prefix['retained_actual_diagnostic_steps']==3 and prefix['retained_steps_recomputed']==0
    assert independent['all_requested_steps_passed'] and independent['accepted_steps']==3 and independent['all_plan_hashes_unchanged']
    assert all(len(s['independent_nine_checks'])==9 and all(v is True for v in s['independent_nine_checks'].values()) for s in independent['independent_steps'])
    assert independent['actual_total_added_m3']==plan['actual_added_volume_at_source_m3']
    assert sha(Path(plan['source'])/'capture/checkpoint.npz')==plan['checkpoint_sha256']
    assert all(str(Path(x).resolve()) in plan['required_sha256'] for cmd in (command,audit) for x in cmd if x.endswith('.py'))
    assert not Path(plan['output']).exists()
    return plan

