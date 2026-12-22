"""Register independently passed checks without rewriting production states."""
from pathlib import Path
import shutil
import psutil
from batch_manager import BATCH,read_json,dump,write_status,now
from batch_manager_resumable import write_results

state=read_json(BATCH/'batch_status.json')
assert not psutil.pid_exists(state['manager_pid']), 'Controller still active; do not race status updates.'
changes=[]
for ident in ('ds_p10_a060','ds_p10_a075'):
    case=next(c for c in state['cases'] if c['case_id']==ident)
    assert case['status']=='verification_failed'
    output=Path(case['output_directory'])
    report=read_json(output/'readback_saved_reference_verification.json')
    summary=read_json(output/'summary.json')
    assert report['passed'] and not report['partial'] and report['checked_days']==[0,30,90,180,365]
    assert summary['completed'] and summary['accepted_time_days']==365
    canonical=output/'readback_verification.json'
    assert not canonical.exists()
    shutil.copy2(output/'readback_saved_reference_verification.json',canonical)
    case.setdefault('verification_history',[]).append(dict(status=case['status'],error=case.get('error'),
                                                          log=str(output/'verification.log')))
    case.update(status='verified',completed_utc=now(),verification_file=str(canonical),
                verification_script=str(BATCH/'runtime_aux_wi/verify_saved_reference.py'),
                verification_recovery='Initial reference validated against actual saved day-0 state; complete physics readback passed.')
    case.pop('error',None)
    case.pop('exit_code',None)
    changes.append(ident)
state['verification_reconciled_utc']=now()
write_status(state)
write_results(state)
dump(BATCH/'batch_completion.json',dict(status=state['status'],updated_utc=now(),counts=state['counts'],
                                        verification_recovered=changes,pending_cases=['ds_m05_a060']))
print(f"Verification recovered for {changes}; counts={state['counts']}")
