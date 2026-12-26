"""Read independent native continuation audit plus strict segment history checks."""
from run2061 import D,ROOT,B,S,PARENT,setup,sha,dump
setup()
import sys,json,inspect,csv
from pathlib import Path
import numpy as np
import authorized_audit_full_continuation as auditcode
from volume_schedule import pumped
def partial_auditor():
    text=inspect.getsource(auditcode.audit_base)
    i=text.index('    validation = read(')
    j=text.index('    limit = read(')
    assert 'if require_terminal:' in text[i:j]
    text=text[:i]+'''    if require_terminal:
        raise ValueError("Use full auditor for a terminal result")
    last = decode(run / "capture/last_accepted_full.npz")
'''+text[j:]
    ns=vars(auditcode).copy()
    exec(text+'\n'+inspect.getsource(auditcode.audit),ns)
    return ns['audit']
def do_audit(directory):
    run=directory.resolve()
    assert run.parent==D
    read=auditcode.read
    execution=read(run/'execution.json')
    terminal=bool(execution['native_reached_target'])
    answer=(auditcode.audit if terminal else partial_auditor())(run,terminal)
    summary=read(run/'results/summary.json')
    cfg=read(run/'config.json')
    with (run/'results/history.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    source=Path(read(run/'continuation_manifest.json')['source'])
    with (source/'results/history.csv').open(encoding='utf-8-sig',newline='') as f:
        prefix=list(csv.DictReader(f))
    if not rows[:len(prefix)]==prefix:answer['errors'].append('Prior history changed')
    if len(rows)-len(prefix)!=answer['accepted_tail_steps_independently_checked']:
        answer['errors'].append('Tail history count does not match full state count')
    state=auditcode.decode(run/'capture'/'last_accepted_full.npz')
    seed=summary['seed_time_s']
    assert abs(state.time-float(rows[-1]['time_s']))<1.e-9
    max_error=0.
    for i,row in enumerate(rows):
        t=float(row['time_s']);added=pumped(cfg,t,seed)
        err=abs(float(row['volume_m3'])+float(row['leakoff_m3'])-added-summary['seed_volume_m3'])/(added+summary['seed_volume_m3'])
        if not np.isfinite(err) or err>1.e-6 or (i and t<=float(rows[i-1]['time_s'])):
            answer['errors'].append(f'Invalid time or mass history, row {i+1}')
        max_error=max(max_error,err)
    if not execution['sources_unchanged']:answer['errors'].append('Sources changed')
    if terminal and (not execution['native_validation_passed'] or abs(added-3.6)>1e-10):
        answer['errors'].append('Native endpoint acceptance or target not reached')
    answer.update(passed=not answer['errors'],terminal=terminal,source_rows=len(prefix),history_rows=len(rows),
                  max_cumulative_error=max_error,added_m3=added,remaining_m3=3.6-added,final_history_row=rows[-1],
                  total_storage_m3=float(state.w.sum()*state.mesh.EltArea),total_leakoff_m3=float(state.LkOffTotal),
                  audit_script_sha256=sha(Path(__file__)),original_auditor_sha256=sha(Path(auditcode.__file__)),
                  applied_audit=('Original whole terminal audit' if terminal else 'Original per-step checks without terminal-only checks. This is not a terminal result.'))
    dump(run/'independent_audit.json',answer)
    return answer
if __name__=='__main__':
    a=do_audit(D/sys.argv[1]);print(json.dumps(a,ensure_ascii=False,indent=2))
    raise SystemExit(0 if a['passed'] else 1)

