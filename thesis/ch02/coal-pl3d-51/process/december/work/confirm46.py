"""Qualify one lineage only, joining the exact parent SHA and audit at each restart."""
from front51 import *
import subprocess
from verify import verify
def certify(tail):
    p=W/'solver/r3_2046';run=p/tail;assert run.exists()
    r=find(ROWS,2046);raw=P(r['source']);assert sha(raw)==r['source_sha256']
    entry=S/'a232/code/audit_full_continuation.py'
    last=run/'results/validation.json';val=read(last);assert val['passed'] and all(val['checks'].values())
    assert read(run/'results/summary.json')['reached_final_time']
    audit=run/'independent_continuation_audit.json'
    if not audit.exists():
        out=subprocess.run([sys.executable,'-B',str(entry),'--run',str(run),'--require-terminal'],capture_output=True)
        (p/(tail+'_audit.log')).write_bytes(out.stdout+out.stderr);out.check_returncode()
    a=read(audit);assert a['passed'] and a['require_terminal'] and not a['errors']
    verify(run)
    path=run;segments=[];states=[];required=None
    while True:
        name=path.name
        q=read(p/(name+'_verified.json'));assert q['independent_prefix_checks_passed']
        steps=q['steps']
        if required:
            idx=next(i for i,k in enumerate(steps) if k['sha256']==required)
            steps=steps[:idx+1]
            check=read(p/('certified_'+name)/'independent_prefix_audit.json')
            assert check['passed'] and check['checkpoint_sha256']==required and all(check['last_retained_step_checks'].values())
        else:assert q['reached_volume']
        for k in steps:
            assert sha(P(k['raw']))==k['sha256'] and k['geometry_passed'] and k['min_p_pa']>=0
            assert k['width_R']<=1 and k['front_retreat_m2']<=1.e-8
            assert max(k['cumulative_mass_rel'],k['step_mass_rel'])<1.e-6
        states=steps+states;segments.insert(0,dict(run=str(path),retained=len(steps),last_sha256=steps[-1]['sha256']))
        src=P(read(path/'continuation_manifest.json')['source'])
        required=sha(src/'capture/checkpoint.npz')
        if required==sha(raw):break
        path=P(read(src/'resume.json')['parent']).parents[2]
        assert path.parent==p and len(segments)<40
    history=run/'results/history.csv'
    rows=lambda f:list(csv.DictReader(f.open(encoding='utf-8-sig')))
    whole=rows(history);old=rows(raw.parents[2]/'results/history.csv')
    assert whole[:len(old)]==old and len(whole)==len(old)+len(states)
    errors=[];prev=0
    for k,row in enumerate(whole):
        t=float(row['time_s']);assert t>prev
        v=pumped(r['config'],t,r['seed_time_s']);v0=r['seed_volume_m3'];assert abs(v-float(row['pumped_since_seed_m3']))<1.e-8
        errors.append(abs(float(row['volume_m3'])+float(row['leakoff_m3'])-v0-v)/(v0+v))
        if k>=len(old):
            st=states[k-len(old)]
            assert abs(t-st['time_s'])<1.e-10 and abs((t-prev)*.8-(v-float(whole[k-1]['pumped_since_seed_m3'])))<1e-9
        prev=t
    assert max(errors)<1e-6 and abs(v-3.6)<1.e-9
    final=states[-1]
    report=dict(depth_m=2046,passed=True,preserved_prefix=True,terminal_qualified=True,source=str(raw),source_sha256=sha(raw),
        prefix_rows=len(old),accepted_steps=len(states),history_rows=len(whole),starting_volume_m3=r['added_volume_m3'],added_volume_m3=v,
        full_history_max_relative_balance_error=max(errors),tail_rate_m3_min=48,elapsed_s=t-r['seed_time_s'],native_validation=str(last),
        independent_terminal_audit=str(audit),native_check_count=len(val['checks']),terminal_check_count=a['check_count'],
        full_state=dict(path=final['raw'],sha256=final['sha256']),segments=segments,steps=states,
        method='Midpoint wet-area flux, a232 contact/release implementation, unchanged 48 m3/min tail, adaptive time steps and outer iteration guesses.')
    write(p/'qualified.json',report)
    print(len(states),v,len(val['checks']),a['check_count'])
if __name__=='__main__':certify(sys.argv[1])

