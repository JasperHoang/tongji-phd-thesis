"""One native PL3D lineage per depth. Keep new exports separate from the first release."""
import data
from data import *
from verify import lines
import csv
root=W/'work/english'
prior=read(W/'work/native_only/source.json')
orig=data.approved
evidence={}
def eligible(d):
    if d not in {2019,2034,2040,2043,2061,2070}:return orig(d)
    p=W/'solver'/f'r2_{d}'
    earlier=find(prior,d)
    goal=True
    if d==2061:
        p=W/'solver/z2061/r2'
        run=p/'bal'
        q=read(p/'checked_tail.json')
        assert q['terminal_claimed'] and read(p/'segment_audit.json')['terminal_validated'] and read(p/'terminal_field_audit.json')['passed']
        f=P(q['last']['file']);assert sha(f)==q['last']['sha256']
        audit=run/'independent_audit.json'
    else:
        if (p/'qualified.json').is_file():
            q=read(p/'qualified.json');assert q['passed'] and q['preserved_prefix']
            f=P(q['full_state']['path']);assert sha(f)==q['full_state']['sha256']
            run=f.parents[2];audit=P(q['independent_terminal_audit'])
        else:
            if d==2040:
                good=[(read(t)['steps'][-1]['added_m3'],t) for t in p.glob('*_verified.json') if read(t).get('independent_prefix_checks_passed') and read(t).get('steps')]
                leaf=max(good)[1];run=p/leaf.stem.removesuffix('_verified')
            else:run=p/('finish' if d==2034 else 'trial')
            tail=read(p/(run.name+'_verified.json'));assert tail['independent_prefix_checks_passed']
            goal=tail['reached_volume']
            f=P(tail['steps'][-1]['raw']);assert sha(f)==tail['steps'][-1]['sha256']
            audit=run/'independent_continuation_audit.json' if goal else p/(run.name+'_verified.json')
            if d==2034:
                b=read(p/'certified_middle/independent_prefix_audit.json')
                assert b['passed'] and b['checkpoint_sha256']==sha(p/'s_middle/capture/checkpoint.npz')
            if d==2040 and run.name.startswith('mix'):
                b=read(p/'stage1/independent_prefix_audit.json')
                assert b['passed'] and b['checkpoint_sha256']==sha(p/'s_middle/capture/checkpoint.npz')
    a=read(audit);checks=nc=0
    if goal:
        assert a['passed'] and a['require_terminal'] and not a['errors']
        v=read(run/'results/validation.json')
        assert v['passed'] and all(v['checks'].values()) and read(run/'results/summary.json')['reached_final_time']
        checks=a['check_count'];nc=len(v['checks'])
    idx=lines(run/'capture/accepted_full_index.jsonl')
    assert idx[-1]['full_state']['sha256']==sha(f)
    hist=run/'results/history.csv'
    prev=P(earlier['raw_state']).parents[2]/'results/history.csv'
    rows=lambda x:list(csv.DictReader(x.open(encoding='utf-8-sig')))
    events=rows(hist);before=rows(prev)
    assert len(events)>len(before) and events[:len(before)]==before
    cfg=find(ROWS,d)['config']
    seed=find(ROWS,d)['seed_time_s'];v0=find(ROWS,d)['seed_volume_m3']
    err=[];last=-1.
    for h in events:
        t=float(h['time_s']);assert t>last;last=t
        inj=pumped(cfg,t,seed);assert abs(inj-float(h['pumped_since_seed_m3']))<1e-8
        err.append(abs(float(h['volume_m3'])+float(h['leakoff_m3'])-inj-v0)/(inj+v0))
    fr=decode(f);z=asgrid(fr,d);assert abs(fr.time-last)<1e-9 and max(err)<1e-6
    assert fr.pFluid[fr.EltCrack].min()>=0 and np.isfinite(fr.pFluid[fr.EltCrack]).all()
    if goal:
        assert abs(inj-3.6)<1e-9
        fac=run/'results'/f'state_{fr.time:09.3f}s.npz';grid=base.load_state(fac)
        for k in ('x_m','depth_m','fill_fraction','aperture_m','fluid_pressure_pa','net_pressure_pa','front_segments_m','active','time_s'):
            assert np.array_equal(z[k],grid[k],equal_nan=True),(d,k)
    evidence[d]=dict(depth_m=d,previous_m3=earlier['added_volume_m3'],added_m3=inj,start_sha256=earlier['raw_sha256'],accepted_sha256=sha(f),
                     accepted=str(f),endpoint=goal,checks=checks,native_checks=nc,previous_rows=len(before),new_steps=len(events)-len(before),
                     full_rows=len(events),max_mass_error=max(err),audit=str(audit),history=str(hist))
    return f,inj,max(err),goal
if __name__=='__main__':
    data.approved=eligible
    rr=data.snapshot('english')
    assert not any(x['category']=='supplement' for x in rr)
    assert max(x['W_mm'] for x in rr)<=8
    assert all(x['depth_m'] in (2040,1998) or x['native_endpoint'] for x in rr)
    for x in rr:
        v=find(prior,x['depth_m'])
        if x['depth_m'] not in evidence:
            assert x['raw_sha256']==v['raw_sha256'] and abs(x['added_volume_m3']-v['added_volume_m3'])<1e-10
        assert sha(P(x['raw_state']))==x['raw_sha256'] and sha(P(x['field']))==x['field_sha256']
    write(root/'evidence.json',evidence)
    print(len(rr),sum(x['native_endpoint'] for x in rr),'native endpoints')

