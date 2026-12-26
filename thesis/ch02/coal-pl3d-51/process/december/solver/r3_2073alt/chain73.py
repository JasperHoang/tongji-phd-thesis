"""Verify all linked states from the exact raw starting frame. No solver imports."""
import csv,sys
from resume73 import P,ROOT as W,D,read,write,sha
def rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def pumped(cfg,t):
    q=cfg['injection_schedule']
    return sum(x['rate_m3_s']*max(0,min(t,q[k+1]['start_time_s'] if k+1<len(q) else t)-x['start_time_s']) for k,x in enumerate(q))
def chain(labels):
    raw=read(W/'starting_point.json')
    initial=read(W/'initial/resume.json')
    assert initial['rate']==768 and raw['exact_supply_certificate'] and raw['geometry_audit']['passed']
    h=raw['raw_sha256'];assert sha(P(raw['raw_state']))==h==initial['parent_sha256']
    cfg=read(W/'initial/config.json')
    assert cfg['injection_depth_m']==D
    v0=float(raw['added_volume_m3']);v=v0
    hist=rows(W/'initial/results/history.csv')
    count=len(hist);assert count==initial['history_length']
    seed=float(hist[0]['time_s']);vs=float(hist[0]['volume_m3'])
    t=float(hist[-1]['time_s']);assert abs(pumped(cfg,t)-v)<1.e-10
    steps=[]
    for label in labels:
        base=W/label
        manifest=read(base/'continuation_manifest.json')
        assert all(sha(P(k))==val for k,val in manifest['sources_sha256'].items())
        assert sha(P(manifest['checkpoint']))==h
        src=P(manifest['source'])
        a=read(src/'resume.json')
        assert a['rate']==768 and a['parent_sha256']==h
        cn=read(base/'config.json')
        for k in ['mesh','geology','layers','injection_depth_m','young_modulus_pa','poisson_ratio','viscosity_pa_s']:
            assert cn[k]==cfg[k]
        old=cfg['injection_schedule']
        assert cn['injection_schedule'][:len(old)]==old
        assert all(x['rate_m3_s']==12.8 for x in cn['injection_schedule'][len(old):])
        check=read(W/(label+'_verified.json'))
        assert check['independent_prefix_checks_passed'] and check['steps']
        for s in check['steps']:
            assert abs(s['time_s']-t-s['dt'])<1.e-9 and 0<s['dt']<=manifest['max_dt_s']+1.e-9 and manifest['max_dt_s']<=1.
            assert abs(v+12.8*s['dt']-s['added_m3'])<1.e-9
            assert abs(s['added_m3']-pumped(cfg,s['time_s']))<1.e-9
            assert s['geometry_passed'] and s['min_p_pa']>=0. and s['width_R']<=1.
            assert max(s['step_mass_rel'],s['cumulative_mass_rel'])<1.e-6
            h=s['sha256'];assert sha(P(s['raw']))==h
            t=s['time_s'];v=s['added_m3'];steps.append(s)
        current=rows(base/'results/history.csv')
        assert hist==current[:len(hist)]
        assert len(current)==count+len(steps)
        hist=current
    errors=[]
    for row in hist:
        volume=pumped(cfg,float(row['time_s']))
        assert abs(volume-float(row['pumped_since_seed_m3']))<1.e-9
        rel=abs((float(row['volume_m3'])+float(row['leakoff_m3']))-vs-volume)/(vs+volume)
        assert rel<1.e-6
        errors.append(rel)
    terminal=check['reached_volume']
    report=dict(depth_m=D,passed=True,terminal_qualified=False,preserved_prefix=True,history_rows=len(hist),
       prefix_rows=count,accepted_steps=len(steps),branches=labels,starting_volume_m3=v0,added_volume_m3=v,
       elapsed_s=t-seed,time_s=t,seed_time_s=seed,seed_volume_m3=vs,remaining_m3=3.6-v,tail_rate_m3_min=768.,
       full_state=dict(path=steps[-1]['raw'],sha256=h),full_history_max_relative_balance_error=max(errors),
       tail_max_step_mass_rel=max(s['step_mass_rel'] for s in steps),tail_min_pressure_pa=min(s['min_p_pa'] for s in steps),
       tail_max_width_R=max(s['width_R'] for s in steps),tail_max_retreat_m2=max(s['front_retreat_m2'] for s in steps),
       steps=steps)
    if terminal:
        assert abs(v-3.6)<1.e-9
        terminal_path=base/'independent_continuation_audit.json'
        native_path=base/'results/validation.json'
        audit=read(terminal_path);native=read(native_path);exe=read(base/'execution.json')
        assert audit['passed'] and audit['require_terminal'] and native['passed']
        assert exe['sources_unchanged'] and exe['native_reached_target'] and exe['native_validation_passed']
        assert h==sha(base/'capture/last_accepted_full.npz')
        assert len(check['steps'])==audit['accepted_tail_steps_independently_checked']
        report.update(terminal_qualified=True,independent_terminal_audit=str(terminal_path),native_validation=str(native_path))
    write(W/('qualified.json' if terminal else labels[-1]+'_chain.json'),report)
    print({k:z for k,z in report.items() if k!='steps'})
if __name__=='__main__':chain(sys.argv[1:])



