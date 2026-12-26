"""Keep archived, native, retained and secondary-model results separate."""
import sys,hashlib,json,shutil,csv,os,importlib.util
from pathlib import Path as P
import numpy as np
from native import S,V,W,read,write,sha
from verify import decode,asgrid,pumped
import build_composite_figure as base
from fracture_geometry import geometry_audit
F=V/'v22第10_13页图件修订'
SEL=read(V/'snapshot/selection.json')['selected']
ROWS=read(V/'snapshot/comparison.json')['source_rows']
DEPTHS=[1965,2019,2034,2040,2043,2061,2064,2067,2070]
def find(rows,d):return next(r for r in rows if r['depth_m']==d)
def met(grid):
    f=grid['fill_fraction'].reshape(int(grid['ny']),int(grid['nx']))
    return dict(L_m=float(f.sum(axis=1).max()*grid['hx_m']),H_m=float(f.sum(axis=0).max()*grid['hy_m']),
                W_mm=float(np.max(grid['aperture_m'])*1000),area_m2=float(f.sum()*grid['hx_m']*grid['hy_m']),
                volume_m3=float(np.sum(grid['aperture_m'])*grid['hx_m']*grid['hy_m']))
def approved(d):
    root=W/f'solver/z{d}'
    if d==1965:
        reports=[read(f) for f in root.glob('**/audit_*.json') if f.name[6:9].isnumeric()]
        for r in sorted([x for x in reports if x.get('passed') and x.get('original_nine_independently_replayed') and x.get('seed_whole_history_independently_replayed')],key=lambda q:(q['actual_added_volume_m3'],q['terminal_qualified']),reverse=True):
            f=P(r['source'])/'actual_native_candidate.npz'
            assert sha(f)==r['checkpoint_sha256'] and sha(f.parent/'COMMITTED.json')==r['committed_marker_sha256']
            return f,r['actual_added_volume_m3'],r['maximum_all_history_cumulative_relative_error'],r['terminal_qualified']
    if d==2061:
        r=read(root/'checked_tail.json'); x=r['last'];f=P(x['file']);assert sha(f)==x['sha256']
        assert all(max(s['cumulative_relative_error'],s['step_relative_error'])<=1e-6 and s['min_fluid_pressure_pa']>=0 and s['scaled_R']<=1 and s['receded_m2']<=1.e-8 for s in r['states'])
        return f,x['pumped_m3'],max(s['cumulative_relative_error'] for s in r['states']),r.get('terminal_claimed',False)
    if d==2064:
        if (root/'qualified.json').is_file():
            q=read(root/'qualified.json')
            assert q['passed'] and q['preserved_prefix'] and read(P(q['native_validation']))['passed'] and read(P(q['independent_terminal_audit']))['passed']
            f=P(q['full_state']['path']);assert sha(f)==q['full_state']['sha256']
            return f,q['added_volume_m3'],q['full_history_max_relative_balance_error'],True
        reports=[read(f) for f in root.glob('**/independent_audit.json') if 'refined' not in str(f)]
        r=max([q for q in reports if q.get('passed') and q.get('original_checks_per_step')==9 and q.get('last_state')],key=lambda q:q['last_added_volume_m3'])
        f=P(r['last_state']['path']);assert sha(f)==r['last_state']['sha256']
        return f,r['last_added_volume_m3'],r['max_cumulative_relative_error'],r['terminal_qualification_claimed']
    options=[]
    for path in root.glob('*_verified.json'):
        q=read(path)
        if q.get('independent_prefix_checks_passed') and q['steps']:
            last=q['steps'][-1];f=P(last['raw']);assert sha(f)==last['sha256']
            terminal=f.parents[2]/'independent_continuation_audit.json'
            ok=q['reached_volume'] and terminal.is_file() and read(terminal)['passed'] and read(terminal)['require_terminal']
            options.append((f,last['added_m3'],max(s['cumulative_mass_rel'] for s in q['steps']),ok))
    return max(options,key=lambda a:a[1])
def supplement(d,label):
    root=W/'supplement'/label/f'z{d}';path=root/'field.npz'
    q=read(root/'checks.json');report=read(root/'input.json')
    v=read(V/'snapshot/selection.json')
    assert sha(path)==q['field_sha256'] and sha(P(report['root_state']))==report['root_sha256']
    assert q['max_mass_rel']<1e-6 and q['max_cell_residual_m3']<1e-9 and q['min_p_pa']>0
    grid=base.load_state(path);r=find(ROWS,d)
    assert abs(pumped(r['config'],float(grid['time_s']),r['seed_time_s'])-3.6)<1e-9
    assert abs(met(grid)['volume_m3']+float(grid['total_leakoff_m3'])-3.6-r['seed_volume_m3'])/(3.6+r['seed_volume_m3'])<1e-6
    pf=grid['fluid_pressure_pa'][grid['active']];assert np.all(np.isfinite(pf)) and np.min(pf)>=0 and np.min(grid['aperture_m'])>=0
    steps=[json.loads(line) for line in (root/'steps.jsonl').read_text('utf8').splitlines()]
    assert len(steps)==report['n'] and min(row['dt_s'] for row in steps)>0
    prevtime=report['time0'];prevv=report['v0'];prevleak=0
    for k,x in enumerate(steps):
        assert abs(x['raw_time_s']-prevtime-x['dt_s'])<1e-10
        assert abs(pumped(r['config'],x['raw_time_s'],r['seed_time_s'])-x['pumped_m3'])<1e-9
        assert x['pumped_m3']>prevv and x['area_m2']>0 and x['max_contact_excess_pa']<.01
        assert abs(x['volume_m3']+x['leakoff_m3']-r['seed_volume_m3']-x['pumped_m3'])/(r['seed_volume_m3']+x['pumped_m3'])<1e-6
        assert 0<=x['carter_step_m3']<=x['potential_step_m3']+1e-12 and x['leakoff_m3']>=prevleak
        if k:assert abs(x['leakoff_m3']-prevleak-x['carter_step_m3'])<1e-11
        prevtime,prevv,prevleak=x['raw_time_s'],x['pumped_m3'],x['leakoff_m3']
    return path,grid,q
def controls():
    cases=[];sens=[]
    for d in (1968,1992,2007,2016,2022,2037,2058,2079):
        label='dt4' if d==2022 else 'controls'
        p,g,r=supplement(d,label)
        ref=base.load_state(V/f'snapshot/states/z{d}.npz')
        a,b=met(ref),met(g)
        inp=read(p.parent/'input.json')
        row=dict(depth_m=d,rate_m3_min=inp['rate_m3_s']*60,initial_volume_m3=inp['v0'],steps=inp['n'])
        for key in a:
            row['archived_'+key]=a[key];row['supplement_'+key]=b[key];row['difference_percent_'+key]=(b[key]/a[key]-1)*100
        cases.append(row)
    for d in DEPTHS:
        if d==1965:continue
        row=dict(depth_m=d)
        for label in ('dt1','dt2','dt4'):
            p,g,r=supplement(d,label)
            for k,v in met(g).items():row[label+'_'+k]=v
        for k in met(g):row['rel_pct_256_vs_128_'+k]=100*(row['dt4_'+k]/row['dt2_'+k]-1)
        sens.append(row)
    base.write_csv(W/'work/replay.csv',cases);base.write_csv(W/'work/refinement.csv',sens)
    print('Max differences (%)',[(k,round(max(abs(x['difference_percent_'+k]) for x in cases),4)) for k in a])
    print('128-256 (%)',[(k,round(max(abs(x['rel_pct_256_vs_128_'+k]) for x in sens),4)) for k in a])
def snapshot(variant):
    out=W/'work'/variant;out.mkdir(exist_ok=True)
    states=out/'fields';states.mkdir(exist_ok=True)
    rows=[]
    for item in SEL:
        d=item['depth_m'];cid=item['case_id'];r=find(ROWS,d);cfg=r['config'];orig=P(item['source'])
        assert sha(orig)==item['source_sha256']
        statefile=V/'snapshot/states'/(cid+'.npz');assert sha(statefile)==item['frozen_state_sha256']
        kind='retained' if d==1998 else 'archived'
        vol=item['added_volume_m3'];src=orig;err=r.get('mass_relative_error')
        if d in DEPTHS:
            f,v,e,ok=approved(d)
            assert v>vol+1e-9 and e<1e-6
            kind='native' if ok and abs(v-3.6)<1e-9 else 'partial'
            if variant=='combined' and kind=='partial' and (W/'supplement/accepted256'/cid/'field.npz').exists():
                tag='last256' if (W/'supplement/last256'/cid/'independent_check.json').exists() else 'accepted256'
                src,grid,checks=supplement(d,tag)
                audit=read(src.parent/'independent_check.json')
                assert audit['independent_step_checks_passed'] and audit['geometry_audit']['passed'] and audit['field_sha256']==sha(src)
                err=checks['max_mass_rel'];vol=checks['final']['pumped_m3'];kind='supplement';statefile=src
            else:
                vol=v;src=f;err=e
                fr=decode(f);grid=asgrid(fr,d)
                mass=abs(float(fr.w.sum()*fr.mesh.EltArea+fr.LkOffTotal)-vol-r['seed_volume_m3'])/(vol+r['seed_volume_m3'])
                assert mass<1e-6
                statefile=states/(cid+'.npz')
                np.savez_compressed(statefile,**grid)
            print(variant,cid,kind,round(vol,8),flush=True)
        else:grid=base.load_state(statefile)
        raw=float(grid['time_s']);elapsed=raw-r['seed_time_s']
        assert abs(pumped(cfg,raw,r['seed_time_s'])-vol)<1e-8,(d,vol,pumped(cfg,raw,r['seed_time_s']))
        mm=met(grid)
        assert np.isfinite(grid['aperture_m']).all() and grid['aperture_m'].min()>=-1e-10 and np.isfinite(grid['front_segments_m']).all()
        if d in DEPTHS:
            geo=geometry_audit(grid)
            assert geo['passed'],(d,geo)
        rate=cfg.get('injection_schedule',[{'rate_m3_s':cfg['injection_rate_m3_s']}])[-1]['rate_m3_s']*60.
        rows.append(dict(depth_m=d,case_id=cid,category=kind,added_volume_m3=vol,elapsed_s=elapsed,final_rate_m3_min=rate,**mm,
                 native_endpoint=kind in ('archived','native'),initial_snapshot_m3=item['added_volume_m3'],
                 max_reported_mass_rel=err,raw_state=str(src),raw_sha256=sha(src),field=str(statefile),field_sha256=sha(statefile)))
    assert len(rows)==45 and sum(r['category']=='archived' for r in rows)==35
    write(out/'source.json',rows)
    base.write_csv(out/'source.csv',rows)
    return rows
if __name__=='__main__':
    for opt in sys.argv[1:]:
        if opt=='controls':controls()
        else:snapshot(opt)

