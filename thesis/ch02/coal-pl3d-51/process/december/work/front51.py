"""Use coordinate identity for PL3D tip links. No segment can be simplified away."""
from data import *
import fracture_geometry as fg
from collections import defaultdict
def rings(front):
    f=np.asarray(front,float)
    assert f.ndim==2 and f.shape[1]==4 and np.isfinite(f).all()
    links=defaultdict(list)
    for i,row in enumerate(f):
        a,b=tuple(row[:2]),tuple(row[2:])
        assert a!=b
        links[a].append((i,b));links[b].append((i,a))
    assert all(len(pairs)==2 for pairs in links.values())
    rem=set(range(len(f)));out=[]
    while rem:
        i=min(rem);rem.remove(i)
        points=[tuple(f[i,:2]),tuple(f[i,2:])]
        while points[-1]!=points[0]:
            opts=[l for l in links[points[-1]] if l[0] in rem]
            assert len(opts)==1
            j,p=opts[0];rem.remove(j);points.append(p)
        assert len(points)>=4
        out.append(np.asarray(points))
    assert sum(len(p)-1 for p in out)==len(f)
    return out
fg.front_components=rings
GAPS=(1977,2013,2025,2031,2046,2073)
def component_check(state,fr,a):
    path=state.parent
    assert a['original_nine_independently_replayed'] and a['seed_whole_history_independently_replayed']
    assert a['checkpoint_sha256']==sha(state) and a['committed_marker_sha256']==sha(path/'COMMITTED.json')
    assert a['accepted_history_sha256']==sha(path/'accepted_history.csv')
    spec=read(path/'component_authority_schema.json')['attributes']
    def get(key):
        x=store[spec[key]['key']]
        assert hashlib.sha256(x.tobytes()).hexdigest()==spec[key]['sha256_bytes']
        return x
    with np.load(path/'component_authority.npz') as store:
        ids=get('parent_ids');op=get('w');pr=get('pFluid')
    assert np.isfinite(pr).all() and pr.min()>=0 and np.isfinite(op).all() and op.min()>=-1.e-10
    assert len(ids)==len(op)==len(pr)==a['component_count']
    assert np.array_equal(np.unique(ids),np.sort(fr.EltCrack))
    assert np.max(abs(np.bincount(ids,weights=op,minlength=len(fr.w))-fr.w))<1e-14
    assert set(np.flatnonzero(np.bincount(ids)>1))==set(a['split_parent_ids'])
    assert set(fr.EltCrack[~np.isfinite(fr.pFluid[fr.EltCrack])])<=set(a['split_parent_ids'])
def collect(test=False):
    out=W/'work'/('english51test' if test else 'english51')
    (out/'fields').mkdir(exist_ok=True,parents=True)
    rr=read(W/'work/english/source.json')
    assert len(rr)==45 and sum(r['native_endpoint'] for r in rr)==44
    records=[]
    for r in rr:
        assert sha(P(r['raw_state']))==r['raw_sha256'] and sha(P(r['field']))==r['field_sha256']
        rings(base.load_state(P(r['field']))['front_segments_m'])
    extra=(W/'solver/r3_1998/qualified.json').exists() and '--retained' not in sys.argv
    if extra:rr=[r for r in rr if r['depth_m']!=1998]
    for d in GAPS+((1998,) if extra else ()):
        r=find(ROWS,d);cfg=r['config'];old=P(r['source']);cid=r['case_id'];seed=r['seed_time_s'];v0=r['seed_volume_m3']
        assert sha(old)==r['source_sha256'] and sha(old.with_name(old.stem+'_schema.json'))==r['source_schema_sha256']
        receipt=W/'solver'/f'r3_{d}'/'qualified.json'
        if d==2073 and (W/'solver/r3_2073alt/qualified.json').is_file():
            receipt=W/'solver/r3_2073alt/qualified.json'
        terminal=receipt.exists()
        if terminal:
            q=read(receipt);assert q['passed'] and q['preserved_prefix']
            state=P(q['full_state']['path']);assert sha(state)==q['full_state']['sha256']
            audit=P(q['independent_terminal_audit']);a=read(audit);assert a['passed']
            validation=P(q['native_validation']);val=read(validation);assert val['passed']
            separate=state.name=='actual_native_candidate.npz'
            if separate:
                assert val['terminal_qualified'] and val['original_nine_per_step'] and val['checks_by_step']
                for x in val['checks_by_step']:
                    assert x['passed'] and all(sha(P(x[k]['path']))==x[k]['sha256'] for k in ('native','cumulative','independent','committed'))
                    h=read(P(x['native']['path']));aa=read(P(x['independent']['path']))
                    assert h['passed'] and len(h['checks'])==9 and all(h['checks'].values()) and not h['numerical_thresholds_changed']
                    assert aa['passed'] and aa['original_nine_independently_replayed'] and aa['seed_whole_history_independently_replayed']
            else:
                assert all(val['checks'].values()) and a['require_terminal'] and not a['errors']
            hist=state.parent/'accepted_history.csv' if separate else validation.parent/'history.csv'
        elif test:
            state=old;hist=old.parents[2]/'results/history.csv'
        else:raise AssertionError(f'No qualified receipt for {d}')
        events=lambda p:list(csv.DictReader(p.open(encoding='utf-8-sig')))
        ev=events(hist);before=events(old.parents[2]/'results/history.csv')
        assert ev[:len(before)]==before,(d,'prefix')
        times=[];errors=[]
        for rec in ev:
            t=float(rec['time_s']);inject=pumped(cfg,t,seed)
            assert abs(inject-float(rec['pumped_since_seed_m3']))<1e-8
            errors.append(abs(float(rec['volume_m3'])+float(rec['leakoff_m3'])-inject-v0)/(inject+v0))
            times.append(t)
        assert np.min(np.diff(times))>0 and max(errors)<1e-6
        fr=decode(state);grid=asgrid(fr,d);mm=met(grid);geo=geometry_audit(grid)
        assert abs(fr.time-t)<1e-9 and geo['passed'] and np.isfinite(fr.w).all() and fr.w.min()>=-1e-10,(d,geo)
        mass=abs(float(fr.w.sum()*fr.mesh.EltArea+fr.LkOffTotal)-inject-v0)/(inject+v0)
        assert mass<1e-6
        if terminal and separate:
            component_check(state,fr,a)
            assert a['terminal_qualified'] and a['require_terminal']
        else:assert np.isfinite(fr.pFluid[fr.EltCrack]).all() and np.min(fr.pFluid[fr.EltCrack])>=0
        if terminal:
            assert abs(inject-3.6)<1e-9 and len(ev)>len(before)
        if terminal and not separate:
            companion=hist.parent/f'state_{t:09.3f}s.npz'
            assert companion.exists(),companion
            ref=base.load_state(companion)
            for k in ('x_m','depth_m','fill_fraction','aperture_m','fluid_pressure_pa','net_pressure_pa','front_segments_m','active','time_s'):
                assert np.array_equal(grid[k],ref[k],equal_nan=True),(d,k)
        field=out/'fields'/(cid+'.npz');np.savez_compressed(field,**grid)
        rate=cfg['injection_schedule'][-1]['rate_m3_s']*60
        rr.append(dict(depth_m=d,case_id=cid,category='native' if terminal else 'partial',added_volume_m3=inject,elapsed_s=t-seed,final_rate_m3_min=rate,**mm,
                    native_endpoint=terminal,initial_snapshot_m3=r['added_volume_m3'],max_reported_mass_rel=max(errors),raw_state=str(state),raw_sha256=sha(state),field=str(field),field_sha256=sha(field)))
        records.append(dict(depth_m=d,previous=r['source'],old_sha256=sha(old),prefix_rows=len(before),accepted_steps=len(ev)-len(before),total_rows=len(ev),
                     max_cumulative_mass_relative=max(errors),history=str(hist),receipt=str(receipt) if terminal else None,geometry=geo,terminal=terminal,
                     validation=str(validation) if terminal else None,independent=str(audit) if terminal else None))
        print(d,terminal,round(inject,6),round(mm['W_mm'],4),len(ev)-len(before),flush=True)
    rr.sort(key=lambda r:r['depth_m']);assert [r['depth_m'] for r in rr]==list(range(1950,2101,3))
    if not test:assert all(r['native_endpoint'] or r['depth_m']==1998 for r in rr)
    scale=max(8,2*int(np.ceil(max(r['W_mm'] for r in rr)/2)))
    write(out/'settings.json',dict(width_limit_mm=scale,proof=test,extra1998=extra))
    write(out/'source.json',rr);write(out/'checks.json',records);base.write_csv(out/'source.csv',rr)
    print('Width limit',scale,'mm')
if __name__=='__main__':collect('--test' in sys.argv)

