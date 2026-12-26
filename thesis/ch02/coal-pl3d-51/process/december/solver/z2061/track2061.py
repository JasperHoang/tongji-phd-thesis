"""Build a live digest from complete accepted records only. No solver state is written."""
from audit2061 import *
from geometry_check import inspect as inspect_geometry
from volume_schedule import rate_at
from datetime import datetime,timezone
def lines(path):
    return [json.loads(s) for s in path.read_text('utf8').splitlines() if s.strip()] if path.exists() else []
def track(names):
    read=auditcode.read
    checkcode=auditcode.array_sha
    old=auditcode.decode(S/PARENT)
    baseline=read(S/'results'/'summary.json')
    seed_time=baseline['seed_time_s'];seed_volume=baseline['seed_volume_m3']
    rows=[]
    for nm in names:
        base=D/nm
        cfg=read(base/'config.json')
        manifest=read(base/'continuation_manifest.json')
        start=auditcode.decode(Path(manifest['checkpoint']))
        assert start.time==old.time
        for k in ['w','pFluid','wHist','LkOff','LkOffTotal','Ffront','Tarrival','TarrvlZrVrtx','closed']:
            assert np.array_equal(getattr(start,k),getattr(old,k),equal_nan=True)
        index=lines(base/'capture/accepted_full_index.jsonl')
        cert_path='accepted_supply_guard/accepted_supply.jsonl'
        path=base/'patch_evidence'/cert_path
        if not path.exists():path=next((D/'spool'/nm).glob('*/'+cert_path))
        certs=lines(path)
        coupled=lines(base/'coupled_acceptance.jsonl')
        cumchecks=lines(base/'precommit_guard/cumulative_checks.jsonl')
        for rec in index:
            entry=rec['full_state'];path=Path(entry['path'])
            assert entry['roundtrip_passed'] and entry['sha256']==sha(path)
            assert entry['schema_sha256']==sha(path.with_name(path.stem+'_schema.json'))
            new=auditcode.decode(path)
            assert new.time==rec['time_s'] and new.time>old.time
            dt=new.time-old.time
            rate=rate_at(cfg,old.time)
            added=pumped(cfg,new.time,seed_time)
            assert abs(added-pumped(cfg,old.time,seed_time)-dt*rate)<1e-12
            assert new.time<=cfg['final_time_s']+1.e-8
            matches=[c for c in certs if c.get('passed') is True and abs(c['time_s']-new.time)<1.e-9 and c['width_sha256']==checkcode(new.w) and c['fluid_pressure_sha256']==checkcode(new.pFluid) and c['front_sha256']==checkcode(new.Ffront) and c['actual_leakoff_sha256']==checkcode(new.LkOff)]
            assert len(matches)>0
            c=matches[-1]
            assert abs(c['old_time_s']-old.time)<1.e-9 and c['maximum_leakoff_bound_excess_m3']<=1.e-13 and c['maximum_limited_pressure_error_pa']<=.01
            assert np.all(np.isfinite(new.w)) and np.min(new.w)>=-1.e-10
            assert np.all(np.isfinite(new.pFluid[new.EltCrack]))
            pmin=float(new.pFluid[new.EltCrack].min());assert pmin>=0
            qleak=float(new.LkOff.sum())
            assert np.all(np.isfinite(new.LkOff)) and new.LkOff.min()>=-1e-13 and qleak<=c['potential_Carter_volume_m3']+1.e-13
            assert abs(new.LkOffTotal-old.LkOffTotal-qleak)<=1e-12
            storage=float(new.w.sum()*new.mesh.EltArea)
            err=abs(storage-old.w.sum()*old.mesh.EltArea-rate*dt+qleak)/storage
            err_all=abs(storage+new.LkOffTotal-added-seed_volume)/(seed_volume+added)
            assert err<=1.e-6 and err_all<=1.e-6
            geom=inspect_geometry(old,new)
            assert geom['passed']
            match=[x for x in coupled if abs(x['time_s']-new.time)<1e-9 and x.get('width_sha256')==checkcode(new.w) and x.get('pressure_sha256')==checkcode(new.pFluid) and x.get('front_sha256')==checkcode(new.Ffront) and x.get('leakoff_sha256')==checkcode(new.LkOff)]
            assert len(match)>0
            assert any(abs(x['time_s']-new.time)<1e-9 and x['passed'] and x['original_six_checks_passed'] for x in cumchecks)
            coupling=match[-1]
            if coupling['kind']=='converged_extended_front':
                ids=np.array(coupling['ribbon_ids'],int)
                assert np.array_equal(old.EltRibbon,ids)
                a=np.array(coupling['trial_ribbon_width_m']);b=new.w[ids]
                R=float(np.max(abs(a-b)/(1.e-10+1.e-3*np.maximum(np.maximum(abs(a),abs(b)),1.e-8))))
                assert R<=1. and abs(R-coupling['unrelaxed_width_residual'])<=1.e-10
            else:
                assert coupling['kind']=='native_stagnant_same_footprint' and np.array_equal(new.Ffront,old.Ffront)
                R=None
            rows.append(dict(branch=nm,file=str(path),sha256=entry['sha256'],time_s=float(new.time),elapsed_from_seed_s=float(new.time-seed_time),dt_s=float(dt),rate_m3_min=float(rate*60),pumped_m3=float(added),remaining_m3=float(3.6-added),storage_m3=storage,cumulative_leakoff_m3=float(new.LkOffTotal),step_leakoff_m3=qleak,step_Carter_potential_m3=c['potential_Carter_volume_m3'],min_fluid_pressure_pa=pmin,limited_count=len(c['limited_ids']),contact_cells=len(new.closed),scaled_R=R,step_relative_error=float(err),cumulative_relative_error=float(err_all),polygon_area_m2=geom['new']['polygon_area_m2'],receded_m2=geom['receded_area_m2'],max_aperture_mm=float(new.w.max()*1.e3)))
            old=new
    assert rows
    last=rows[-1]
    out=dict(checked=datetime.now(timezone.utc).isoformat(),prefix_rows=369,new_steps=len(rows),added_volume_m3=last['pumped_m3'],remaining_m3=last['remaining_m3'],last=last,states=rows,terminal_claimed=False)
    dump(D/'checked_tail.tmp',out);(D/'checked_tail.tmp').replace(D/'checked_tail.json')
    with (D/'checked_tail.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return out
if __name__=='__main__':
    out=track(sys.argv[1:])
    print(json.dumps({k:v for k,v in out.items() if k!='states'},ensure_ascii=False,indent=2))

