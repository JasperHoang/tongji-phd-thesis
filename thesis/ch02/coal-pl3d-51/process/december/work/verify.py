"""Independent checkpoint verification for a partial native run or an accepted endpoint."""
import sys,csv, json, hashlib, os
from pathlib import Path as P
from native import S,V,W,sha,read,write
import numpy as np
sys.path[:0]=[str(S/'code'),str(S/'code/accelerated_volume_v32')]
from audit_full_continuation import decode
from volume_schedule import pumped
from geometry_check import inspect
def hasha(x):return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
def lines(p):return [json.loads(line) for line in p.read_text('utf8').splitlines() if line.strip()]
def asgrid(fr,d):
    mesh=fr.mesh;n=mesh.NumberOfElts
    fill=np.zeros(n);fill[fr.EltChannel]=1.;fill[fr.EltTip]=fr.FillF
    active=np.zeros(n,dtype=bool);active[fr.EltCrack]=True
    front=fr.Ffront.copy(); front[:,[1,3]]=d-front[:,[1,3]]
    return dict(nx=mesh.nx,ny=mesh.ny,hx_m=mesh.hx,hy_m=mesh.hy,x_m=mesh.CenterCoor[:,0],depth_m=d-mesh.CenterCoor[:,1],
                fill_fraction=fill,active=active,aperture_m=fr.w,net_pressure_pa=fr.pNet,fluid_pressure_pa=fr.pFluid,
                front_segments_m=front,time_s=fr.time,source_actual_x_m=0.,source_actual_depth_m=d)
def verify(run):
    m=read(run/'continuation_manifest.json'); cfg=read(run/'config.json')
    d=int(cfg['injection_depth_m']); src=P(m['source'])
    old=decode(P(m['checkpoint'])); cp=read(run/'prefix_certificate.json')
    assert cp['all_prefix_rows_pressure_and_global_mass_checked']
    assert all(sha(P(path))==digest for path,digest in m['sources_sha256'].items())
    seed=cp['original_seed_time_s']; vs=cp['original_seed_volume_m3']
    records=lines(run/'capture/accepted_full_index.jsonl')
    certs=lines(P(read(run/'patch_evidence/ssd_spool.json')['SSD_stage'])/'accepted_supply_guard/accepted_supply.jsonl')
    couplings=lines(run/'coupled_acceptance.jsonl')
    hist=list(csv.DictReader((run/'results/history.csv').open(encoding='utf-8-sig')))
    before=read(src/'config.json')
    for k in ('mesh','geology','layers','viscosity_pa_s','young_modulus_pa','poisson_ratio'):assert cfg[k]==before[k]
    assert abs(pumped(cfg,cfg['final_time_s'],seed)-3.6)<1e-10
    assert abs(pumped(cfg,old.time,seed)-pumped(before,old.time,seed))<1e-10
    assert abs(cfg['injection_schedule'][-1]['rate_m3_s']-before['injection_schedule'][-1]['rate_m3_s'])<1e-12
    seen=[]
    for rec in records:
        q=rec['full_state']; path=P(q['path']);assert sha(path)==q['sha256']; fr=decode(path); dt=fr.time-old.time
        assert 0<dt<=m['max_dt_s']+1.e-9
        assert np.array_equal(fr.mesh.CenterCoor,old.mesh.CenterCoor) and fr.mesh.EltArea==old.mesh.EltArea
        pf=fr.pFluid[fr.EltCrack]; assert np.isfinite(pf).all() and pf.min()>=0 and np.isfinite(fr.w).all() and fr.w.min()>=-1e-10
        hashes=list(map(hasha,(fr.w,fr.pFluid,fr.Ffront,fr.LkOff)))
        def match(c,keys):
            return abs(c['time_s']-fr.time)<1e-10 and [c[k] for k in keys]==hashes and abs(c['old_time_s']-old.time)<1e-10
        c=next(c for c in certs if match(c,['width_sha256','fluid_pressure_sha256','front_sha256','actual_leakoff_sha256']))
        cc=next(c for c in couplings if match(c,['width_sha256','pressure_sha256','front_sha256','leakoff_sha256']))
        assert c['passed'] and not cc['original_candidate_arrays_modified']
        assert c['maximum_leakoff_bound_excess_m3']<=1e-13 and c['maximum_limited_pressure_error_pa']<=.01
        assert fr.LkOff.min()>=-1e-13 and fr.LkOff.sum()<=c['potential_Carter_volume_m3']+1e-13
        assert abs(fr.LkOffTotal-old.LkOffTotal-fr.LkOff.sum())<1.e-12
        geo=inspect(old,fr);assert geo['passed'],geo
        if cc['kind']=='converged_extended_front':
            ids=np.array(cc['ribbon_ids']);assert np.array_equal(ids,old.EltRibbon)
            a=np.array(cc['trial_ribbon_width_m']);b=fr.w[ids]
            R=np.max(abs(a-b)/(1e-10+1e-3*np.maximum(np.maximum(abs(a),abs(b)),1e-8)))
            assert R<=1 and abs(R-cc['unrelaxed_width_residual'])<1e-10
        else:
            assert cc['kind']=='native_stagnant_same_footprint' and np.array_equal(old.Ffront,fr.Ffront)
            R=0.
        volume=fr.w.sum()*fr.mesh.EltArea; added=pumped(cfg,fr.time,seed)
        err=abs(volume+fr.LkOffTotal-vs-added)/(vs+added)
        loc=abs(volume-old.w.sum()*old.mesh.EltArea+fr.LkOff.sum()-(added-pumped(cfg,old.time,seed)))/volume
        assert max(err,loc)<1e-6
        h=next(h for h in hist if abs(float(h['time_s'])-fr.time)<1e-10)
        assert abs(float(h['pumped_since_seed_m3'])-added)<1e-9 and abs(float(h['volume_m3'])-volume)<1e-10
        seen.append(dict(depth=d,time_s=fr.time,elapsed_s=fr.time-seed,dt=dt,added_m3=added,raw=str(path),sha256=q['sha256'],
           geometry_passed=True,front_retreat_m2=geo['receded_area_m2'],min_p_pa=float(pf.min()),width_R=float(R),step_mass_rel=loc,cumulative_mass_rel=err,volume=volume,leakoff=fr.LkOffTotal))
        old=fr
    report={'independent_prefix_checks_passed':True,'steps':seen,'reached_volume':bool(abs(seen[-1]['added_m3']-3.6)<1e-9),'terminal_audit':'separate'}
    write(run.parent/(run.name+'_verified.json'),report)
    print(d,run.name,len(seen),round(seen[-1]['added_m3'],9),f"err={max(x['cumulative_mass_rel'] for x in seen):.3g}",flush=True)
if __name__=='__main__':
    for p in sorted(W.glob('solver/z*/**/capture/accepted_full_index.jsonl')):
        if p.parents[1].name in ('wide','native2','wide_acc','direct') and p.stat().st_size>0:verify(p.parents[1])

