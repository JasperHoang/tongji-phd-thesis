"""Resumeable PL3D -> registered proppant -> production experiment queue.

No incomplete fracture snapshot is admitted downstream. The first lambda=1
replication must be inspected before launching the remaining experiments.
"""
from pathlib import Path
import json,sys,os,time,subprocess,hashlib,shutil
import numpy as np
import psutil
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parents[1]
BASE=ROOT/'outputs/contrast'
CASES=['u020','u041','u043','u052','u062','u127']
LAM=[1,.5,0,-.5,-1]
PYPL=Path('H:/miniconda3/envs/sr311/python.exe')
def dump(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=float),encoding='utf-8');t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def tag(cid,lam):return f'{cid}_lambda{lam:+.1f}'
def ready(cid,lam):
    d=BASE/'pl3d'/tag(cid,lam);s=d/'summary.json';snap=d/'state_00090.000s.npz'
    validation=d/'validation.json'
    if not s.exists() or not snap.exists() or not validation.exists():return False
    return (bool(json.loads(s.read_text('utf-8')).get('reached_final_time',False))
            and bool(json.loads(validation.read_text('utf-8')).get('passed',False)))
def original_registry():
    r=PROJECT/'research/b106_depth_sweep_134_20261011/sources_registry_134.json'
    return {c['case_id']:c for c in json.loads(r.read_text('utf-8'))['cases']}
def compare(cid):
    src=Path(original_registry()[cid]['current_analysis']['source_snapshot'])
    rerun=BASE/'pl3d'/tag(cid,1)/'state_00090.000s.npz'
    out={'case_id':cid,'old_snapshot':str(src),'new_snapshot':str(rerun),
         'old_sha256':sha(src),'new_sha256':sha(rerun),'arrays':{}}
    with np.load(src) as a,np.load(rerun) as b:
        def geometry(z):
            seg=z['front_segments_m'].reshape(-1,2,2);area=float(z['hx_m']*z['hy_m'])
            return {'L_m':float(np.ptp(seg[:,:,0])),'H_m':float(np.ptp(seg[:,:,1])),
                    'A_m2':float(np.sum(z['fill_fraction'][z['active']])*area),
                    'V_m3':float(np.sum(z['aperture_m'][z['active']])*area),
                    'wmax_mm':float(np.max(z['aperture_m'][z['active']])*1000)}
        ga,gb=geometry(a),geometry(b)
        out['geometric_metrics']={'historical':ga,'current_fixed_variant':gb,
              'relative_difference':{k:(gb[k]-ga[k])/ga[k] for k in ga}}
        for k in ['x_m','depth_m','stress_pa','active','aperture_m','front_segments_m']:
            x,y=a[k],b[k];same=x.shape==y.shape
            item={'old_shape':list(x.shape),'new_shape':list(y.shape),'equal_shape':same}
            if same:
                mask=np.isfinite(x)&np.isfinite(y)
                delta=np.asarray(x[mask],float)-np.asarray(y[mask],float)
                item.update(exact=bool(np.array_equal(x,y,equal_nan=True)),
                            max_abs=float(np.max(np.abs(delta),initial=0)),
                            relative_L2=float(np.linalg.norm(delta)/max(np.linalg.norm(x[mask]),1e-30)))
            out['arrays'][k]=item
        out['geometrically_reproduced']=all(v.get('relative_L2',1)<1e-6 for v in out['arrays'].values())
        out['interpretation']='Same grid and fields within relative L2 1e-6.' if out['geometrically_reproduced'] else 'Version replication differs; use rerun lambda=1 as the controlled experimental baseline and disclose the difference.'
        out['historical_front_scheme']=original_registry()[cid].get('front_scheme')
        cfg=json.loads((BASE/'configs'/f'{tag(cid,1)}.json').read_text('utf-8'))
        out['current_front_scheme']=cfg['contrast_experiment'].get('numerical_scheme','explicit_distance_v6')
    dump(BASE/'verification'/f'{cid}_lambda1_comparison.json',out)
    return out
def register(cid,lam):
    t=tag(cid,lam);p=BASE/'registry'/f'{t}.json'
    if p.exists():return p
    c=original_registry()[cid];snap=BASE/'pl3d'/t/'state_00090.000s.npz'
    c['current_analysis']={'source_snapshot':str(snap),'source_snapshot_sha256':sha(snap)}
    dump(p,{'scope':'controlled stress-contrast experiment','lambda':lam,'cases':[c]})
    return p
def schedule_production(cid,lam,registry,prop):
    manifest=ROOT/'job_manifest.json';jobs=json.loads(manifest.read_text('utf-8'));ids={j['id'] for j in jobs}
    original_n=len(jobs)
    for mode in ['actual','infinite']:
        jid=f'contrast_{tag(cid,lam)}_{mode}'
        if jid not in ids:
            jobs.append({'id':jid,'kind':'coupled','case':cid,'scheme':1,'mode':mode,
                         'table':'outputs/geology_tables/layer_table_G1.csv',
                         'batch':f'contrast/production/lambda{lam:+.1f}',
                         'registry':str(registry.relative_to(ROOT)),
                         'proppant_dir':str(prop.relative_to(ROOT)),
                         'capture':True,'priority':4.5})
    with np.load(prop/'fields'/f'{cid}_s1.npz') as z:
        rows=(z['fracture']&(z['width_m']>1e-5)).any(axis=1)
        low=float(z['u_m'][rows].min());high=float(z['u_m'][rows].max())
    depths=[]
    if low < -24:depths.extend(range(int(np.floor(low/2))*2-2,-24,2))
    if high > 157:depths.extend(range(159,int(np.ceil(high/2))*2+3,2))
    for u in depths:
        jid=f'contrast_extra_geo_{u:+04d}'
        if jid not in ids:
            jobs.append({'id':jid,'kind':'geo','batch':'geo_ref_G1_contrast_extension','u':u,
                         'table':'outputs/geology_tables/layer_table_G1.csv','priority':4.4});ids.add(jid)
    if len(jobs)!=original_n:dump(manifest,jobs)
def main():
    # Initial numerical comparison is a task-local gate, not a user approval.
    gate=BASE/'verification/baseline_review.json'
    if not gate.exists() or not json.loads(gate.read_text('utf-8')).get('proceed'):
        raise RuntimeError('The completed u020 lambda=1 comparison has not been reviewed yet.')
    for p in psutil.process_iter(['pid','name','cmdline']):
        if p.pid!=os.getpid() and 'python' in (p.info['name'] or '').lower() and any(Path(v).name=='run_contrast_pipeline.py' for v in p.info['cmdline'] or []):
            raise RuntimeError(f'Contrast manager already running: {p.pid}')
    running={};attempted=set();prop_running={};prop_attempted=set()
    for p in psutil.process_iter(['pid','cmdline']):
        argv=p.info['cmdline'] or []
        if any(Path(v).name=='run_contrast_case.py' for v in argv):
            try: config=Path(argv[argv.index('--config')+1])
            except (ValueError,IndexError):continue
            if config.parent.resolve()==(BASE/'configs').resolve():running[config.stem]=(p,None)
    while True:
        ctrl=json.loads((ROOT/'contrast_control.json').read_text('utf-8'))
        for t,(p,log) in list(running.items()):
            live=p.poll() is None if isinstance(p,subprocess.Popen) else p.is_running()
            if not live:
                if log is not None:log.close()
                del running[t];attempted.add(t)
        for t,(p,log,cid,lam,registry,prop) in list(prop_running.items()):
            if p.poll() is not None:
                log.close();del prop_running[t];prop_attempted.add(t)
                if p.returncode==0 and (prop/'fields'/f'{cid}_s1.npz').exists():
                    schedule_production(cid,lam,registry,prop)
        # Prioritize six fresh baselines, then decreasing contrasts.
        for lam in LAM:
            for cid in CASES:
                t=tag(cid,lam)
                if ready(cid,lam):
                    if lam==1 and not (BASE/'verification'/f'{cid}_lambda1_comparison.json').exists():compare(cid)
                    registry=register(cid,lam);prop=BASE/'proppant'/t
                    if (prop/'summary.json').exists():schedule_production(cid,lam,registry,prop)
                    elif t not in prop_running and t not in prop_attempted and len(prop_running)<int(ctrl.get('proppant_workers',2)):
                        prop.mkdir(parents=True,exist_ok=True);log=(prop/'run.log').open('w',encoding='utf-8')
                        env=os.environ.copy();env.update(MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
                        p=subprocess.Popen([sys.executable,'-X','utf8',str(ROOT/'run_registered_proppant.py'),'--registry',str(registry),'--cases',cid,'--schemes','1','--out',str(prop)],env=env,stdout=log,stderr=subprocess.STDOUT)
                        prop_running[t]=(p,log,cid,lam,registry,prop)
                    continue
                if t in running or t in attempted or len(running)>=int(ctrl.get('workers',4)):continue
                out=BASE/'pl3d'/t;out.mkdir(parents=True,exist_ok=True)
                (BASE/'logs').mkdir(exist_ok=True)
                log=(BASE/'logs'/f'{t}.log').open('w',encoding='utf-8');env=os.environ.copy()
                env.update(MKL_NUM_THREADS=str(ctrl.get('threads',1)),OMP_NUM_THREADS=str(ctrl.get('threads',1)),OPENBLAS_NUM_THREADS='1',NUMBA_NUM_THREADS='1',PYTHONUTF8='1')
                p=subprocess.Popen([str(PYPL),'-X','utf8',str(ROOT/'run_contrast_case.py'),'--config',str(BASE/'configs'/f'{t}.json'),'--out',str(out)],env=env,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
                running[t]=(p,log)
        complete=[tag(cid,lam) for lam in LAM for cid in CASES if ready(cid,lam)]
        prop_complete=[tag(cid,lam) for lam in LAM for cid in CASES if (BASE/'proppant'/tag(cid,lam)/'summary.json').exists()]
        dump(BASE/'queue_status.json',{'pid':os.getpid(),'pl3d_complete':complete,'pl3d_running':list(running),
              'pl3d_failed':sorted(attempted-set(complete)),'proppant_complete':prop_complete,'proppant_running':list(prop_running),
              'proppant_failed':sorted(prop_attempted-set(prop_complete))})
        if len(prop_complete)==30 or (not running and not prop_running and len(attempted|set(complete))==30):break
        time.sleep(4)
if __name__=='__main__':main()
