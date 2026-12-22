from pathlib import Path
import os, sys, json, csv, hashlib
sys.dont_write_bytecode = True
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '4'
import numpy as np
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
BATCH=Path('G:/thesis_code/v6_layered/sensitivity_analysis/production_batch_20260910')
CORE=BATCH/'runtime/core'
sys.path.insert(0,str(CORE))
from mesh_tools import load_mesh
DAYS=np.array([0,2,30,90,180,364,365])
EPS_P=.05
EPS_S=.01

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,np.ndarray):return clean(v.tolist())
    if isinstance(v,np.generic):return clean(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    if isinstance(v,Path):return str(v)
    return v

def dump(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def csvwrite(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(clean(r) for r in rows)

def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def cases():
    data=json.loads((BATCH/'interfracture_stress_paths_20260912/data_manifest.json').read_text(encoding='utf-8'))['cases']
    geometry={c['case_id']:c for c in json.loads((BATCH/'shmax_xy_zm30_20260911/data_manifest.json').read_text(encoding='utf-8'))['cases']}
    for c in data:
        other=geometry[c['case_id']]
        assert c['source_run']==other['source_run'] and c['mesh_path']==other['mesh_path']
        c['contrast_MPa']=other['contrast_MPa'];c['angle_deg']=other['angle_deg']
        c.setdefault('mesh_sha256',other['mesh_sha256'])
    return sorted(data,key=lambda c:(c['contrast_MPa'],c['angle_deg']))

def statepath(c,day):
    run=Path(c['source_run'])
    return run/'predictor_previous.npz' if day==364 else run/f'state_day_{day:03d}.npz'

def loadstate(c,day):
    with np.load(statepath(c,day),allow_pickle=False) as z:
        data={k:z[k].copy() for k in ('p','p_frac','u','slip','slip_distance','aperture_hydraulic','conductivity_mD_m','t','step')}
    assert abs(float(data['t'])/86400-day)<1e-9
    return data

def weighted(values,weights):return float(np.average(values,weights=weights))

def quantile(values,weights,q=(.05,.5,.95)):
    good=np.isfinite(values)&(weights>0)
    if not good.any():return np.full(len(q),np.nan)
    v,w=values[good],weights[good];order=np.argsort(v);v,w=v[order],w[order]
    # Inverse of the weighted empirical CDF, no assumption of independent faces.
    c=np.cumsum(w)/w.sum()
    return v[np.minimum(np.searchsorted(c,q),len(v)-1)]

def native_normal(m,s,ref,kn):
    u=s['u'].reshape(-1,3)
    jump=(u[m.tri_plus_mech_nodes]-u[m.tri_minus_mech_nodes]).mean(1)
    un=np.einsum('ij,ij->i',jump,m.tri_normals)
    return (-ref['sigma_n0']-kn*(un-ref['un0']))/1e6
