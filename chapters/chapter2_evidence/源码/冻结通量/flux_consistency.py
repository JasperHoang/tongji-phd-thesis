"""Frozen-state pressure-difference evaluation; original files are read-only."""
from pathlib import Path
from decimal import Decimal, localcontext
import csv, json, hashlib, math, time
import numpy as np
from scipy.sparse import csr_matrix

ROOT=Path(__file__).resolve().parent
R=ROOT.parent
OUT=ROOT/'analysis'
OUT.mkdir(exist_ok=True)

def write_csv(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader();out.writerows(rows)

def jsonread(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def difference_flux(F,p):
    """Retain each observed face coefficient without averaging or clipping."""
    n=len(p)
    if F.shape[0]!=n or F.shape[1]<n: raise ValueError('matrix shape')
    if F[:,n:].nnz and np.any(F[:,n:].data!=0): raise ValueError('nonzero exterior coefficient')
    A=F[:,:n].tocoo()
    use=A.row!=A.col
    i,j,a=A.row[use],A.col[use],A.data[use]
    if np.any(a<0): raise ValueError('negative connection coefficient')
    return np.bincount(i,weights=a*(p[j]-p[i]),minlength=n)

def exact_flux(F,p,i):
    with localcontext() as ctx:
        ctx.prec=50
        pi=Decimal.from_float(float(p[i]));v=Decimal(0)
        for j,c in zip(F.indices[F.indptr[i]:F.indptr[i+1]],F.data[F.indptr[i]:F.indptr[i+1]]):
            if j!=i and j<len(p):
                v+=Decimal.from_float(float(c))*(Decimal.from_float(float(p[j]))-pi)
        return v

def error(value,ref):
    with localcontext() as ctx:
        ctx.prec=50
        return float(abs(Decimal.from_float(float(value))-ref))

def main():
    started=time.perf_counter();rows=[];high=[];sources=[];inputs=[]
    checks=[]
    F=csr_matrix([[-2.,2.,0.],[2.,-5.,3.],[0.,3.,-3.]])
    for pressure,expected in [(np.array([10.,10.,10.]),np.zeros(3)),(np.array([0.,3.,5.]),np.array([6.,0.,-6.]))]:
        actual=difference_flux(F,pressure)
        checks.append({'case':'constant' if pressure[0]==10 else 'balanced_throughflow','passed':bool(np.array_equal(actual,expected))})
    if not all(x['passed'] for x in checks): raise RuntimeError('analytic fixtures failed')
    for batch,manifest in [('batchA','manifest.json'),('batchH2','manifest_resumed.json'),('batchH2w','manifest_resumed.json')]:
        cases=jsonread(R/batch/manifest)
        verify=jsonread(R/batch/'verification_full.json')['runs'] if batch=='batchH2' else None
        for case in cases:
            if not case.get('capture_supply'):continue
            if batch=='batchA' and case['family'] not in ['v16','v17','v18']:continue
            if verify is not None and verify[case['run_id']]['passed'] is not True:raise RuntimeError('unverified input')
            cap=R/batch/'capture'/case['run_id']
            inputs.append({'batch':batch,'run_id':case['run_id'],'depth_m':case['depth_m'],'family':case['family']})
            for line in (cap/'index.jsonl').read_text(encoding='utf-8').splitlines():
                ent=json.loads(line)
                if not ent.get('saved') or 'file' not in ent:continue
                path=cap/ent['file'];raw=path.read_bytes()
                sources.append({'path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),'source_type':'existing_capture'})
                with np.load(path,allow_pickle=False) as z:
                    n=len(z['ids']);p=z['p'];dt=float(z['dt']);area=float(z['area']);tol=float(z['arithmetic'])
                    F=csr_matrix((z['F_data'],z['F_indices'],z['F_indptr']),shape=tuple(z['F_shape']))
                    old=np.asarray(F@np.r_[p,np.zeros(F.shape[1]-n)]).ravel()
                    new=difference_flux(F,p)
                    oldvol=(dt*old+dt*z['Q']/area-(z['w']-z['old_w']))*area
                    newvol=(dt*new+dt*z['Q']/area-(z['w']-z['old_w']))*area
                    if not np.array_equal(oldvol,z['demand']):
                        if np.max(np.abs(oldvol-z['demand']))>tol:raise RuntimeError('cannot reproduce original demand')
                    local=z['local'].astype(int)
                    maskold=oldvol[local]<-tol;masknew=newvol[local]<-tol
                    relold=oldvol[local]>z['potential'][local]+tol
                    relnew=newvol[local]>z['potential'][local]+tol
                    constant=np.full(n,3e7)
                    constold=np.asarray(F@np.r_[constant,np.zeros(F.shape[1]-n)]).ravel()
                    constnew=difference_flux(F,constant)
                    A=F[:,:n].tocsr();sym=A-A.T
                    scale=float(np.max(np.abs(F.data)))
                    rownorm=np.asarray(np.abs(F).sum(axis=1)).ravel()
                    rowerr=np.asarray(F.sum(axis=1)).ravel()
                    ident={'source_type':'derived_frozen_state','batch':batch,'run_id':case['run_id'],'depth_m':case['depth_m'],'family':case['family'],'sequence':ent['sequence']}
                    rows.append({**ident,'n':n,'max_row_sum_relative':float(np.max(np.abs(rowerr)/np.maximum(rownorm,np.finfo(float).tiny))),
                        'max_face_asymmetry_relative':float(np.max(np.abs(sym.data))/scale) if sym.nnz else 0.,
                        'constant_old_max_m_s':float(np.max(np.abs(constold))),'constant_new_max_m_s':float(np.max(np.abs(constnew))),
                        'max_volume_change_m3':float(np.max(np.abs(newvol-oldvol))),'arithmetic_tolerance_m3':tol,
                        'max_change_over_tolerance':float(np.max(np.abs(newvol-oldvol)))/tol,'infeasible_classification_changes':int(np.count_nonzero(maskold!=masknew)),
                        'release_classification_changes':int(np.count_nonzero(relold!=relnew)),
                        'n_constrained_rows':len(local),'old_infeasible_rows':int(maskold.sum()),'new_infeasible_rows':int(masknew.sum()),
                        'demand_reproduction_max_m3':float(np.max(np.abs(oldvol-z['demand'])))})
                    failure=set(ent['row'].get('new_negative_ids',[])+ent['row'].get('infeasible_storage_ids',[]))
                    selected=set(np.flatnonzero(np.isin(z['ids'],list(failure))).tolist())
                    selected.update([0,n//2,n-1])
                    for i in sorted(selected):
                        ref=exact_flux(F,p,i)
                        high.append({**ident,'cell_id':int(z['ids'][i]),'failure_cell':int(z['ids'][i]) in failure,
                            'old_absolute_error_m_s':error(old[i],ref),'new_absolute_error_m_s':error(new[i],ref),
                            'old_volume_error_m3':dt*area*error(old[i],ref),'new_volume_error_m3':dt*area*error(new[i],ref)})
    write_csv('flux_systems.csv',rows);write_csv('flux_high_precision_rows.csv',high);write_csv('flux_source_files.csv',sources)
    summaries={}
    for label,allowed in [('vendor',['batchA','batchH2']),('wet_diagnostic',['batchH2w'])]:
        rr=[r for r in rows if r['batch'] in allowed];hh=[r for r in high if r['batch'] in allowed]
        summaries[label]={'runs':len({r['run_id'] for r in rr}),'systems':len(rr),'rows':sum(r['n'] for r in rr),
            'max_volume_change_m3':max(r['max_volume_change_m3'] for r in rr),'max_change_over_tolerance':max(r['max_change_over_tolerance'] for r in rr),
            'infeasible_classification_changes':sum(r['infeasible_classification_changes'] for r in rr),'release_classification_changes':sum(r['release_classification_changes'] for r in rr),
            'constant_old_max_m_s':max(r['constant_old_max_m_s'] for r in rr),'constant_new_max_m_s':max(r['constant_new_max_m_s'] for r in rr),
            'max_face_asymmetry_relative':max(r['max_face_asymmetry_relative'] for r in rr),'max_row_sum_relative':max(r['max_row_sum_relative'] for r in rr),
            'high_precision_rows':len(hh),'high_precision_improved':sum(r['new_absolute_error_m_s']<r['old_absolute_error_m_s'] for r in hh),
            'high_precision_worsened':sum(r['new_absolute_error_m_s']>r['old_absolute_error_m_s'] for r in hh),
            'max_old_volume_error_m3':max(r['old_volume_error_m3'] for r in hh),'max_new_volume_error_m3':max(r['new_volume_error_m3'] for r in hh),
            'source_type':'derived_frozen_state','scope':'arithmetic evaluation only; no transient solver claim'}
    summary={'protocol_sha256':hashlib.sha256((ROOT/'局部通量检验预设.md').read_bytes()).hexdigest(),'analytic_checks':checks,'groups':summaries,'wall_s':time.perf_counter()-started,
             'original_inputs_unchanged':all(hashlib.sha256(Path(x['path']).read_bytes()).hexdigest()==x['sha256'] for x in sources)}
    (OUT/'flux_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
