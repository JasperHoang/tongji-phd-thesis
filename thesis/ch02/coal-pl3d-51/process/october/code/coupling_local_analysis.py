"""Independent root-sign and fixed-operator liquid-budget diagnosis."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
import shapely
from shapely.geometry import LineString
from shapely.ops import polygonize

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'diagnostics/coupling_review_20261028'
PROJECT=Path(r'G:\thesis_code\Fortran转Python_sr311')


def read(path):
    return json.loads(path.read_text('utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def budget(run,cluster):
    folder=run/'patch_evidence/pressure_observer/latest_event'
    files=[folder/x for x in ('event.json','state.npz','actual_FinDiffOprtr.npz')]
    hashes={str(p):digest(p) for p in files}
    with np.load(files[1],allow_pickle=False) as archive:
        z={k:archive[k].copy() for k in archive.files}
    F=sparse.load_npz(files[2]).tocsr()
    ids=z['global_ids'].astype(int);rows=np.flatnonzero(np.isin(ids,cluster))
    assert len(rows)==len(cluster)
    outside=np.flatnonzero(~np.isin(ids,cluster))
    internal=F[rows,:][:,rows]
    cut=F[rows,:][:,outside]
    offdiag=F[:,:len(ids)]-sparse.diags(F[:,:len(ids)].diagonal())
    assert not np.any(offdiag.data<0.)
    assert np.max(np.asarray(internal.sum(axis=0)))<=1.e-25
    assert np.all(z['final_p'][ids[outside]]>=0.)
    dt,area=float(z['dt']),float(z['cell_area'])
    storage=float(np.sum(z['final_w'][cluster]-z['old_w'][cluster])*area)
    injection=float(z['Q'][cluster].sum()*dt)
    potential=float(z['leakoff'][cluster].sum())
    maximum=float(dt*area*cut.dot(z['final_p'][ids[outside]]).sum())
    p=np.r_[z['final_p'][ids],np.zeros(F.shape[1]-len(ids))]
    actual_flux=float(dt*area*np.asarray(F.dot(p)).ravel()[rows].sum())
    cfg=read(run/'config.json');nx=cfg['mesh']['nx']
    xs=np.linspace(*cfg['mesh']['x_bounds_m'],nx)
    ys=np.linspace(*cfg['mesh']['y_bounds_m'],cfg['mesh']['ny'])
    neighbors=outside[np.unique(cut.nonzero()[1])]
    report={'source_run':str(run),'cluster_ids':cluster,'dt_s':dt,
            'source_event':read(files[0]).get('summary',{}),
            'storage_increment_m3':storage,'potential_Carter_m3':potential,
            'direct_injection_m3':injection,'actual_net_inflow_m3':actual_flux,
            'maximum_net_inflow_at_nonnegative_pressure_m3':maximum,
            'required_actual_leakoff_for_this_candidate_m3':actual_flux+injection-storage,
            'storage_minus_injection_over_maximum_inflow':(storage-injection)/maximum if maximum else None,
            'storage_plus_potential_over_maximum_inflow':(storage+potential-injection)/maximum if maximum else None,
            'cluster_center_coordinates':[[float(xs[i%nx]),float(ys[i//nx])] for i in cluster],
            'cluster_is_imposed_tip':bool(np.all(np.isin(cluster,z['to_impose']))),
            'cluster_is_elastic_tip':bool(np.all(np.isin(cluster,z['elasticity_EltTip']))),
            'neighbor_ids':ids[neighbors].tolist(),
            'neighbor_contact_ids':np.intersect1d(ids[neighbors],z['active']).tolist(),
            'cluster_pressure_pa':z['final_p'][cluster].tolist(),
            'neighbor_pressure_pa':z['final_p'][ids[neighbors]].tolist(),
            'neighbor_aperture_m':z['final_w'][ids[neighbors]].tolist(),
            'source_sha256':hashes,
            'scope':'Captured conductivity, exterior pressure and imposed width frozen; not a proof of impossibility for every coupled solution.',
            'transient_advance':False,'production_result_changed':False}
    assert all(digest(Path(p))==value for p,value in hashes.items())
    return report


def main():
    os.environ['NUMBA_CACHE_DIR']=str(Path(os.environ['TEMP'])/'b106_front_20261008_cache')
    sys.path.insert(0,str(PROJECT/'single_fracture'))
    import bootstrap
    bootstrap.load_solver()
    from mesh_config import make_mesh
    sys.path.insert(0,str(ROOT/'code/ssd_v15/upstream_v11'))
    from incremental_edge_front import interpolator,true_sdf,edge_roots
    from shapely.strtree import STRtree
    cfg=read(ROOT/'runs_accelerated_v15/z1965_336da1b5/config.json')
    mesh=make_mesh(cfg['mesh'])
    src=DEST/'z1965_step_b/reconstruction_000.npz'
    with np.load(src,allow_pickle=False) as z:
        front=z['old_front'].copy();delta=z['delta'].copy()
    poly,=polygonize([LineString(s.reshape(2,2)) for s in front])
    edge=25903;p0,p1=mesh.VertexCoor[mesh.Connectivityedgesnodes[edge]]
    f=interpolator(mesh,delta)
    points=np.asarray(poly.exterior.coords)
    segments=np.stack((points[:-1],points[1:]),axis=1)
    tree=STRtree([LineString(s) for s in segments])
    samples=f(np.stack((p0,(p0+p1)/2,p1)))
    roots=edge_roots(p0,p1,samples,poly,segments,tree,float(np.nanmax(abs(delta))),80.)
    signs=[]
    for t,point in roots:
        offset=1.e-6/np.linalg.norm(p1-p0)
        near=p0+np.array([t-offset,t,t+offset])[:,None]*(p1-p0)
        values=true_sdf(poly,near)+f(near)
        signs.append({'point':point.tolist(),'residual_m':float(values[1]),
                      'sign_change':bool(values[0]*values[2]<0.),'adjacent_residuals_m':values.tolist()})
    root_report={'edge_id':edge,'endpoints':[p0.tolist(),p1.tolist()],
                 'root_count':len(roots),'root_sign_tests':signs,
                 'two_distinct_sign_changing_roots':len(roots)==2 and all(s['sign_change'] for s in signs),
                 'reconstructed_from_saved_actual_trial':True,'source_sha256':digest(src)}
    b=budget(ROOT/'runs_accelerated_v15/z1995_a8d55d9a',[13269])
    report={'front':root_report,'supply':b,'production_code_modified':False}
    (DEST/'local_evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'front':root_report,'supply':{k:b[k] for k in (
        'cluster_ids','dt_s','storage_increment_m3','potential_Carter_m3',
        'maximum_net_inflow_at_nonnegative_pressure_m3','required_actual_leakoff_for_this_candidate_m3',
        'storage_minus_injection_over_maximum_inflow','neighbor_contact_ids','cluster_pressure_pa')}},ensure_ascii=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(13.4,4.25),layout='constrained')
    ax=fig.add_subplot(131)
    xx,yy=np.meshgrid(np.linspace(-18.,-16.,260),np.linspace(-.95,.45,230))
    xy=np.c_[xx.ravel(),yy.ravel()]
    implicit=(true_sdf(poly,xy)+f(xy)).reshape(xx.shape)
    ax.contour(xx,yy,implicit,levels=[0.],colors=['#1978a5'],linewidths=2.)
    ax.plot(points[:,0],points[:,1],color='#34434b',lw=1.3,label='上一步已接受前缘')
    ax.plot([],[],color='#1978a5',lw=2.,label='当前试算的连续前缘')
    ax.plot([p0[0],p1[0]],[p0[1],p1[1]],color='#b77e19',lw=2.5,label='出现两个交点的网格边')
    for _,point in roots:ax.scatter(*point,s=38,c='#cc3a48',zorder=5)
    ax.set(xlim=(-18.,-16.),ylim=(-.95,.45),xlabel='水平位置 / m',ylabel='相对射孔深度 / m',
           title='(a) 1965 m：真实双交点')
    ax.legend(loc='lower left',fontsize=8,frameon=False)
    ax.grid(alpha=.18);ax.set_aspect('equal')
    ax=fig.add_subplot(132)
    ts=np.linspace(0.,1.,800);ps=p0+ts[:,None]*(p1-p0)
    values=true_sdf(poly,ps)+f(ps)
    ax.axhline(0.,color='#65757b',lw=.8)
    ax.plot(ps[:,0],values,color='#1978a5',lw=2.)
    for _,point in roots:ax.scatter(point[0],0.,c='#cc3a48',s=36,zorder=4)
    ax.set(xlabel='该网格边的水平位置 / m',ylabel='前缘方程残差 / m',
           title='(b) 两个根均发生符号变化')
    ax.grid(alpha=.18)
    ax=fig.add_subplot(133)
    vals=np.array([b['storage_increment_m3'],b['potential_Carter_m3'],
                   b['maximum_net_inflow_at_nonnegative_pressure_m3']])*1e6
    bars=ax.bar(['所需储液\n增量','潜在\nCarter滤失','非负压下\n供液上限'],vals,
                color=['#d16947','#d7ae66','#33998e'],width=.6)
    for rect,val in zip(bars,vals):
        ax.text(rect.get_x()+rect.get_width()/2,val,f'{val:.3g}',ha='center',va='bottom',fontsize=9)
    ax.set(ylabel='该冻结单元的液量 / mL',title='(c) 1995 m：单元13269供液预算')
    ax.text(.98,.96,f"仅储液需求 / 供液上限\n{b['storage_minus_injection_over_maximum_inflow']:.2f} 倍",
            transform=ax.transAxes,ha='right',va='top',fontsize=10)
    ax.set_ylim(0,max(vals)*1.3);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.suptitle('失败步骤的局部证据：前缘表示限制与供液不足',fontsize=14)
    fig.savefig(DEST/'coupling_failure_analysis.png',dpi=200)
    fig.savefig(DEST/'coupling_failure_analysis.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
