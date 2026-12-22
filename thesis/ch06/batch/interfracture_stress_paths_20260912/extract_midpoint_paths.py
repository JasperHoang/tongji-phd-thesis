"""Read saved V6 states at fixed interfracture midpoints; no simulation calls."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
from scipy.stats import t as student_t

R=Path(__file__).resolve().parent
B=R.parent
DAYS=[0,2,30,90,180,365]
T95=float(student_t.ppf(.975,3))

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def containing_cell(xyz,point):
    candidates=np.flatnonzero(((xyz.min(1)-1e-9<=point)&(point<=xyz.max(1)+1e-9)).all(1))
    a=xyz[candidates]
    bary123=np.linalg.solve((a[:,1:]-a[:,:1]).transpose(0,2,1),(point-a[:,0])[:,:,None])[:,:,0]
    bary=np.c_[1-bary123.sum(1),bary123]
    inside=(bary.min(1)>=-1e-9)&(bary.max(1)<=1+1e-9)
    assert inside.any(),('No containing cell',point)
    valid=np.flatnonzero(inside);j=valid[np.argmax(bary[valid].min(1))]
    return int(candidates[j]),bary[j],int(inside.sum())

def verify_intersections(nodes,tris,fids,intersections,angle):
    center=np.array([150.,150.,-30.]);d=np.array([np.cos(np.radians(angle)),-np.sin(np.radians(angle)),0.])
    a=nodes[tris];e1=a[:,1]-a[:,0];e2=a[:,2]-a[:,0];normal=np.cross(e1,e2)
    den=normal@d;good=np.abs(den)>1e-12
    s=np.full(len(a),np.nan);s[good]=np.einsum('ij,ij->i',a[good,0]-center,normal[good])/den[good]
    v=center+s[:,None]*d-a[:,0]
    g11=np.einsum('ij,ij->i',e1,e1);g22=np.einsum('ij,ij->i',e2,e2);g12=np.einsum('ij,ij->i',e1,e2)
    b1=np.einsum('ij,ij->i',v,e1);b2=np.einsum('ij,ij->i',v,e2);det=g11*g22-g12*g12
    u=(b1*g22-b2*g12)/det;w=(b2*g11-b1*g12)/det
    good &= (u>=-1e-8)&(w>=-1e-8)&(u+w<=1+1e-8)&(np.abs(s)<=60)
    hits=np.flatnonzero(good)
    assert set(fids[hits])==set(range(5))
    selected=[]
    for r in intersections:
        options=hits[(fids[hits]==int(r['fracture_id_0based']))&(np.abs(s[hits]-float(r['s_m']))<1e-7)]
        assert len(options)>0
        j=int(options[0]);p=center+float(r['s_m'])*d
        np.testing.assert_allclose(p,[float(r[k]) for k in ['x_m','y_m','z_m']],atol=1e-8,rtol=0)
        selected.append(j)
    return selected,normal/np.linalg.norm(normal,axis=1)[:,None]

def projection(tensor,n):
    return (tensor[...,0]*n[...,0]**2+tensor[...,1]*n[...,1]**2+tensor[...,2]*n[...,2]**2
            +2*tensor[...,3]*n[...,0]*n[...,1]+2*tensor[...,4]*n[...,1]*n[...,2]+2*tensor[...,5]*n[...,0]*n[...,2])

def main():
    manifest=json.loads((B/'shmax_xy_zm30_20260911/data_manifest.json').read_text(encoding='utf-8'))
    coords=[];interrows=[];paths=[];summaries=[];metrics=[];robust=[];checks=[]
    (R/'data').mkdir(exist_ok=True)
    for c in manifest['cases']:
        ident=c['case_id'];angle=c['angle_deg'];contrast=c['contrast_MPa'];run=Path(c['source_run'])
        assert sha(c['mesh_path'])==c['mesh_sha256']
        with np.load(c['mesh_path']) as m:
            nodes=m['nodes'];tets=m['tets'];tris=m['triangles'];fids=m['fracture_ids']
        xyz=nodes[tets];centers=xyz.mean(1);vol=np.abs(np.linalg.det(xyz[:,1:]-xyz[:,:1]))/6
        with np.load(Path(c['mesh_path']).parent/'material_fields.npz') as m:
            alpha=m['biot_alpha'];E=m['E_Pa'];nu=m['nu'];lid=m['layer_id']
        ipath=B/'shmin_xy_zm30_20260911/wells'/f'{ident}_fracture_intersections.csv'
        ints=sorted(read_csv(ipath),key=lambda x:float(x['s_m']))
        assert len(ints)==5 and len({r['fracture_id_0based'] for r in ints})==5
        hittri,normals=verify_intersections(nodes,tris,fids,ints,angle)
        ip=np.array([[float(row[k]) for k in ['x_m','y_m','z_m']] for row in ints]);points=(ip[:-1]+ip[1:])/2
        ids=[];neighborhoods={radius:[] for radius in [5.,10.]}
        for j,(row,tri) in enumerate(zip(ints,hittri)):
            interrows.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,spatial_fracture=j+1,
                                  source_fracture_id=int(row['fracture_id_0based']),triangle_id=tri,**{k:float(row[k]) for k in ['s_m','x_m','y_m','z_m']}))
        for j,p in enumerate(points):
            cell,bary,nvalid=containing_cell(xyz,p);ids.append(cell)
            r=dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,probe=f'P{j+1}',
                   left_spatial_fracture=j+1,right_spatial_fracture=j+2,
                   left_source_fracture_id=int(ints[j]['fracture_id_0based']),right_source_fracture_id=int(ints[j+1]['fracture_id_0based']),
                   x_m=float(p[0]),y_m=float(p[1]),z_m=float(p[2]),s_m=(float(ints[j]['s_m'])+float(ints[j+1]['s_m']))/2,
                   spacing_m=float(np.linalg.norm(ip[j+1]-ip[j])),cell_id=cell,containing_cells=nvalid,
                   cell_center_distance_m=float(np.linalg.norm(centers[cell]-p)),layer_id=int(lid[cell]),alpha=float(alpha[cell]),
                   minimum_barycentric_coordinate=float(bary.min()),**{f'barycentric_{k}':float(bary[k]) for k in range(4)})
            assert lid[cell]==1
            coords.append(r)
            dist=np.linalg.norm(centers-p,axis=1)
            for radius in neighborhoods:
                nbr=np.flatnonzero(dist<=radius)
                assert len(nbr)>0,(ident,j,radius)
                neighborhoods[radius].append(nbr)
        ids=np.array(ids);record={};neigh_records={radius:[] for radius in neighborhoods};sourcehash={};tensor_error=0.
        for day in DAYS:
            source=run/f'state_day_{day:03d}.npz';sourcehash[source.name]=sha(source)
            if source.name in c['source_state_sha256']:assert sourcehash[source.name]==c['source_state_sha256'][source.name]
            with np.load(source) as z:
                assert float(z['t'])==day*86400.
                s=z['total_stress_compression_Pa']/1e6;p=z['p']/1e6;sh=z['Shmin_Pa']/1e6;sH=z['SHmax_Pa']/1e6
                eigen=np.linalg.eigvalsh(s[ids][:,[0,3,3,1]].reshape(-1,2,2))
                tensor_error=max(tensor_error,float(abs(eigen[:,0]-sh[ids]).max()))
                np.testing.assert_allclose(eigen[:,0],sh[ids],atol=1e-12,rtol=0)
                st=s[ids];eff=st.copy();eff[:,:3]-=(alpha[ids]*p[ids])[:,None]
                val={'Shmin_MPa':sh[ids],'SHmax_MPa':sH[ids],'p_MPa':p[ids],
                     'effective_Shmin_MPa':sh[ids]-alpha[ids]*p[ids],
                     'sigma_xx_MPa':st[:,0],'sigma_yy_MPa':st[:,1],'sigma_zz_MPa':st[:,2],'sigma_xy_MPa':st[:,3],
                     'normal_projection_MPa':.5*(projection(st,normals[hittri[:-1]])+projection(st,normals[hittri[1:]])),
                     'compression_strain':eff[:,:3].sum(1)*1e6*(1-2*nu[ids])/E[ids]}
                if day==0:base={k:v.copy() for k,v in val.items()}
                val['delta_Shmin_MPa']=val['Shmin_MPa']-base['Shmin_MPa']
                val['delta_effective_Shmin_MPa']=val['effective_Shmin_MPa']-base['effective_Shmin_MPa']
                val['delta_p_MPa']=val['p_MPa']-base['p_MPa']
                val['delta_compression_strain']=val['compression_strain']-base['compression_strain']
                record[day]=val
                for j in range(4):
                    paths.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,probe=f'P{j+1}',cell_id=int(ids[j]),
                                      **{k:float(v[j]) for k,v in val.items()}))
                for name,v in val.items():
                    mean=float(v.mean());sd=float(v.std(ddof=1));half=T95*sd/2
                    summaries.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,field=name,n=4,
                                          mean=mean,sample_sd=sd,se=sd/2,ci95_low=mean-half,ci95_high=mean+half,ci95_width=2*half,
                                          minimum=float(v.min()),maximum=float(v.max())))
                for radius,nbrs in neighborhoods.items():
                    nv=np.array([np.average(sh[q],weights=vol[q]) for q in nbrs]);neigh_records[radius].append(nv)
                    for j,v in enumerate(nv):robust.append(dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,probe=f'P{j+1}',
                                                               radius_m=radius,cells=len(nbrs[j]),Shmin_MPa=float(v)))
        sh=np.array([record[d]['Shmin_MPa'] for d in DAYS]);mu=sh.mean(1);sd=sh.std(1,ddof=1);width=T95*sd
        last=sh[-1]-sh[-2];delta=sh-sh[0];dw=T95*delta.std(1,ddof=1)
        im=int(np.argmin(mu));wm=int(np.argmax(width[1:]))+1
        met=dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,mean_day000_MPa=float(mu[0]),mean_day030_MPa=float(mu[2]),mean_day365_MPa=float(mu[-1]),
                 minimum_saved_mean_day=DAYS[im],rebound_from_saved_minimum_MPa=float(mu[-1]-mu[im]),late_change_180_365_MPa=float(mu[-1]-mu[-2]),
                 early_drop_0_30_MPa=float(mu[0]-mu[2]),ci95_width_day000_MPa=float(width[0]),ci95_width_day030_MPa=float(width[2]),
                 ci95_width_day180_MPa=float(width[-2]),ci95_width_day365_MPa=float(width[-1]),maximum_production_ci95_width_day=DAYS[wm],
                 ci95_width_365_over_30=float(width[-1]/width[2]),ci95_width_365_over_production_max=float(width[-1]/width[wm]),
                 delta_ci95_width_365_over_30=float(dw[-1]/dw[2]))
        for threshold in [.001,.01,.05,.1]:
            tag=str(threshold).replace('.','p')
            met[f'points_late_increase_over_{tag}_MPa']=int((last>threshold).sum())
        for radius,nv in neigh_records.items():
            nv=np.array(nv);met[f'neighborhood_{radius:g}m_late_mean_change_MPa']=float((nv[-1]-nv[-2]).mean())
        metrics.append(met)
        np.savez_compressed(R/'data'/f'{ident}_midpoint_paths.npz',days=np.array(DAYS),points_xyz_m=points,cell_ids=ids,
                            intersections_xyz_m=ip,intersection_triangles=np.array(hittri),source_fracture_ids=np.array([int(r['fracture_id_0based']) for r in ints]),
                            **{name:np.array([record[d][name] for d in DAYS]) for name in record[0]})
        checks.append(dict(case_id=ident,source_run=str(run),mesh_path=c['mesh_path'],mesh_sha256=c['mesh_sha256'],
                           source_state_sha256=sourcehash,intersections_sha256=sha(ipath),reference_sha256=sha(run/'reference.npz'),
                           settings_sha256=sha(run/'settings.json'),material_sha256=sha(Path(c['mesh_path']).parent/'material_fields.npz'),
                           maximum_probe_eigen_error_MPa=tensor_error))
        print(f'{ident}: mean day365={mu[-1]:.4f}; late change={mu[-1]-mu[-2]:+.5f}; CI width 365/30={width[-1]/width[2]:.3f}',flush=True)
    for name,rows in [('probe_coordinates.csv',coords),('fracture_intersections.csv',interrows),('midpoint_paths.csv',paths),('midpoint_summary.csv',summaries),
                      ('rebound_and_spread.csv',metrics),('neighborhood_robustness.csv',robust)]:write_csv(R/name,rows)
    dump(R/'data_manifest.json',dict(cases=checks,days=DAYS,case_count=24,probe_count=96,confidence_interval='pointwise mean +/- t(0.975,3) * sample_SD / sqrt(4)',
                                   t_critical=T95,assumption='Nominal independent-sample t interval; fixed spatial probes are not independent experimental repetitions.',
                                   sampling='Piecewise constant stress of the original tetrahedron containing the exact midpoint; no spatial/time smoothing.',
                                   original_values_modified=False,new_production_simulations=0))

if __name__=='__main__':main()
