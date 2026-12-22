"""Reconstruct saved contact tractions using frozen topology; no equilibrium solve."""
from pathlib import Path
import sys,json
import numpy as np
from extract_midpoint_paths import R,B,DAYS,sha,read_csv,write_csv,dump,projection

sys.dont_write_bytecode=True
CORE=B/'runtime/core'
sys.path.insert(0,str(CORE))
from mesh_tools import load_mesh

def main():
    manifest=json.loads((R/'data_manifest.json').read_text(encoding='utf-8'))
    locations=read_csv(R/'fracture_intersections.csv');rows=[];aggregate=[];checks=[]
    for c in manifest['cases']:
        ident=c['case_id'];run=Path(c['source_run']);settings=json.loads((run/'settings.json').read_text())
        contrast=settings['config']['_sensitivity']['stress_difference_MPa'];angle=settings['config']['_sensitivity']['angle_deg']
        for name in ['mesh.py','mesh_tools.py']:
            assert sha(CORE/name)==settings['source_sha256'][name]
        m=load_mesh(c['mesh_path']);fm=settings['config']['global']['fracture_mech'];v6=settings['config']['global']['v6']
        kn=settings['contact']['K_n'];knh=v6['K_n_hydraulic'];af=fm['alpha_f'];amin=fm['a_min_m'];amax=fm['a_max_m'];psi=np.radians(fm['psi_deg'])
        with np.load(run/'reference.npz') as z:ref={k:z[k] for k in z.files}
        il=sorted([r for r in locations if r['case_id']==ident],key=lambda r:int(r['spatial_fracture']))
        scopes=[]
        for r in il:
            fid=int(r['source_fracture_id']);ix=m.fracture_tris[fid];p=np.array([float(r[k]) for k in ['x_m','y_m','z_m']])
            near=ix[np.linalg.norm(m.tri_centers[ix]-p,axis=1)<=3.]
            assert len(near)>0
            scopes.extend([(int(r['spatial_fracture']),fid,'whole_fracture',ix),
                           (int(r['spatial_fracture']),fid,'near_well_3m',near),
                           (int(r['spatial_fracture']),fid,'intersection_face',np.array([int(r['triangle_id'])]))])
            for radius in [5.,10.]:
                near_r=ix[np.linalg.norm(m.tri_centers[ix]-p,axis=1)<=radius]
                scopes.append((int(r['spatial_fracture']),fid,f'near_well_{radius:g}m',near_r))
        maxap=0.;maxref=0.;global_ref=None;casearrays=[]
        for day in DAYS:
            source=run/f'state_day_{day:03d}.npz';assert sha(source)==c['source_state_sha256'][source.name]
            with np.load(source) as z:
                u=z['u'].reshape(-1,3);pf=z['p_frac'];ap=z['aperture_hydraulic'];slip=z['slip_distance'];tensor=z['total_stress_compression_Pa']
                assert len(u)==m.n_nodes_mech
                jump=(u[m.tri_plus_mech_nodes].mean(1)-u[m.tri_minus_mech_nodes].mean(1))
                un=np.einsum('ij,ij->i',jump,m.tri_normals)
                if day==0:
                    np.testing.assert_array_equal(z['u'],ref['u_ref'])
                    maxref=float(abs(un-ref['un0']).max());assert maxref<1e-13
                    avg=.5*(tensor[m.tri_plus_cell]+tensor[m.tri_minus_cell])
                    np.testing.assert_allclose(projection(avg,m.tri_normals),-ref['sigma_n0'],atol=1e-7,rtol=1e-14)
                closure_total=-ref['sigma_n0']-kn*(un-ref['un0'])
                closure_effective=closure_total-af*pf
                expected=np.clip(m.tri_aperture+(kn*(un-ref['un0'])+af*(pf-settings['p0_Pa']))/knh+np.tan(psi)*slip,amin,amax)
                maxap=max(maxap,float(abs(expected-ap).max()));assert np.max(abs(expected-ap))<1e-11
                current=dict(total_normal_MPa=closure_total/1e6,effective_normal_MPa=closure_effective/1e6,
                             pressure_MPa=pf/1e6,aperture_mm=ap*1000,conductivity_mD_m=z['conductivity_mD_m'],
                             floor_fraction=(ap<=amin+1e-12).astype(float))
                if day==0:initial={k:v.copy() for k,v in current.items()}
                current['delta_effective_normal_MPa']=current['effective_normal_MPa']-initial['effective_normal_MPa']
                current['delta_total_normal_MPa']=current['total_normal_MPa']-initial['total_normal_MPa']
                current['delta_pressure_MPa']=current['pressure_MPa']-initial['pressure_MPa']
                for order,fid,scope,ix in scopes:
                    r=dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,spatial_fracture=order,
                           source_fracture_id=fid,scope=scope,faces=len(ix),area_m2=float(m.tri_areas[ix].sum()))
                    r.update({k:float(np.average(val[ix],weights=m.tri_areas[ix])) for k,val in current.items()})
                    rows.append(r)
                for scope,member in [('all_fracture_faces','whole_fracture'),('all_near_well_patches','near_well_3m'),
                                     ('all_near_well_patches_5m','near_well_5m'),('all_near_well_patches_10m','near_well_10m')]:
                    ix=np.arange(m.n_tris) if scope=='all_fracture_faces' else np.concatenate([x[3] for x in scopes if x[2]==member])
                    r=dict(case_id=ident,contrast_MPa=contrast,angle_deg=angle,day=day,scope=scope,faces=len(ix),area_m2=float(m.tri_areas[ix].sum()))
                    r.update({k:float(np.average(val[ix],weights=m.tri_areas[ix])) for k,val in current.items()})
                    aggregate.append(r)
                    if scope=='all_fracture_faces':casearrays.append(r)
        checks.append(dict(case_id=ident,maximum_reconstructed_aperture_error_m=maxap,initial_jump_error_m=maxref,
                           mechanics_nodes=m.n_nodes_mech,fracture_faces=m.n_tris))
        print(f'{ident}: effective closure delta365={casearrays[-1]["delta_effective_normal_MPa"]:+.4f} MPa; aperture replay error={maxap:.2e} m',flush=True)
    write_csv(R/'fracture_closure_paths.csv',rows);write_csv(R/'fracture_closure_summary.csv',aggregate)
    dump(R/'closure_verification.json',dict(passed=True,cases=checks,definition='compression-positive effective normal = -sigma_n0 - K_n*(un-un0) - alpha_f*p_frac',
                                           no_mechanics_solve=True,original_values_modified=False))

if __name__=='__main__':main()
