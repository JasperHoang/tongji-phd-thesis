"""Native-element subdomain force replay and same-pressure load counterfactuals.

No flow/time advancement. Native committed friction history is conditioned on
the actual snapshot; any additional return-map correction is solved and logged.
"""
from common import *
import argparse, time, gc
import scipy.sparse as sp
from layer_config import LayerConfig
from material_fields import MaterialFields
from fracture_contact import ContactParams
from v5_fracture import V5Mechanics
from elasticity_fem import assemble_K_matrix_from,compute_stress_per_tet
from biot_coupling import assemble_B_from
from mesh_tools import trace_from_cells
import numerics
from numerics import configure_linear_solver, solve_sparse

OUT=ROOT/'mechanical_controls'

def clear_factors():
    for solver,_ in numerics._PARDISO_CACHE.values():
        solver.free_memory(everything=True)
    numerics._PARDISO_CACHE.clear()

def correction(mech,slip):
    return np.asarray(mech.contact.J.T@(mech.mesh.tri_areas[:,None]*mech.contact.params.K_s*slip).ravel()).ravel()

class Subdomain:
    def __init__(self,mech,radius,cfg):
        self.mech=mech;m=mech.mesh;self.mesh=m
        self.cells=np.flatnonzero(np.max(abs(m.cell_centers[:,:2]-150),axis=1)<radius)
        self.cellmask=np.zeros(m.n_cells,bool);self.cellmask[self.cells]=True
        assert self.cellmask[m.tri_plus_cell].all() and self.cellmask[m.tri_minus_cell].all(),'Subdomain cuts a fracture'
        self.nodes=np.unique(m.tet_to_node_mech[self.cells])
        othernodes=np.unique(m.tet_to_node_mech[~self.cellmask])
        self.interface_nodes=np.intersect1d(self.nodes,othernodes)
        self.active=np.zeros(m.n_nodes_mech*3,bool)
        self.active[(self.nodes[:,None]*3+np.arange(3)).ravel()]=True
        self.interface=np.zeros_like(self.active)
        self.interface[(self.interface_nodes[:,None]*3+np.arange(3)).ravel()]=True
        bottom=self.nodes[m.nodes_mech[self.nodes,2]<m.nodes_orig[:,2].min()+1e-7]
        assert len(bottom)>3
        # A bottom roller retains original vertical restraint. Three in-plane
        # gauge DOFs remove only x/y translation and z-axis rigid rotation.
        a=int(bottom[np.argmin(np.linalg.norm(m.nodes_mech[bottom,:2]-[150-radius,150-radius],axis=1))])
        b=int(bottom[np.argmax(m.nodes_mech[bottom,0])])
        assert abs(m.nodes_mech[b,0]-m.nodes_mech[a,0])>radius
        self.pins=np.array([3*a,3*a+1,3*b+1])
        self.fixed=np.r_[3*bottom+2,self.pins]
        self.free=self.active.copy();self.free[self.fixed]=False
        # Reassemble selected tetrahedra. DO NOT slice the global bulk stiffness.
        mat=mech.materials
        self.Kbulk=assemble_K_matrix_from(m.nodes_mech,m.tet_to_node_mech[self.cells],m.n_nodes_mech,mech.mp,
                    lam_per_cell=mat.lame_lambda[self.cells],mu_per_cell=mat.lame_mu[self.cells])
        self.K=(self.Kbulk+mech.K_fracture).tocsr()
        self.B=assemble_B_from(m.nodes_mech,m.tet_to_node_mech[self.cells],m.n_nodes_mech)
        # Only original top-face tractions belong to the internal column.
        bd=np.flatnonzero((m.face_to_cells[:,1]==-1)&self.cellmask[np.maximum(m.face_to_cells[:,0],0)])
        fc=m.face_centers[bd]
        assert (fc[:,:2]>1e-6).all() and (fc[:,:2]<300-1e-6).all()
        top=bd[fc[:,2]>-1e-7]
        ids=trace_from_cells(m.face_to_nodes[top],m.face_to_cells[top,0],m.tet_to_node_orig,m.tet_to_node_mech)
        self.traction=np.zeros_like(self.active,dtype=float)
        for i in range(3):np.add.at(self.traction,ids[:,i]*3+2,-cfg.sigma_V_top_Pa*m.face_areas[top]/3)
        self.radius=radius
        self.Kff=self.K[self.free][:,self.free]

    def rhs(self,s):
        return self.traction+self.B.T@(self.mech.materials.alpha[self.cells]*s['p'][self.cells])

    def equivalent_force(self,s):
        mech=self.mech
        trial=mech.contact.trial(s['u'],s['slip'],s['p_frac'])
        raw=self.K@s['u']-correction(mech,s['slip']+trial.slip_delta)-self.rhs(s)
        interior=self.free&~self.interface
        scale=max(np.linalg.norm(self.rhs(s)[self.free]),1.)
        leakage=float(np.linalg.norm(raw[interior])/scale)
        assert leakage<5e-9,('interior residual',leakage)
        force=np.zeros_like(raw)
        # Values on original vertical Dirichlet DOFs are absorbed into support
        # reactions. This convention has no effect on free-DOF displacements.
        used=self.interface.copy();used[self.fixed[self.fixed%3==2]]=False
        force[used]=raw[used]
        return force,leakage

    def solve(self,s,force):
        mech=self.mech;u=s['u'].copy();u[self.free]=0.
        f=self.rhs(s)+force
        u[self.free]=solve_sparse(self.Kff,(f+correction(mech,s['slip'])-self.K@u)[self.free])
        scale=max(np.linalg.norm(f[self.free]),1.)
        norm=None
        def residual(v):
            trial=mech.contact.trial(v,s['slip'],s['p_frac'])
            r=self.K@v-correction(mech,s['slip']+trial.slip_delta)-f
            return r,trial,float(np.linalg.norm(r[self.free])/scale)
        for it in range(41):
            r,trial,norm=residual(u)
            if norm<=1e-10:break
            assert it<40,('subdomain Newton failure',norm)
            tang=self.K
            if trial.sliding.any():tang=tang+mech.contact.stiffness(trial)-mech.centroid_elastic
            du=np.zeros_like(u);du[self.free]=solve_sparse(tang[self.free][:,self.free],-r[self.free])
            for j in range(16):
                candidate=u+2.**(-j)*du
                new=residual(candidate)[2]
                if new<norm*(1-1e-4*2.**(-j)) or new<=1e-10:
                    u=candidate;break
            else:raise RuntimeError(('subdomain line search',norm))
        reaction=np.zeros_like(r);reaction[self.fixed]=r[self.fixed]
        plastic=correction(mech,s['slip']+trial.slip_delta)
        total=(f+plastic+reaction).reshape(-1,3)
        resultant=total.sum(0)
        moment=np.cross(self.mesh.nodes_mech-[150,150,-30],total).sum(0)
        loadnorm=max(float(np.linalg.norm(total,axis=1).sum()),1.)
        pinmax=float(np.max(abs(reaction[self.pins])))
        force_rel=float(np.linalg.norm(resultant)/loadnorm)
        moment_rel=float(np.linalg.norm(moment)/(loadnorm*300))
        assert force_rel<1e-8 and moment_rel<1e-8,(force_rel,moment_rel)
        assert pinmax/loadnorm<1e-8,('Non-negligible gauge reactions',pinmax,loadnorm)
        return u,dict(residual=norm,newton_iterations=it,additional_sliding_faces=int(trial.sliding.sum()),
                    maximum_additional_slip_m=float(abs(trial.slip_delta).max()),minimum_dissipation=float(trial.dissipation.min()),
                    resultant_N=resultant,moment_Nm=moment,force_balance_relative=force_rel,moment_balance_relative=moment_rel,
                    maximum_horizontal_gauge_reaction_N=pinmax,gauge_reaction_relative=pinmax/loadnorm)

def run_case(c,radii):
    start=time.perf_counter();cid=c['case_id'];run=Path(c['source_run'])
    settings=json.loads((run/'settings.json').read_text(encoding='utf-8'))
    cfg=LayerConfig.from_json(settings['config_source']);m=load_mesh(c['mesh_path'])
    mat=MaterialFields.from_config(cfg,m);params=ContactParams(**settings['contact'])
    for name in ['v5_fracture.py','elasticity_fem.py','mesh_tools.py','mesh.py','biot_coupling.py','fracture_contact.py','material_fields.py']:
        assert sha(CORE/name)==settings['source_sha256'][name],name
    mech=V5Mechanics(m,mat,cfg,params,alpha_f=1.)
    with np.load(run/'reference.npz') as z:ref={k:z[k].copy() for k in z.files}
    for key in ['un0','ut0','sigma_n0']:setattr(mech.contact,key,ref[key].copy())
    pay=(m.tri_centers[:,2]>=-40-1e-9)&(m.tri_centers[:,2]<=-20+1e-9)
    w=m.tri_areas[pay]
    data={int(day):loadstate(c,int(day)) for day in DAYS}
    for day,s in data.items():
        native=mech.residual(s['u'],s['p'],s['p_frac'],s['slip'])[2]
        assert native<=2e-9,('Original state not balanced',cid,day,native)
    knh=settings['config']['global']['v6']['K_n_hydraulic'];fm=settings['config']['global']['fracture_mech']
    b0=data[0]['aperture_hydraulic'];sn0=native_normal(m,data[0],ref,params.K_n)
    results=[];summary=[]
    for radius in radii:
        sub=Subdomain(mech,radius,cfg);f0,leak0=sub.equivalent_force(data[0]);records=[];snAh=[];snBh=[];Cgh=[];fh=[]
        for day,s in data.items():
            ft,leak=sub.equivalent_force(s)
            ua,auditA=sub.solve(s,ft)
            ub,auditB=sub.solve(s,f0)
            sna=native_normal(m,dict(u=ua),ref,params.K_n)
            snb=native_normal(m,dict(u=ub),ref,params.K_n)
            saved=native_normal(m,s,ref,params.K_n)
            reproduce=float(abs(sna-saved).max())
            assert reproduce<1e-4,('Failed original-traction replay',cid,day,reproduce)
            cg=sna-snb
            deltaP=(data[0]['p_frac']-s['p_frac'])/1e6
            ba=np.clip(m.tri_aperture-(sna-sn0+deltaP)*1e6/knh,fm['a_min_m'],fm['a_max_m'])
            bb=np.clip(m.tri_aperture-(snb-sn0+deltaP)*1e6/knh,fm['a_min_m'],fm['a_max_m'])
            assert abs(ba-s['aperture_hydraulic']).max()<1e-7
            record=dict(day=day,replayA=auditA,referenceB=auditB,interior_leakage=leak,
                        max_native_Sn_reproduction_error_MPa=reproduce,max_actual_aperture_reproduction_error_m=float(abs(ba-s['aperture_hydraulic']).max()),
                        C_gamma_mean_MPa=weighted(cg[pay],w),C_gamma_q05_q50_q95_MPa=quantile(cg[pay],w),
                        closure_promoted_area_fraction=float(w[cg[pay]>.01].sum()/w.sum()),
                        closure_relieved_area_fraction=float(w[cg[pay]<-.01].sum()/w.sum()),
                        actual_b_mean_mm=weighted(ba[pay]*1e3,w),reference_b_mean_mm=weighted(bb[pay]*1e3,w),
                        actual_C_retention=weighted(ba[pay]**3,w)/weighted(b0[pay]**3,w),
                        reference_C_retention=weighted(bb[pay]**3,w)/weighted(b0[pay]**3,w))
            records.append(record);snAh.append(sna);snBh.append(snb);Cgh.append(cg);fh.append(ft[sub.interface].copy())
            summary.append(dict(case_id=cid,contrast_MPa=c['contrast_MPa'],angle_deg=c['angle_deg'],radius_m=radius,
                                **{k:v for k,v in record.items() if k not in ('replayA','referenceB','C_gamma_q05_q50_q95_MPa')},
                                C_gamma_q05_MPa=record['C_gamma_q05_q50_q95_MPa'][0],C_gamma_q50_MPa=record['C_gamma_q05_q50_q95_MPa'][1],
                                C_gamma_q95_MPa=record['C_gamma_q05_q50_q95_MPa'][2],reference_residual=auditB['residual'],
                                reference_additional_sliding_faces=auditB['additional_sliding_faces']))
            print(json.dumps(clean(dict(case=cid,radius=radius,day=day,C_gamma=record['C_gamma_mean_MPa'],replay_error=reproduce,B_iters=auditB['newton_iterations']))),flush=True)
        name=f'{cid}_r{radius:g}'
        np.savez_compressed(OUT/f'{name}.npz',days=DAYS,xyz=m.tri_centers,area_m2=m.tri_areas,pay_mask=pay,
            Sn_actual_MPa=np.array(snAh),Sn_reference_load_MPa=np.array(snBh),C_gamma_MPa=np.array(Cgh),
            interface_nodes=sub.interface_nodes,interface_dof_mask=sub.interface,interface_forces_N=np.array(fh),
            subdomain_cells=sub.cells,subdomain_fixed_dofs=sub.fixed)
        result=dict(case_id=cid,radius_m=radius,native_cells=len(sub.cells),mechanical_nodes=len(sub.nodes),
            interface_nodes=len(sub.interface_nodes),records=records,
            conditioning='Same actual full internal pressure and actual committed slip at each snapshot; solve additional native Coulomb return map. This is a conditional static counterfactual, not a new production history.',
            boundary_convention='Original bottom vertical roller retained. Side interface forces assembled from internal native elements; vertical force at roller DOFs assigned to support reactions. Three horizontal rigid-mode gauges use actual displacements; negligible reactions verified.')
        dump(OUT/f'{name}_verification.json',result);results.append(result);clear_factors();gc.collect()
    return summary,results

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    OUT.mkdir(exist_ok=True);configure_linear_solver('pardiso')
    ids=['ds_p00_a000','ds_p00_a030','ds_p00_a045','ds_p00_a075','ds_m05_a045','ds_p10_a045']
    if args.pilot:ids=ids[:1]
    allcases={c['case_id']:c for c in cases()};summaries=[];results=[]
    manifest=dict(status='running',case_ids=ids,radii_m=[90] if args.pilot else [90,110],cases=[],flow_solves=0)
    for cid in ids:
        summary,case_results=run_case(allcases[cid],manifest['radii_m']);summaries+=summary;results+=case_results
        manifest['cases']=results;dump(OUT/'manifest.json',manifest);csvwrite(OUT/'summary.csv',summaries)
        clear_factors();gc.collect()
    manifest['status']='pilot_complete' if args.pilot else 'complete';manifest['state_pairs']=len(summaries)
    dump(OUT/'manifest.json',manifest);print('MECHANICAL COMPLETE',len(results),flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:dump(OUT/'failure.json',dict(error=repr(e)));raise
