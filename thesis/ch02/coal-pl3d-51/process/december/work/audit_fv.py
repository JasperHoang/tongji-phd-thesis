"""Recheck the fixed-grid results using the per-step fields, independently of the solve."""
from data import *
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist
import shapely as sh
sys.path.insert(0,'G:/thesis_code/Fortran转Python_sr311/single_fracture')
from geology_factory import load_geology
def audit(d,tag='accepted256',coarse='accepted128'):
    f,grid,info=supplement(d,tag)
    root=f.parent;cfg=read(root/'input.json')
    inp=cfg['params']; parent=P(cfg['root_state']);old=decode(parent)
    nx,ny=old.mesh.nx,old.mesh.ny;N=nx*ny;hx=old.mesh.hx;hy=old.mesh.hy;A=hx*hy
    xyz=old.mesh.CenterCoor
    fields=load_geology(inp).vector_fields(*xyz.T)
    stress=fields['stress_pa']*1e-6;ct=fields['carter_m_sqrt_s']
    Ep=inp['young_modulus_pa']/(1-inp['poisson_ratio']**2)
    full=asgrid(old,d);last=old.w*1000
    c0=full['fill_fraction'];fc=c0.copy()
    initial=np.where(np.isfinite(old.Tarrival),old.Tarrival,old.TarrvlZrVrtx)
    secondary=np.full(N,np.nan)
    fluid=old.pFluid*1.e-6
    kw=np.minimum(last,.00001)
    yy,xx=np.mgrid[-ny+1:ny,-nx+1:nx];R=np.zeros_like(yy,dtype=float)
    for xx0 in (.5*hx+xx*hx,.5*hx-xx*hx):
        for yy0 in (.5*hy+yy*hy,.5*hy-yy*hy):
            R+=(xx0**2+yy0**2)**.5/(xx0*yy0)
    R*=Ep/(8*np.pi)*1e-9
    h=[json.loads(l) for l in (root/'steps.jsonl').read_text().splitlines()]
    with np.load(root/'trajectory.npz') as z:a={k:z[k] for k in z.files}
    assert len(a['offsets'])==len(h)+1
    errs=[];sign=0;growth=0;max_eng=0;max_leak=0;min_sink=1;max_flux=0
    lastT=float(old.time);lk=float(old.LkOffTotal);peak=0;freeerr=0;minP=np.inf
    for it,row in enumerate(h):
        t=row['raw_time_s'];dt=t-lastT
        ids,w,p,F,L,U,c,m=[a[k][slice(*a['offsets'][it:it+2])] for k in ('ids','width_mm','pressure_mpa','fill','sink_mm','carter_mm','contact','limited')]
        i,j,q=[a[k][slice(*a['edge_offsets'][it:it+2])] for k in ('edge0','edge1','flux_mm')]
        assert np.all(np.diff(ids)>0) and np.all(np.isfinite(p)) and np.all(np.isfinite(w)) and w.min()>=0 and p.min()>=0
        assert np.all((F>=fc[ids])&(F<=1)) and np.all(np.isin(np.flatnonzero(fc>0),ids))
        minP=min(minP,p.min()*1e6)
        full_w=np.zeros(N);full_w[ids]=w
        # Recompute every face flux from its locations, previous aperture and final pressures.
        distance=np.linalg.norm(xyz[ids[i]]-xyz[ids[j]],axis=1)
        assert np.all(np.isin(abs(ids[i]-ids[j]),[1,nx]))
        qtest=dt*(p[i]-p[j])*((last[ids[i]]+last[ids[j]])*.5)**3/(12*inp['viscosity_pa_s']*distance**2)
        max_flux=max(max_flux,max(abs(qtest-q))*A/1000)
        mass=w-last[ids]+L
        np.add.at(mass,i,qtest);np.add.at(mass,j,-qtest)
        mass[ids==old.source[0]]-=dt*cfg['rate_m3_s']*1000/A
        errs.append(float(abs(mass).max()*A/1000))
        # Rebuild the two wet-age cohorts independently using integrated Carter terms.
        new=(fc[ids]==0)&(F>0);later=(fc[ids]>0)&(F>fc[ids])
        secondary[ids[later]]=lastT
        def rootdiff(arr):
            return np.sqrt(np.maximum(t-arr,0))-np.sqrt(np.maximum(lastT-arr,0))
        expected=4000*ct[ids]*(c0[ids]*np.nan_to_num(rootdiff(initial[ids]))+(F-c0[ids])*np.nan_to_num(rootdiff(secondary[ids])))
        secondary[ids[new]]=t
        max_leak=max(max_leak,max(abs(expected-U))*A/1000)
        assert np.max(L-U)<1e-10 and np.min(L)>-1e-10 and np.allclose(L[~m],U[~m],rtol=0,atol=1e-11)
        min_sink=min(min_sink,float(L.min()*A/1e3))
        assert np.all(abs(p[m]*1e6-1.)<.01) and np.all(w[c]==kw[ids][c])
        lk+=float(L.sum()*A/1000);assert abs(lk-row['leakoff_m3'])<1e-10
        assert not np.any((F==0)&(w!=0))
        assert abs(1e-3*A*w.sum()-row['volume_m3'])<1.e-9
        # Different convolution implementation, no use of the iterative solver matrix.
        H=fftconvolve(full_w.reshape(ny,nx),R,mode='same').ravel()+stress
        freeerr=max(freeerr,float(max(abs(H[ids[~c]]-p[~c])))*1e6)
        peak=max(peak,float((p-H[ids]).max())*1e6)
        assert np.all(w>=kw[ids]-1e-12)
        if new.any():
            # Accepted extensions must be contiguous and meet the opening-energy test.
            incoming=np.isin(j,np.where(new)[0]);u,v=ids[i[incoming]],ids[j[incoming]]
            assert np.array_equal(np.sort(v),ids[new])
            assert np.all(fc[u]>0)
            prestress=fftconvolve(last.reshape(ny,nx),R,mode='same').ravel()+stress
            G=(fluid[u]-prestress[v])**2*1.e12/(2.*R[ny-1,nx-1]*1e9)
            assert np.all(fluid[u]>prestress[v]) and np.all(G>=fields['toughness_pa_sqrt_m'][v]**2/Ep)
            growth+=int(new.sum())
        last=full_w;kw[ids]=np.minimum(1.e-5,np.maximum(kw[ids],w));fluid[ids]=p;lastT=t;fc[ids]=F
    assert max(errs)<1e-9 and max_flux<1e-10 and max_leak<1e-11 and max(peak,freeerr)<.01
    assert np.allclose(grid['aperture_m'],last*1e-3,atol=1e-13,rtol=0) and np.array_equal(grid['fill_fraction'],fc)
    assert abs(lk-grid['total_leakoff_m3'])<1e-11
    assert np.allclose(grid['fluid_pressure_pa'][fc>0],fluid[fc>0]*1.e6,atol=1e-6,rtol=0)
    check=geometry_audit(grid)
    assert check['passed']
    _,g0,_=supplement(d,coarse)
    q=met(grid);ref=met(g0)
    ret=dict(depth_m=d,independent_step_checks_passed=True,full_steps=len(h),initial_added_m3=cfg['v0'],final_volume_added=info['final']['pumped_m3'],
        geometry_audit=check,field_sha256=sha(f),state_archive_sha256=sha(root/'trajectory.npz'),max_flux_error_m3=float(max_flux),
        max_cell_residual_m3=max(errs),max_carter_diff_m3=float(max_leak),min_sink_m3=min_sink,max_mechanical_error_pa=max(peak,freeerr),
        pressure_min_pa=float(minP),mass_error=info['max_mass_rel'],n_new_cells=growth,**q,
        relative_difference_percent={k:100*(q[k]/ref[k]-1) for k in q})
    write(root/'independent_check.json',ret)
    print(d,'step error',f'{max(errs):.3g}', 'free',f'{freeerr:.3g}','sensitivity', [round(v,3) for v in ret['relative_difference_percent'].values()],flush=True)
if __name__=='__main__':
    for d in list(map(int,sys.argv[1:])) or DEPTHS[1:]:
        audit(d)

